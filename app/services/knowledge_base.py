import secrets
from collections.abc import Callable

from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager
from app.schemas.knowledge import KnowledgeEntry


class KnowledgeBaseService:
    def __init__(
        self,
        qdrant: QdrantManager,
        embedding_model: BGE_M3_Embedding,
        bm25_invalidator: Callable[[str], None] | None = None,
    ):
        self.qdrant = qdrant
        self.embedding_model = embedding_model
        self._bm25_invalidator = bm25_invalidator

    def _invalidate_bm25(self, hotel_slug: str) -> None:
        if self._bm25_invalidator is not None:
            self._bm25_invalidator(hotel_slug)

    def create(self, entry: KnowledgeEntry) -> KnowledgeEntry:
        knowledge_id = self._generate_knowledge_id()
        entry = entry.model_copy(update={"knowledge_id": knowledge_id})

        normalized_question = self._normalize_question(entry.question)
        existing = self.qdrant.get_by_question(
            hotel_slug=entry.hotel_slug,
            question=normalized_question,
        )
        if existing:
            raise ValueError(
                "Knowledge entry with the same question already exists for this hotel."
            )

        text = f"{entry.question}\n{entry.answer}"
        vector = self.embedding_model.embed_documents([text])[0]
        payload = entry.model_dump(mode="json", exclude_none=True)
        payload["knowledge_id"] = entry.knowledge_id
        payload["question_normalized"] = normalized_question

        point = self._build_point(
            knowledge_id=entry.knowledge_id,
            vector=vector.tolist(),
            payload=payload,
        )
        self.qdrant.upsert_points([point])
        self._invalidate_bm25(entry.hotel_slug)
        return entry

    def create_from_staff_answer(
        self,
        hotel_slug: str,
        conversation_id: int,
        question: str,
        answer: str,
        category: str = "General",
        language: str = "en",
    ) -> KnowledgeEntry:
        entry = KnowledgeEntry(
            knowledge_id=0,
            hotel_slug=hotel_slug,
            category=category,
            question=question,
            answer=answer,
            language=language,
            status="pending",
            source_type="staff_answer",
            conversation_id=conversation_id,
        )
        return self.create(entry)

    def _generate_knowledge_id(self) -> int:
        while True:
            knowledge_id = secrets.randbits(63)
            if knowledge_id == 0:
                continue
            if self.qdrant.get_by_knowledge_id(knowledge_id=knowledge_id) is None:
                return knowledge_id

    @staticmethod
    def _normalize_question(question: str) -> str:
        return " ".join(question.strip().lower().split())

    @staticmethod
    def _build_point(knowledge_id: int, vector: list[float], payload: dict):
        from qdrant_client.models import PointStruct

        return PointStruct(
            id=knowledge_id,
            vector=vector,
            payload=payload,
        )

    def get(self, knowledge_id: int) -> KnowledgeEntry | None:
        point = self.qdrant.get_by_knowledge_id(knowledge_id=knowledge_id)
        if point is None:
            return None
        return KnowledgeEntry.model_validate(point.payload or {})

    def list_by_hotel(self, hotel_slug: str) -> list[KnowledgeEntry]:
        points = self.qdrant.list_by_hotel(hotel_slug=hotel_slug)
        return [
            KnowledgeEntry.model_validate(point.payload or {})
            for point in points
        ]

    def get_existing_knowledge_ids(
        self,
        hotel_slug: str,
    ) -> set[int]:
        points = self.qdrant.list_by_hotel(
            hotel_slug=hotel_slug,
        )

        return {
            int(point.payload["knowledge_id"])
            for point in points
            if point.payload and point.payload.get("knowledge_id") is not None
        }

    def get_knowledge_updated_at(
        self,
        knowledge_id: int,
    ) -> str | None:
        point = self.qdrant.get_by_knowledge_id(
            knowledge_id=knowledge_id,
        )

        if point is None or point.payload is None:
            return None

        updated_at = point.payload.get("updated_at")

        if updated_at is None:
            return None

        return str(updated_at)

    def update(self, entry: KnowledgeEntry) -> KnowledgeEntry:
        existing = self.qdrant.get_by_knowledge_id(
            knowledge_id=entry.knowledge_id
        )
        if existing is None:
            raise ValueError(
                f"Knowledge entry '{entry.knowledge_id}' does not exist."
            )

        existing_payload = existing.payload or {}
        old_question = existing_payload.get("question", "")
        normalized_question = self._normalize_question(entry.question)

        if normalized_question != self._normalize_question(old_question):
            duplicate = self.qdrant.get_by_question(
                hotel_slug=entry.hotel_slug,
                question=normalized_question,
            )
            if duplicate and duplicate.id != existing.id:
                raise ValueError(
                    "Knowledge entry with the same question already exists for this hotel."
                )

        text = f"{entry.question}\n{entry.answer}"
        vector = self.embedding_model.embed_documents([text])[0]
        payload = entry.model_dump(mode="json", exclude_none=True)
        payload["knowledge_id"] = entry.knowledge_id
        payload["question_normalized"] = normalized_question

        self.qdrant.update_point(
            point_id=entry.knowledge_id,
            vector=vector.tolist(),
            payload=payload,
        )
        self._invalidate_bm25(entry.hotel_slug)
        return entry

    def delete(self, knowledge_id: int) -> None:
        existing = self.qdrant.get_by_knowledge_id(knowledge_id=knowledge_id)
        if existing is None:
            raise ValueError(
                f"Knowledge entry '{knowledge_id}' does not exist."
            )

        hotel_slug = (existing.payload or {}).get("hotel_slug")
        self.qdrant.delete_point(point_id=knowledge_id)
        if hotel_slug:
            self._invalidate_bm25(hotel_slug)

    def approve(self, knowledge_id: int) -> KnowledgeEntry:
        return self._set_status(knowledge_id=knowledge_id, status="approved")

    def reject(self, knowledge_id: int) -> KnowledgeEntry:
        return self._set_status(knowledge_id=knowledge_id, status="rejected")

    def _set_status(self, knowledge_id: int, status: str) -> KnowledgeEntry:
        existing = self.qdrant.get_by_knowledge_id(
            knowledge_id=knowledge_id
        )
        if existing is None:
            raise ValueError(
                f"Knowledge entry '{knowledge_id}' does not exist."
            )

        payload = dict(existing.payload or {})
        hotel_slug = payload.get("hotel_slug")
        payload["status"] = status

        self.qdrant.update_payload(
            point_id=knowledge_id,
            payload=payload,
        )
        if hotel_slug:
            self._invalidate_bm25(hotel_slug)

        return KnowledgeEntry.model_validate(payload)

    def sync_entries_batch(self, entries: list[dict]) -> int:
        """Batch-embed and upsert many Laravel knowledge entries in ONE OpenAI API call."""
        if not entries:
            return 0

        texts = [f"{e['question']}\n{e['answer']}" for e in entries]
        vectors = self.embedding_model.embed_documents(texts)

        points = []
        touched_hotels: set[str] = set()
        for entry, vector in zip(entries, vectors):
            normalized_question = self._normalize_question(entry["question"])
            priority_num = int(entry.get("priority", 5))
            payload = {
                "knowledge_id": entry["knowledge_id"],
                "hotel_slug": entry["hotel_slug"],
                "category": entry["category"],
                "question": entry["question"],
                "answer": entry["answer"],
                "language": "en",
                "status": "approved" if entry["status"] == "active" else "rejected",
                "priority": (
                    "high"
                    if priority_num >= 8
                    else "medium"
                    if priority_num >= 4
                    else "low"
                ),
                "metadata": entry.get("metadata"),
                "created_at": entry["created_at"],
                "updated_at": entry["updated_at"],
                "question_normalized": normalized_question,
                "source_type": "laravel",
            }
            points.append(
                self._build_point(
                    knowledge_id=entry["knowledge_id"],
                    vector=vector.tolist(),
                    payload=payload,
                )
            )
            touched_hotels.add(entry["hotel_slug"])

        self.qdrant.upsert_points(points)
        for slug in touched_hotels:
            self._invalidate_bm25(slug)
        return len(points)

    def sync_entry(
        self,
        knowledge_id: int,
        hotel_slug: str,
        category: str,
        question: str,
        answer: str,
        status: str,
        priority: int,
        metadata: dict | None,
        created_at: str,
        updated_at: str,
    ) -> KnowledgeEntry:
        normalized_question = self._normalize_question(question)

        text = f"{question}\n{answer}"
        vector = self.embedding_model.embed_documents([text])[0]

        payload = {
            "knowledge_id": knowledge_id,
            "hotel_slug": hotel_slug,
            "category": category,
            "question": question,
            "answer": answer,
            "language": "en",
            "status": "approved" if status == "active" else "rejected",
            "priority": (
                "high"
                if priority >= 8
                else "medium"
                if priority >= 4
                else "low"
            ),
            "metadata": metadata,
            "created_at": created_at,
            "updated_at": updated_at,
            "question_normalized": normalized_question,
            "source_type": "laravel",
            }

        point = self._build_point(
            knowledge_id=knowledge_id,
            vector=vector.tolist(),
            payload=payload,
        )

        self.qdrant.upsert_points([point])

        self._invalidate_bm25(hotel_slug)

        return KnowledgeEntry.model_validate(payload)
        
