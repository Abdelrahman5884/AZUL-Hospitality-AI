from app.clients.backend_client import BackendClient
from app.services.knowledge_base import KnowledgeBaseService


class KnowledgeSyncService:
    def __init__(
        self,
        backend_client: BackendClient,
        knowledge_base_service: KnowledgeBaseService,
    ):
        self.backend_client = backend_client
        self.knowledge_base_service = knowledge_base_service

    def sync(self, hotel_slug: str | None = None) -> dict:
        vector_size = getattr(
            self.knowledge_base_service.embedding_model,
            "vector_size",
            1024,
        )
        self.knowledge_base_service.qdrant.create_collection(vector_size=vector_size)
        knowledge_entries = self.backend_client.get_all_knowledge(
            hotel_slug=hotel_slug
        )

        hotels: dict[str, set[int]] = {}
        synced_count = 0
        skipped_count = 0
        deleted_count = 0

        for entry in knowledge_entries:
            hotels.setdefault(entry.hotel.slug, set()).add(entry.id)

        to_sync: list[dict] = []
        for entry in knowledge_entries:
            existing_updated_at = (
                self.knowledge_base_service.get_knowledge_updated_at(
                    entry.id
                )
            )

            laravel_updated_at = entry.updated_at.isoformat()

            if existing_updated_at == laravel_updated_at:
                skipped_count += 1
                continue

            to_sync.append(
                {
                    "knowledge_id": entry.id,
                    "hotel_slug": entry.hotel.slug,
                    "category": entry.category,
                    "question": entry.title,
                    "answer": entry.content,
                    "status": entry.status,
                    "priority": entry.priority,
                    "metadata": entry.metadata,
                    "created_at": entry.created_at.isoformat(),
                    "updated_at": laravel_updated_at,
                }
            )

        if to_sync:
            synced_count = self.knowledge_base_service.sync_entries_batch(to_sync)

        for slug in hotels:
            existing_ids = (
                self.knowledge_base_service.get_existing_knowledge_ids(
                    slug
                )
            )

            deleted_ids = existing_ids - hotels[slug]

            for knowledge_id in deleted_ids:
                self.knowledge_base_service.delete(
                    knowledge_id
                )
                deleted_count += 1

        return {
            "status": "ok",
            "hotels": sorted(hotels.keys()),
            "total_fetched": len(knowledge_entries),
            "synced": synced_count,
            "skipped": skipped_count,
            "deleted": deleted_count,
        }