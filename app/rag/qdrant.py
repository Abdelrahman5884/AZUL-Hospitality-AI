from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)


class QdrantManager:
    def __init__(
        self,
        url: str,
        api_key: str | None,
        collection_name: str = "hotel_knowledge_base",
    ):
        if not url:
            raise ValueError("QDRANT_URL is not configured.")

        self.collection_name = collection_name
        clean_api_key = api_key or None
        if url.startswith(("http://", "https://")):
            self.client = QdrantClient(
                url=url,
                api_key=clean_api_key,
            )
        else:
            self.client = QdrantClient(path=url)

    def create_collection(self, vector_size: int = 1024) -> None:
        collections = self.client.get_collections()
        exists = any(
            collection.name == self.collection_name
            for collection in collections.collections
        )

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )

        # Ensure payload indexes exist (required by Qdrant Cloud for filtered queries)
        for field_name, schema_type in (
            ("hotel_slug", PayloadSchemaType.KEYWORD),
            ("status", PayloadSchemaType.KEYWORD),
            ("question_normalized", PayloadSchemaType.KEYWORD),
            ("knowledge_id", PayloadSchemaType.INTEGER),
        ):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
            except Exception:
                # Embedded local Qdrant or already-existing index: safe to ignore
                pass

    def upsert_points(self, points: list[PointStruct]) -> None:
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

    def get_by_question(self, hotel_slug: str, question: str):
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="hotel_slug",
                    match=MatchValue(value=hotel_slug),
                ),
                FieldCondition(
                    key="question_normalized",
                    match=MatchValue(value=question),
                ),
            ]
        )

        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=query_filter,
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        return results[0] if results else None

    def get_by_knowledge_id(self, knowledge_id: int):
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="knowledge_id",
                    match=MatchValue(value=knowledge_id),
                ),
            ]
        )

        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=query_filter,
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
        return results[0] if results else None

    def list_by_hotel(self, hotel_slug: str):
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="hotel_slug",
                    match=MatchValue(value=hotel_slug),
                ),
            ]
        )

        results: list = []
        offset = None

        while True:
            page, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            results.extend(page)

            if next_offset is None:
                break

            offset = next_offset

        return results

    def update_point(
        self,
        point_id: int,
        vector: list[float],
        payload: dict,
    ) -> None:
        point = PointStruct(
            id=point_id,
            vector=vector,
            payload=payload,
        )

        self.client.upsert(
            collection_name=self.collection_name,
            points=[point],
        )

    def delete_point(self, point_id: int) -> None:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=[point_id],
        )

    def update_payload(self, point_id: int, payload: dict) -> None:
        self.client.set_payload(
            collection_name=self.collection_name,
            payload=payload,
            points=[point_id],
        )

    def search(
        self,
        query_vector: list[float],
        hotel_slug: str,
        top_k: int = 5,
        score_threshold: float | None = None,
    ):
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="hotel_slug",
                    match=MatchValue(value=hotel_slug),
                ),
                FieldCondition(
                    key="status",
                    match=MatchValue(value="approved"),
                ),
            ]
        )

        if hasattr(query_vector, "tolist"):
            query_vector = query_vector.tolist()

        return self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        ).points
