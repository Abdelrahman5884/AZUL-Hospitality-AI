from app.clients.backend_client import BackendClient
from app.services.knowledge_base import KnowledgeBaseService
from app.services.knowledge_sync import KnowledgeSyncService
from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager
from app.config import get_settings


settings = get_settings()

backend_client = BackendClient(
    settings.backend_base_url
)

qdrant = QdrantManager(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
)

embedding_model = BGE_M3_Embedding()

knowledge_base_service = KnowledgeBaseService(
    qdrant=qdrant,
    embedding_model=embedding_model,
)

sync_service = KnowledgeSyncService(
    backend_client=backend_client,
    knowledge_base_service=knowledge_base_service,
)

sync_service.sync()

print("Knowledge sync completed successfully.")
points = qdrant.list_by_hotel("qusour_el_arab")

print(f"Qdrant points found: {len(points)}")

for point in points:
    print("-" * 50)
    print("Point ID:", point.id)
    print("Payload:", point.payload)