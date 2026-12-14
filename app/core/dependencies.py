import logging

from app.clients.backend_client import BackendClient
from app.config import get_settings
from app.rag.embeddings import BGE_M3_Embedding, EmbeddingModel, OpenAIEmbedding
from app.rag.qdrant import QdrantManager
from app.rag.retrieval import Retriever
from app.services.conversation import ConversationManager
from app.services.handover import HandoverService
from app.services.booking_repository import BookingRepository
from app.services.knowledge_base import KnowledgeBaseService
from app.services.guest_identity import GuestIdentityService

logger = logging.getLogger(__name__)

conversation_manager = ConversationManager()
handover_service = HandoverService()
booking_repository = BookingRepository()

_settings = get_settings()

if (_settings.embedding_provider or "local").strip().lower() == "openai":
    embedding_model: EmbeddingModel = OpenAIEmbedding(
        api_key=_settings.openai_api_key or "",
        model=_settings.embedding_model,
        base_url=_settings.openai_base_url,
    )
    _use_reranker = False if _settings.use_reranker is False else False
else:
    embedding_model = BGE_M3_Embedding()
    _use_reranker = bool(_settings.use_reranker)

qdrant_manager = QdrantManager(
    url=_settings.qdrant_url,
    api_key=_settings.qdrant_api_key,
    collection_name=_settings.qdrant_collection,
)
try:
    qdrant_manager.create_collection(vector_size=embedding_model.vector_size)
except Exception as exc:
    logger.warning("Qdrant collection initialization deferred: %s", exc)

retriever = Retriever(
    qdrant=qdrant_manager,
    embedding_model=embedding_model,
    use_reranker=_use_reranker,
)
knowledge_base_service = KnowledgeBaseService(
    qdrant=qdrant_manager,
    embedding_model=embedding_model,
    bm25_invalidator=retriever.invalidate_hotel,
)
backend_client = BackendClient(
    base_url=_settings.backend_base_url,
    api_key=_settings.backend_api_key,
    default_hotel_slug=_settings.default_hotel_slug,
)
guest_identity_service = GuestIdentityService()
