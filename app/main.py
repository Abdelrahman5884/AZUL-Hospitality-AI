import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.handover import router as handover_router
from app.api.knowledge import router as knowledge_router
from app.api.booking import router as booking_router
from app.api.webhooks import router as webhooks_router
from app.config import get_settings
from app.core.dependencies import backend_client, knowledge_base_service, qdrant_manager, retriever
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chatbot import (
    ChatbotService,
    build_default_chatbot_service,
)
from app.services.knowledge_sync import KnowledgeSyncService

logger = logging.getLogger(__name__)
_sync_lock = threading.Lock()
_synced_once = False


def _load_fast_kb_from_backend() -> int:
    """Load active KB entries directly into fast in-memory BM25 (0 OpenAI Embedding calls!)."""
    entries = backend_client.get_all_knowledge()
    grouped: dict[str, list[dict]] = {}
    for entry in entries:
        if entry.status not in {"active", "approved"}:
            continue
        grouped.setdefault(entry.hotel.slug, []).append(
            {
                "knowledge_id": entry.id,
                "hotel_slug": entry.hotel.slug,
                "category": entry.category,
                "subcategory": None,
                "question": entry.title,
                "answer": entry.content,
                "language": "en",
                "priority": entry.priority,
                "status": "approved",
            }
        )
    return retriever.load_fast_documents(grouped)


def _ensure_synced() -> None:
    """Ensure knowledge is loaded from Laravel (ultra-fast cold start on serverless)."""
    global _synced_once
    if _synced_once:
        return
    with _sync_lock:
        if _synced_once:
            return
        try:
            settings = get_settings()
            if settings.embedding_provider.strip().lower() == "openai" and not settings.use_reranker:
                # Serverless fast path: 1 single JSON fetch + in-memory BM25 (~0.35s vs ~4s)
                loaded = _load_fast_kb_from_backend()
                logger.info("Fast in-memory KB loaded from Laravel: %d entries", loaded)
                _synced_once = True
                return

            vector_size = getattr(knowledge_base_service.embedding_model, "vector_size", 1024)
            qdrant_manager.create_collection(vector_size=vector_size)
            info = qdrant_manager.client.get_collection(qdrant_manager.collection_name)
            points_count = getattr(info, "points_count", 0) or 0
            if points_count == 0:
                logger.info("Qdrant collection is empty; batch-syncing knowledge from Laravel backend...")
                result = KnowledgeSyncService(
                    backend_client=backend_client,
                    knowledge_base_service=knowledge_base_service,
                ).sync()
                logger.info("Knowledge auto-sync completed: %s", result)
            _synced_once = True
        except Exception as exc:
            logger.warning("Knowledge auto-sync skipped/failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_ensure_synced, daemon=True).start()
    yield


app = FastAPI(
    title="Hotel Chatbot AI Service",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(handover_router)
app.include_router(booking_router)
app.include_router(knowledge_router)
app.include_router(webhooks_router)

chatbot_service = build_default_chatbot_service()


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "AZUL Hospitality AI", "status": "ok"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if not (
        ChatbotService._is_pure_greeting(request.message)
        or ChatbotService._is_pure_booking_trigger(request.message)
    ):
        _ensure_synced()
    return chatbot_service.respond(
        request=request,
        conversation_id=request.conversation_id,
    )
