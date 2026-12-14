import hmac
import logging
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from app.config import get_settings
from app.core.dependencies import knowledge_base_service, qdrant_manager, retriever
from app.services.audit_log import AuditLogger

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/webhooks",
    tags=["Webhooks"],
)


class WebhookHotelPayload(BaseModel):
    id: int
    name: str = ""
    slug: str


class WebhookKnowledgePayload(BaseModel):
    id: int
    hotel_id: int
    category: str = "General"
    title: str = ""
    content: str = ""
    metadata: dict[str, Any] | None = None
    status: str = "active"
    priority: int = 5
    created_at: str | None = None
    updated_at: str | None = None
    hotel: WebhookHotelPayload


class KnowledgeWebhookEvent(BaseModel):
    event_id: str | None = None
    event: Literal["created", "updated", "deleted"]
    knowledge: WebhookKnowledgePayload


@router.post("/knowledge")
def handle_knowledge_webhook(
    payload: KnowledgeWebhookEvent,
    x_webhook_secret: str | None = Header(default=None, alias="X-Webhook-Secret"),
) -> dict[str, Any]:
    settings = get_settings()
    configured_secret = (settings.knowledge_webhook_secret or "").strip()

    if configured_secret:
        provided = (x_webhook_secret or "").strip()
        if not provided or not hmac.compare_digest(configured_secret, provided):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing X-Webhook-Secret header.",
            )

    knowledge = payload.knowledge
    vector_size = getattr(knowledge_base_service.embedding_model, "vector_size", 1024)
    qdrant_manager.create_collection(vector_size=vector_size)

    if payload.event == "deleted":
        try:
            knowledge_base_service.delete(knowledge.id)
            deleted = True
        except ValueError:
            deleted = False
        retriever.delete_fast_document(knowledge.hotel.slug, knowledge.id)

        AuditLogger.log(
            "knowledge_webhook_deleted",
            knowledge_id=knowledge.id,
            hotel_id=knowledge.hotel.slug,
        )

        return {
            "status": "ok",
            "event": payload.event,
            "event_id": payload.event_id,
            "knowledge_id": knowledge.id,
            "deleted": deleted,
        }

    now_iso = datetime.now(timezone.utc).isoformat()
    entry = knowledge_base_service.sync_entry(
        knowledge_id=knowledge.id,
        hotel_slug=knowledge.hotel.slug,
        category=knowledge.category,
        question=knowledge.title,
        answer=knowledge.content,
        status=knowledge.status,
        priority=knowledge.priority,
        metadata=knowledge.metadata,
        created_at=knowledge.created_at or now_iso,
        updated_at=knowledge.updated_at or now_iso,
    )
    retriever.upsert_fast_document(
        knowledge.hotel.slug,
        {
            "knowledge_id": knowledge.id,
            "hotel_slug": knowledge.hotel.slug,
            "category": knowledge.category,
            "subcategory": None,
            "question": knowledge.title,
            "answer": knowledge.content,
            "language": "en",
            "priority": knowledge.priority,
            "status": knowledge.status,
        },
    )

    AuditLogger.log(
        f"knowledge_webhook_{payload.event}",
        knowledge_id=entry.knowledge_id,
        hotel_id=entry.hotel_slug,
    )

    return {
        "status": "ok",
        "event": payload.event,
        "event_id": payload.event_id,
        "knowledge_id": entry.knowledge_id,
        "hotel_slug": entry.hotel_slug,
        "entry_status": entry.status.value,
    }
