from fastapi import APIRouter, HTTPException, Query

from app.core.dependencies import backend_client, knowledge_base_service
from app.services.audit_log import AuditLogger
from app.services.knowledge_sync import KnowledgeSyncService
from app.schemas.knowledge import (
    KnowledgeCreateRequest,
    KnowledgeEntry,
    KnowledgeStatus,
    KnowledgeUpdateRequest,
)


router = APIRouter(
    prefix="/knowledge",
    tags=["Knowledge Base"],
)


@router.post("/sync")
def sync_knowledge_from_backend(
    hotel_slug: str | None = Query(None),
) -> dict:
    sync_service = KnowledgeSyncService(
        backend_client=backend_client,
        knowledge_base_service=knowledge_base_service,
    )
    return sync_service.sync(hotel_slug=hotel_slug)


def _handle_value_error(exc: ValueError) -> HTTPException:
    message = str(exc)

    if "already exists" in message:
        return HTTPException(status_code=409, detail=message)

    if "does not exist" in message or "not found" in message:
        return HTTPException(status_code=404, detail=message)

    return HTTPException(status_code=400, detail=message)


@router.post("", response_model=KnowledgeEntry, status_code=201)
def create_knowledge(
    request: KnowledgeCreateRequest,
    staff_id: int | None = Query(None),
) -> KnowledgeEntry:
    entry = KnowledgeEntry(
        # The service generates the real knowledge_id. Zero is only the
        # temporary schema value required before creation.
        knowledge_id=0,
        hotel_slug=request.hotel_slug,
        category=request.category,
        question=request.question,
        answer=request.answer,
        language=request.language,
        status=KnowledgeStatus.pending,
    )

    try:
        result = knowledge_base_service.create(entry)
        AuditLogger.log(
            "knowledge_create",
            staff_id=staff_id,
            knowledge_id=result.knowledge_id,
            hotel_id=result.hotel_slug,
        )
        return result
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.get("", response_model=list[KnowledgeEntry])
def list_knowledge(
    hotel_slug: str = Query(...),
    status: KnowledgeStatus | None = Query(None),
) -> list[KnowledgeEntry]:
    entries = knowledge_base_service.list_by_hotel(hotel_slug)

    if status is not None:
        entries = [entry for entry in entries if entry.status == status]

    return entries


@router.get("/{knowledge_id}", response_model=KnowledgeEntry)
def get_knowledge(knowledge_id: int) -> KnowledgeEntry:
    entry = knowledge_base_service.get(knowledge_id)

    if entry is None:
        raise HTTPException(
            status_code=404,
            detail="Knowledge entry not found.",
        )

    return entry


@router.put("/{knowledge_id}", response_model=KnowledgeEntry)
def update_knowledge(
    knowledge_id: int,
    request: KnowledgeUpdateRequest,
    staff_id: int | None = Query(None),
) -> KnowledgeEntry:
    existing = knowledge_base_service.get(knowledge_id)

    if existing is None:
        raise HTTPException(
            status_code=404,
            detail="Knowledge entry not found.",
        )

    entry = existing.model_copy(
        update={
            "question": request.question,
            "answer": request.answer,
            "category": request.category,
            "language": request.language,
        }
    )

    try:
        result = knowledge_base_service.update(entry)
        AuditLogger.log(
            "knowledge_update",
            staff_id=staff_id,
            knowledge_id=result.knowledge_id,
            hotel_id=result.hotel_slug,
        )
        return result
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.delete("/{knowledge_id}", status_code=204)
def delete_knowledge(
    knowledge_id: int,
    staff_id: int | None = Query(None),
) -> None:
    try:
        entry = knowledge_base_service.get(knowledge_id)
        knowledge_base_service.delete(knowledge_id)
        AuditLogger.log(
            "knowledge_delete",
            staff_id=staff_id,
            knowledge_id=knowledge_id,
            hotel_id=entry.hotel_slug if entry else None,
        )
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post("/{knowledge_id}/approve", response_model=KnowledgeEntry)
def approve_knowledge(
    knowledge_id: int,
    staff_id: int | None = Query(None),
) -> KnowledgeEntry:
    try:
        result = knowledge_base_service.approve(knowledge_id)
        AuditLogger.log(
            "knowledge_approval",
            staff_id=staff_id,
            knowledge_id=result.knowledge_id,
            hotel_id=result.hotel_slug,
        )
        return result
    except ValueError as exc:
        raise _handle_value_error(exc) from exc


@router.post("/{knowledge_id}/reject", response_model=KnowledgeEntry)
def reject_knowledge(
    knowledge_id: int,
    staff_id: int | None = Query(None),
) -> KnowledgeEntry:
    try:
        result = knowledge_base_service.reject(knowledge_id)
        AuditLogger.log(
            "knowledge_rejection",
            staff_id=staff_id,
            knowledge_id=result.knowledge_id,
            hotel_id=result.hotel_slug,
        )
        return result
    except ValueError as exc:
        raise _handle_value_error(exc) from exc
