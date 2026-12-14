from fastapi import APIRouter, HTTPException

from app.schemas.handover import (
    ConversationMode,
    HandoverRequest,
    HandoverResponse,
    HandoverState,
    TakeoverRequest,
    StaffResponseRequest,
    LearnFromStaffRequest,
)
from app.core.dependencies import (
    conversation_manager,
    handover_service,
    knowledge_base_service,
)
from app.services.audit_log import AuditLogger


router = APIRouter(
    prefix="/handover",
    tags=["Handover"],
)



def build_handover_response(
    conversation_id: int,
    state: HandoverState,
) -> HandoverResponse:
    return HandoverResponse(
        conversation_id=conversation_id,
        mode=state.mode,
        reason=state.reason,
        assigned_staff_id=state.assigned_staff_id,
        guest_question=state.guest_question,
        staff_answer=state.staff_answer,
        returning_guest=state.returning_guest,
    )


@router.post("/{conversation_id}", response_model=HandoverResponse)
def create_handover(
    conversation_id: int,
    request: HandoverRequest,
) -> HandoverResponse:

    state = conversation_manager.get_state(conversation_id)

    state = handover_service.create_handover(
        state=state,
        reason=request.reason,
        guest_question=request.guest_question,
    )
    conversation_manager.save_state(conversation_id, state)

    return build_handover_response(conversation_id, state)

@router.post(
    "/{conversation_id}/takeover",
    response_model=HandoverResponse,
)
def takeover(
    conversation_id: int,
    request: TakeoverRequest,
) -> HandoverResponse:

    state = conversation_manager.get_state(conversation_id)

    # Allow staff to take over directly from AI mode
    if state.mode == ConversationMode.STAFF_ACTIVE:
        raise HTTPException(
            status_code=400,
            detail="Conversation is already active with staff",
        )

    state = handover_service.take_over(
        state=state,
        staff_id=request.staff_id,
    )

    AuditLogger.log(
        "manual_takeover",
        staff_id=request.staff_id,
        conversation_id=conversation_id,
    )

    conversation_manager.save_state(
        conversation_id,
        state,
    )

    return build_handover_response(
        conversation_id,
        state,
    )
@router.post(
    "/{conversation_id}/response",
    response_model=HandoverResponse,
)
def staff_response(
    conversation_id: int,
    request: StaffResponseRequest,
) -> HandoverResponse:

    state = conversation_manager.get_state(conversation_id)

    # Laravel is the source of truth for handover state; if FastAPI restarted
    # or staff replied directly from inbox, synchronize mode to STAFF_ACTIVE.
    if not handover_service.is_staff_active(state):
        state = handover_service.take_over(
            state=state,
            staff_id=request.staff_id or 0,
        )

    state = handover_service.add_staff_answer(
        state=state,
        answer=request.answer,
    )
    conversation_manager.save_state(conversation_id, state)

    AuditLogger.log(
        "staff_response",
        staff_id=request.staff_id,
        conversation_id=conversation_id,
    )

    return build_handover_response(conversation_id, state)


@router.post(
    "/{conversation_id}/return",
    response_model=HandoverResponse,
)
def return_to_ai(
    conversation_id: int,
    staff_id: int | None = None,
) -> HandoverResponse:

    state = conversation_manager.get_state(conversation_id)

    if state.mode != ConversationMode.AI_ACTIVE:
        state = handover_service.return_to_ai(state)
        conversation_manager.save_state(conversation_id, state)

    AuditLogger.log(
        "return_to_ai",
        staff_id=staff_id,
        conversation_id=conversation_id,
    )

    return build_handover_response(conversation_id, state)


@router.post(
    "/{conversation_id}/learn",
)
def learn_from_staff(
    conversation_id: int,
    request: LearnFromStaffRequest,
):
    state = conversation_manager.get_state(conversation_id)

    if not handover_service.is_staff_active(state):
        raise HTTPException(
            status_code=400,
            detail="Conversation is not active with staff.",
        )

    if not handover_service.has_learning_data(state):
        raise HTTPException(
            status_code=400,
            detail="A guest question and staff answer are required before learning.",
        )
    if state.guest_question is None or state.staff_answer is None:
        raise HTTPException(
            status_code=400,
            detail="A guest question and staff answer are required before learning.",
        )
    try:
        entry = knowledge_base_service.create_from_staff_answer(
            hotel_slug=request.hotel_slug,
            conversation_id=conversation_id,
            question=state.guest_question,
            answer=state.staff_answer,
            category=request.category,
            language=request.language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    AuditLogger.log(
        "knowledge_learning_submitted",
        staff_id=request.staff_id,
        conversation_id=conversation_id,
        knowledge_id=entry.knowledge_id,
        hotel_id=request.hotel_slug,
    )

    return entry

