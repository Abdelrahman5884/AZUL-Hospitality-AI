from app.schemas.booking import BookingState
from app.schemas.handover import (
    ConversationMode,
    HandoverReason,
    HandoverState,
)
from app.schemas.lead import (
    LeadClassification,
    LeadScore,
    LeadSignals,
)
from app.services.handover import HandoverService


def test_create_handover_sets_pending_mode_and_reason():
    service = HandoverService()
    state = HandoverState()

    result = service.create_handover(
        state=state,
        reason=HandoverReason.USER_REQUESTED_HUMAN,
    )

    assert result is state
    assert result.mode == ConversationMode.HANDOVER_PENDING
    assert result.reason == HandoverReason.USER_REQUESTED_HUMAN


def test_take_over_assigns_staff_and_activates_staff_mode():
    service = HandoverService()

    state = HandoverState(
        mode=ConversationMode.HANDOVER_PENDING,
        reason=HandoverReason.KNOWLEDGE_NOT_FOUND,
    )

    result = service.take_over(
        state=state,
        staff_id="staff_001",
    )

    assert result is state
    assert result.mode == ConversationMode.STAFF_ACTIVE
    assert result.assigned_staff_id == "staff_001"


def test_return_to_ai_clears_handover_information():
    service = HandoverService()

    state = HandoverState(
        mode=ConversationMode.STAFF_ACTIVE,
        reason=HandoverReason.USER_REQUESTED_HUMAN,
        assigned_staff_id="staff_001",
    )

    result = service.return_to_ai(state)

    assert result is state
    assert result.mode == ConversationMode.AI_ACTIVE
    assert result.reason is None
    assert result.assigned_staff_id is None


def test_handover_preserves_booking_and_lead_state():
    service = HandoverService()

    booking_state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )

    lead_score = LeadScore(
        score=70,
        classification=LeadClassification.HOT,
        signals=LeadSignals(
            booking_intent=True,
            room_intent=True,
            dates_provided=True,
            guest_count_provided=True,
        ),
    )

    state = HandoverState(
        booking_state=booking_state,
        lead_score=lead_score,
    )

    service.create_handover(
        state=state,
        reason=HandoverReason.KNOWLEDGE_NOT_FOUND,
    )

    assert state.booking_state is booking_state
    assert state.lead_score is lead_score

    assert state.booking_state.data["guests"] == "2"
    assert state.lead_score.score == 70


def test_is_ai_active():
    service = HandoverService()

    state = HandoverState(
        mode=ConversationMode.AI_ACTIVE,
    )

    assert service.is_ai_active(state) is True
    assert service.is_handover_pending(state) is False
    assert service.is_staff_active(state) is False


def test_is_handover_pending():
    service = HandoverService()

    state = HandoverState(
        mode=ConversationMode.HANDOVER_PENDING,
    )

    assert service.is_ai_active(state) is False
    assert service.is_handover_pending(state) is True
    assert service.is_staff_active(state) is False


def test_is_staff_active():
    service = HandoverService()

    state = HandoverState(
        mode=ConversationMode.STAFF_ACTIVE,
    )

    assert service.is_ai_active(state) is False
    assert service.is_handover_pending(state) is False
    assert service.is_staff_active(state) is True