from app.schemas.handover import (
    ConversationMode,
    HandoverReason,
    HandoverState,
)
from app.services.conversation import ConversationManager


def test_get_state_creates_new_conversation():
    manager = ConversationManager()

    state = manager.get_state("conversation_001")

    assert isinstance(state, HandoverState)
    assert state.mode == ConversationMode.AI_ACTIVE
    assert state.reason is None
    assert state.clarification_attempts == 0
    assert state.booking_state is None
    assert state.booking_request is None
    assert state.lead_score is None


def test_save_state_persists_conversation_state():
    manager = ConversationManager()

    state = HandoverState(
        mode=ConversationMode.HANDOVER_PENDING,
        reason=HandoverReason.USER_REQUESTED_HUMAN,
        clarification_attempts=2,
    )

    manager.save_state(
        "conversation_001",
        state,
    )

    result = manager.get_state("conversation_001")

    assert result is state
    assert result.mode == ConversationMode.HANDOVER_PENDING
    assert result.reason == HandoverReason.USER_REQUESTED_HUMAN
    assert result.clarification_attempts == 2


def test_remove_deletes_conversation_state():
    manager = ConversationManager()

    state = HandoverState(
        mode=ConversationMode.STAFF_ACTIVE,
    )

    manager.save_state(
        "conversation_001",
        state,
    )

    manager.remove("conversation_001")

    result = manager.get_state("conversation_001")

    assert result is not state
    assert result.mode == ConversationMode.AI_ACTIVE
    assert result.reason is None
    assert result.clarification_attempts == 0