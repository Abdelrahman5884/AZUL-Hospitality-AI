from app.services.chatbot import build_default_chatbot_service
from app.schemas.chat import ChatRequest
from app.schemas.handover import (
    ConversationMode,
    HandoverReason,
)


def main():
    service = build_default_chatbot_service()

    conversation_id = "test_staff_takeover"

    # ==========================================
    # 1. Start conversation
    # ==========================================

    print("=" * 70)
    print("STEP 1 - INITIAL STATE")
    print("=" * 70)

    state = service.conversation_manager.get_state(
        conversation_id
    )

    print("MODE:", state.mode)

    assert state.mode == ConversationMode.AI_ACTIVE

    # ==========================================
    # 2. Force a handover
    # ==========================================

    print("\n" + "=" * 70)
    print("STEP 2 - CREATE HANDOVER")
    print("=" * 70)

    state = service.handover_service.create_handover(
        state=state,
        reason=HandoverReason.CLARIFICATION_FAILED,
    )

    service.conversation_manager.save_state(
        conversation_id,
        state,
    )

    print("MODE:", state.mode)
    print("REASON:", state.reason)

    assert state.mode == ConversationMode.HANDOVER_PENDING

    # ==========================================
    # 3. Staff takes over
    # ==========================================

    print("\n" + "=" * 70)
    print("STEP 3 - STAFF TAKES OVER")
    print("=" * 70)

    state = service.handover_service.take_over(
        state=state,
        staff_id="staff_001",
    )

    service.conversation_manager.save_state(
        conversation_id,
        state,
    )

    print("MODE:", state.mode)
    print("STAFF:", state.assigned_staff_id)

    assert state.mode == ConversationMode.STAFF_ACTIVE
    assert state.assigned_staff_id == "staff_001"

    # ==========================================
    # 4. User sends message while staff active
    # ==========================================

    print("\n" + "=" * 70)
    print("STEP 4 - USER MESSAGE WHILE STAFF ACTIVE")
    print("=" * 70)

    request = ChatRequest(
        hotel_id="qusour_el_arab",
        message="What time is check-in?",
    )

    response = service.respond(
        request=request,
        conversation_id=conversation_id,
    )

    print("DECISION:", response.decision)
    print("RESPONSE:", response.response)

    assert response.decision == "handover"
    assert response.response is None

    # ==========================================
    # 5. Staff returns conversation to AI
    # ==========================================

    print("\n" + "=" * 70)
    print("STEP 5 - RETURN TO AI")
    print("=" * 70)

    state = service.handover_service.return_to_ai(state)

    service.conversation_manager.save_state(
        conversation_id,
        state,
    )

    print("MODE:", state.mode)
    print("STAFF:", state.assigned_staff_id)

    assert state.mode == ConversationMode.AI_ACTIVE
    assert state.assigned_staff_id is None

    # ==========================================
    # 6. User sends message again
    # ==========================================

    print("\n" + "=" * 70)
    print("STEP 6 - AI RESPONDS AGAIN")
    print("=" * 70)

    response = service.respond(
        request=request,
        conversation_id=conversation_id,
    )

    print("DECISION:", response.decision)
    print("RESPONSE:", response.response)

    assert response.decision == "answer"

    print("\n" + "=" * 70)
    print("ALL STAFF TAKEOVER TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()