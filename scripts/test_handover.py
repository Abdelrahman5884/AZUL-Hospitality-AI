from app.schemas.handover import (
    ConversationMode,
    HandoverReason,
    HandoverState,
)
from app.services.clarification import ClarificationService
from app.services.handover import HandoverService


def main():
    clarification = ClarificationService(max_attempts=3)
    handover = HandoverService()

    state = HandoverState()

    print("=" * 70)
    print("INITIAL STATE")
    print("=" * 70)
    print(state)

    # -----------------------------
    # Clarification attempts
    # -----------------------------

    for attempt in range(1, 4):
        print("\n" + "-" * 70)
        print(f"CLARIFICATION ATTEMPT #{attempt}")
        print("-" * 70)

        if clarification.should_clarify(state):
            state = clarification.record_attempt(state)

            print(
                "Message:",
                clarification.get_clarification_message(
                    state.clarification_attempts,
                    "I need more information to help you.",
                ),
            )

            print(
                "Attempts:",
                state.clarification_attempts,
            )

    # -----------------------------
    # Handover
    # -----------------------------

    print("\n" + "=" * 70)
    print("CREATING HANDOVER")
    print("=" * 70)

    state = handover.create_handover(
        state=state,
        reason=HandoverReason.CLARIFICATION_FAILED,
        guest_question="Do you offer airport pickup?",
    )

    print("Mode:", state.mode)
    print("Reason:", state.reason)
    print("Guest Question:", state.guest_question)

    assert state.mode == ConversationMode.HANDOVER_PENDING
    assert state.reason == HandoverReason.CLARIFICATION_FAILED
    assert state.guest_question == "Do you offer airport pickup?"

    # -----------------------------
    # Staff takes over
    # -----------------------------

    print("\n" + "=" * 70)
    print("STAFF TAKES OVER")
    print("=" * 70)

    state = handover.take_over(
        state=state,
        staff_id="staff_001",
    )

    print("Mode:", state.mode)
    print("Staff:", state.assigned_staff_id)

    assert state.mode == ConversationMode.STAFF_ACTIVE
    assert state.assigned_staff_id == "staff_001"

    # -----------------------------
    # Staff answers the guest
    # -----------------------------

    print("\n" + "=" * 70)
    print("STAFF ANSWERS")
    print("=" * 70)

    state = handover.add_staff_answer(
        state=state,
        answer="Yes, airport pickup is available for $20.",
    )

    print("Staff Answer:", state.staff_answer)

    assert state.staff_answer == "Yes, airport pickup is available for $20."

    # -----------------------------
    # Learning data check
    # -----------------------------

    print("\n" + "=" * 70)
    print("CHECK LEARNING DATA")
    print("=" * 70)

    print("Guest Question:", state.guest_question)
    print("Staff Answer:", state.staff_answer)

    assert handover.has_learning_data(state) is True

    print("Learning data is ready for KB draft.")

    # -----------------------------
    # Staff returns conversation
    # to AI
    # -----------------------------

    print("\n" + "=" * 70)
    print("STAFF RETURNS TO AI")
    print("=" * 70)

    state = handover.return_to_ai(state)

    print("Mode:", state.mode)
    print("Reason:", state.reason)
    print("Staff:", state.assigned_staff_id)

    assert state.mode == ConversationMode.AI_ACTIVE

    print("\n" + "=" * 70)
    print("ALL HANDOVER TESTS PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()