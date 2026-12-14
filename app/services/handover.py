from app.schemas.handover import (
    ConversationMode,
    HandoverReason,
    HandoverState,
)


class HandoverService:
    def create_handover(
        self,
        state: HandoverState,
        reason: HandoverReason,
        guest_question: str | None = None,
    ) -> HandoverState:
        state.mode = ConversationMode.HANDOVER_PENDING
        state.reason = reason
        state.assigned_staff_id = None
        state.guest_question = guest_question
        # A new handover must never inherit an answer from a previous
        # handover; otherwise the learning endpoint could learn stale data.
        state.staff_answer = None

        return state

    def take_over(
        self,
        state: HandoverState,
        staff_id: int,
    ) -> HandoverState:
        state.mode = ConversationMode.STAFF_ACTIVE
        state.assigned_staff_id = staff_id

        return state

    def return_to_ai(
        self,
        state: HandoverState,
    ) -> HandoverState:
        state.mode = ConversationMode.AI_ACTIVE
        state.reason = None
        state.assigned_staff_id = None
        state.guest_question = None
        state.staff_answer = None

        return state

    def is_ai_active(self, state: HandoverState) -> bool:
        return state.mode == ConversationMode.AI_ACTIVE

    def is_handover_pending(self, state: HandoverState) -> bool:
        return state.mode == ConversationMode.HANDOVER_PENDING

    def is_staff_active(self, state: HandoverState) -> bool:
        return state.mode == ConversationMode.STAFF_ACTIVE

    def add_staff_answer(
        self,
        state: HandoverState,
        answer: str,
    ) -> HandoverState:
        state.staff_answer = answer

        return state
    def has_learning_data(self, state: HandoverState) -> bool:
        return bool(
            state.guest_question
            and state.staff_answer
        )
