from app.schemas.handover import HandoverState


class ConversationManager:
    def __init__(self):
        self._conversations: dict[int, HandoverState] = {}

    def get_state(self, conversation_id: int) -> HandoverState:
        if conversation_id not in self._conversations:
            self._conversations[conversation_id] = HandoverState()

        return self._conversations[conversation_id]

    def save_state(
        self,
        conversation_id: int,
        state: HandoverState,
    ) -> None:
        self._conversations[conversation_id] = state

    def remove(self, conversation_id: int) -> None:
        self._conversations.pop(conversation_id, None)
