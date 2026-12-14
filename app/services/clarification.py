import re

from app.schemas.handover import HandoverState


class ClarificationService:
    def __init__(self, max_attempts: int = 1):
        self.max_attempts = max_attempts

    def should_clarify(self, state: HandoverState) -> bool:
        return state.clarification_attempts < self.max_attempts

    def record_attempt(self, state: HandoverState) -> HandoverState:
        state.clarification_attempts += 1
        return state

    def has_exceeded_limit(self, state: HandoverState) -> bool:
        return state.clarification_attempts >= self.max_attempts

    @staticmethod
    def _detect_language(message: str) -> str:
        if re.search(r"[\u0600-\u06ff]", message):
            return "ar"

        lowered = message.lower()
        franco_markers = (
            "3ayz",
            "3ayza",
            "3ayez",
            "a7gez",
            "a3raf",
            "emta",
            "ezay",
            "fein",
            "bokra",
            "momken",
            "msh",
            "mesh",
            "3andy",
            "3and",
            "leh",
        )

        if any(
            re.search(rf"\b{re.escape(marker)}\b", lowered)
            for marker in franco_markers
        ):
            return "fr"

        return "en"

    def get_clarification_message(
        self,
        attempt: int,
        message: str,
    ) -> str:
        language = self._detect_language(message)

        messages = {
            "en": "Could you clarify what you're looking for?",
            "ar": "ممكن توضّحلي قصدك أكتر؟",
            "fr": "Momken tewadda7ly 2asdak aktar?",
        }
        return messages[language]
