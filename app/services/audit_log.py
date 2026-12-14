import json
import logging
from datetime import datetime, timezone


_logger = logging.getLogger("hotel_chatbot.audit")


class AuditLogger:
    """Structured staff activity logging for the AI service.

    Production deployments should route application logs to a persistent,
    access-controlled log sink.
    """

    @staticmethod
    def log(
        action: str,
        *,
        staff_id: int | str | None = None,
        conversation_id: int | None = None,
        hotel_id: str | None = None,
        knowledge_id: int | None = None,
        booking_id: int | None = None,
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "staff_id": staff_id,
            "conversation_id": conversation_id,
            "hotel_id": hotel_id,
            "knowledge_id": knowledge_id,
            "booking_id": booking_id,
        }
        _logger.info("STAFF_ACTIVITY %s", json.dumps(event, separators=(",", ":")))
