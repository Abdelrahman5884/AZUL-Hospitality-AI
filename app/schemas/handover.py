from enum import Enum

from pydantic import BaseModel, Field

from app.schemas.booking import BookingRequest, BookingState
from app.schemas.lead import LeadScore


class ConversationMode(str, Enum):
    AI_ACTIVE = "ai_active"
    HANDOVER_PENDING = "handover_pending"
    STAFF_ACTIVE = "staff_active"


class HandoverReason(str, Enum):
    KNOWLEDGE_NOT_FOUND = "knowledge_not_found"
    CLARIFICATION_FAILED = "clarification_failed"
    USER_REQUESTED_HUMAN = "user_requested_human"
    STAFF_REQUESTED = "staff_requested"


class HandoverState(BaseModel):
    mode: ConversationMode = ConversationMode.AI_ACTIVE
    reason: HandoverReason | None = None
    clarification_attempts: int = 0
    max_clarification_attempts: int = 3
    assigned_staff_id: int | None = None
    booking_state: BookingState | None = None
    booking_request: BookingRequest | None = None
    room_inquiry_data: dict[str, str] = Field(default_factory=dict)
    lead_score: LeadScore | None = None
    staff_answer: str | None = None
    guest_question: str | None = None
    returning_guest: bool | None = None
    booking_form_sent: bool = False
    recent_messages: list[dict[str, str]] = Field(default_factory=list)

class HandoverRequest(BaseModel):
    reason: HandoverReason
    guest_question: str | None = None

class TakeoverRequest(BaseModel):
    staff_id: int

class StaffResponseRequest(BaseModel):
    answer: str
    staff_id: int | None = None

class HandoverResponse(BaseModel):
    conversation_id: int
    mode: ConversationMode
    reason: HandoverReason | None = None
    assigned_staff_id: int | None = None
    guest_question: str | None = None
    staff_answer: str | None = None
    returning_guest: bool | None = None


class LearnFromStaffRequest(BaseModel):
    hotel_slug: str
    category: str = "General"
    language: str = "en"
    staff_id: int | None = None
