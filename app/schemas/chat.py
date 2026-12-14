from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.booking import BookingRequest
from app.schemas.lead import LeadScore


class ChatHistoryItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    # Public API contract stays `hotel_slug`. Internal service code can use
    # `request.hotel_id` through the compatibility property below.
    hotel_slug: str = Field(min_length=1)
    conversation_id: int
    message: str = Field(min_length=1)
    phone: str | None = None
    email: str | None = None
    history: list[ChatHistoryItem] | None = None
    rooms: list[dict] | None = None
    @property
    def hotel_id(self) -> str:
        return self.hotel_slug


class RetrievedSource(BaseModel):
    knowledge_id: int | str | None = None
    score: float | None = None
    question: str | None = None
    answer: str | None = None
    category: str | None = None
    subcategory: str | None = None
    language: str | None = None
    metadata: dict | None = None


class ChatResponse(BaseModel):
    response: str | None = None
    decision: Literal["answer", "clarification", "handover", "booking"]
    knowledge_id: int | None = None
    sources: list[RetrievedSource] | None = None
    booking_request: BookingRequest | None = None
    lead_score: LeadScore | None = None
    returning_guest: bool | None = None
