from enum import Enum

from pydantic import BaseModel, Field


class BookingField(BaseModel):
    name: str
    required: bool = True
    description: str | None = None


class BookingConfig(BaseModel):
    hotel_id: str
    fields: list[BookingField] = Field(default_factory=list)


class BookingStatus(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class BookingState(BaseModel):
    hotel_id: str
    data: dict[str, str] = Field(default_factory=dict)
    # Sensitive booking values are kept out of normal booking data and are
    # never serialized into LLM-facing prompts or chat responses.
    sensitive_data: dict[str, str] = Field(default_factory=dict, exclude=True)
    completed: bool = False


class BookingRequest(BaseModel):
    booking_id: int
    conversation_id: int
    hotel_id: str
    data: dict[str, str]
    status: BookingStatus = BookingStatus.PENDING
    staff_note: str | None = None

class BookingStatusUpdate(BaseModel):
    status: BookingStatus
    staff_note: str | None = None

class BookingResponse(BaseModel):
    id: int
    hotel_id: str
    conversation_id: int | None = None

    guest_name: str
    guest_phone: str
    guest_email: str

    check_in: str
    check_out: str
    guests: int
    room_type: str

    status: str
    booking_reference: str

    total_price: float
    currency: str
    nights: int
    number_of_rooms: int
