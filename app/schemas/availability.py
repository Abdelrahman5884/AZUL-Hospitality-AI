from pydantic import BaseModel


class AvailabilityRequest(BaseModel):
    hotel_id: str | int
    accommodation_type: str
    check_in: str
    check_out: str
    guests: int
    number_of_rooms: int = 1


class AvailabilityResponse(BaseModel):
    available: bool
    hotel_id: str | int
    accommodation_type: str
    available_rooms: int

    price_per_night: float | None = None
    currency: str | None = None
    nights: int | None = None
    total_price: float | None = None

    message: str | None = None