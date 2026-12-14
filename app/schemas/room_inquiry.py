from pydantic import BaseModel


class RoomInquiry(BaseModel):
    accommodation_type: str | None = None
    check_in: str | None = None
    check_out: str | None = None
    guests: str | None = None
    number_of_rooms: str | None = None