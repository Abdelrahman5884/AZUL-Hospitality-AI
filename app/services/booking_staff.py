from app.schemas.booking import BookingRequest, BookingStatus
from app.services.booking_repository import BookingRepository


class BookingStaffService:

    def __init__(
        self,
        booking_repository: BookingRepository,
    ):
        self.booking_repository = booking_repository

    def accept_booking(
        self,
        booking_id: int,
        staff_note: str | None = None,
    ) -> BookingRequest:

        return self.booking_repository.update_status(
            booking_id=booking_id,
            status=BookingStatus.ACCEPTED,
            staff_note=staff_note,
        )

    def reject_booking(
        self,
        booking_id: int,
        staff_note: str | None = None,
    ) -> BookingRequest:

        return self.booking_repository.update_status(
            booking_id=booking_id,
            status=BookingStatus.REJECTED,
            staff_note=staff_note,
        )
