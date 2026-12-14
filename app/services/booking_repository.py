from app.schemas.booking import BookingRequest, BookingStatus


class BookingRepository:
    def __init__(self):
        self._bookings: dict[int, BookingRequest] = {}

    def create(
        self,
        booking: BookingRequest,
    ) -> BookingRequest:

        booking_id = booking.booking_id

        if booking_id in self._bookings:
            raise ValueError(
                f"Booking '{booking_id}' already exists."
            )

        self._bookings[booking_id] = booking

        return booking

    def get(
        self,
        booking_id: int,
    ) -> BookingRequest | None:

        return self._bookings.get(booking_id)

    def update_status(
        self,
        booking_id: int,
        status: BookingStatus,
        staff_note: str | None = None,
    ) -> BookingRequest:

        booking = self.get(booking_id)

        if booking is None:
            raise ValueError(
                f"Booking '{booking_id}' not found."
            )
        if booking.status != BookingStatus.PENDING:
            raise ValueError(
            f"Booking '{booking_id}' has already been "
            f"processed with status '{booking.status.value}'."
            )
        booking.status = status
        booking.staff_note = staff_note

        return booking

    def list_pending(self) -> list[BookingRequest]:

        return [
            booking
            for booking in self._bookings.values()
            if booking.status == BookingStatus.PENDING
        ]
