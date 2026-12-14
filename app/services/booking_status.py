from app.schemas.booking import BookingRequest, BookingStatus


class BookingStatusService:

    @staticmethod
    def get_guest_message(
        booking: BookingRequest,
    ) -> str:

        if booking.status == BookingStatus.PENDING:
            return (
                "Your booking request has been submitted "
                "and is being reviewed by our hotel team. "
                "We’ll let you know once a decision has been made."
            )

        if booking.status == BookingStatus.ACCEPTED:
            return (
                "Great news! Your booking request has been "
                "accepted. We look forward to welcoming you!"
            )

        if booking.status == BookingStatus.REJECTED:
            return (
                "Unfortunately, your booking request could not "
                "be accepted. Please contact the hotel team "
                "for further assistance."
            )

        return ""
