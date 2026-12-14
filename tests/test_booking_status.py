from app.schemas.booking import BookingRequest, BookingStatus
from app.services.booking_status import BookingStatusService


def make_booking(status: BookingStatus) -> BookingRequest:
    return BookingRequest(
        booking_id="booking_001",
        conversation_id="conversation_001",
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
        status=status,
    )


def test_pending_booking_returns_pending_message():
    booking = make_booking(BookingStatus.PENDING)

    result = BookingStatusService.get_guest_message(booking)

    assert result == (
        "Your booking request has been submitted "
        "and is being reviewed by our hotel team. "
        "We’ll let you know once a decision has been made."
    )


def test_accepted_booking_returns_accepted_message():
    booking = make_booking(BookingStatus.ACCEPTED)

    result = BookingStatusService.get_guest_message(booking)

    assert result == (
        "Great news! Your booking request has been "
        "accepted. We look forward to welcoming you!"
    )


def test_rejected_booking_returns_rejected_message():
    booking = make_booking(BookingStatus.REJECTED)

    result = BookingStatusService.get_guest_message(booking)

    assert result == (
        "Unfortunately, your booking request could not "
        "be accepted. Please contact the hotel team "
        "for further assistance."
    )


def test_get_guest_message_does_not_modify_booking():
    booking = make_booking(BookingStatus.ACCEPTED)

    original_status = booking.status
    original_data = booking.data.copy()

    BookingStatusService.get_guest_message(booking)

    assert booking.status == original_status
    assert booking.data == original_data