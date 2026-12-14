import pytest

from app.schemas.booking import BookingRequest, BookingStatus
from app.services.booking_repository import BookingRepository
from app.services.booking_staff import BookingStaffService


def make_booking() -> BookingRequest:
    return BookingRequest(
        booking_id="booking_001",
        conversation_id="conversation_001",
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )


def test_accept_booking_updates_status():
    repository = BookingRepository()
    service = BookingStaffService(repository)

    booking = make_booking()
    repository.create(booking)

    result = service.accept_booking("booking_001")

    assert result.status == BookingStatus.ACCEPTED
    assert repository.get("booking_001").status == BookingStatus.ACCEPTED


def test_accept_booking_stores_staff_note():
    repository = BookingRepository()
    service = BookingStaffService(repository)

    repository.create(make_booking())

    result = service.accept_booking(
        "booking_001",
        staff_note="Room confirmed.",
    )

    assert result.status == BookingStatus.ACCEPTED
    assert result.staff_note == "Room confirmed."


def test_reject_booking_updates_status():
    repository = BookingRepository()
    service = BookingStaffService(repository)

    repository.create(make_booking())

    result = service.reject_booking("booking_001")

    assert result.status == BookingStatus.REJECTED
    assert repository.get("booking_001").status == BookingStatus.REJECTED


def test_reject_booking_stores_staff_note():
    repository = BookingRepository()
    service = BookingStaffService(repository)

    repository.create(make_booking())

    result = service.reject_booking(
        "booking_001",
        staff_note="No rooms available.",
    )

    assert result.status == BookingStatus.REJECTED
    assert result.staff_note == "No rooms available."


def test_accept_booking_raises_for_unknown_booking():
    repository = BookingRepository()
    service = BookingStaffService(repository)

    with pytest.raises(ValueError, match="not found"):
        service.accept_booking("booking_999")


def test_reject_booking_raises_for_unknown_booking():
    repository = BookingRepository()
    service = BookingStaffService(repository)

    with pytest.raises(ValueError, match="not found"):
        service.reject_booking("booking_999")