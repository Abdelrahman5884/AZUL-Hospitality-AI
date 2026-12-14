import pytest

from app.schemas.booking import (
    BookingRequest,
    BookingStatus,
)
from app.services.booking_repository import BookingRepository


def make_booking(
    booking_id: str = "booking_001",
    status: BookingStatus = BookingStatus.PENDING,
) -> BookingRequest:
    return BookingRequest(
        booking_id=booking_id,
        conversation_id="conversation_001",
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
        status=status,
    )


def test_create_stores_and_returns_booking():
    repository = BookingRepository()

    booking = make_booking()

    result = repository.create(booking)

    assert result is booking
    assert repository.get("booking_001") is booking


def test_get_returns_none_for_unknown_booking():
    repository = BookingRepository()

    result = repository.get("booking_999")

    assert result is None


def test_create_rejects_duplicate_booking_id():
    repository = BookingRepository()

    booking = make_booking()

    repository.create(booking)

    with pytest.raises(ValueError, match="already exists"):
        repository.create(
            make_booking(
                booking_id="booking_001",
            )
        )


def test_update_status_changes_booking_status():
    repository = BookingRepository()

    booking = make_booking()

    repository.create(booking)

    result = repository.update_status(
        booking_id="booking_001",
        status=BookingStatus.ACCEPTED,
    )

    assert result.status == BookingStatus.ACCEPTED
    assert result.staff_note is None


def test_update_status_stores_staff_note():
    repository = BookingRepository()

    booking = make_booking()

    repository.create(booking)

    result = repository.update_status(
        booking_id="booking_001",
        status=BookingStatus.REJECTED,
        staff_note="No rooms available for these dates.",
    )

    assert result.status == BookingStatus.REJECTED
    assert result.staff_note == (
        "No rooms available for these dates."
    )


def test_update_status_rejects_unknown_booking():
    repository = BookingRepository()

    with pytest.raises(ValueError, match="not found"):
        repository.update_status(
            booking_id="booking_999",
            status=BookingStatus.ACCEPTED,
        )


def test_update_status_rejects_already_processed_booking():
    repository = BookingRepository()

    booking = make_booking()

    repository.create(booking)

    repository.update_status(
        booking_id="booking_001",
        status=BookingStatus.ACCEPTED,
    )

    with pytest.raises(
        ValueError,
        match="already been processed",
    ):
        repository.update_status(
            booking_id="booking_001",
            status=BookingStatus.REJECTED,
        )


def test_list_pending_returns_only_pending_bookings():
    repository = BookingRepository()

    pending_booking = make_booking(
        booking_id="booking_001",
    )

    accepted_booking = make_booking(
        booking_id="booking_002",
    )

    rejected_booking = make_booking(
        booking_id="booking_003",
    )

    repository.create(pending_booking)
    repository.create(accepted_booking)
    repository.create(rejected_booking)

    repository.update_status(
        booking_id="booking_002",
        status=BookingStatus.ACCEPTED,
    )

    repository.update_status(
        booking_id="booking_003",
        status=BookingStatus.REJECTED,
    )

    result = repository.list_pending()

    assert result == [pending_booking]


def test_list_pending_returns_empty_when_no_pending_bookings():
    repository = BookingRepository()

    booking = make_booking()

    repository.create(booking)

    repository.update_status(
        booking_id="booking_001",
        status=BookingStatus.ACCEPTED,
    )

    result = repository.list_pending()

    assert result == []