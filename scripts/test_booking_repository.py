from app.schemas.booking import (
    BookingRequest,
    BookingStatus,
)
from app.services.booking_repository import BookingRepository


def main():
    repository = BookingRepository()

    booking = BookingRequest(
        hotel_id="qusour_el_arab",
        data={
            "check_in": "10 سبتمبر 2026",
            "check_out": "12 سبتمبر 2026",
            "guests": "2",
            "room_type": "Double Room",
        },
    )

    # Create
    created = repository.create(
        booking_id="booking_001",
        booking=booking,
    )

    print("\n" + "=" * 70)
    print("BOOKING CREATED")
    print("=" * 70)
    print(created.model_dump())

    assert created.status == BookingStatus.PENDING

    # Get
    saved = repository.get("booking_001")

    assert saved is not None
    assert saved.hotel_id == "qusour_el_arab"

    print("\nBOOKING RETRIEVED")
    print(saved.model_dump())

    # Pending bookings
    pending = repository.list_pending()

    assert len(pending) == 1

    print("\nPENDING BOOKINGS:", len(pending))

    # Accept
    accepted = repository.update_status(
        booking_id="booking_001",
        status=BookingStatus.ACCEPTED,
        staff_note="Room confirmed by hotel staff.",
    )

    assert accepted.status == BookingStatus.ACCEPTED
    assert (
        accepted.staff_note
        == "Room confirmed by hotel staff."
    )

    print("\nBOOKING ACCEPTED")
    print(accepted.model_dump())

    # Reject
    rejected = repository.update_status(
        booking_id="booking_001",
        status=BookingStatus.REJECTED,
        staff_note="No rooms available.",
    )

    assert rejected.status == BookingStatus.REJECTED
    assert (
        rejected.staff_note
        == "No rooms available."
    )

    print("\nBOOKING REJECTED")
    print(rejected.model_dump())

    print("\n" + "=" * 70)
    print("BOOKING REPOSITORY TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()