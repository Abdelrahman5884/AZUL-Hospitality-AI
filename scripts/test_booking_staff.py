from app.schemas.booking import (
    BookingRequest,
    BookingStatus,
)
from app.services.booking_repository import BookingRepository
from app.services.booking_staff import BookingStaffService


def create_booking(
    booking_id: str,
    conversation_id: str,
) -> BookingRequest:

    return BookingRequest(
        booking_id=booking_id,
        conversation_id=conversation_id,
        hotel_id="qusour_el_arab",
        data={
            "check_in": "10 سبتمبر 2026",
            "check_out": "12 سبتمبر 2026",
            "guests": "2",
            "room_type": "Double Room",
        },
    )


def main():

    repository = BookingRepository()

    staff_service = BookingStaffService(
        booking_repository=repository,
    )

    # ==================================================
    # ACCEPT TEST
    # ==================================================

    accepted_booking = create_booking(
        booking_id="booking_accept_test",
        conversation_id="conversation_accept_test",
    )

    repository.create(accepted_booking)

    print("\n" + "=" * 70)
    print("INITIAL ACCEPT BOOKING")
    print("=" * 70)

    print(
        repository
        .get("booking_accept_test")
        .model_dump()
    )

    assert (
        repository.get("booking_accept_test").status
        == BookingStatus.PENDING
    )

    accepted = staff_service.accept_booking(
        booking_id="booking_accept_test",
        staff_note="Room confirmed.",
    )

    print("\n" + "=" * 70)
    print("BOOKING ACCEPTED")
    print("=" * 70)

    print(accepted.model_dump())

    assert accepted.status == BookingStatus.ACCEPTED

    assert (
        accepted.staff_note
        == "Room confirmed."
    )

    # --------------------------------------------------
    # Cannot change accepted booking
    # --------------------------------------------------

    try:

        staff_service.reject_booking(
            booking_id="booking_accept_test",
            staff_note="Trying to reject.",
        )

        raise AssertionError(
            "Accepted booking was allowed to change."
        )

    except ValueError as error:

        print("\nEXPECTED ERROR:")
        print(error)

    # ==================================================
    # REJECT TEST
    # ==================================================

    rejected_booking = create_booking(
        booking_id="booking_reject_test",
        conversation_id="conversation_reject_test",
    )

    repository.create(rejected_booking)

    print("\n" + "=" * 70)
    print("INITIAL REJECT BOOKING")
    print("=" * 70)

    print(
        repository
        .get("booking_reject_test")
        .model_dump()
    )

    assert (
        repository.get("booking_reject_test").status
        == BookingStatus.PENDING
    )

    rejected = staff_service.reject_booking(
        booking_id="booking_reject_test",
        staff_note="No rooms available.",
    )

    print("\n" + "=" * 70)
    print("BOOKING REJECTED")
    print("=" * 70)

    print(rejected.model_dump())

    assert rejected.status == BookingStatus.REJECTED

    assert (
        rejected.staff_note
        == "No rooms available."
    )

    # --------------------------------------------------
    # Cannot change rejected booking
    # --------------------------------------------------

    try:

        staff_service.accept_booking(
            booking_id="booking_reject_test",
            staff_note="Trying to accept.",
        )

        raise AssertionError(
            "Rejected booking was allowed to change."
        )

    except ValueError as error:

        print("\nEXPECTED ERROR:")
        print(error)

    # ==================================================
    # FINAL
    # ==================================================

    print("\n" + "=" * 70)
    print("BOOKING STAFF TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()