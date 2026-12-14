from app.schemas.booking import BookingRequest
from app.services.booking_status import BookingStatusService


def main():

    booking = BookingRequest(
        booking_id="booking_status_test",
        conversation_id="conversation_status_test",
        hotel_id="qusour_el_arab",
        data={
            "check_in": "10 سبتمبر 2026",
            "check_out": "12 سبتمبر 2026",
            "guests": "2",
            "room_type": "Double Room",
        },
    )

    message = BookingStatusService.get_guest_message(
        booking
    )

    print("\n" + "=" * 70)
    print("GUEST STATUS MESSAGE")
    print("=" * 70)

    print(message)

    assert message == (
        "Your booking request has been submitted "
        "and is being reviewed by our hotel team. "
        "We’ll let you know once a decision has been made."
    )

    print("\n" + "=" * 70)
    print("BOOKING STATUS TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()