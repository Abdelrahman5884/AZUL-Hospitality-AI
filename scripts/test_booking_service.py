from app.schemas.booking import (
    BookingConfig,
    BookingField,
    BookingState,
)
from app.services.booking import BookingService


def main():
    service = BookingService()

    config = BookingConfig(
        hotel_id="qusour_el_arab",
        fields=[
            BookingField(
                name="check_in",
                description="Check-in date",
            ),
            BookingField(
                name="check_out",
                description="Check-out date",
            ),
            BookingField(
                name="guests",
                description="Number of guests",
            ),
            BookingField(
                name="room_type",
                description="Preferred room type",
            ),
        ],
    )

    state = BookingState(
        hotel_id="qusour_el_arab"
    )

    print("=" * 70)
    print("INITIAL STATE")
    print("=" * 70)

    print("DATA:", state.data)
    print("COMPLETED:", state.completed)

    # -----------------------------------------
    # Add first batch of data
    # -----------------------------------------

    service.add_data(
        state,
        {
            "check_in": "2026-09-10",
            "check_out": "2026-09-12",
            "guests": "2",
        },
    )

    print("\n" + "=" * 70)
    print("AFTER ADDING FIRST DATA")
    print("=" * 70)

    print("DATA:", state.data)

    missing = service.get_missing_fields(
        config,
        state,
    )

    print("MISSING:", missing)

    next_field = service.get_next_field(
        config,
        state,
    )

    print("NEXT FIELD:", next_field)

    assert missing == ["room_type"]
    assert next_field == "room_type"
    assert not service.is_complete(config, state)

    # -----------------------------------------
    # Add remaining data
    # -----------------------------------------

    service.add_data(
        state,
        {
            "room_type": "Double Room",
        },
    )

    print("\n" + "=" * 70)
    print("AFTER COMPLETING BOOKING DATA")
    print("=" * 70)

    print("DATA:", state.data)

    completed = service.is_complete(
        config,
        state,
    )

    print("COMPLETED:", completed)

    assert completed
    assert state.completed

    # -----------------------------------------
    # Create booking request
    # -----------------------------------------

    booking_request = service.create_request(
        state
    )

    print("\n" + "=" * 70)
    print("BOOKING REQUEST")
    print("=" * 70)

    print("HOTEL:", booking_request.hotel_id)
    print("DATA:", booking_request.data)
    print("STATUS:", booking_request.status)

    assert booking_request.hotel_id == "qusour_el_arab"
    assert booking_request.status.value == "pending"

    print("\n" + "=" * 70)
    print("BOOKING SERVICE TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()