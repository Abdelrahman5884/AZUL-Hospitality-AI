from app.schemas.booking import BookingConfig, BookingField, BookingState
from app.services.booking import BookingService
from app.services.booking_extractor import BookingExtractor
from app.services.hotel_config import HotelConfigService


def main():
    hotel_config_service = HotelConfigService()
    booking_service = BookingService()
    extractor = BookingExtractor()

    hotel_id = "qusour_el_arab"

    config = hotel_config_service.get_booking_config(hotel_id)

    state = BookingState(
        hotel_id=hotel_id
    )

    messages = [
        "عايز احجز من 10 لـ12 سبتمبر لشخصين",
        "Double Room",
    ]

    for index, message in enumerate(messages, start=1):
        print("\n" + "=" * 70)
        print(f"MESSAGE #{index}")
        print("=" * 70)

        print("USER:", message)

        fields = [
            {
                "name": field.name,
                "description": field.description or "",
            }
            for field in config.fields
        ]

        extracted = extractor.extract(
            message=message,
            fields=fields,
        )

        print("EXTRACTED:", extracted)

        booking_service.add_data(
            state=state,
            data=extracted,
        )

        print("CURRENT DATA:", state.data)

        missing = booking_service.get_missing_fields(
            config=config,
            state=state,
        )

        print("MISSING:", missing)

        if missing:
            next_field = booking_service.get_next_field(
                config=config,
                state=state,
            )

            print("NEXT FIELD:", next_field)

        else:
            booking_service.is_complete(
                config=config,
                state=state,
            )

            request = booking_service.create_request(
                state=state,
            )

            print("\nBOOKING REQUEST CREATED")
            print("HOTEL:", request.hotel_id)
            print("DATA:", request.data)
            print("STATUS:", request.status)

    print("\n" + "=" * 70)
    print("FINAL STATE")
    print("=" * 70)

    print("DATA:", state.data)
    print("COMPLETED:", state.completed)


if __name__ == "__main__":
    main()