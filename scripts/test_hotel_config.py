from app.services.hotel_config import HotelConfigService


def main():
    service = HotelConfigService()

    config = service.get_booking_config(
        "qusour_el_arab"
    )

    print("=" * 70)
    print("QUSOUR EL ARAB")
    print("=" * 70)

    print("HOTEL:", config.hotel_id)

    for field in config.fields:
        print(
            f"- {field.name} | "
            f"required={field.required}"
        )

    config_2 = service.get_booking_config(
        "hotel_002"
    )

    print("\n" + "=" * 70)
    print("HOTEL 002")
    print("=" * 70)

    print("HOTEL:", config_2.hotel_id)

    for field in config_2.fields:
        print(
            f"- {field.name} | "
            f"required={field.required}"
        )


if __name__ == "__main__":
    main()