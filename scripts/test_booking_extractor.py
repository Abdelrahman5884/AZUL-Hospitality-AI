from app.services.booking_extractor import BookingExtractor


def main():
    extractor = BookingExtractor()

    fields = [
        {
            "name": "check_in",
            "description": "Check-in date",
        },
        {
            "name": "check_out",
            "description": "Check-out date",
        },
        {
            "name": "guests",
            "description": "Number of guests",
        },
        {
            "name": "room_type",
            "description": "Preferred room type",
        },
    ]

    messages = [
        "عايز احجز من 10 لـ12 سبتمبر لشخصين في Double Room",
        "I want to book from September 15 to September 18 for 3 guests",
        "3ayz a7gez mn 20 l 22 September le 2 people",
    ]

    for index, message in enumerate(messages, start=1):
        print("\n" + "=" * 70)
        print(f"TEST {index}")
        print("=" * 70)

        print("USER:")
        print(message)

        result = extractor.extract(
            message=message,
            fields=fields,
        )

        print("\nEXTRACTED DATA:")
        print(result)


if __name__ == "__main__":
    main()