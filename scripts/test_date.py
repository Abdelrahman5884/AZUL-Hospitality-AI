from datetime import date, datetime


def normalize_room_inquiry_date(value: str) -> str:
    value = value.strip()

    # Already ISO format
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
        return parsed.strftime("%Y-%m-%d")
    except ValueError:
        pass

    arabic_months = {
        "يناير": 1,
        "فبراير": 2,
        "مارس": 3,
        "أبريل": 4,
        "ابريل": 4,
        "مايو": 5,
        "يونيو": 6,
        "يوليو": 7,
        "أغسطس": 8,
        "اغسطس": 8,
        "سبتمبر": 9,
        "أكتوبر": 10,
        "اكتوبر": 10,
        "نوفمبر": 11,
        "ديسمبر": 12,
    }

    # Check Arabic month names directly
    for month_name, month_number in arabic_months.items():
        if month_name in value:
            day_part = value.replace(month_name, "").strip()

            # Example: "15 سبتمبر 2026"
            parts = day_part.split()

            if len(parts) == 2:
                day = int(parts[0])
                year = int(parts[1])

                return date(
                    year,
                    month_number,
                    day,
                ).strftime("%Y-%m-%d")

            # Example: "15 سبتمبر"
            if len(parts) == 1:
                day = int(parts[0])
                year = date.today().year

                return date(
                    year,
                    month_number,
                    day,
                ).strftime("%Y-%m-%d")

    raise ValueError(
        f"Unsupported date format: {value}"
    )


print(
    "RESULT 1:",
    normalize_room_inquiry_date("15 سبتمبر"),
)

print(
    "RESULT 2:",
    normalize_room_inquiry_date("18 سبتمبر"),
)

print(
    "RESULT 3:",
    normalize_room_inquiry_date("15 سبتمبر 2026"),
)