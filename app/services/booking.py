import re
import secrets
from datetime import datetime

from app.schemas.booking import (
    BookingConfig,
    BookingRequest,
    BookingState,
)


class BookingService:

    def get_missing_fields(
        self,
        config: BookingConfig,
        state: BookingState,
    ) -> list[str]:

        missing_fields = []

        for field in config.fields:
            if not field.required:
                continue

            value = state.data.get(field.name)

            if field.name in state.sensitive_data:
                value = state.sensitive_data.get(field.name)

            if value is None or not str(value).strip():
                missing_fields.append(field.name)

        return missing_fields

    def get_invalid_fields(
        self,
        state: BookingState,
    ) -> list[str]:

        invalid_fields = []

        for field_name in ("check_in", "check_out"):
            value = state.data.get(field_name)

            if value and not self._has_year(value):
                invalid_fields.append(field_name)

        # Accommodation type must be specific. A generic value such as
        # "room", "اوضة", or "tent" is not enough to complete the booking.
        accommodation_type = state.data.get("accommodation_type")
        if accommodation_type and not self._is_valid_accommodation_type(
            accommodation_type
        ):
            invalid_fields.append("accommodation_type")

        for field_name in ("guests", "number_of_rooms"):
            value = state.data.get(field_name)
            if value and not re.fullmatch(r"[1-9]\d*", str(value).strip()):
                invalid_fields.append(field_name)

        payment = state.data.get("payment")
        if payment and not self._is_valid_payment_method(payment):
            invalid_fields.append("payment")

        # A booking cannot start in the past.
        check_in = state.data.get("check_in")
        check_out = state.data.get("check_out")

        if check_in and self._has_year(check_in):
            parsed_check_in = self._parse_date(check_in)
            if (
                parsed_check_in is not None
                and parsed_check_in.date() < datetime.now().date()
            ):
                invalid_fields.append("check_in")

        # If both dates have a year, also validate their order.
        # Check-out must be after check-in.

        if (
            check_in
            and check_out
            and self._has_year(check_in)
            and self._has_year(check_out)
        ):
            parsed_check_in = self._parse_date(check_in)
            parsed_check_out = self._parse_date(check_out)

            if (
                parsed_check_in is not None
                and parsed_check_out is not None
                and parsed_check_out <= parsed_check_in
            ):
                invalid_fields.append("check_out")

        return invalid_fields

    @staticmethod
    def _has_year(value: str) -> bool:
        arabic_digits = str.maketrans(
            "٠١٢٣٤٥٦٧٨٩",
            "0123456789",
        )
        normalized = value.translate(arabic_digits)
        return bool(re.search(r"\b20\d{2}\b", normalized))

    @staticmethod
    def _parse_date(value: str) -> datetime | None:
        # The extractor normally preserves the guest's date text.
        # Normalize Arabic month names before parsing common date formats.
        normalized = " ".join(value.strip().split())

        arabic_digits = str.maketrans(
            "٠١٢٣٤٥٦٧٨٩",
            "0123456789",
        )
        normalized = normalized.translate(arabic_digits)

        arabic_months = {
            "يناير": "January",
            "فبراير": "February",
            "مارس": "March",
            "أبريل": "April",
            "ابريل": "April",
            "مايو": "May",
            "يونيو": "June",
            "يوليو": "July",
            "أغسطس": "August",
            "اغسطس": "August",
            "سبتمبر": "September",
            "أكتوبر": "October",
            "اكتوبر": "October",
            "نوفمبر": "November",
            "ديسمبر": "December",
        }

        for arabic_month, english_month in arabic_months.items():
            normalized = normalized.replace(
                arabic_month,
                english_month,
            )
        formats = (
            "%d %B %Y",
            "%B %d %Y",
            "%d %b %Y",
            "%b %d %Y",
            "%Y-%m-%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
        )

        for date_format in formats:
            try:
                return datetime.strptime(normalized, date_format)
            except ValueError:
                continue

        return None

    @staticmethod
    def _is_valid_accommodation_type(value: str) -> bool:
        normalized = " ".join(value.strip().lower().split())

        valid_exact = {
            "single",
            "single room",
            "double",
            "double room",
            "triple",
            "triple room",
            "سنجل",
            "سنجل اوضة",
            "اوضة سنجل",
            "غرفة سنجل",
            "دوبل",
            "اوضة دوبل",
            "غرفة دوبل",
            "تريبل",
            "اوضة تريبل",
            "غرفة تريبل",
            "اوضة مفرد",
            "غرفة مفرد",
            "اوضة مزدوجة",
            "غرفة مزدوجة",
            "اوضة ثلاثية",
            "غرفة ثلاثية",
            "خيمة بحمام خاص",
            "خيمة مع حمام خاص",
            "خيمة بسرير فقط",
            "خيمة مع سرير فقط",
        }

        if normalized in valid_exact:
            return True

        # English tent variants.
        if normalized.startswith("tent"):
            return any(
                phrase in normalized
                for phrase in (
                    "private toilet",
                    "private toilets",
                    "private bathroom",
                    "beds only",
                    "bed only",
                )
            )

        return False

    @staticmethod
    def _is_valid_payment_method(value: str) -> bool:
        normalized = " ".join(value.strip().lower().split())
        return normalized in {
            "instapay",
            "insta pay",
            "انستا باي",
            "إنستا باي",
            "انستاباي",
            "إنستاباي",
            "انستا",
            "bank transfer",
            "banktransfer",
            "transfer",
            "تحويل",
            "تحويل بنكي",
            "تحويل بنكى",
        }

    def has_invalid_accommodation_type(
        self,
        state: BookingState,
    ) -> bool:
        value = state.data.get("accommodation_type")
        return bool(
            value
            and not self._is_valid_accommodation_type(value)
        )

    def has_invalid_payment_method(
        self,
        state: BookingState,
    ) -> bool:
        value = state.data.get("payment")
        return bool(value and not self._is_valid_payment_method(value))

    def has_past_check_in(
        self,
        state: BookingState,
    ) -> bool:
        check_in = state.data.get("check_in")
        if not check_in or not self._has_year(check_in):
            return False

        parsed_check_in = self._parse_date(check_in)
        return bool(
            parsed_check_in is not None
            and parsed_check_in.date() < datetime.now().date()
        )

    def has_invalid_date_range(
        self,
        state: BookingState,
    ) -> bool:
        check_in = state.data.get("check_in")
        check_out = state.data.get("check_out")

        if not check_in or not check_out:
            return False

        if not self._has_year(check_in) or not self._has_year(check_out):
            return False

        parsed_check_in = self._parse_date(check_in)
        parsed_check_out = self._parse_date(check_out)

        return bool(
            parsed_check_in is not None
            and parsed_check_out is not None
            and parsed_check_out <= parsed_check_in
        )

    def add_data(
        self,
        state: BookingState,
        data: dict[str, str],
    ) -> BookingState:

        for key, value in data.items():
            if value is not None and str(value).strip():
                state.data[key] = str(value).strip()

        return state

    def is_complete(
        self,
        config: BookingConfig,
        state: BookingState,
    ) -> bool:

        missing_fields = self.get_missing_fields(
            config=config,
            state=state,
        )

        invalid_fields = self.get_invalid_fields(
            state=state,
        )

        state.completed = (
            len(missing_fields) == 0
            and len(invalid_fields) == 0
        )

        return state.completed

    def get_next_field(
        self,
        config: BookingConfig,
        state: BookingState,
    ) -> str | None:

        missing_fields = self.get_missing_fields(
            config=config,
            state=state,
        )

        if missing_fields:
            return missing_fields[0]

        invalid_fields = self.get_invalid_fields(
            state=state,
        )

        if invalid_fields:
            return invalid_fields[0]

        return None
    def create_request(
        self,
        state: BookingState,
        conversation_id: int,
    ) -> BookingRequest:

        if not state.completed:
            raise ValueError(
            "Cannot create booking request before "
            "all required fields are collected."
        )

        booking_id = secrets.randbits(63)
        if booking_id == 0:
            booking_id = 1

        return BookingRequest(
        booking_id=booking_id,
        conversation_id=conversation_id,
        hotel_id=state.hotel_id,
        data=state.data.copy(),
    )

