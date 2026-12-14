import pytest

from app.schemas.booking import (
    BookingConfig,
    BookingField,
    BookingState,
    BookingStatus,
)
from app.services.booking import BookingService


def make_config() -> BookingConfig:
    return BookingConfig(
        hotel_id="hotel_001",
        fields=[
            BookingField(
                name="check_in",
                required=True,
                description="check-in date",
            ),
            BookingField(
                name="check_out",
                required=True,
                description="check-out date",
            ),
            BookingField(
                name="guests",
                required=True,
                description="number of guests",
            ),
            BookingField(
                name="room_type",
                required=False,
                description="room type",
            ),
        ],
    )


def test_get_missing_fields_returns_required_missing_fields():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
        },
    )

    result = service.get_missing_fields(
        config=make_config(),
        state=state,
    )

    assert result == ["check_out", "guests"]


def test_get_missing_fields_ignores_optional_fields():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )

    result = service.get_missing_fields(
        config=make_config(),
        state=state,
    )

    assert result == []


def test_add_data_updates_booking_state():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
    )

    result = service.add_data(
        state=state,
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )

    assert result.data == {
        "check_in": "10 September 2026",
        "check_out": "12 September 2026",
        "guests": "2",
    }


def test_add_data_ignores_none_and_empty_values():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "guests": "2",
        },
    )

    service.add_data(
        state=state,
        data={
            "check_in": None,
            "check_out": "",
            "guests": "   ",
        },
    )

    assert state.data == {
        "guests": "2",
    }


def test_get_invalid_fields_detects_dates_without_year():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September",
            "check_out": "12 September 2026",
        },
    )

    result = service.get_invalid_fields(state)

    assert result == ["check_in"]


def test_get_invalid_fields_returns_empty_for_valid_dates():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
        },
    )

    result = service.get_invalid_fields(state)

    assert result == []


def test_is_complete_returns_true_when_required_data_is_valid():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )

    result = service.is_complete(
        config=make_config(),
        state=state,
    )

    assert result is True
    assert state.completed is True


def test_is_complete_returns_false_when_required_data_is_missing():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
        },
    )

    result = service.is_complete(
        config=make_config(),
        state=state,
    )

    assert result is False
    assert state.completed is False


def test_is_complete_returns_false_when_date_is_invalid():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )

    result = service.is_complete(
        config=make_config(),
        state=state,
    )

    assert result is False
    assert state.completed is False


def test_get_next_field_returns_first_missing_field():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
        },
    )

    result = service.get_next_field(
        config=make_config(),
        state=state,
    )

    assert result == "check_out"


def test_get_next_field_returns_invalid_field():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )

    result = service.get_next_field(
        config=make_config(),
        state=state,
    )

    assert result == "check_in"


def test_get_next_field_returns_none_when_booking_is_complete():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
    )

    result = service.get_next_field(
        config=make_config(),
        state=state,
    )

    assert result is None


def test_create_request_returns_pending_booking_request():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
        completed=True,
    )

    result = service.create_request(
        state=state,
        conversation_id="conversation_001",
    )

    assert result.booking_id.startswith("booking_")
    assert result.conversation_id == "conversation_001"
    assert result.hotel_id == "hotel_001"

    assert result.data == {
        "check_in": "10 September 2026",
        "check_out": "12 September 2026",
        "guests": "2",
    }

    assert result.status == BookingStatus.PENDING


def test_create_request_rejects_incomplete_booking():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
        },
        completed=False,
    )

    with pytest.raises(ValueError):
        service.create_request(
            state=state,
            conversation_id="conversation_001",
        )


def test_create_request_copies_booking_data():
    service = BookingService()

    state = BookingState(
        hotel_id="hotel_001",
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
        },
        completed=True,
    )

    result = service.create_request(
        state=state,
        conversation_id="conversation_001",
    )

    result.data["guests"] = "5"

    assert state.data["guests"] == "2"