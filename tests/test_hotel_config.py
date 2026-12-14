import pytest

from app.services.hotel_config import HotelConfigService


def test_get_booking_config_for_qusour_el_arab():
    service = HotelConfigService()

    config = service.get_booking_config("qusour_el_arab")

    assert config.hotel_id == "qusour_el_arab"
    assert [field.name for field in config.fields] == [
        "check_in",
        "check_out",
        "guests",
        "room_type",
    ]


def test_get_booking_config_for_hotel_002():
    service = HotelConfigService()

    config = service.get_booking_config("hotel_002")

    assert config.hotel_id == "hotel_002"
    assert [field.name for field in config.fields] == [
        "check_in",
        "check_out",
        "guests",
        "room_type",
        "meal_plan",
    ]


def test_booking_fields_are_required_by_default():
    service = HotelConfigService()

    config = service.get_booking_config("qusour_el_arab")

    assert all(field.required for field in config.fields)


def test_unknown_hotel_raises_value_error():
    service = HotelConfigService()

    with pytest.raises(
        ValueError,
        match="No booking configuration found for hotel",
    ):
        service.get_booking_config("unknown_hotel")