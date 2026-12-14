from app.llm.client import BookingExtraction, ExtractedBookingField
from app.services.booking_extractor import BookingExtractor


class FakeLLMClient:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def extract_booking_data(
        self,
        system_prompt: str,
        user_prompt: str,
    ):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        return self.result


def make_result(**fields):
    return BookingExtraction(
        fields=[
            ExtractedBookingField(
                name=name,
                value=value,
            )
            for name, value in fields.items()
        ]
    )


def make_extractor(result):
    llm_client = FakeLLMClient(result)

    extractor = BookingExtractor(
        llm_client=llm_client,
    )

    return extractor, llm_client


def test_extract_returns_booking_fields_from_llm():
    extractor, llm_client = make_extractor(
        make_result(
            check_in="10 September 2026",
            check_out="12 September 2026",
            guests="2",
        )
    )

    result = extractor.extract(
        message="I want a room from 10 to 12 September 2026 for 2 people",
        fields=[
            {
                "name": "check_in",
                "description": "check-in date",
            },
            {
                "name": "check_out",
                "description": "check-out date",
            },
            {
                "name": "guests",
                "description": "number of guests",
            },
        ],
    )

    assert result == {
        "check_in": "10 September 2026",
        "check_out": "12 September 2026",
        "guests": "2",
    }

    assert len(llm_client.calls) == 1


def test_extract_returns_empty_dict_when_no_fields_are_extracted():
    extractor, _ = make_extractor(
        make_result()
    )

    result = extractor.extract(
        message="I want to book a room",
        fields=[
            {
                "name": "check_in",
                "description": "check-in date",
            },
            {
                "name": "check_out",
                "description": "check-out date",
            },
            {
                "name": "guests",
                "description": "number of guests",
            },
        ],
    )

    assert result == {}


def test_extract_passes_current_data_to_llm_prompt():
    extractor, llm_client = make_extractor(
        make_result(
            check_in="10 September 2026",
            check_out="12 September 2026",
        )
    )

    extractor.extract(
        message="2026",
        fields=[
            {
                "name": "check_in",
                "description": "check-in date",
            },
            {
                "name": "check_out",
                "description": "check-out date",
            },
        ],
        current_data={
            "check_in": "10 September",
            "check_out": "12 September",
        },
    )

    prompt = llm_client.calls[0]["user_prompt"]

    assert "check_in: 10 September" in prompt
    assert "check_out: 12 September" in prompt
    assert "2026" in prompt


def test_extract_passes_available_fields_to_llm_prompt():
    extractor, llm_client = make_extractor(
        make_result(
            guests="2",
        )
    )

    extractor.extract(
        message="لشخصين",
        fields=[
            {
                "name": "check_in",
                "description": "check-in date",
            },
            {
                "name": "guests",
                "description": "number of guests",
            },
        ],
    )

    prompt = llm_client.calls[0]["user_prompt"]

    assert "check_in" in prompt
    assert "check-in date" in prompt
    assert "guests" in prompt
    assert "number of guests" in prompt


def test_extract_uses_empty_current_data_when_not_provided():
    extractor, llm_client = make_extractor(
        make_result(
            guests="2",
        )
    )

    extractor.extract(
        message="2 people",
        fields=[
            {
                "name": "guests",
                "description": "number of guests",
            },
        ],
    )

    prompt = llm_client.calls[0]["user_prompt"]

    assert "No booking data collected yet." in prompt


def test_extract_returns_only_fields_provided_by_llm():
    extractor, _ = make_extractor(
        make_result(
            guests="2",
        )
    )

    result = extractor.extract(
        message="لشخصين",
        fields=[
            {
                "name": "check_in",
                "description": "check-in date",
            },
            {
                "name": "check_out",
                "description": "check-out date",
            },
            {
                "name": "guests",
                "description": "number of guests",
            },
        ],
    )

    assert result == {
        "guests": "2",
    }


def test_extract_preserves_llm_field_values():
    extractor, _ = make_extractor(
        make_result(
            check_in="10 سبتمبر",
            guests="2",
        )
    )

    result = extractor.extract(
        message="10 سبتمبر لشخصين",
        fields=[
            {
                "name": "check_in",
                "description": "check-in date",
            },
            {
                "name": "guests",
                "description": "number of guests",
            },
        ],
    )

    assert result["check_in"] == "10 سبتمبر"
    assert result["guests"] == "2"


def test_extract_builds_system_prompt_with_booking_rules():
    extractor, llm_client = make_extractor(
        make_result()
    )

    extractor.extract(
        message="2026",
        fields=[
            {
                "name": "check_in",
                "description": "check-in date",
            },
        ],
        current_data={
            "check_in": "10 سبتمبر",
        },
    )

    prompt = llm_client.calls[0]["system_prompt"]

    assert "Never guess missing information." in prompt
    assert "Never invent values." in prompt
    assert "Never invent or assume a year." in prompt
    assert "GUEST COUNT RULES" in prompt
    assert "CONTEXT RULES" in prompt