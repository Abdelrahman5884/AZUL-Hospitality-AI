from app.schemas.booking import BookingConfig, BookingField
from app.schemas.chat import ChatRequest
from app.schemas.lead import LeadClassification
from app.services.chatbot import ChatbotService
from app.services.conversation import ConversationManager


class FakeRetriever:
    def retrieve(
        self,
        query: str,
        hotel_id: str,
        top_k: int = 5,
    ):
        return [
            {
                "knowledge_id": "kb_001",
                "score": 0.95,
                "question": "What time is check-in?",
                "answer": "Check-in starts at 2:00 PM.",
                "category": "check_in_check_out",
                "subcategory": None,
                "language": "en",
            }
        ]


class FakeLLMClient:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.decide_calls = 0

    def decide(self, system_prompt: str, user_prompt: str):
        self.decide_calls += 1
        return next(self.decisions)


class FakeBookingExtractor:
    def __init__(self, results):
        self.results = iter(results)
        self.extract_calls = 0

    def extract(
        self,
        message: str,
        fields: list[dict],
        current_data: dict[str, str] | None = None,
    ):
        self.extract_calls += 1
        return next(self.results)


class FakeHotelConfigService:
    def get_booking_config(self, hotel_id: str):
        return BookingConfig(
            hotel_id=hotel_id,
            fields=[
                BookingField(
                    name="check_in",
                    description="check-in date",
                    required=True,
                ),
                BookingField(
                    name="check_out",
                    description="check-out date",
                    required=True,
                ),
                BookingField(
                    name="guests",
                    description="number of guests",
                    required=True,
                ),
            ],
        )


def build_service(
    decisions,
    booking_extractions=None,
):
    llm_client = FakeLLMClient(decisions)

    booking_extractor = FakeBookingExtractor(
        booking_extractions or []
    )

    service = ChatbotService(
        retriever=FakeRetriever(),
        llm_client=llm_client,
        conversation_manager=ConversationManager(),
        booking_extractor=booking_extractor,
        hotel_config_service=FakeHotelConfigService(),
    )

    return service, llm_client, booking_extractor


def test_lead_signals_accumulate_across_booking_messages():
    from app.llm.client import LLMDecision
    from app.schemas.lead import LeadSignals

    service, llm_client, booking_extractor = build_service(
        decisions=[
            LLMDecision(
                decision="booking",
                response=None,
                lead_signals=LeadSignals(
                    booking_intent=True,
                    room_intent=True,
                ),
            )
        ],
        booking_extractions=[
            {},
            {
                "check_in": "10 September 2026",
                "check_out": "12 September 2026",
                "guests": "2",
            },
        ],
    )

    conversation_id = "conversation_001"

    # ==========================================
    # First message starts the booking flow
    # ==========================================

    first_result = service.respond(
        ChatRequest(
            hotel_id="hotel_001",
            message="عايز احجز أوضة",
        ),
        conversation_id=conversation_id,
    )

    assert first_result.decision == "booking"
    assert first_result.lead_score is not None

    assert first_result.lead_score.signals.booking_intent is True
    assert first_result.lead_score.signals.room_intent is True

    # ==========================================
    # Second message continues the booking flow
    # ==========================================

    result = service.respond(
        ChatRequest(
            hotel_id="hotel_001",
            message="من 10 لـ 12 سبتمبر 2026 لشخصين",
        ),
        conversation_id=conversation_id,
    )

    assert result.decision == "booking"
    assert result.lead_score is not None

    # Signals from the first message are preserved.
    assert result.lead_score.signals.booking_intent is True
    assert result.lead_score.signals.room_intent is True

    # Booking information from the second message
    # is reflected in lead scoring.
    assert result.lead_score.signals.dates_provided is True
    assert result.lead_score.signals.guest_count_provided is True

    # Booking extractor handled the second message.
    assert booking_extractor.extract_calls == 2

    # Intent LLM was called only once.
    # The second message continued the existing booking flow.
    assert llm_client.decide_calls == 1

    assert result.booking_request is not None


def test_booking_message_updates_lead_score_and_booking_state():
    from app.llm.client import LLMDecision
    from app.schemas.lead import LeadSignals

    service, llm_client, booking_extractor = build_service(
        decisions=[
            LLMDecision(
                decision="booking",
                response=None,
                lead_signals=LeadSignals(
                    booking_intent=True,
                    booking_requested=True,
                    room_intent=True,
                    dates_provided=True,
                    guest_count_provided=True,
                ),
            )
        ],
        booking_extractions=[
            {
                "check_in": "10 September 2026",
                "check_out": "12 September 2026",
                "guests": "2",
            }
        ],
    )

    conversation_id = "conversation_002"

    result = service.respond(
        ChatRequest(
            hotel_id="hotel_001",
            message=(
                "عايز احجز أوضة من 10 لـ 12 سبتمبر 2026 "
                "لشخصين"
            ),
        ),
        conversation_id=conversation_id,
    )

    assert result.decision == "booking"

    # ==========================================
    # Lead scoring
    # ==========================================

    assert result.lead_score is not None

    assert result.lead_score.signals.booking_intent is True
    assert result.lead_score.signals.booking_requested is True
    assert result.lead_score.signals.room_intent is True
    assert result.lead_score.signals.dates_provided is True
    assert result.lead_score.signals.guest_count_provided is True

    assert result.lead_score.classification == LeadClassification.HOT

    # ==========================================
    # Booking
    # ==========================================

    assert result.booking_request is not None

    assert result.booking_request.data["check_in"] == (
        "10 September 2026"
    )

    assert result.booking_request.data["check_out"] == (
        "12 September 2026"
    )

    assert result.booking_request.data["guests"] == "2"

    # ==========================================
    # Flow behavior
    # ==========================================

    assert llm_client.decide_calls == 1
    assert booking_extractor.extract_calls == 1


def test_normal_question_returns_lead_score():
    from app.llm.client import LLMDecision
    from app.schemas.lead import LeadSignals

    service, llm_client, booking_extractor = build_service(
        decisions=[
            LLMDecision(
                decision="answer",
                knowledge_id="kb_001",
                response="Check-in starts at 2:00 PM.",
                lead_signals=LeadSignals(),
            ),
            LLMDecision(
                decision="answer",
                knowledge_id="kb_001",
                response="Check-in starts at 2:00 PM.",
                lead_signals=LeadSignals(),
            ),
        ]
    )

    result = service.respond(
        ChatRequest(
            hotel_id="hotel_001",
            message="What time is check-in?",
        ),
        conversation_id="conversation_003",
    )

    assert result.decision == "answer"
    assert result.response == "Check-in starts at 2:00 PM."

    assert result.lead_score is not None
    assert result.lead_score.score == 0
    assert result.lead_score.classification == LeadClassification.COLD

    assert llm_client.decide_calls == 2
    assert booking_extractor.extract_calls == 0