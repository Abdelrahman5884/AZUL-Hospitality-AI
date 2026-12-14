# there was a problem i will fix it later
import re

import pytest

from app.llm.client import BookingExtraction, ExtractedBookingField, LLMDecision
from app.schemas.booking import BookingRequest, BookingStatus
from app.schemas.chat import ChatRequest
from app.schemas.handover import ConversationMode, HandoverReason, HandoverState
from app.schemas.lead import LeadSignals
from app.services.booking import BookingService
from app.services.booking_repository import BookingRepository
from app.services.booking_staff import BookingStaffService
from app.services.booking_status import BookingStatusService
from app.services.chatbot import ChatbotService
from app.services.clarification import ClarificationService
from app.services.conversation import ConversationManager
from app.services.handover import HandoverService
from app.services.hotel_config import HotelConfigService
from app.services.lead_scoring import LeadScorer


HOTEL_ID = "qusour_el_arab"


class FakeRetriever:
    """Deterministic RAG dependency for application-level tests."""

    def __init__(self, results=None):
        self.results = results or [
            {
                "knowledge_id": "kb_checkin",
                "question": "What time is check-in?",
                "answer": "Check-in is at 13:00.",
                "category": "check_in_out",
                "subcategory": "check_in",
                "language": "en",
                "priority": "high",
                "score": 0.97,
            },
            {
                "knowledge_id": "kb_breakfast",
                "question": "What time is breakfast?",
                "answer": "Breakfast is served from 07:00 to 10:00.",
                "category": "food_and_beverage",
                "subcategory": "breakfast",
                "language": "en",
                "priority": "high",
                "score": 0.91,
            },
        ]
        self.calls = []

    def retrieve(self, query: str, hotel_id: str, top_k: int = 5) -> list[dict]:
        self.calls.append(
            {
                "query": query,
                "hotel_id": hotel_id,
                "top_k": top_k,
            }
        )
        return self.results


class FakeBookingExtractor:
    """
    Deterministic booking extractor.

    It simulates the behavior expected from the real LLM extractor while
    allowing the application flow to be tested without an API call.
    """

    def extract(self, message, fields, current_data=None):
        text = message.lower()
        current_data = current_data or {}
        extracted = {}

        # Dates: deliberately simple test fixtures.
        if "10 september 2026" in text:
            extracted["check_in"] = "10 September 2026"
        if "12 september 2026" in text:
            extracted["check_out"] = "12 September 2026"

        if "10 سبتمبر 2026" in text:
            extracted["check_in"] = "10 سبتمبر 2026"
        if "12 سبتمبر 2026" in text:
            extracted["check_out"] = "12 سبتمبر 2026"

        # Year-only continuation.
        if re.fullmatch(r"\s*2026\s*", message):
            for key in ("check_in", "check_out"):
                if key in current_data and "2026" not in current_data[key]:
                    extracted[key] = f"{current_data[key]} 2026"

        # Guest count.
        if "2 people" in text or "2 guests" in text or "شخصين" in text:
            extracted["guests"] = "2"
        elif "3 people" in text or "3 guests" in text or "3 أشخاص" in text:
            extracted["guests"] = "3"

        # Room type.
        if "double room" in text or "غرفة دبل" in text or "غرفة مزدوجة" in text:
            extracted["room_type"] = "Double Room"

        if "single room" in text or "غرفة سنجل" in text:
            extracted["room_type"] = "Single Room"

        # Hotel 002 optional field.
        if "half board" in text:
            extracted["meal_plan"] = "Half Board"

        return extracted


class FakeLLM:
    """
    Fake structured LLM.

    It models:
    - intent classification
    - multilingual answer generation
    - knowledge sufficiency
    - lead signals
    - booking extraction

    It deliberately distinguishes the actual guest message from prompt
    instructions so tests do not repeat the earlier "booking keyword in
    the prompt" bug.
    """

    def __init__(self, answer_available=True):
        self.answer_available = answer_available
        self.decide_calls = []
        self.extract_calls = []

    @staticmethod
    def _guest_message(prompt: str) -> str:
        matches = re.findall(
            r"(?:USER MESSAGE|USER QUESTION):\s*(.+?)(?:\n\n|$)",
            prompt,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return matches[-1].strip() if matches else prompt.strip()

    @staticmethod
    def _language(message: str) -> str:
        if re.search(r"[\u0600-\u06ff]", message):
            return "ar"
        # Franco Arabic should receive a Franco Arabic response.
        if re.search(r"\b(?:3ayz|3ayza|3ayez|a7gez|a3raf|emta|ezay|fein|bokra|momken|msh|mesh|3andy|3and|leh)\b", message.lower()):
            return "fr"
        return "en"

    @staticmethod
    def _is_booking(message: str) -> bool:
        text = message.lower()

        english = (
            "i want to book",
            "i'd like to book",
            "i would like to book",
            "make a booking",
            "book a room",
            "reserve a room",
        )
        arabic = (
            "عايز احجز",
            "عاوز احجز",
            "ممكن احجز",
            "عايز حجز",
        )
        franco = (
            "3ayz a7gez",
            "3ayza a7gez",
            "momken a7gez",
        )

        return (
            any(x in text for x in english)
            or any(x in message for x in arabic)
            or any(x in text for x in franco)
        )

    @staticmethod
    def _is_human_request(message: str) -> bool:
        text = message.lower()
        return (
            "human" in text
            or "agent" in text
            or "staff" in text
            or "real person" in text
            or "موظف" in message
            or "حد من الفندق" in message
        )

    def _signals(self, message: str) -> LeadSignals:
        text = message.lower()

        booking = self._is_booking(message)
        availability = (
            "availability" in text
            or "available" in text
            or "متاح" in message
            or "متوفر" in message
        )
        pricing = (
            "price" in text
            or "cost" in text
            or "rate" in text
            or "بكام" in message
            or "السعر" in message
        )
        room = (
            "room" in text
            or "غرفة" in message
            or "أوضة" in message
        )
        dates = bool(
            re.search(r"\b\d{1,2}\s+(?:september|october|november)\b", text)
            or re.search(r"\b\d{1,2}\s*[-/]\s*\d{1,2}\b", text)
            or "سبتمبر" in message
        )
        guests = (
            bool(re.search(r"\b\d+\s+(?:people|guests|persons)\b", text))
            or "شخص" in message
        )
        room_type = "double" in text or "single" in text or "دبل" in message or "سنجل" in message
        offer = (
            "offer" in text
            or "discount" in text
            or "deal" in text
            or "خصم" in message
            or "عرض" in message
        )

        return LeadSignals(
            booking_intent=booking,
            availability_intent=availability,
            pricing_intent=pricing,
            room_intent=room,
            dates_provided=dates,
            guest_count_provided=guests,
            room_type_provided=room_type,
            offer_intent=offer,
            booking_requested=booking,
        )

    def decide(self, system_prompt: str, user_prompt: str) -> LLMDecision:
        self.decide_calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )

        message = self._guest_message(user_prompt)
        signals = self._signals(message)

        # Intent call.
        if "Determine the user's intent." in user_prompt:
            if self._is_human_request(message):
                return LLMDecision(
                    decision="handover",
                    lead_signals=signals,
                )

            if self._is_booking(message):
                return LLMDecision(
                    decision="booking",
                    lead_signals=signals,
                )

            return LLMDecision(
                decision="answer",
                lead_signals=signals,
            )

        # RAG answer call.
        if not self.answer_available:
            return LLMDecision(
                decision="handover",
                knowledge_id=None,
                response=None,
                lead_signals=signals,
            )

        language = self._language(message)

        if language == "ar":
            response = "الـcheck-in الساعة 13:00."
        elif language == "fr":
            response = "El check-in sa3a 13:00."
        else:
            response = "Check-in is at 13:00."

        return LLMDecision(
            decision="answer",
            knowledge_id="kb_checkin",
            response=response,
            lead_signals=signals,
        )

    def extract_booking_data(self, system_prompt: str, user_prompt: str):
        self.extract_calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )

        current_data = {}
        current_match = re.search(
            r"CURRENT BOOKING DATA:\s*(.*?)(?:\n\nGUEST MESSAGE:|$)",
            user_prompt,
            flags=re.DOTALL,
        )

        if current_match:
            for line in current_match.group(1).splitlines():
                line = line.strip()
                if line.startswith("- ") and ":" in line:
                    key, value = line[2:].split(":", 1)
                    current_data[key.strip()] = value.strip()

        message_match = re.search(
            r"GUEST MESSAGE:\s*(.*?)(?:\n\nExtract booking|$)",
            user_prompt,
            flags=re.DOTALL,
        )
        message = message_match.group(1).strip() if message_match else ""

        extractor = FakeBookingExtractor()
        data = extractor.extract(message, [], current_data)

        return BookingExtraction(
            fields=[
                ExtractedBookingField(name=name, value=value)
                for name, value in data.items()
            ]
        )


def build_chatbot(*, answer_available=True, retriever=None):
    llm = FakeLLM(answer_available=answer_available)

    return ChatbotService(
        retriever=retriever or FakeRetriever(),
        llm_client=llm,
        conversation_manager=ConversationManager(),
        clarification_service=ClarificationService(max_attempts=1),
        handover_service=HandoverService(),
        booking_service=BookingService(),
        booking_extractor=FakeBookingExtractor(),
        hotel_config_service=HotelConfigService(),
        booking_repository=BookingRepository(),
    )


# ============================================================
# 1. NORMAL CHAT / RAG
# ============================================================


@pytest.mark.parametrize(
    "message, expected_language",
    [
        ("What time is check-in?", "en"),
        ("الـcheck-in امتى؟", "ar"),
        ("el check-in emta?", "fr"),
        ("كنت عايز أعرف الـcheck-in امتى؟", "ar"),
    ],
)
def test_normal_question_supports_language_intent(message, expected_language):
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(hotel_id=HOTEL_ID, message=message),
        conversation_id=f"lang-{expected_language}-{message}",
    )

    assert response.decision == "answer"
    assert response.knowledge_id == "kb_checkin"
    assert response.response

    if expected_language == "en":
        assert "check-in" in response.response.lower()
        assert not re.search(r"[\u0600-\u06ff]", response.response)
    elif expected_language == "ar":
        assert re.search(r"[\u0600-\u06ff]", response.response)
    else:
        assert "check-in" in response.response.lower()
        assert not re.search(r"[\u0600-\u06ff]", response.response)


def test_retrieval_sources_are_returned():
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(hotel_id=HOTEL_ID, message="What time is check-in?"),
        conversation_id="sources",
    )

    assert response.sources
    assert response.sources[0].knowledge_id == "kb_checkin"
    assert response.sources[0].answer == "Check-in is at 13:00."


def test_retriever_receives_hotel_id_and_top_k():
    retriever = FakeRetriever()
    chatbot = build_chatbot(retriever=retriever)

    chatbot.respond(
        ChatRequest(hotel_id="hotel_abc", message="What time is check-in?"),
        conversation_id="hotel-id",
    )

    assert retriever.calls
    assert retriever.calls[-1]["hotel_id"] == "hotel_abc"
    assert retriever.calls[-1]["top_k"] == 5


# ============================================================
# 2. INTENT CLASSIFICATION
# ============================================================


@pytest.mark.parametrize(
    "message",
    [
        "I want to book a room",
        "I would like to make a booking",
        "عايز احجز أوضة",
        "ممكن احجز من 10 لـ 12 سبتمبر؟",
        "3ayz a7gez room",
    ],
)
def test_booking_intent_is_detected_across_languages(message):
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(hotel_id=HOTEL_ID, message=message),
        conversation_id=f"booking-intent-{message}",
    )

    assert response.decision == "booking"


@pytest.mark.parametrize(
    "message",
    [
        "What time is check-in?",
        "Do you have Double Rooms?",
        "How much is the room?",
        "el check-in emta?",
        "الـcheck-in امتى؟",
    ],
)
def test_information_questions_are_not_booking_requests(message):
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(hotel_id=HOTEL_ID, message=message),
        conversation_id=f"not-booking-{message}",
    )

    assert response.decision == "answer"


def test_explicit_human_request_goes_to_handover():
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to speak to a human agent.",
        ),
        conversation_id="human-request",
    )

    assert response.decision == "handover"

    state = chatbot.conversation_manager.get_state("human-request")
    assert state.mode == ConversationMode.HANDOVER_PENDING
    assert state.reason == HandoverReason.USER_REQUESTED_HUMAN


# ============================================================
# 3. LEAD SIGNALS / SCORING
# ============================================================


@pytest.mark.parametrize(
    "message, expected",
    [
        (
            "I want to book a Double Room for 2 people from 10 September to 12 September 2026",
            {
                "booking_intent": True,
                "room_intent": True,
                "guest_count_provided": True,
                "room_type_provided": True,
                "dates_provided": True,
            },
        ),
        (
            "بكام الليلة؟",
            {
                "pricing_intent": True,
            },
        ),
        (
            "فيه availability بكرة؟",
            {
                "availability_intent": True,
            },
        ),
        (
            "3ayz a7gez room",
            {
                "booking_intent": True,
                "room_intent": True,
                "booking_requested": True,
            },
        ),
    ],
)
def test_lead_signals_follow_guest_message(message, expected):
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(hotel_id=HOTEL_ID, message=message),
        conversation_id=f"lead-{message}",
    )

    assert response.lead_score is not None

    for signal, expected_value in expected.items():
        assert getattr(response.lead_score.signals, signal) is expected_value


def test_lead_scorer_caps_at_100():
    score = LeadScorer().score(
        LeadSignals(
            booking_intent=True,
            availability_intent=True,
            pricing_intent=True,
            room_intent=True,
            dates_provided=True,
            guest_count_provided=True,
            room_type_provided=True,
            offer_intent=True,
            booking_requested=True,
        )
    )

    assert score.score == 100
    assert score.classification.value == "hot"


# ============================================================
# 4. RAG FAILURE / CLARIFICATION / HANDOVER
# ============================================================


def test_unknown_question_starts_clarification_flow():
    chatbot = build_chatbot(answer_available=False)

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="Tell me something completely unrelated to the hotel.",
        ),
        conversation_id="unknown-1",
    )

    assert response.decision == "clarification"


def test_unknown_question_handover_after_one_clarification_attempt():
    chatbot = build_chatbot(answer_available=False)

    conversation_id = "unknown-escalation"

    first_response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="Unknown question attempt 0",
        ),
        conversation_id=conversation_id,
    )

    assert first_response.decision == "clarification"

    second_response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="Still unclear",
        ),
        conversation_id=conversation_id,
    )

    assert second_response.decision == "handover"

    state = chatbot.conversation_manager.get_state(conversation_id)
    assert state.mode == ConversationMode.HANDOVER_PENDING
    assert state.reason == HandoverReason.CLARIFICATION_FAILED


def test_clarification_counter_resets_after_successful_answer():
    chatbot = build_chatbot(answer_available=False)

    conversation_id = "clarification-reset"

    response = chatbot.respond(
        ChatRequest(hotel_id=HOTEL_ID, message="Unknown"),
        conversation_id=conversation_id,
    )
    assert response.decision == "clarification"

    state = chatbot.conversation_manager.get_state(conversation_id)
    assert state.clarification_attempts == 1

    chatbot.llm_client.answer_available = True

    response = chatbot.respond(
        ChatRequest(hotel_id=HOTEL_ID, message="What time is check-in?"),
        conversation_id=conversation_id,
    )

    assert response.decision == "answer"

    state = chatbot.conversation_manager.get_state(conversation_id)
    assert state.clarification_attempts == 0


# ============================================================
# 5. BOOKING FLOW
# ============================================================


def test_booking_starts_and_asks_for_missing_information():
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to book a room",
        ),
        conversation_id="booking-missing",
    )

    assert response.decision == "booking"
    assert response.response


def test_booking_can_be_completed_in_one_message():
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message=(
                "I want to book a Double Room for 2 people "
                "from 10 September 2026 to 12 September 2026"
            ),
        ),
        conversation_id="booking-complete",
    )

    assert response.decision == "booking"
    assert response.booking_request is not None

    booking = response.booking_request

    assert booking.hotel_id == HOTEL_ID
    assert booking.status == BookingStatus.PENDING
    assert booking.data["check_in"] == "10 September 2026"
    assert booking.data["check_out"] == "12 September 2026"
    assert booking.data["guests"] == "2"
    assert booking.data["room_type"] == "Double Room"


def test_booking_can_be_collected_progressively():
    chatbot = build_chatbot()
    conversation_id = "booking-progressive"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to book a room",
        ),
        conversation_id=conversation_id,
    )
    assert response.decision == "booking"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="10 September 2026",
        ),
        conversation_id=conversation_id,
    )
    assert response.decision == "booking"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="12 September 2026",
        ),
        conversation_id=conversation_id,
    )
    assert response.decision == "booking"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="2 people",
        ),
        conversation_id=conversation_id,
    )
    assert response.decision == "booking"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="Double Room",
        ),
        conversation_id=conversation_id,
    )

    assert response.booking_request is not None
    assert response.booking_request.data["check_in"] == "10 September 2026"
    assert response.booking_request.data["check_out"] == "12 September 2026"
    assert response.booking_request.data["guests"] == "2"
    assert response.booking_request.data["room_type"] == "Double Room"


def test_booking_rejects_yearless_date_until_year_is_known():
    chatbot = build_chatbot()
    conversation_id = "booking-year"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to book a room",
        ),
        conversation_id=conversation_id,
    )
    assert response.decision == "booking"

    # Fake extractor does not invent a year.
    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="10 September",
        ),
        conversation_id=conversation_id,
    )

    # The real service should remain in booking flow and ask for the year.
    assert response.decision == "booking"
    assert response.response
    assert "year" in response.response.lower()
    assert not re.search(r"[\u0600-\u06ff]", response.response)


def test_booking_year_only_message_completes_existing_date():
    chatbot = build_chatbot()
    conversation_id = "booking-year-continuation"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to book a room",
        ),
        conversation_id=conversation_id,
    )
    assert response.decision == "booking"

    # Seed the same booking state that a previous extraction would create.
    state = chatbot.conversation_manager.get_state(conversation_id)
    state.booking_state.data["check_in"] = "10 September"
    state.booking_state.data["check_out"] = "12 September"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="2026",
        ),
        conversation_id=conversation_id,
    )

    assert response.decision == "booking"

    state = chatbot.conversation_manager.get_state(conversation_id)
    assert state.booking_state is not None
    assert state.booking_state.data["check_in"] == "10 September 2026"
    assert state.booking_state.data["check_out"] == "12 September 2026"


def test_booking_does_not_create_request_before_required_fields():
    service = BookingService()
    state = service.add_data(
        state=__import__("app.schemas.booking", fromlist=["BookingState"]).BookingState(
            hotel_id=HOTEL_ID,
            data={"check_in": "10 September 2026"},
        ),
        data={},
    )

    config = HotelConfigService().get_booking_config(HOTEL_ID)

    assert service.is_complete(config, state) is False

    with pytest.raises(ValueError):
        service.create_request(
            state=state,
            conversation_id="incomplete",
        )


# ============================================================
# 6. BOOKING REPOSITORY / STAFF
# ============================================================


def make_booking(status=BookingStatus.PENDING):
    return BookingRequest(
        booking_id="booking_test_001",
        conversation_id="conversation_001",
        hotel_id=HOTEL_ID,
        data={
            "check_in": "10 September 2026",
            "check_out": "12 September 2026",
            "guests": "2",
            "room_type": "Double Room",
        },
        status=status,
    )


def test_booking_repository_create_get_and_pending():
    repository = BookingRepository()
    booking = make_booking()

    repository.create(booking)

    assert repository.get(booking.booking_id) == booking
    assert repository.list_pending() == [booking]


def test_booking_repository_rejects_duplicate_booking_id():
    repository = BookingRepository()
    booking = make_booking()

    repository.create(booking)

    with pytest.raises(ValueError):
        repository.create(booking)


@pytest.mark.parametrize(
    "staff_action, expected_status",
    [
        ("accept", BookingStatus.ACCEPTED),
        ("reject", BookingStatus.REJECTED),
    ],
)
def test_staff_can_process_pending_booking(staff_action, expected_status):
    repository = BookingRepository()
    booking = make_booking()
    repository.create(booking)

    staff = BookingStaffService(repository)

    if staff_action == "accept":
        updated = staff.accept_booking(
            booking.booking_id,
            staff_note="Staff approved.",
        )
    else:
        updated = staff.reject_booking(
            booking.booking_id,
            staff_note="Staff rejected.",
        )

    assert updated.status == expected_status
    assert updated.staff_note
    assert repository.list_pending() == []


def test_processed_booking_cannot_be_processed_again():
    repository = BookingRepository()
    booking = make_booking()
    repository.create(booking)

    staff = BookingStaffService(repository)
    staff.accept_booking(booking.booking_id)

    with pytest.raises(ValueError):
        staff.reject_booking(booking.booking_id)


def test_staff_cannot_process_missing_booking():
    repository = BookingRepository()
    staff = BookingStaffService(repository)

    with pytest.raises(ValueError):
        staff.accept_booking("does_not_exist")


# ============================================================
# 7. BOOKING STATUS MESSAGES
# ============================================================


@pytest.mark.parametrize(
    "status, expected_text",
    [
        (BookingStatus.PENDING, "submitted"),
        (BookingStatus.ACCEPTED, "accepted"),
        (BookingStatus.REJECTED, "could not"),
    ],
)
def test_booking_status_messages(status, expected_text):
    booking = make_booking(status=status)

    message = BookingStatusService.get_guest_message(booking)

    assert expected_text.lower() in message.lower()


# ============================================================
# 8. HANDOVER STATE MACHINE
# ============================================================


def test_handover_state_transitions():
    service = HandoverService()
    state = HandoverState()

    assert service.is_ai_active(state)

    state = service.create_handover(
        state,
        HandoverReason.USER_REQUESTED_HUMAN,
    )

    assert service.is_handover_pending(state)
    assert state.reason == HandoverReason.USER_REQUESTED_HUMAN

    state = service.take_over(
        state,
        staff_id="staff_001",
    )

    assert service.is_staff_active(state)
    assert state.assigned_staff_id == "staff_001"

    state = service.return_to_ai(state)

    assert service.is_ai_active(state)
    assert state.reason is None
    assert state.assigned_staff_id is None


def test_staff_active_conversation_does_not_return_to_ai_automatically():
    chatbot = build_chatbot()
    conversation_id = "staff-active"

    state = chatbot.conversation_manager.get_state(conversation_id)
    state.mode = ConversationMode.STAFF_ACTIVE
    state.assigned_staff_id = "staff_001"

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="What time is check-in?",
        ),
        conversation_id=conversation_id,
    )

    assert response.decision == "handover"
    assert response.response is None


# ============================================================
# 9. CONVERSATION STATE ISOLATION
# ============================================================


def test_conversations_do_not_share_booking_state():
    chatbot = build_chatbot()

    first = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to book a room",
        ),
        conversation_id="guest-A",
    )

    assert first.decision == "booking"

    second = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="What time is check-in?",
        ),
        conversation_id="guest-B",
    )

    assert second.decision == "answer"


def test_conversation_remove_deletes_state():
    manager = ConversationManager()

    state = manager.get_state("conversation-x")
    assert state is manager.get_state("conversation-x")

    manager.remove("conversation-x")

    new_state = manager.get_state("conversation-x")
    assert new_state is not state


# ============================================================
# 10. HOTEL CONFIG
# ============================================================


def test_qusour_booking_config_has_expected_fields():
    config = HotelConfigService().get_booking_config(HOTEL_ID)

    assert [field.name for field in config.fields] == [
        "check_in",
        "check_out",
        "guests",
        "room_type",
    ]


def test_second_hotel_can_have_different_booking_fields():
    config = HotelConfigService().get_booking_config("hotel_002")

    assert [field.name for field in config.fields] == [
        "check_in",
        "check_out",
        "guests",
        "room_type",
        "meal_plan",
    ]


def test_unknown_hotel_has_no_booking_config():
    with pytest.raises(ValueError):
        HotelConfigService().get_booking_config("unknown_hotel")


# ============================================================
# 11. SCHEMA / INPUT BOUNDARIES
# ============================================================


def test_empty_chat_message_is_rejected():
    with pytest.raises(Exception):
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="",
        )


def test_booking_request_defaults_to_pending():
    booking = make_booking()

    assert booking.status == BookingStatus.PENDING


def test_lead_score_range_is_enforced():
    from app.schemas.lead import LeadScore, LeadClassification

    with pytest.raises(Exception):
        LeadScore(
            score=101,
            classification=LeadClassification.HOT,
            signals=LeadSignals(),
        )


# ============================================================
# 12. PROMPT REGRESSION: LANGUAGE REQUIREMENT MUST EXIST
# ============================================================


def test_system_prompt_contains_multilingual_response_contract():
    from app.llm.prompts import SYSTEM_PROMPT

    prompt = SYSTEM_PROMPT.lower()

    assert "english" in prompt
    assert "arabic" in prompt
    assert "franco arabic" in prompt
    assert "response" in prompt
    assert "latest message" in prompt


# ============================================================
# 13. CRITICAL REGRESSION TESTS FOR CURRENT HARDCODED ARABIC
# ============================================================


def test_english_booking_question_should_be_english():
    """
    English booking requests must receive an English fixed prompt.
    """
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to book a room",
        ),
        conversation_id="english-booking-language",
    )

    assert response.decision == "booking"
    assert response.response

    # English request must not receive an Arabic-only prompt.
    assert not re.search(r"[\u0600-\u06ff]", response.response)


def test_english_missing_year_prompt_should_be_english():
    """
    English year clarification must remain in English.
    """
    chatbot = build_chatbot()
    conversation_id = "english-year-language"

    chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="I want to book a room",
        ),
        conversation_id=conversation_id,
    )

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="10 September",
        ),
        conversation_id=conversation_id,
    )

    assert response.decision == "booking"
    assert response.response
    assert not re.search(r"[\u0600-\u06ff]", response.response)


def test_english_clarification_should_be_english():
    """
    English clarification must remain in English.
    """
    chatbot = build_chatbot(answer_available=False)

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="Some unsupported English question",
        ),
        conversation_id="english-clarification",
    )

    assert response.decision == "clarification"
    assert response.response
    assert not re.search(r"[\u0600-\u06ff]", response.response)


# ============================================================
# 14. SAFETY / NO INVENTION
# ============================================================


def test_rag_answer_must_use_known_knowledge_id():
    chatbot = build_chatbot()

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="What time is check-in?",
        ),
        conversation_id="known-kb",
    )

    assert response.decision == "answer"
    assert response.knowledge_id == "kb_checkin"


def test_no_answer_does_not_fabricate_hotel_information():
    chatbot = build_chatbot(answer_available=False)

    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="What is the secret VIP price?",
        ),
        conversation_id="no-fabrication",
    )

    assert response.decision in {"clarification", "handover"}
    assert response.knowledge_id is None


# ============================================================
# 15. FULL USER JOURNEY
# ============================================================


def test_full_guest_journey_question_to_booking_to_staff():
    chatbot = build_chatbot()
    conversation_id = "full-journey"

    # Guest asks a normal question.
    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message="What time is check-in?",
        ),
        conversation_id=conversation_id,
    )
    assert response.decision == "answer"

    # Same guest starts booking.
    response = chatbot.respond(
        ChatRequest(
            hotel_id=HOTEL_ID,
            message=(
                "I want to book a Double Room for 2 people "
                "from 10 September 2026 to 12 September 2026"
            ),
        ),
        conversation_id=conversation_id,
    )

    assert response.booking_request is not None

    booking = response.booking_request

    # Booking is persisted.
    stored = chatbot.booking_repository.get(booking.booking_id)
    assert stored is not None
    assert stored.status == BookingStatus.PENDING

    # Staff processes it.
    staff = BookingStaffService(chatbot.booking_repository)
    accepted = staff.accept_booking(
        booking.booking_id,
        staff_note="Confirmed by hotel staff.",
    )

    assert accepted.status == BookingStatus.ACCEPTED
    assert chatbot.booking_repository.list_pending() == []