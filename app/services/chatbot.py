from app.config import get_settings
from app.llm.client import OpenAIClient
from app.llm.prompts import SYSTEM_PROMPT
from app.rag.retrieval import Retriever
from app.schemas.booking import BookingState
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    RetrievedSource,
)
from app.schemas.handover import (
    ConversationMode,
    HandoverReason,
    
)
from app.schemas.lead import LeadSignals

from app.core.dependencies import (
    conversation_manager,
    handover_service,
    booking_repository,
    guest_identity_service,
    retriever as default_retriever,
)
from datetime import date, datetime
import requests
from app.schemas.availability import AvailabilityRequest
from app.services.booking import BookingService
from app.services.booking_extractor import BookingExtractor
from app.services.clarification import ClarificationService
from app.services.conversation import ConversationManager
from app.services.handover import HandoverService
from app.services.hotel_config import HotelConfigService
from app.services.lead_scoring import LeadScorer
from app.services.booking_repository import BookingRepository
from app.clients.backend_client import BackendClient
from app.services.room_inquiry import RoomInquiryExtractor
from app.services.guest_identity import GuestIdentityService
from app.services.privacy import SensitiveDataGuard


class ChatbotService:
    def __init__(
        self,
        retriever: Retriever,
        llm_client: OpenAIClient,
        conversation_manager: ConversationManager | None = None,
        clarification_service: ClarificationService | None = None,
        handover_service: HandoverService | None = None,
        booking_service: BookingService | None = None,
        booking_extractor: BookingExtractor | None = None,
        hotel_config_service: HotelConfigService | None = None,
        booking_repository: BookingRepository | None = None,
        backend_client: BackendClient | None = None,
        guest_identity_service: GuestIdentityService | None = None,
    ):
        self.retriever = retriever
        self.llm_client = llm_client

        self.conversation_manager = (
            conversation_manager or ConversationManager()
        )

        self.clarification_service = (
            clarification_service
            or ClarificationService(max_attempts=1)
        )

        self.handover_service = (
            handover_service or HandoverService()
        )

        self.lead_scorer = LeadScorer()

        # Keep the conversation language for short continuation messages
        # such as "1", "2", or a date. Those messages contain too little
        # language information to detect Arabic/English reliably.
        self._conversation_languages: dict[int, str] = {}

        self.booking_service = (
            booking_service or BookingService()
        )

        self.room_inquiry_extractor = RoomInquiryExtractor(
            llm_client=self.llm_client
        )

        self.booking_extractor = (
            booking_extractor
            or BookingExtractor(llm_client=llm_client)
        )

        self.hotel_config_service = (
            hotel_config_service or HotelConfigService()
        )

        self.booking_repository = (
            booking_repository or BookingRepository()
        )
        self.backend_client = backend_client
        self.guest_identity_service = (
            guest_identity_service or GuestIdentityService()
        )
        self.sensitive_data_guard = SensitiveDataGuard()

    @staticmethod
    def _normalize_short_text(text: str) -> str:
        cleaned = (text or "").strip().lower()
        cleaned = cleaned.translate(str.maketrans({
            "أ": "ا",
            "إ": "ا",
            "آ": "ا",
            "ة": "ه",
            "ى": "ي",
            "؟": "",
            "?": "",
            "!": "",
            ".": "",
            "،": "",
            ",": "",
        }))
        return " ".join(cleaned.split())

    @classmethod
    def _is_pure_greeting(cls, text: str) -> bool:
        norm = cls._normalize_short_text(text)
        return norm in {
            "ازيك", "ازيكم", "عامل ايه", "عامله ايه", "اخبارك",
            "اهلا", "اهلا بيك", "اهلين", "مرحبا", "هاي", "هالو", "الو",
            "السلام عليكم", "سلام عليكم", "سلام",
            "صباح الخير", "مساء الخير",
            "hi", "hello", "hey", "hii", "good morning", "good evening",
            "salam", "ahlan", "ezayak", "ezayek",
        }

    @classmethod
    def _is_pure_acknowledgment(cls, text: str) -> bool:
        norm = cls._normalize_short_text(text)
        return norm in {
            "اه", "ايوا", "ايوة", "تمام", "ماشي", "اوك", "اوكي", "طيب", "حلو",
            "جميل", "ممتاز", "شكرا", "متشكر", "تسلم", "يعطيك العافيه",
            "ok", "okay", "yes", "yeah", "yep", "cool", "great", "thanks", "thank you", "thx",
            "tamam", "mashy", "shokran", "aywa",
        }

    @classmethod
    def _is_pure_booking_trigger(cls, text: str) -> bool:
        norm = cls._normalize_short_text(text)
        return norm in {
            "احجز", "عايز احجز", "عايزه احجز", "كنت عايز احجز", "كنت عايزه احجز",
            "ممكن احجز", "احجزلي", "عايز اعمل حجز", "ابعت لينك الحجز", "لينك الحجز",
            "فورم الحجز", "اريد الحجز", "ابغى احجز",
            "i want to book", "want to book", "book", "book now", "book a room",
            "booking link", "booking form", "reserve", "3ayez a7gez", "3ayza a7gez",
        }

    @classmethod
    def _needs_room_catalog(cls, text: str) -> bool:
        norm = cls._normalize_short_text(text)
        keywords = (
            "سعر", "اسعار", "بكام", "كام", "تكلفه", "فلوس",
            "غرف", "غرفه", "اوض", "اوضه", "خيم", "خيمه", "شاليه", "دوم", "اقامه", "مبيت",
            "متاح", "متاحه", "متوفر", "متوفره", "فاضي", "فاضيه", "افيلابل", "محجوز", "محجوزه",
            "دلوقتي", "النهارده", "حاليا", "كله", "انواع", "نوع",
            "price", "prices", "rate", "rates", "cost", "room", "rooms", "tent", "tents",
            "dome", "chalet", "stay", "accommodation", "how much",
            "available", "availability", "vacant", "booked", "free", "now", "today",
        )
        return any(kw in norm for kw in keywords)

    def _format_rooms_catalog(
        self,
        hotel_slug: str,
        live_rooms: list[dict] | None = None,
    ) -> str:
        rooms = live_rooms
        if rooms is None:
            if not self.backend_client or not hasattr(self.backend_client, "get_hotel_rooms"):
                return "(none)"
            rooms = self.backend_client.get_hotel_rooms(hotel_slug)
        if not rooms:
            return "(none)"
        # Use Cairo time (UTC+2) so "today" aligns with the hotel's local date
        from datetime import timedelta, timezone
        today_str = datetime.now(timezone(timedelta(hours=2))).date().isoformat()
        lines: list[str] = [f"TODAY'S DATE (Egypt time): {today_str}"]
        for r in rooms:
            name = r.get("name") or "Room"
            price = r.get("price")
            cap = r.get("capacity")
            desc = (r.get("description") or "").strip()
            raw_status = str(r.get("status") or "available").strip().lower()
            is_available = raw_status == "available"
            status_tag = "STATUS: AVAILABLE TODAY" if is_available else f"STATUS: UNAVAILABLE TODAY ({raw_status})"
            booked_ranges = r.get("booked_ranges") or []
            ranges_str = ""
            if isinstance(booked_ranges, list) and booked_ranges:
                formatted_ranges = [
                    f"{rng.get('check_in')} to {rng.get('check_out')}"
                    for rng in booked_ranges
                    if isinstance(rng, dict) and rng.get("check_in") and rng.get("check_out")
                ]
                if formatted_ranges:
                    ranges_str = f" | BOOKED DATES: {', '.join(formatted_ranges)}"
            elif not is_available and r.get("check_in") and r.get("check_out"):
                ranges_str = f" | BOOKED DATES: {r.get('check_in')} to {r.get('check_out')}"
            price_str = f"{int(price) if float(price).is_integer() else price} EGP/night" if price is not None else "price on request"
            cap_str = f"up to {cap} guests" if cap else ""
            meta = ", ".join(p for p in (cap_str, price_str) if p)
            lines.append(f"- {name} ({meta}) | {status_tag}{ranges_str} — {desc}")
        return "\n".join(lines) if len(lines) > 1 else "(none)"
    @staticmethod
    def _format_recent_history(
        request: ChatRequest,
        state,
        max_messages: int = 6,
        max_chars: int = 240,
    ) -> str:
        raw_turns: list[tuple[str, str]] = []

        if getattr(request, "history", None):
            for item in request.history[-max_messages:]:
                content = (item.content or "").strip()
                if content:
                    label = "Assistant" if item.role == "assistant" else "Guest"
                    raw_turns.append((label, content[:max_chars]))
        else:
            stored = getattr(state, "recent_messages", None) or []
            for item in stored[-max_messages:]:
                content = str(item.get("content") or "").strip()
                if content:
                    label = "Assistant" if item.get("role") == "assistant" else "Guest"
                    raw_turns.append((label, content[:max_chars]))

        if not raw_turns:
            return "(none)"

        return "\n".join(f"{role}: {text}" for role, text in raw_turns)

    def _record_turn(
        self,
        conversation_id: int,
        user_message: str,
        assistant_response: str | None,
    ) -> None:
        state = self.conversation_manager.get_state(conversation_id)
        history = list(getattr(state, "recent_messages", None) or [])

        clean_user = (user_message or "").strip()
        if clean_user:
            history.append({"role": "user", "content": clean_user[:240]})

        clean_assistant = (assistant_response or "").strip()
        if clean_assistant:
            history.append({"role": "assistant", "content": clean_assistant[:240]})

        state.recent_messages = history[-8:]
        self.conversation_manager.save_state(conversation_id, state)

    def respond(
        self,
        request: ChatRequest,
        conversation_id: int,
    ) -> ChatResponse:
        sanitized_message = self.sensitive_data_guard.redact(request.message)
        response = self._respond_core(
            request=request,
            conversation_id=conversation_id,
        )
        if response.response is not None:
            self._record_turn(
                conversation_id=conversation_id,
                user_message=sanitized_message,
                assistant_response=response.response,
            )
        return response

    def _respond_core(
        self,
        request: ChatRequest,
        conversation_id: int,
    ) -> ChatResponse:

        # ==========================================
        # 1. Get current conversation state
        # ==========================================

        state = self.conversation_manager.get_state(
            conversation_id
        )

        # Capture sensitive identity values locally, then redact them from
        # the request before any LLM-facing code sees the message.
        sensitive_data = self.sensitive_data_guard.extract(request.message)
        request = request.model_copy(
            update={"message": self.sensitive_data_guard.redact(request.message)}
        )

        guest_match = self.guest_identity_service.identify(
            hotel_id=request.hotel_id,
            conversation_id=conversation_id,
            phone=request.phone,
            email=request.email,
        )
        state.returning_guest = guest_match.returning_guest

        detected_language = self._detect_language(request.message)
        if not self._is_language_neutral_message(request.message):
            self._conversation_languages[conversation_id] = detected_language

        # ==========================================
        # 2. Staff is currently handling the chat
        # Only manual staff takeover (STAFF_ACTIVE) pauses the AI.
        # During HANDOVER_PENDING, the AI stays active until staff manually takes over.
        # ==========================================

        if state.mode == ConversationMode.STAFF_ACTIVE:
            return ChatResponse(
                response=None,
                decision="handover",
                knowledge_id=None,
                sources=None,
                booking_request=state.booking_request,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # 3. Determine user intent
        #
        # IMPORTANT:
        # We must determine intent on every turn,
        # even when a booking is already active.
        #
        # Otherwise every message during a booking
        # would automatically be treated as booking data.
        # ==========================================

        active_booking = (
            state.booking_state is not None
            and state.booking_request is None
        )

        current_booking_data = (
            state.booking_state.data
            if active_booking
            else {}
        )
        next_booking_field = None

        active_room_inquiry = bool(
            getattr(state, "room_inquiry_data", {})
        )
        current_room_inquiry_data = (
            getattr(state, "room_inquiry_data", {})
            if active_room_inquiry
            else {}
        )
        room_inquiry_required_fields = [
            "accommodation_type",
            "check_in",
            "check_out",
            "guests",
            "number_of_rooms",
        ]
        next_room_inquiry_field = None

        if active_room_inquiry:
            for field in room_inquiry_required_fields:
                if not current_room_inquiry_data.get(field):
                    next_room_inquiry_field = field
                    break

        if active_booking and state.booking_state is not None:
            booking_config = self.hotel_config_service.get_booking_config(
                request.hotel_id
            )

            next_booking_field = self.booking_service.get_next_field(
                config=booking_config,
                state=state.booking_state,
            )
        

        recent_history_text = self._format_recent_history(request, state)
        booking_form_sent = bool(getattr(state, "booking_form_sent", False))
        settings = get_settings()
        booking_url_preview = (
            f"{settings.booking_form_base_url.rstrip('/')}/{request.hotel_id}"
            + (f"?conversation_id={conversation_id}" if conversation_id and conversation_id > 0 else "")
            if settings.booking_form_base_url
            else ""
        )

        # ==========================================
        # Fast zero-latency paths (0 OpenAI tokens, <5ms)
        # ==========================================
        if not active_booking and not active_room_inquiry:
            # 1. Standalone pure greeting
            if self._is_pure_greeting(request.message):
                state.clarification_attempts = 0
                state.reason = None
                self.conversation_manager.save_state(conversation_id, state)
                language = self._get_conversation_language(conversation_id, request.message)
                instant_greetings = {
                    "ar": "أهلاً بيك في كمب قصور العرب 😊 إزاي أقدر أساعدك النهاردة؟ تحب تسأل عن الغرف والأسعار، الموقع، ولا الأنشطة؟",
                    "fr": "Ahlan beek fi Qusoor El Arab Camp 😊 Ezay a2dar asa3dak el naharda? Te7eb tes2al 3an el rooms wel as3ar, el location, wala el activities?",
                    "en": "Welcome to Qusoor El Arab Camp! 😊 How can I help you today — rooms & rates, location, or activities?",
                }
                return ChatResponse(
                    response=instant_greetings[language],
                    decision="answer",
                    knowledge_id=None,
                    sources=None,
                    lead_score=state.lead_score,
                    returning_guest=state.returning_guest,
                )

            # 2. Standalone explicit booking request in form mode (first time)
            if (
                settings.booking_mode == "form"
                and not booking_form_sent
                and booking_url_preview
                and self._is_pure_booking_trigger(request.message)
            ):
                previous_signals = (
                    state.lead_score.signals
                    if state.lead_score is not None
                    else LeadSignals()
                )
                merged_signals = previous_signals.merge(
                    LeadSignals(booking_intent=True, booking_requested=True)
                )
                state.lead_score = self.lead_scorer.score(merged_signals)
                state.booking_form_sent = True
                state.clarification_attempts = 0
                state.reason = None
                self.conversation_manager.save_state(conversation_id, state)
                language = self._get_conversation_language(conversation_id, request.message)
                booking_msgs = {
                    "ar": (
                        "أكيد تحت أمرك! تقدر تملى فورم الحجز من اللينك ده بسهولة:\n\n"
                        f"{booking_url_preview}\n\n"
                        "ولو في أي خطوة مش واضحة أو حابب تعرف الأسعار والتفاصيل قبل الحجز قولي فوراً."
                    ),
                    "fr": (
                        "Akeed ta7t amrak! Te2dar temla booking form men el link da:\n\n"
                        f"{booking_url_preview}\n\n"
                        "W law fi ay step mesh wad7a aw 3ayez ta3raf el as3ar abl el 7agz 2olly."
                    ),
                    "en": (
                        "I'd be happy to help you book! Please fill out the quick reservation form here:\n\n"
                        f"{booking_url_preview}\n\n"
                        "Let me know if you need any help with the form or want details on rooms and rates first."
                    ),
                }
                return ChatResponse(
                    response=booking_msgs[language],
                    decision="booking",
                    knowledge_id=None,
                    sources=None,
                    booking_request=None,
                    lead_score=state.lead_score,
                    returning_guest=state.returning_guest,
                )

        # Build context-aware retrieval query ONLY for genuinely context-dependent follow-ups
        # (don't let a previous topic like "كله متاح دلوقتى" drown out a new topic like "ابعت لوكيشن"!)
        is_pure_ack = self._is_pure_acknowledgment(request.message)
        retrieval_query = request.message
        if len(request.message.strip()) < 25 and not is_pure_ack:
            from app.rag.retrieval import expand_query_for_retrieval
            has_own_topic = "\n" in expand_query_for_retrieval(request.message)
            if not has_own_topic:
                prev_guest_msgs = []
                if getattr(request, "history", None):
                    prev_guest_msgs = [
                        item.content.strip()
                        for item in request.history
                        if item.role != "assistant" and (item.content or "").strip()
                    ]
                else:
                    prev_guest_msgs = [
                        str(item.get("content") or "").strip()
                        for item in (getattr(state, "recent_messages", None) or [])
                        if item.get("role") != "assistant" and str(item.get("content") or "").strip()
                    ]
                if prev_guest_msgs:
                    retrieval_query = f"{prev_guest_msgs[-1]} {request.message}"

        # Zero-miss full-KB prompt-cached mode for hotels with <= 80 entries (0ms retrieval,
        # 100% Arabic/English/slang recall, automatically prompt-cached by OpenAI!).
        # Falls back to top-8 RAG retrieval for large hotels (> 80 entries).
        pre_retrieved_results: list[dict] = []
        full_kb_mode = False
        effective_system_prompt = SYSTEM_PROMPT
        pre_context_text = "(see HOTEL KNOWLEDGE BASE in instructions above)"

        if not active_booking and not active_room_inquiry and not is_pure_ack:
            full_kb_bundle = (
                self.retriever.get_full_fast_documents(request.hotel_id, max_entries=80)
                if hasattr(self.retriever, "get_full_fast_documents")
                else None
            )
            if full_kb_bundle is not None:
                all_docs, compact_kb_text = full_kb_bundle
                pre_retrieved_results = all_docs
                full_kb_mode = True
                effective_system_prompt = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"HOTEL KNOWLEDGE BASE (format `[ID] Question => Answer` — ONLY source of truth for hotel facts):\n"
                    f"{compact_kb_text}"
                )
            else:
                try:
                    pre_retrieved_results = self.retriever.retrieve(
                        query=retrieval_query,
                        hotel_slug=request.hotel_id,
                        top_k=8,
                    )
                except Exception:
                    pre_retrieved_results = []
                pre_context_lines = [
                    f"[{r['knowledge_id']}] {r.get('question', '')} => {r.get('answer', '')}"
                    for r in pre_retrieved_results
                    if r.get("knowledge_id") is not None
                ]
                pre_context_text = "\n".join(pre_context_lines) if pre_context_lines else "(none)"
        else:
            pre_context_text = "(none)"

        rooms_context_text = "(none)"
        live_rooms_payload = getattr(request, "rooms", None)
        if not is_pure_ack and (
            self._needs_room_catalog(retrieval_query)
            or self._needs_room_catalog(recent_history_text)
        ):
            rooms_context_text = self._format_rooms_catalog(
                request.hotel_id,
                live_rooms=live_rooms_payload,
            )

        intent_prompt = f"""RECENT CONVERSATION (oldest -> newest):
{recent_history_text}

LATEST GUEST MESSAGE:
{request.message}

STATE:
- active_booking={active_booking}, data={current_booking_data}, next_field={next_booking_field}
- active_room_inquiry={active_room_inquiry}, data={current_room_inquiry_data}, next_field={next_room_inquiry_field}
- booking_mode={settings.booking_mode}, booking_form_already_sent={booking_form_sent}

HOTEL ROOMS & LIVE AVAILABILITY (real-time from database — ALWAYS respect STATUS):
{rooms_context_text}

RETRIEVED HOTEL KNOWLEDGE (verified hotel facts):
{pre_context_text}

Choose ONE decision for the LATEST guest message:
- "answer": Guest asks about the hotel (live room availability for today OR specific dates like "من 17 لـ 19 ديسمبر", location/map, prices/rates, rooms/tents, food/menu, activities, day use, check-in/out, payment, policies, contact, etc.) AND either RETRIEVED HOTEL KNOWLEDGE or HOTEL ROOMS & LIVE AVAILABILITY answers it.
  * IMPORTANT FOR AVAILABILITY: Always check `TODAY'S DATE`, each room's `STATUS: AVAILABLE TODAY` vs `STATUS: UNAVAILABLE TODAY`, AND its `BOOKED DATES`!
    - If asked "كله متاح دلوقتي؟", clearly say NOT all rooms are available if any room is `UNAVAILABLE TODAY`, list what's available today with prices, and explicitly name what's booked today (and upcoming booked dates if helpful).
    - If asked about specific future dates (e.g. "من 17 لـ 19 ديسمبر"), check if those dates overlap any room's `BOOKED DATES` and answer DIRECTLY which rooms are booked vs free on those exact dates!
  * Combine all relevant facts cleanly (e.g., always include the Google Maps link when asked for location/map). Set `knowledge_id` to the primary matching integer `[ID=...]` (or `null` if answered from HOTEL ROOMS & LIVE AVAILABILITY) and write a warm, concise, natural `response` in the guest's language/dialect.
- "booking": Guest explicitly wants to start/submit a reservation now (and is NOT confused/stuck with the form), OR is answering `next_field` of an active booking.
- "booking_help": Guest says they don't understand/can't fill out the booking form, needs help with booking steps, OR `booking_form_already_sent=True` and they still ask for help with the form.
- "room_inquiry": ONLY when `HOTEL ROOMS & LIVE AVAILABILITY` is `(none)` and `active_room_inquiry=True`. Whenever `HOTEL ROOMS & LIVE AVAILABILITY` has rooms, ALWAYS answer room/date/availability questions with "answer" directly!
- "greeting": Greetings, thanks, acknowledgments ("اه", "تمام", "ماشي", "اوك", "حلو", "شكرا"), introductions, or light social chat. Reply warmly in context of RECENT CONVERSATION!
- "out_of_scope": Clear request unrelated to the hotel.
- "handover": ONLY when guest explicitly asks for a human/staff/receptionist, OR asks a specific hotel fact NOT supported by RETRIEVED HOTEL KNOWLEDGE or HOTEL ROOMS & LIVE AVAILABILITY above.
- "unclear": Truly ambiguous even with RECENT CONVERSATION.

RESPONSE RULES:
- For "answer": use ONLY RETRIEVED HOTEL KNOWLEDGE and HOTEL ROOMS & LIVE AVAILABILITY, preserving exact statuses, links, numbers, times, and prices.
- For "greeting", "out_of_scope", "booking_help", or "unclear": fill `response` directly in the guest's exact language/dialect (Egyptian Arabic / Franco / English), `knowledge_id=null`.
- For "booking_help": address RECENT CONVERSATION — NEVER repeat a link-only canned reply or re-list fields you already listed.
  * If fields not yet explained: briefly list (نوع الغرفة، تاريخ الوصول والمغادرة، عدد الغرف والأشخاص، الاسم والموبايل والإيميل، طريقة الدفع، ورقم/صورة البطاقة), ask which step is unclear, and offer staff help. Only include ({booking_url_preview}) if `booking_form_already_sent=False`.
  * If fields already explained: move forward practically from Step 1 (ask room type & dates, or what exact issue they see on screen) and remind them staff help is available anytime.
- For "booking", "room_inquiry", "handover": leave `response=null`, `knowledge_id=null`.
- Set `lead_signals` from the LATEST guest message only."""

        decision = self.llm_client.decide(
            system_prompt=effective_system_prompt,
            user_prompt=intent_prompt,
        )
        # ==========================================
        # Context-aware booking continuation
        # ==========================================

        if active_booking and next_booking_field:
            booking_continuation_fields = {
                "check_in",
                "check_out",
                "guests",
                "accommodation_type",
                "number_of_rooms",
                "payment",
                "id_card",
            }

            if (
                next_booking_field in booking_continuation_fields
                and request.message.strip()
                and decision.decision == "unclear"
            ):
                decision.decision = "booking"



        # ==========================================
        # Context-aware room inquiry continuation
        # ==========================================

        active_room_inquiry = bool(
            getattr(state, "room_inquiry_data", {})
        )

        current_room_inquiry_data = (
            getattr(state, "room_inquiry_data", {})
            if active_room_inquiry
            else {}
        )

        room_inquiry_required_fields = [
            "accommodation_type",
            "check_in",
            "check_out",
            "guests",
            "number_of_rooms",
        ]

        next_room_inquiry_field = None

        if active_room_inquiry:
            for field in room_inquiry_required_fields:
                if not current_room_inquiry_data.get(field):
                    next_room_inquiry_field = field
                    break

        if (
            active_room_inquiry
            and next_room_inquiry_field
            and request.message.strip()
            and decision.decision in {"unclear", "booking"}
        ):
            decision.decision = "room_inquiry"

        # ==========================================
        # Deterministic room inquiry detection
        # ==========================================

        message_lower = request.message.lower()

        explicit_booking_words = [
            "احجز",
            "حجز",
            "احجزلي",
            "عايز احجز",
            "عايزة احجز",
            "book",
            "booking",
            "reserve",
            "reservation",
        ]

        room_inquiry_words = [
            "غرفة",
            "اوضة",
            "أوضة",
            "room",
            "double",
            "دوبل",
            "single",
            "سنجل",
            "triple",
            "تريبل",
            "خيمة",
            "tent",
        ]

        has_explicit_booking_request = any(
            word in message_lower
            for word in explicit_booking_words
        )

        has_room_type = any(
            word in message_lower
            for word in room_inquiry_words
        )

        has_date = any(
            month in message_lower
            for month in [
                "يناير",
                "فبراير",
                "مارس",
                "أبريل",
                "ابريل",
                "مايو",
                "يونيو",
                "يوليو",
                "أغسطس",
                "اغسطس",
                "سبتمبر",
                "أكتوبر",
                "اكتوبر",
                "نوفمبر",
                "ديسمبر",
                "january",
                "february",
                "march",
                "april",
                "may",
                "june",
                "july",
                "august",
                "september",
                "october",
                "november",
                "december",
            ]
        )

        has_guest_count = any(
            word in message_lower
            for word in [
                "شخص",
                "اشخاص",
                "أشخاص",
                "ضيف",
                "ضيوف",
                "guest",
                "guests",
            ]
        )

        if (
            decision.decision == "booking"
            and has_room_type
            and has_date
            and has_guest_count
            and not has_explicit_booking_request
        ):
            decision.decision = "room_inquiry"
        if decision.decision == "room_inquiry":
            decision.lead_signals.room_intent = True
            decision.lead_signals.booking_intent = False
            decision.lead_signals.booking_requested = False

        if decision.decision == "booking":
            decision.lead_signals.booking_intent = True
            decision.lead_signals.booking_requested = True

        # ==========================================
        # 4. Update lead score
        # ==========================================

        previous_signals = (
            state.lead_score.signals
            if state.lead_score is not None
            else LeadSignals()
        )

        merged_signals = previous_signals.merge(
            decision.lead_signals
        )

        state.lead_score = self.lead_scorer.score(
            merged_signals
        )

        self.conversation_manager.save_state(
            conversation_id,
            state,
        )

        # ==========================================
        # 5. Explicit human request
        # ==========================================

        if decision.decision == "handover":
            state = self.handover_service.create_handover(
                state=state,
                reason=HandoverReason.USER_REQUESTED_HUMAN,
                guest_question=request.message,
            )

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return ChatResponse(
                response=self._handover_message(
                    request.message
                ),
                decision="handover",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # 6. Greeting
        # ==========================================

        if decision.decision == "greeting":
            state.clarification_attempts = 0
            state.reason = None

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return ChatResponse(
                response=decision.response or self._greeting_message(
                    request.message
                ),
                decision="answer",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # 7. Out of scope
        # ==========================================

        if decision.decision == "out_of_scope":
            state.clarification_attempts = 0
            state.reason = None

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return ChatResponse(
                response=decision.response or self._out_of_scope_message(
                    request.message
                ),
                decision="answer",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # 7b. Contextual booking / form help (1 LLM call, no robotic repetition)
        # ==========================================

        if decision.decision == "booking_help":
            state.clarification_attempts = 0
            state.reason = None
            if booking_url_preview and booking_url_preview in (decision.response or ""):
                state.booking_form_sent = True

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            language = self._get_conversation_language(
                conversation_id,
                request.message,
            )
            fallback_help = {
                "ar": (
                    "أكيد أقدر أساعدك خطوة بخطوة! فورم الحجز بيطلب بس: "
                    "نوع الغرفة، تاريخ الوصول والمغادرة، عدد الغرف والأشخاص، "
                    "اسمك ورقم موبايلك وإيميلك، وطريقة الدفع ورقم/صورة البطاقة. "
                    "قولي إيه الجزء اللي واقف معاك وأنا أوضحهولك، أو لو تفضل أوصلك بحد من فريق الفندق يساعدك فورًا."
                ),
                "fr": (
                    "Akeed a2dar asa3dak step by step! El form byetlob bas: "
                    "no3 el room, check-in w check-out, 3adad el rooms wel guests, "
                    "esmak w mobile w email, payment method w ID. "
                    "2olly eh el goz2 elly wa2ef ma3ak, aw law te7eb awasalak b 7ad mn el hotel team."
                ),
                "en": (
                    "I'd be happy to walk you through it! The booking form just asks for: "
                    "room type, check-in and check-out dates, number of rooms and guests, "
                    "your name, phone, email, payment method, and ID number/photo. "
                    "Let me know which part is unclear, or tell me if you'd like me to connect you with our hotel team."
                ),
            }

            return ChatResponse(
                response=decision.response or fallback_help[language],
                decision="answer",
                knowledge_id=None,
                sources=None,
                booking_request=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # 8. Unclear intent
        # ==========================================

        if decision.decision == "unclear":
            if self.clarification_service.should_clarify(state):
                state = self.clarification_service.record_attempt(
                    state
                )

                attempt = state.clarification_attempts

                clarification_message = (
                    decision.response
                    or self.clarification_service.get_clarification_message(
                        attempt=attempt,
                        message=request.message,
                    )
                )

                self.conversation_manager.save_state(
                    conversation_id,
                    state,
                )

                return ChatResponse(
                    response=clarification_message,
                    decision="clarification",
                    knowledge_id=None,
                    sources=None,
                    lead_score=state.lead_score,
                returning_guest=state.returning_guest,
                )

            state = self.handover_service.create_handover(
                state=state,
                reason=HandoverReason.CLARIFICATION_FAILED,
                guest_question=request.message,
            )

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return ChatResponse(
                response=self._handover_message(
                    request.message
                ),
                decision="handover",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # 9. Booking flow
        #
        # This handles both:
        # - starting a new booking
        # - continuing an existing booking
        #
        # IMPORTANT:
        # Do not create a new BookingState when one
        # already exists, otherwise previous booking
        # data would be lost.
        # ==========================================

        if decision.decision == "booking":

            settings = get_settings()

            # Temporary booking form mode.
            # The existing chat-based booking flow remains untouched
            # and can be restored by setting BOOKING_MODE=chat.
            if settings.booking_mode == "form":
                booking_url = (
                    f"{settings.booking_form_base_url.rstrip('/')}"
                    f"/{request.hotel_id}"
                    + (f"?conversation_id={conversation_id}" if conversation_id and conversation_id > 0 else "")
                )

                language = self._get_conversation_language(
                    conversation_id,
                    request.message,
                )

                if state.booking_form_sent:
                    follow_up_messages = {
                        "en": (
                            "If you're having any trouble with the booking form, "
                            "tell me which field is unclear and I'll guide you step by step — "
                            "or let me know if you'd like a team member from the hotel to help you directly."
                        ),
                        "ar": (
                            "لو في أي حاجة مش واضحة في فورم الحجز، قولي إيه الخطوة اللي واقفة معاك "
                            "وهشرحهالك واحدة واحدة — أو قولي لو تحب أوصّلك بحد من فريق الفندق يساعدك مباشرة."
                        ),
                        "fr": (
                            "Law fi ay 7aga mesh wad7a fel booking form, 2olly eh el step elly wa2fa ma3ak "
                            "w hashra7halak wa7da wa7da — aw law te7eb awasalak b 7ad mn team el hotel."
                        ),
                    }
                    return ChatResponse(
                        response=decision.response or follow_up_messages[language],
                        decision="answer",
                        knowledge_id=None,
                        sources=None,
                        booking_request=None,
                        lead_score=state.lead_score,
                        returning_guest=state.returning_guest,
                    )

                state.booking_form_sent = True
                self.conversation_manager.save_state(
                    conversation_id,
                    state,
                )

                messages = {
                    "en": (
                        "Sure! Please fill out the booking form below "
                        "to submit your reservation request:\n\n"
                        f"{booking_url}"
                    ),
                    "ar": (
                        "تمام! ممكن تملأ فورم الحجز من اللينك ده "
                        "علشان تبعت طلب الحجز:\n\n"
                        f"{booking_url}"
                    ),
                    "fr": (
                        "Tamam! Emla el booking form men el link da "
                        "3ashan teb3at talab el 7agz:\n\n"
                        f"{booking_url}"
                    ),
                }

                return ChatResponse(
                    response=messages[language],
                    decision="booking",
                    knowledge_id=None,
                    sources=None,
                    booking_request=None,
                    lead_score=state.lead_score,
                    returning_guest=state.returning_guest,
                )

            # Existing chat-based booking flow.
            if state.booking_state is None:
                state.booking_state = BookingState(
                    hotel_id=request.hotel_id,
                    data=dict(getattr(state, "room_inquiry_data", {}) or {}),
                )
                # A booking started after a room inquiry can reuse the
                # information already collected, but the old inquiry should
                # no longer remain active as a separate flow.
                state.room_inquiry_data = {}

            if sensitive_data:
                state.booking_state.sensitive_data.update(sensitive_data)

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return self._handle_booking(
                request=request,
                conversation_id=conversation_id,
                state=state,
            )
        # ==========================================
        # 10. Room inquiry flow
        # ==========================================

        if decision.decision == "room_inquiry":
            state.clarification_attempts = 0
            return self._handle_room_inquiry(
                request=request,
                conversation_id=conversation_id,
                state=state,
            )

        # ==========================================
        # 10b. Single-call RAG answer fast path (saves a full 2nd OpenAI call!)
        # ==========================================

        if decision.decision == "answer":
            pre_retrieved_ids = {
                r.get("knowledge_id")
                for r in pre_retrieved_results
                if r.get("knowledge_id") is not None
            }
            valid_kb_answer = (
                decision.knowledge_id is not None
                and decision.knowledge_id in pre_retrieved_ids
            )
            valid_rooms_answer = (
                rooms_context_text != "(none)"
                and decision.knowledge_id is None
            )
            if decision.response and (valid_kb_answer or valid_rooms_answer):
                state.clarification_attempts = 0
                state.reason = None
                self.conversation_manager.save_state(conversation_id, state)
                source_docs = (
                    [r for r in pre_retrieved_results if r.get("knowledge_id") == decision.knowledge_id]
                    if full_kb_mode
                    else pre_retrieved_results
                )
                pre_sources = [
                    RetrievedSource(
                        knowledge_id=r["knowledge_id"],
                        score=float(r.get("score") or 1.0),
                        question=r.get("question"),
                        answer=r.get("answer"),
                        category=r.get("category"),
                        subcategory=r.get("subcategory"),
                        language=r.get("language"),
                    )
                    for r in source_docs
                ]
                return ChatResponse(
                    response=decision.response,
                    decision="answer",
                    knowledge_id=decision.knowledge_id if valid_kb_answer else None,
                    sources=pre_sources or None,
                    lead_score=state.lead_score,
                    returning_guest=state.returning_guest,
                )

        # ==========================================
        # 11. Retrieve relevant hotel knowledge (fallback path)
        # ==========================================

        results = pre_retrieved_results or self.retriever.retrieve(
            query=retrieval_query,
            hotel_slug=request.hotel_id,
            top_k=3,
        )

        # ==========================================
        # 11. Build RAG context
        # ==========================================

        context_parts = []

        for index, result in enumerate(results, start=1):
            context_parts.append(
                f"""
Knowledge {index}
Knowledge ID: {result["knowledge_id"]}
Question: {result["question"]}
Answer: {result["answer"]}
Category: {result["category"]}
RRF Score: {result["score"]:.4f}
"""
            )

        context = "\n".join(context_parts)

        user_prompt = f"""RECENT CONVERSATION (oldest -> newest):
{recent_history_text}

LATEST GUEST MESSAGE:
{request.message}

RETRIEVED HOTEL KNOWLEDGE (ONLY source of truth for hotel-specific facts):
{context or "(no relevant entries found)"}

DECISION RULES:
1. If RETRIEVED HOTEL KNOWLEDGE clearly answers the guest's question:
   - decision = "answer"
   - knowledge_id = the exact integer `Knowledge ID` of the supporting entry
   - response = concise, natural reply in the guest's language/dialect preserving exact numbers/times/prices.
2. If RETRIEVED HOTEL KNOWLEDGE does NOT contain enough info for a hotel-specific fact:
   - DO NOT guess or invent.
   - decision = "handover", knowledge_id = null, response = null.
3. Never mention RAG, embeddings, knowledge base, or internal rules."""

        # ==========================================
        # 12. Ask LLM for RAG answer
        # ==========================================

        decision = self.llm_client.decide(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # ==========================================
        # 13. Validate the LLM's RAG answer
        # ==========================================
        retrieved_ids = {
            result.get("knowledge_id")
            for result in results
            if result.get("knowledge_id") is not None
        }

        # Normalize RAG responses where the LLM returns "hotel_question" with a valid answer & knowledge_id
        if (
            decision.decision == "hotel_question"
            and decision.response
            and decision.knowledge_id in retrieved_ids
        ):
            decision.decision = "answer"

        if decision.decision == "answer":
            selected_id = decision.knowledge_id
            if (
                not decision.response
                or selected_id is None
                or selected_id not in retrieved_ids
            ):
                state = self.handover_service.create_handover(
                    state=state,
                    reason=HandoverReason.KNOWLEDGE_NOT_FOUND,
                    guest_question=request.message,
                )
                self.conversation_manager.save_state(
                    conversation_id,
                    state,
                )
                return ChatResponse(
                    response=self._handover_message(request.message),
                    decision="handover",
                    knowledge_id=None,
                    sources=None,
                    lead_score=state.lead_score,
                    returning_guest=state.returning_guest,
                )

        # ==========================================
        # 14. Convert retrieved results to schemas
        # ==========================================

        sources = [
            RetrievedSource(
                knowledge_id=result["knowledge_id"],
                score=result["score"],
                question=result["question"],
                answer=result["answer"],
                category=result["category"],
                subcategory=result["subcategory"],
                language=result["language"],
            )
            for result in results
        ]

        # ==========================================
        # 14. LLM successfully answered
        # ==========================================

        if decision.decision == "answer":
            state.clarification_attempts = 0
            state.reason = None

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return ChatResponse(
                response=decision.response,
                decision="answer",
                knowledge_id=decision.knowledge_id,
                sources=sources,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # 15. LLM could not answer
        # ==========================================

        if self.clarification_service.should_clarify(state):

            state = self.clarification_service.record_attempt(
                state
            )

            attempt = state.clarification_attempts

            clarification_message = (
                self.clarification_service
                .get_clarification_message(
                    attempt=attempt,
                    message=request.message,
                )
            )

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return ChatResponse(
                response=clarification_message,
                decision="clarification",
                knowledge_id=None,
                sources=sources,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        state = self.handover_service.create_handover(
            state=state,
            reason=HandoverReason.CLARIFICATION_FAILED,
            guest_question=request.message,
        )

        self.conversation_manager.save_state(
            conversation_id,
            state,
        )

        return ChatResponse(
            response=self._handover_message(
                request.message
            ),
            decision="handover",
            knowledge_id=None,
            sources=sources,
            lead_score=state.lead_score,
        )

    def _normalize_accommodation_type(self, value: str) -> str:
        value = value.strip().lower()

        mapping = {
            "دوبل": "double",
            "دبل": "double",
            "double": "double",

            "سنجل": "single",
            "سنجل": "single",
            "single": "single",

            "تريبل": "triple",
            "تربل": "triple",
            "triple": "triple",

            "خيمة": "tent",
            "tent": "tent",
        }

        return mapping.get(value, value)


    def _normalize_room_inquiry_date(self, value: str) -> str:
        value = value.strip()

        # Standard ISO and English date formats (with year)
        for fmt in (
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%d %B %Y",
            "%d %b %Y",
            "%B %d %Y",
            "%B %d, %Y",
            "%b %d %Y",
            "%b %d, %Y",
            "%d/%m/%Y",
            "%d-%m-%Y",
        ):
            try:
                parsed = datetime.strptime(value, fmt)
                return parsed.strftime("%Y-%m-%d")
            except ValueError:
                pass

        # English date formats without year (default to current or next year)
        for fmt in ("%d %B", "%d %b", "%B %d", "%b %d"):
            try:
                parsed = datetime.strptime(value, fmt)
                today = date.today()
                candidate = date(today.year, parsed.month, parsed.day)
                if candidate < today:
                    candidate = date(today.year + 1, parsed.month, parsed.day)
                return candidate.strftime("%Y-%m-%d")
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

        for month_name, month_number in arabic_months.items():
            if month_name in value:
                day_part = value.replace(
                    month_name,
                    "",
                ).strip()

                parts = day_part.split()

                # Example: 15 سبتمبر 2026
                if len(parts) == 2:
                    day = int(parts[0])
                    year = int(parts[1])

                    return date(
                        year,
                        month_number,
                        day,
                    ).strftime("%Y-%m-%d")

                # Example: 15 سبتمبر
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

    def _handle_room_inquiry(
        self,
        request: ChatRequest,
        conversation_id: int,
        state,
    ) -> ChatResponse:

        current_data = getattr(
            state,
            "room_inquiry_data",
            {}
        ) or {}

        missing_fields_before_extraction = [
            field
            for field in [
                "accommodation_type",
                "check_in",
                "check_out",
                "guests",
            ]
            if not current_data.get(field)
        ]

        expected_next_field = (
            missing_fields_before_extraction[0]
            if missing_fields_before_extraction
            else None
        )

        extracted = self.room_inquiry_extractor.extract(
            message=request.message,
            current_data=current_data,
        )

        if (
            expected_next_field == "check_out"
            and request.message.strip()
        ):
            extracted["check_out"] = request.message.strip()
            extracted.pop("check_in", None)

        print("ROOM INQUIRY EXTRACTED:", extracted)
        current_data.update(extracted)



        # Normalize accommodation type returned by the extractor
        accommodation_type_mapping = {
            "دوبل": "double",
            "دبل": "double",
            "مزدوج": "double",
            "double": "double",

            "سنجل": "single",
            "سينجل": "single",
            "مفرد": "single",
            "single": "single",

            "تريبل": "triple",
            "تربل": "triple",
            "ثلاثي": "triple",
            "ثلاثية": "triple",
            "triple": "triple",

            "خيمة": "tent",
            "tent": "tent",
        }

        if extracted.get("accommodation_type"):
            extracted["accommodation_type"] = accommodation_type_mapping.get(
                extracted["accommodation_type"].strip().lower(),
                extracted["accommodation_type"].strip().lower(),
            )

        current_data.update(extracted)
        # Required information for checking availability/prices.
        required_fields = [
            "accommodation_type",
            "check_in",
            "check_out",
            "guests",
            "number_of_rooms",
        ]

        missing_fields = [
            field
            for field in required_fields
            if not current_data.get(field)
        ]

        state.room_inquiry_data = current_data

        self.conversation_manager.save_state(
            conversation_id,
            state,
        )

        if missing_fields:
            language = self._conversation_languages.get(
                conversation_id,
            ) or self._detect_language(request.message)


            next_field = missing_fields[0]

            messages = {
                "en": {
                    "check_in": "What is your check-in date?",
                    "check_out": "What is your check-out date?",
                    "guests": "How many guests will be staying?",
                    "number_of_rooms": "How many rooms do you need?",
                    "accommodation_type": "What type of room would you like?",
                },
                "ar": {
                    "check_in": "ممكن أعرف تاريخ الوصول؟",
                    "check_out": "ممكن أعرف تاريخ المغادرة؟",
                    "guests": "ممكن أعرف عدد الأشخاص؟",
                    "number_of_rooms": "ممكن أعرف محتاج كام غرفة؟",
                    "accommodation_type": "ممكن أعرف نوع الغرفة اللي حضرتك عايزها؟",
                },
                "fr": {
                    "check_in": "What is your check-in date?",
                    "check_out": "What is your check-out date?",
                    "guests": "How many guests will be staying?",
                    "number_of_rooms": "How many rooms do you need?",
                    "accommodation_type": "What type of room would you like?",
                },
            }

            response = messages.get(
                language,
                messages["en"],
            ).get(
                next_field,
                "Could you provide the missing information?",
            )

            return ChatResponse(
                response=response,
                decision="answer",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # Check availability and pricing
        # ==========================================

        number_of_rooms = current_data.get(
            "number_of_rooms"
        ) or "1"

        print("ROOM INQUIRY DATA BEFORE API:", current_data)
        print("ROOM INQUIRY NUMBER OF ROOMS:", number_of_rooms)

        try:
            check_in = self._normalize_room_inquiry_date(
                current_data["check_in"]
            )

            check_out = self._normalize_room_inquiry_date(
                current_data["check_out"]
            )
            print("NORMALIZED CHECK IN:", check_in)
            print("NORMALIZED CHECK OUT:", check_out)

            availability_request = AvailabilityRequest(
                hotel_id=request.hotel_id,
                accommodation_type=current_data["accommodation_type"],
                check_in=check_in,
                check_out=check_out,
                guests=int(current_data["guests"]),
                number_of_rooms=int(number_of_rooms),
            )
            print("AVAILABILITY REQUEST:", availability_request)

            if self.backend_client is None:
                raise RuntimeError(
                    "Backend client is not configured."
                )

            availability = self.backend_client.check_availability(
                availability_request
            )
            print("AVAILABILITY RESPONSE:", availability)

        except ValueError as e:
            print(f"Error occurred while checking availability: {e}")
            language = self._get_conversation_language(
                conversation_id,
                request.message,
            )

            messages = {
                "en": (
                    "I couldn't understand the dates correctly. "
                    "Could you provide the check-in and check-out dates?"
                ),
                "ar": (
                    "مش قادر أفهم التواريخ بشكل صحيح. "
                    "ممكن تبعتلي تاريخ الوصول والمغادرة؟"
                ),
                "fr": (
                    "I couldn't understand the dates correctly. "
                    "Could you provide the check-in and check-out dates?"
                ),
            }

            return ChatResponse(
                response=messages.get(
                    language,
                    messages["en"],
                ),
                decision="answer",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
            )

        except requests.RequestException:
            language = self._get_conversation_language(
                conversation_id,
                request.message,
            )

            messages = {
                "en": (
                    "I'm unable to check availability right now. "
                    "Please try again in a moment."
                ),
                "ar": (
                    "مش قادر أتحقق من التوافر والأسعار دلوقتي. "
                    "ممكن تجرب تاني بعد شوية؟"
                ),
                "fr": (
                    "I'm unable to check availability right now. "
                    "Please try again in a moment."
                ),
            }

            return ChatResponse(
                response=messages.get(
                    language,
                    messages["en"],
                ),
                decision="answer",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
            )

        # ==========================================
        # Let the LLM generate the final response
        # ==========================================

        language = self._get_conversation_language(
            conversation_id,
            request.message,
        )

        availability_data = availability.model_dump()

        system_prompt = """
    You are the AI assistant of Qusour El Arab Hotel.

    You are answering a guest who asked about room availability
    and/or pricing.

    The availability result below comes directly from the hotel's
    availability system and is the ONLY source of truth for
    availability and pricing.

    Rules:
    - Use ONLY the information provided in the availability result.
    - Never invent or assume availability.
    - Never invent or change prices.
    - Never change or recalculate numbers.
    - Never invent dates, room types, guests, or room counts.
    - Never claim that a booking has been made or confirmed.
    - If available, clearly explain the room availability and pricing.
    - If unavailable, clearly explain the provided reason.
    - If fewer rooms are available than requested, clearly mention
    how many rooms are currently available.
    - Answer in the same language and style as the guest.
    - Be natural, friendly, professional, and concise.
    - Do not mention APIs, backend systems, JSON, prompts,
    or internal processing.
    """

        user_prompt = f"""
    GUEST MESSAGE:
    {request.message}

    RESPONSE LANGUAGE:
    {language}

    AVAILABILITY RESULT:
    {availability_data}

    Generate a short, natural reply to the guest.

    Do not use JSON.
    Do not use escaped characters such as \\n.
    Do not mention booking or reservation.
    Do not add greetings like "Dear Guest" or sign-offs like "Best regards".

    If the room is available, mention:
    - room type
    - dates
    - number of guests
    - price per night
    - total price

    If the room is unavailable, explain the reason from the availability result.

    If only fewer rooms are available than requested, clearly state
    the number currently available.

    Keep the response concise and conversational.
    """

        response = self.llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        return ChatResponse(
            response=response,
            decision="answer",
            knowledge_id=None,
            sources=None,
            lead_score=state.lead_score,
            returning_guest=state.returning_guest,
        )
    # ==========================================
    # Booking
    # ==========================================

    def _handle_booking(
        self,
        request: ChatRequest,
        conversation_id: int,
        state,
    ) -> ChatResponse:

        # ==========================================
        # Get hotel booking configuration
        # ==========================================

        config = self.hotel_config_service.get_booking_config(
            request.hotel_id
        )

        # ==========================================
        # Prepare fields for extraction
        # ==========================================

        fields = [
            {
                "name": field.name,
                "description": field.description or "",
            }
            for field in config.fields
        ]

        # ==========================================
        # Extract booking information
        # ==========================================

        next_field_before_update = self.booking_service.get_next_field(
            config=config,
            state=state.booking_state,
        )

        extracted = self.booking_extractor.extract(
            message=request.message,
            fields=fields,
            current_data=state.booking_state.data,
        )

        # Resolve explicit dates deterministically after the LLM extraction.
        # The LLM must not reinterpret date numbers as guests or invent/change
        # dates from previous turns.
        date_values = self._extract_date_values(request.message)

        if len(date_values) == 2:
            extracted["check_in"] = date_values[0]
            extracted["check_out"] = date_values[1]

            # Keep previously confirmed guest count unless the current
            # message explicitly provides a new guest count.
            if (
                state.booking_state.data.get("guests")
                and self._extract_guest_count(request.message) is None
            ):
                 extracted.pop("guests", None)

        elif len(date_values) == 1 and next_field_before_update in {
            "check_in",
            "check_out",
        }:
            date_value = date_values[0]
            extracted.pop("check_in", None)
            extracted.pop("check_out", None)
            extracted[next_field_before_update] = date_value

            # If the guest is correcting an invalid check-in, discard any
            # stale checkout that the LLM may have inferred from an earlier
            # turn. The checkout must be asked for again.
            if next_field_before_update == "check_in":
                state.booking_state.data.pop("check_out", None)

        # A short numeric answer such as "2" or "two" is common when
        # the bot has just asked for the number of rooms or guests.
        # Use the booking sequence to resolve that answer deterministically
        # instead of requiring the guest to repeat the field name.
        if next_field_before_update in {"number_of_rooms", "guests"}:
            numeric_value = self._standalone_number(request.message)
            if numeric_value is not None and not extracted.get(next_field_before_update):
                extracted[next_field_before_update] = numeric_value

        # ==========================================
        # Preserve yearless dates when the extractor
        # does not return them.
        #
        # BookingService will then detect the missing
        # year through get_invalid_fields().
        # ==========================================

        if self._contains_yearless_date(request.message):

            if (
                not extracted.get("check_in")
                and not state.booking_state.data.get("check_in")
            ):
                extracted["check_in"] = request.message

            elif (
                not extracted.get("check_out")
                and not state.booking_state.data.get("check_out")
            ):
                extracted["check_out"] = request.message

        # Resolve common short booking values deterministically.
        # This prevents simple Arabic variants/typos from becoming
        # unclear when the current booking step is obvious.
        # Accommodation type should be understood wherever the guest
        # mentions it, not only when the bot has just asked for it.
        # This lets natural messages such as "عايز غرفة سينجل ل فرد واحد"
        # fill the type immediately instead of forcing an exact reply.
        accommodation_type = self._normalize_accommodation_type(
            request.message
        )
        if accommodation_type is not None:
            extracted["accommodation_type"] = accommodation_type

        if next_field_before_update in {"number_of_rooms", "guests", "accommodation_type"}:
            guest_count = self._extract_guest_count(request.message)
            if guest_count is not None:
                extracted["guests"] = guest_count

        if "payment" in extracted:
            payment_method = self._normalize_payment_method(
                str(extracted["payment"])
            )
            if payment_method is not None:
                extracted["payment"] = payment_method

        if next_field_before_update == "payment":
            payment_method = self._normalize_payment_method(
                request.message
            )
            if payment_method is not None:
                extracted["payment"] = payment_method
            else:
                language = self._get_conversation_language(
                    conversation_id,
                    request.message,
                )

                invalid_payment_messages = {
                    "en": (
                        "This payment method is not available. "
                        "The available methods are InstaPay or Bank Transfer."
                    ),
                    "ar": (
                        "طريقة الدفع دي غير متاحة. "
                        "المتاح حاليًا إنستا باي أو التحويل البنكي."
                    ),
                    "fr": (
                        "El payment method da mesh available. "
                        "El available methods are InstaPay aw Bank Transfer."
                    ),
                }

                self.conversation_manager.save_state(
                    conversation_id,
                    state,
                )

                return ChatResponse(
                    response=invalid_payment_messages[language],
                    decision="booking",
                    knowledge_id=None,
                    sources=None,
                    lead_score=state.lead_score,
                returning_guest=state.returning_guest,
                )
        # ==========================================
        # Update booking state
        # ==========================================

        self.booking_service.add_data(
            state=state.booking_state,
            data=extracted,
        )

        # ==========================================
        # Update lead score from booking data
        #
        # Booking and Lead Scoring are connected.
        # Booking data provides additional lead signals.
        # ==========================================

        booking_signals = self._lead_signals_from_booking(
            state.booking_state,
        )

        previous_signals = (
            state.lead_score.signals
            if state.lead_score is not None
            else LeadSignals()
        )

        merged_signals = previous_signals.merge(
            booking_signals
        )

        state.lead_score = self.lead_scorer.score(
            merged_signals
        )

        # ==========================================
        # Validate date information
        # ==========================================

        invalid_fields = (
            self.booking_service.get_invalid_fields(
                state.booking_state
            )
        )

        if invalid_fields:
            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            language = self._get_conversation_language(
                conversation_id,
                request.message,
            )

            if self.booking_service.has_invalid_accommodation_type(
                state.booking_state
            ):
                response = self._invalid_accommodation_type_message(
                    language
                )
            elif self.booking_service.has_invalid_payment_method(
                state.booking_state
            ):
                response = self._invalid_payment_method_message(language)
            elif any(
                field in invalid_fields
                for field in ("guests", "number_of_rooms")
            ):
                response = self._invalid_count_message(language)
            elif self.booking_service.has_past_check_in(
                state.booking_state
            ):
                response = self._past_check_in_message(
                    language
                )
            elif self.booking_service.has_invalid_date_range(
                state.booking_state
            ):
                response = self._invalid_date_range_message(
                    language
                )
            else:
                response = self._missing_year_message(
                    language
                )

            return ChatResponse(
                response=response,
                decision="booking",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # Check completion
        # ==========================================

        if not self.booking_service.is_complete(
            config=config,
            state=state.booking_state,
        ):
            next_field = self.booking_service.get_next_field(
                config=config,
                state=state.booking_state,
            )

            next_field_description = next(
                (
                    field.description
                    for field in config.fields
                    if field.name == next_field
                ),
                next_field,
            )

            self.conversation_manager.save_state(
                conversation_id,
                state,
            )

            return ChatResponse(
                response=self._booking_question(
                    next_field=next_field,
                    description=next_field_description,
                    message=request.message,
                    language=self._get_conversation_language(
                        conversation_id,
                        request.message,
                    ),
                ),
                decision="booking",
                knowledge_id=None,
                sources=None,
                lead_score=state.lead_score,
                returning_guest=state.returning_guest,
            )

        # ==========================================
        # Create final booking request
        # ==========================================

        booking_request = self.booking_service.create_request(
            state=state.booking_state,
            conversation_id=conversation_id,
        )

        # The public booking object intentionally excludes sensitive identity
        # values. Only the Backend receives them, and only at the final
        # booking handoff. They never enter the ChatResponse or LLM prompts.
        backend_booking_request = booking_request.model_copy(deep=True)
        backend_booking_request.data.update(
            state.booking_state.sensitive_data
        )

        self.booking_repository.create(
            booking=booking_request,
        )

        if self.backend_client is not None:
            self.backend_client.create_booking(backend_booking_request)

        state.booking_state.sensitive_data.clear()

        state.booking_request = booking_request
        state.booking_state = None

        # Booking data is complete.
        # Keep the request in conversation state.
        # Staff delivery will be implemented separately.

        self.conversation_manager.save_state(
            conversation_id,
            state,
        )

        return ChatResponse(
            response=self._booking_completed_message(
                self._get_conversation_language(
                    conversation_id,
                    request.message,
                )
            ),
            decision="booking",
            knowledge_id=None,
            sources=None,
            booking_request=booking_request,
            lead_score=state.lead_score,
        )

    # ==========================================
    # Lead signals
    # ==========================================

    @staticmethod
    def _lead_signals_from_booking(
        booking_state: BookingState,
    ) -> LeadSignals:

        data = booking_state.data

        return LeadSignals(
            dates_provided=bool(
                data.get("check_in")
                and data.get("check_out")
            ),
            guest_count_provided=bool(
                data.get("guests")
            ),
            room_type_provided=bool(
                data.get("accommodation_type")
            ),
        )

    @staticmethod
    def _extract_date_text(message: str) -> str | None:
        """Extract one explicit date while preserving the guest's text."""
        import re

        text = " ".join(message.strip().split())
        if not text:
            return None

        # Numeric dates: 10/11/2026, 10-11-2026, 2026-11-10
        numeric_pattern = r"(?:\d{1,4}[/-]\d{1,2}[/-]\d{1,4})"

        months = (
            "january|february|march|april|may|june|july|august|"
            "september|october|november|december|jan|feb|mar|apr|"
            "jun|jul|aug|sep|sept|oct|nov|dec|"
            "يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|"
            "أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر"
        )
        word_date_pattern = (
            rf"(?:\d{{1,2}}\s+(?:{months})\s+\d{{4}}|"
            rf"(?:{months})\s+\d{{1,2}}\s+\d{{4}})"
        )

        matches = re.findall(
            rf"{numeric_pattern}|{word_date_pattern}",
            text,
            flags=re.IGNORECASE,
        )
        if len(matches) == 1:
            return matches[0]

        return None

    @staticmethod
    def _extract_date_values(message: str) -> list[str]:
        """Extract all explicit dates from a message, in the order written."""
        import re

        text = " ".join(message.strip().split())
        if not text:
            return []

        numeric_pattern = r"(?:\d{1,4}[/-]\d{1,2}[/-]\d{1,4})"
        months = (
            "january|february|march|april|may|june|july|august|"
            "september|october|november|december|jan|feb|mar|apr|"
            "jun|jul|aug|sep|sept|oct|nov|dec|"
            "يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|"
            "أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر"
        )
        word_date_pattern = (
            rf"(?:\d{{1,2}}\s+(?:{months})\s+\d{{4}}|"
            rf"(?:{months})\s+\d{{1,2}}\s+\d{{4}})"
        )

        return re.findall(
            rf"{numeric_pattern}|{word_date_pattern}",
            text,
            flags=re.IGNORECASE,
        )

    @staticmethod
    def _normalize_accommodation_type(message: str) -> str | None:
        import re

        # Normalize common Arabic spelling/spacing variations so the guest
        # can describe the room naturally instead of matching one exact phrase.
        text = message.strip().lower()
        text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
        text = re.sub(r"\s+", " ", text)

        single_patterns = (
            r"\bsingle\b", r"\bsingel\b", r"سنجل", r"سينجل", r"مفرد",
        )
        double_patterns = (
            r"\bdouble\b", r"دوبل", r"دبل", r"مزدوج",
        )
        triple_patterns = (
            r"\btriple\b", r"تريبل", r"ثلاثيه", r"ثلاثية", r"ثلاثي",
        )

        if any(re.search(pattern, text) for pattern in single_patterns):
            return "Single room"
        if any(re.search(pattern, text) for pattern in double_patterns):
            return "Double room"
        if any(re.search(pattern, text) for pattern in triple_patterns):
            return "Triple room"

        if "tent" in text or "خيمه" in text:
            if any(word in text for word in ("private", "خاص", "حمام")):
                return "Tent with private toilets"
            if any(word in text for word in ("bed", "beds", "سرير")):
                return "Tent with beds only"

        return None

    @staticmethod
    def _extract_guest_count(message: str) -> str | None:
        import re

        text = message.strip().lower()
        # Natural phrases such as: "لفرد واحد", "ل 2 اشخاص",
        # "for one person", "for 2 guests".
        match = re.search(
            r"(?:ل\s*|لعدد\s*|for\s+)(\d+)\s*(?:فرد|شخص|اشخاص|أشخاص|guest|guests|person|people)?",
            text,
        )
        if match:
            return match.group(1).translate(
                str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
            )

        words = {
            "واحد": "1", "واحدة": "1", "اتنين": "2", "اثنين": "2",
            "اثنان": "2", "تلاتة": "3", "ثلاثة": "3", "اربعة": "4",
            "أربعة": "4", "خمسة": "5", "ستة": "6", "سبعة": "7",
            "تمانية": "8", "ثمانية": "8", "تسعة": "9", "عشرة": "10",
            "one": "1", "two": "2", "three": "3", "four": "4",
            "five": "5", "six": "6", "seven": "7", "eight": "8",
            "nine": "9", "ten": "10",
        }
        match = re.search(
            r"(?:ل\s*(?:فرد|شخص)?\s*|for\s+)("
            + "|".join(map(re.escape, sorted(words, key=len, reverse=True)))
            + r")\b",
            text,
        )
        if match:
            return words[match.group(1)]

        return None

    @staticmethod
    def _normalize_payment_method(message: str) -> str | None:
        text = " ".join(message.strip().lower().split())

        if text in {
            "bank transfer",
            "banktransfer",
            "transfer",
            "تحويل بنكي",
            "تحويل بنكى",
            "تحويل",
        }:
            return "Bank Transfer"

    
        if text in {"instapay", "insta pay", "انستا باي", "إنستا باي", "انستاباي", "إنستاباي","انستا"}:
            return "InstaPay"

        return None

    @staticmethod
    def _standalone_number(message: str) -> str | None:
        import re

        value = message.strip().lower()
        value = value.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
        if re.fullmatch(r"\d+", value):
            return value

        number_words = {
            "zero": "0",
            "one": "1",
            "two": "2",
            "three": "3",
            "four": "4",
            "five": "5",
            "six": "6",
            "seven": "7",
            "eight": "8",
            "nine": "9",
            "ten": "10",
            "واحد": "1",
            "واحدة": "1",
            "اتنين": "2",
            "اثنين": "2",
            "اثنان": "2",
            "تلاتة": "3",
            "ثلاثة": "3",
            "اربعة": "4",
            "أربعة": "4",
            "خمسة": "5",
            "ستة": "6",
            "سبعة": "7",
            "تمانية": "8",
            "ثمانية": "8",
            "تسعة": "9",
            "عشرة": "10",
        }

        return number_words.get(value)

    # ==========================================
    # Date helpers
    # ==========================================

    @staticmethod
    def _contains_yearless_date(message: str) -> bool:
        """
        Detect simple date expressions such as:
        - 10 September
        - September 10
        - 10 Sep
        - Sep 10

        A 4-digit year means the date is not yearless.
        """

        import re

        if re.search(r"\b\d{4}\b", message):
            return False

        months = (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "jan",
            "feb",
            "mar",
            "apr",
            "jun",
            "jul",
            "aug",
            "sep",
            "sept",
            "oct",
            "nov",
            "dec",
            "يناير",
            "فبراير",
            "مارس",
            "أبريل",
            "ابريل",
            "مايو",
            "يونيو",
            "يوليو",
            "أغسطس",
            "اغسطس",
            "سبتمبر",
            "أكتوبر",
            "اكتوبر",
            "نوفمبر",
            "ديسمبر",
        )

        month_pattern = "|".join(months)

        return bool(
            re.search(
                rf"\b(?:\d{{1,2}}\s+(?:{month_pattern})|"
                rf"(?:{month_pattern})\s+\d{{1,2}})\b",
                message.lower(),
            )
        )

    # ==========================================
    # Language detection
    # ==========================================

    @staticmethod
    def _is_language_neutral_message(message: str) -> bool:
        """Return True for short messages that do not reveal a language."""
        import re

        value = message.strip()
        if not value:
            return True

        if re.fullmatch(r"[0-9٠-٩]+(?:[.,]?[0-9٠-٩]+)?", value):
            return True

        # Dates made only from digits/separators or a month/date expression
        # should keep the language already established by the conversation.
        if re.fullmatch(r"[0-9٠-٩/\-. ]+", value):
            return True

        # A date with an English month can still be part of an Arabic
        # conversation. Keep the established conversation language.
        months = (
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november",
            "december", "jan", "feb", "mar", "apr", "jun", "jul",
            "aug", "sep", "sept", "oct", "nov", "dec",
            "يناير", "فبراير", "مارس", "أبريل", "ابريل", "مايو",
            "يونيو", "يوليو", "أغسطس", "اغسطس", "سبتمبر", "أكتوبر",
            "اكتوبر", "نوفمبر", "ديسمبر",
        )
        month_pattern = "|".join(re.escape(month) for month in months)
        if re.search(
            rf"(?:\b\d{{1,2}}\s+(?:{month_pattern})\b|"
            rf"\b(?:{month_pattern})\s+\d{{1,2}}\b)",
            value.lower(),
        ):
            return True

        # Common booking values such as payment methods and room types are
        # not reliable language signals by themselves.
        if value.lower() in {
            "cash", "visa", "instapay", "single", "double", "triple",
            "tent", "single room", "double room", "triple room",
            "كاش", "كاتش", "فيزا", "انستا باي", "إنستا باي",
            "سنجل", "سينجل", "دوبل", "دبل", "تريبل", "خيمة",
        }:
            return True

        return False

    def _get_conversation_language(
        self,
        conversation_id: int,
        message: str,
    ) -> str:
        if self._is_language_neutral_message(message):
            return self._conversation_languages.get(
                conversation_id,
                "en",
            )

        language = self._detect_language(message)
        self._conversation_languages[conversation_id] = language
        return language

    @staticmethod
    def _detect_language(message: str) -> str:
        """
        Detect the response style from the user's latest message.

        Arabic-script messages -> Arabic.
        Franco-Arabic messages -> Franco Arabic.
        Otherwise -> English.
        """

        import re

        if re.search(r"[\u0600-\u06ff]", message):
            return "ar"

        lowered = message.lower()

        franco_markers = (
            "3ayz",
            "3ayza",
            "3ayez",
            "a7gez",
            "a3raf",
            "emta",
            "ezay",
            "fein",
            "bokra",
            "momken",
            "msh",
            "mesh",
            "3andy",
            "3and",
            "leh",
        )

        if any(
            re.search(
                rf"\b{re.escape(marker)}\b",
                lowered,
            )
            for marker in franco_markers
        ):
            return "fr"

        return "en"

    # ==========================================
    # Greeting message
    # ==========================================

    @classmethod
    def _greeting_message(cls, message: str) -> str:
        language = cls._detect_language(message)

        lowered = message.lower().strip()

        if language == "ar":
            if any(
                phrase in lowered
                for phrase in (
                    "ازيك",
                    "إزيك",
                    "عامل ايه",
                    "عامل إيه",
                )
            ):
                return "الحمد لله تمام 😊 أقدر أساعدك إزاي؟"

            if (
                "السلام عليكم" in message
                or "سلام عليكم" in message
            ):
                return (
                    "وعليكم السلام 😊 أهلاً وسهلاً! "
                    "أقدر أساعدك إزاي؟"
                )

            return "أهلاً وسهلاً 😊 أقدر أساعدك إزاي؟"

        if language == "fr":
            if any(
                phrase in lowered
                for phrase in (
                    "ezayak",
                    "ezayek",
                    "3amel eh",
                )
            ):
                return (
                    "Ana tamam el7amdolillah 😊 "
                    "Ezay a2dar asa3dak?"
                )

            if (
                "salam 3alekum" in lowered
                or "salam 3alaykom" in lowered
            ):
                return (
                    "W 3alekum el salam 😊 "
                    "Ahlan w sahlan! Ezay a2dar asa3dak?"
                )

            return (
                "Ahlan w sahlan 😊 "
                "Ezay a2dar asa3dak?"
            )

        return "Hello! 😊 How can I help you today?"

    # ==========================================
    # Out-of-scope message
    # ==========================================

    @classmethod
    def _out_of_scope_message(cls, message: str) -> str:
        language = cls._detect_language(message)

        messages = {
            "en": (
                "I'm here to help with hotel-related questions, "
                "such as rooms, services, policies, and booking requests. "
                "How can I help you?"
            ),
            "ar": (
                "أنا هنا عشان أساعدك في كل ما يخص الفندق، "
                "زي الغرف والخدمات والسياسات والاستفسارات "
                "أو طلبات الحجز. إزاي أقدر أساعدك؟"
            ),
            "fr": (
                "Ana hena 3ashan asa3dak fe kol ma y5os el hotel, "
                "zay el rooms, el services, el policies, "
                "wel booking requests. Ezay a2dar asa3dak?"
            ),
        }

        return messages[language]

    # ==========================================
    # Booking question
    # ==========================================

    @classmethod
    def _booking_question(
        cls,
        next_field: str | None,
        description: str | None,
        message: str,
        language: str | None = None,
    ) -> str:

        language = language or cls._detect_language(message)

        questions = {
            "en": {
                "check_in": "What date would you like to check in?",
                "check_out": "What date would you like to check out?",
                "guests": "How many guests will be staying?",
                "accommodation_type": "What type of accommodation would you like (e.g. Rooms (single, double or triple) or Tent (with private toilets or with beds only))?",
                "number_of_rooms": "How many rooms do you need?",
                "payment": "Which payment method would you like to use? InstaPay or Bank Transfer?",
                "id_card": "Could you provide your national ID card number?",
            },
            "ar": {
                "check_in": "تمام، تحب الحجز يبدأ إمتى؟",
                "check_out": "تمام، وموعد المغادرة هيكون إمتى؟",
                "guests": "تمام، الحجز هيكون لعدد كام شخص؟",
                "accommodation_type": "تمام، تحب نوع الإقامة إيه؟ اوضة سنجل، اوضة دوبل، اوضة تريبل، خيمة (مع حمام خاص أو مع سرير فقط)؟",
                "number_of_rooms": "تمام، محتاج كام أوضة؟",
                "payment": "تمام، هتدفع بأي طريقة؟ إنستا باي ولا تحويل بنكي؟",
                "id_card": "تمام، ممكن تبعتلي رقم البطاقة الشخصية (الرقم القومي)؟",
            },
            "fr": {
                "check_in": "Tamam, 3ayz el 7agz yebda emta?",
                "check_out": "Tamam, w el check-out haykoon emta?",
                "guests": "Tamam, el 7agz le kam shakhs?",
                "accommodation_type": "Tamam, 3ayz anhy no3 e2ama? Single, Double, Triple, kheima (ma3 el 7amam el khas aw ma3 sarrir faqat)?",
                "number_of_rooms": "Tamam, me7tag kam oda?",
                "payment": "Tamam, hatdef3 b anhy taree2a? InstaPay wala bank transfer?",
                "id_card": "Tamam, momken teb3atly raqam el ba2et el shakhsya (el raqam el 2awmy)?",
            },
        }

        if next_field in questions[language]:
            return questions[language][next_field]

        if description:
            prefixes = {
                "en": "Could you provide",
                "ar": "تمام، ممكن تديني",
                "fr": "Tamam, momken tediny",
            }

            suffix = "?"

            return (
                f"{prefixes[language]} "
                f"{description}{suffix}"
            )

        fallbacks = {
            "en": "Could you provide the required information?",
            "ar": "تمام، ممكن تديني البيانات المطلوبة دي؟",
            "fr": "Tamam, momken tediny el information el matlooba?",
        }

        return fallbacks[language]

    # ==========================================
    # Missing year
    # ==========================================

    @classmethod
    def _missing_year_message(cls, message: str) -> str:
        language = cls._detect_language(message)

        messages = {
            "en": "Could you specify the year for that date?",
            "ar": "تمام، ممكن تحددلي السنة للتاريخ ده؟",
            "fr": "Tamam, momken t7addedly el sana lel date da?",
        }

        return messages[language]

    @classmethod
    def _past_check_in_message(cls, language: str) -> str:
        messages = {
            "en": "The check-in date cannot be in the past. Could you provide a future check-in date?",
            "ar": "تمام، تاريخ الـcheck-in مينفعش يكون فات. ممكن تحددلي تاريخ وصول في المستقبل؟",
            "fr": "Tamam, el check-in mayenfa3sh ykoon fat. Momken tediny check-in date fe el mosta2bal?",
        }
        return messages[language]

    @classmethod
    def _invalid_date_range_message(cls, language: str) -> str:

        messages = {
            "en": "The check-out date must be after the check-in date. Could you provide a valid check-out date?",
            "ar": "تمام، تاريخ الـcheck-out لازم يكون بعد تاريخ الـcheck-in. ممكن تحددلي تاريخ مغادرة صحيح؟",
            "fr": "Tamam, el check-out lazem ykoon ba3d el check-in. Momken tediny check-out date sa7?",
        }

        return messages[language]

    @classmethod
    def _invalid_accommodation_type_message(cls, language: str) -> str:
        messages = {
            "en": "Could you choose a specific accommodation type: Single room, Double room, Triple room, or Tent (with private toilets or with beds only)?",
            "ar": "تمام، محتاج تحدد نوع الإقامة بالضبط: أوضة سنجل، أوضة دوبل، أوضة تريبل، أو خيمة (بحمام خاص أو بسرير فقط).",
            "fr": "Tamam, momken te7added no3 el e2ama belzabt: Single, Double, Triple, aw Tent (ma3 7amam khas aw sarrir faqat)?",
        }
        return messages[language]

    @classmethod
    def _invalid_payment_method_message(cls, language: str) -> str:
        messages = {
            "en": "That payment method is not available. Please choose InstaPay or Bank Transfer.",
            "ar": "طريقة الدفع دي غير متاحة. من فضلك اختار إنستا باي أو تحويل بنكي.",
            "fr": "El payment method da mesh available. Ekhtar InstaPay aw Bank Transfer.",
        }
        return messages[language]

    @classmethod
    def _invalid_count_message(cls, language: str) -> str:
        messages = {
            "en": "Please provide a valid positive number of guests and rooms.",
            "ar": "تمام، ممكن تديني عدد صحيح أكبر من صفر للأشخاص وعدد الغرف؟",
            "fr": "Momken tediny adad sa7e7 akbar men zero lel guests wel rooms?",
        }
        return messages[language]

    # ==========================================
    # Booking completed
    # ==========================================

    @classmethod
    def _booking_completed_message(
        cls,
        language: str,
    ) -> str:

        messages = {
            "en": (
                "All the booking details are complete. "
                "We will send the request to the hotel team for review."
            ),
            "ar": (
                "تمام، كده كل بيانات طلب الحجز مكتملة. "
                "هنبعت الطلب لفريق الفندق للمراجعة."
            ),
            "fr": (
                "Tamam, keda kol el booking details kamla. "
                "Haneb3at el request le team el hotel "
                "3ashan yerag3oh."
            ),
        }

        return messages[language]

    # ==========================================
    # Handover
    # ==========================================

    @classmethod
    def _handover_message(cls, message: str) -> str:
        language = cls._detect_language(message)

        messages = {
            "en": (
                "I'll have a member of the hotel team "
                "help you with this."
            ),
            "ar": (
                "تمام، هخلي حد من فريق الفندق "
                "يساعدك في الموضوع ده."
            ),
            "fr": (
                "Tamam, h5ally 7ad men team el hotel "
                "yesa3dak fel mawdoo3 da."
            ),
        }

        return messages[language]


def build_default_chatbot_service() -> ChatbotService:
    settings = get_settings()

    retriever = default_retriever

    llm_client = OpenAIClient()

    backend_client = BackendClient(
        base_url=settings.backend_base_url,
        api_key=settings.backend_api_key,
        default_hotel_slug=settings.default_hotel_slug,
    )

    return ChatbotService(
        retriever=retriever,
        llm_client=llm_client,
        conversation_manager=conversation_manager,
        handover_service=handover_service,
        booking_repository=booking_repository,
        backend_client=backend_client,
        guest_identity_service=guest_identity_service,
    )

