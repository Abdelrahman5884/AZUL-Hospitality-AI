import time
import requests
from app.schemas.platform_knowledge import PlatformKnowledge
from app.schemas.booking import BookingRequest
from app.schemas.booking import BookingResponse
from app.schemas.staff_answer import StaffAnswer
from app.schemas.availability import (
    AvailabilityRequest,
    AvailabilityResponse,
)


class BackendClient:
    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        default_hotel_slug: str = "qusour_el_arab",
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.default_hotel_slug = default_hotel_slug
        self._session = requests.Session()
        self._rooms_cache: dict[str, tuple[float, list[dict]]] = {}
        self._rooms_ttl_seconds = 300.0

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "ngrok-skip-browser-warning": "true",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-AI-API-KEY"] = self.api_key
        return headers

    def get_staff_answers(self) -> list[StaffAnswer]:
        response = self._session.get(
            f"{self.base_url}/api/v1/ai/staff-answers",
            headers=self._headers(),
            timeout=10,
        )

        response.raise_for_status()

        data = response.json()

        return [
            StaffAnswer.model_validate(item)
            for item in data
        ]

    def create_booking(self, booking: BookingRequest) -> BookingRequest:
        response = self._session.post(
            f"{self.base_url}/api/v1/ai/bookings",
            json=booking.model_dump(mode="json"),
            headers=self._headers(),
            timeout=10,
        )

        response.raise_for_status()

        return BookingRequest.model_validate(response.json())

    def check_availability(
        self,
        availability: AvailabilityRequest,
    ) -> AvailabilityResponse:
        response = self._session.post(
            f"{self.base_url}/api/v1/chatbot/availability",
            json=availability.model_dump(mode="json"),
            headers=self._headers(),
            timeout=10,
        )

        response.raise_for_status()

        return AvailabilityResponse.model_validate(
            response.json()
        )

    def get_booking(self, booking_id: int) -> BookingResponse:
        response = self._session.get(
            f"{self.base_url}/api/v1/chatbot/bookings/{booking_id}",
            headers=self._headers(),
            timeout=10,
        )

        response.raise_for_status()

        return BookingResponse.model_validate(response.json())

    def get_booking_status(self, booking_id: int) -> str:
        booking = self.get_booking(booking_id)
        return booking.status

    def _cache_rooms_from_payload(self, data_section: dict, fallback_slug: str | None = None) -> None:
        raw_rooms = data_section.get("rooms")
        if not isinstance(raw_rooms, list):
            return
        now = time.monotonic()
        grouped: dict[str, list[dict]] = {}
        for room in raw_rooms:
            if not isinstance(room, dict):
                continue
            slug = str(room.get("hotel_slug") or fallback_slug or self.default_hotel_slug)
            grouped.setdefault(slug, []).append(room)
        for slug, items in grouped.items():
            self._rooms_cache[slug] = (now, items)

    def get_hotel_rooms(self, hotel_slug: str) -> list[dict]:
        """Return cached room catalog & prices for a hotel (0ms on warm cache)."""
        now = time.monotonic()
        cached = self._rooms_cache.get(hotel_slug)
        if cached and (now - cached[0]) < self._rooms_ttl_seconds:
            return cached[1]

        try:
            response = self._session.get(
                f"{self.base_url}/api/v1/ai/knowledge/{hotel_slug}",
                params={"all": "true"},
                headers=self._headers(),
                timeout=8,
            )
            if response.ok:
                payload = response.json()
                data_section = payload.get("data", {}) if isinstance(payload, dict) else {}
                self._cache_rooms_from_payload(data_section, fallback_slug=hotel_slug)
                refreshed = self._rooms_cache.get(hotel_slug)
                if refreshed:
                    return refreshed[1]
        except Exception:
            if cached:
                return cached[1]
        return []

    def get_all_knowledge(
        self,
        hotel_slug: str | None = None,
    ) -> list[PlatformKnowledge]:
        if hotel_slug:
            url = f"{self.base_url}/api/v1/ai/knowledge/{hotel_slug}"
            response = self._session.get(
                url,
                params={"all": "true"},
                headers=self._headers(),
                timeout=15,
            )
        else:
            response = self._session.get(
                f"{self.base_url}/api/v1/ai/knowledge",
                params={"all": "true"},
                headers=self._headers(),
                timeout=15,
            )
            if response.status_code == 404:
                response = self._session.get(
                    f"{self.base_url}/api/v1/knowledge/{self.default_hotel_slug}",
                    params={"all": "true"},
                    headers=self._headers(),
                    timeout=15,
                )

        response.raise_for_status()

        payload = response.json()
        data_section = payload.get("data", {}) if isinstance(payload, dict) else {}
        self._cache_rooms_from_payload(data_section, fallback_slug=hotel_slug)
        raw_items = data_section.get("knowledge")
        if raw_items is None:
            raw_items = data_section.get("items", [])

        return [
            PlatformKnowledge.model_validate(item)
            for item in raw_items
        ]