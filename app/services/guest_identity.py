from dataclasses import dataclass, field


@dataclass
class GuestIdentity:
    hotel_id: str
    phone: str | None = None
    email: str | None = None
    conversation_ids: set[int] = field(default_factory=set)


@dataclass
class GuestIdentityMatch:
    returning_guest: bool
    matched_by: str | None = None


class GuestIdentityService:
    """Recognize returning guests from explicitly supplied phone/email.

    Identity is scoped to a hotel and never exposes the stored contact data.
    """

    def __init__(self):
        self._guests: dict[tuple[str, str, str], GuestIdentity] = {}

    @staticmethod
    def _normalize_phone(phone: str) -> str:
        return "".join(ch for ch in phone.strip() if ch.isdigit() or ch == "+")

    @staticmethod
    def _normalize_email(email: str) -> str:
        return email.strip().lower()

    def identify(
        self,
        hotel_id: str,
        conversation_id: int,
        phone: str | None = None,
        email: str | None = None,
    ) -> GuestIdentityMatch:
        normalized_phone = (
            self._normalize_phone(phone) if phone else None
        )
        normalized_email = (
            self._normalize_email(email) if email else None
        )

        if not normalized_phone and not normalized_email:
            return GuestIdentityMatch(returning_guest=False)

        matches: list[GuestIdentity] = []

        if normalized_phone:
            guest = self._guests.get(
                (hotel_id, "phone", normalized_phone)
            )
            if guest:
                matches.append(guest)

        if normalized_email:
            guest = self._guests.get(
                (hotel_id, "email", normalized_email)
            )
            if guest and guest not in matches:
                matches.append(guest)

        returning_guest = any(
            conversation_id not in guest.conversation_ids
            for guest in matches
        )

        if normalized_phone:
            phone_key = (hotel_id, "phone", normalized_phone)
            guest = self._guests.get(phone_key)
            if guest is None:
                guest = GuestIdentity(
                    hotel_id=hotel_id,
                    phone=normalized_phone,
                )
                self._guests[phone_key] = guest
            guest.conversation_ids.add(conversation_id)

        if normalized_email:
            email_key = (hotel_id, "email", normalized_email)
            guest = self._guests.get(email_key)
            if guest is None:
                guest = GuestIdentity(
                    hotel_id=hotel_id,
                    email=normalized_email,
                )
                self._guests[email_key] = guest
            guest.conversation_ids.add(conversation_id)

        matched_by = None
        if matches:
            has_phone = bool(normalized_phone) and any(
                guest.phone == normalized_phone for guest in matches
            )
            has_email = bool(normalized_email) and any(
                guest.email == normalized_email for guest in matches
            )
            if has_phone and has_email:
                matched_by = "phone_and_email"
            elif has_phone:
                matched_by = "phone"
            else:
                matched_by = "email"

        return GuestIdentityMatch(
            returning_guest=returning_guest,
            matched_by=matched_by,
        )
