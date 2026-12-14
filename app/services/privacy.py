import re


class SensitiveDataGuard:
    """Keep sensitive identity values out of LLM prompts and chatbot responses."""

    _ID_CARD_PATTERN = re.compile(r"(?<!\d)\d{14}(?!\d)")
    _PASSPORT_AFTER_LABEL = re.compile(
        r"(?i)(?:passport|جواز\s*السفر|باسبور)\s*(?:(?:no|number)\s*)?(?:is\s*)?[:#-]?\s*([A-Za-z0-9]{6,12})"
    )

    def extract(self, text: str) -> dict[str, str]:
        values: dict[str, str] = {}

        id_match = self._ID_CARD_PATTERN.search(text)
        if id_match:
            values["id_card"] = id_match.group(0)

        passport_match = self._PASSPORT_AFTER_LABEL.search(text)
        if passport_match:
            values["passport"] = passport_match.group(1)

        return values

    def redact(self, text: str) -> str:
        redacted = self._ID_CARD_PATTERN.sub("[REDACTED_ID_CARD]", text)
        redacted = self._PASSPORT_AFTER_LABEL.sub(
            lambda match: match.group(0)[: match.group(0).find(match.group(1))]
            + "[REDACTED_PASSPORT]",
            redacted,
        )
        return redacted
