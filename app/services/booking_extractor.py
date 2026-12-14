from app.llm.client import OpenAIClient


class BookingExtractor:
    def __init__(self, llm_client: OpenAIClient | None = None):
        self.llm_client = llm_client or OpenAIClient()

    def extract(
        self,
        message: str,
        fields: list[dict],
        current_data: dict[str, str] | None = None,
    ) -> dict[str, str]:

        current_data = current_data or {}

        # Sensitive identity fields are intentionally excluded from the
        # LLM extraction contract. They are captured locally by the privacy
        # guard before this method is called.
        safe_fields = [
            field for field in fields
            if field.get("name") not in {"id_card", "passport"}
        ]

        fields_description = "\n".join(
            f"- {field['name']}: {field.get('description', '')}"
            for field in safe_fields
        )

        safe_current_data = {
            key: value
            for key, value in current_data.items()
            if key not in {"id_card", "passport"}
        }

        current_data_description = "\n".join(
            f"- {key}: {value}"
            for key, value in safe_current_data.items()
        )

        system_prompt = """
You are a booking data extraction assistant for a hotel.

Your job is ONLY to extract booking information explicitly provided
by the guest and to complete previously collected booking information
when the guest's message clearly provides missing information.

Supported input languages:
- Arabic
- Egyptian Arabic
- Franco Arabic
- English
- Mixed Arabic/English
- Mixed Arabic/Franco/English

CONTEXT RULES:
- If the guest gives a standalone number such as "2" or "two" while the current booking context is clearly asking for number_of_rooms or guests, treat it as the value for that missing field.
- Accommodation type may be specific, such as Single room, Double room, Triple room, or Tent. Preserve the guest's explicit choice.

LANGUAGE RULES:

- Always respond in the same language used by the guest.
- If the guest writes in English, respond in English.
- If the guest writes in Arabic, respond in Arabic.
- If the guest writes in Egyptian Arabic, respond in Egyptian Arabic.
- If the guest writes in Franco Arabic, respond in Franco Arabic.
- If the guest mixes languages, respond naturally using the dominant language
  of the guest's message.
- Never change the response language based on the language of the retrieved
  knowledge.

Rules:
- Extract only information explicitly stated by the guest.
- Never guess missing information.
- Never invent values.
- Do not determine availability.
- Do not determine prices.
- Do not confirm a booking.
- Return only fields that are actually provided or clearly completed
  by the current guest message.
- If a field is not present and cannot be completed from the current
  message, do not include it.
- Use the exact field names provided.

DATE RULES:
- Never invent or assume a year.
- If the guest provides a date without a year, preserve it without
  adding a year.
- If the guest explicitly provides a year, include the year.
- If the current booking data contains dates without a year and the
  guest provides only a year, apply that year to the existing dates.
- Example:
  Current data:
    check_in = "10 سبتمبر"
    check_out = "12 سبتمبر"

  Guest message:
    "2026"

  Result:
    check_in = "10 سبتمبر 2026"
    check_out = "12 سبتمبر 2026"

- Do not create a new booking field for the year.
- Do not replace an existing date with an unrelated date.
- If only one date has been provided previously, apply the year only
  to that date.
- Never choose a year based on the current date or your own assumptions.

GUEST COUNT RULES:
- If the guest provides a number of guests, return the numeric value only.
- Convert Arabic number expressions to digits.
- Convert English number words to digits.
- Convert Franco Arabic number expressions to digits.
- Examples:
  "شخصين" → "2"
  "3 أشخاص" → "3"
  "two guests" → "2"
  "2 people" → "2"
  "3ayzeen 4 people" → "4"
- Never guess the number of guests.

ROOM COUNT RULES:
- If the guest explicitly says "room", "غرفة", "أوضة", or equivalent
  in the singular, return number_of_rooms = "1".
- If the guest explicitly provides a numeric room count, return that number.
- Convert Arabic and English number expressions to digits.
- Examples:
  "غرفة دوبل" → "number_of_rooms": "1"
  "عايز غرفة سنجل" → "number_of_rooms": "1"
  "one room" → "number_of_rooms": "1"
  "2 rooms" → "number_of_rooms": "2"
  "غرفتين" → "number_of_rooms": "2"
  "3 غرف" → "number_of_rooms": "3"
- Do not infer more than one room unless the guest explicitly indicates
  the number.

CONTEXT RULES:
- The current booking data represents information already collected.
- Do not erase or modify existing information unless the guest clearly
  provides a correction.
- If the guest provides information that completes an existing field,
  return the completed field.
- A short message such as "2026", "2 people", or "Double Room" may be
  a continuation of the existing booking conversation.
"""

        user_prompt = f"""
AVAILABLE BOOKING FIELDS:
{fields_description}

CURRENT BOOKING DATA:
{current_data_description or "No booking data collected yet."}

GUEST MESSAGE:
{message}

Extract the booking information provided by the guest.

Important:
- Consider the CURRENT BOOKING DATA when interpreting the message.
- If the message completes an existing field, return the updated value.
- Do not return unchanged fields unless the current message provides
  information needed to complete or modify them.
- For a year-only message such as "2026", apply the year to existing
  incomplete booking dates when appropriate.
- Do not invent missing information.

Return the result as a JSON object.
Use the exact field names provided above.
"""

        result = self.llm_client.extract_booking_data(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        return {
            field.name: field.value
            for field in result.fields
        }
