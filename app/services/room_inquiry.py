from app.llm.client import OpenAIClient
from app.schemas.room_inquiry import RoomInquiry


class RoomInquiryExtractor:

    def __init__(self, llm_client: OpenAIClient | None = None):
        self.llm_client = llm_client or OpenAIClient()

    def extract(
        self,
        message: str,
        current_data: dict[str, str] | None = None,
    ) -> dict[str, str]:

        current_data = current_data or {}

        current_data_description = "\n".join(
            f"- {key}: {value}"
            for key, value in current_data.items()
        )

        system_prompt = """
You are a hotel room inquiry data extraction assistant.

Your job is ONLY to extract information explicitly provided by
the guest for a room availability or room price inquiry.

Supported languages:
- Arabic
- Egyptian Arabic
- Franco Arabic
- English
- Mixed Arabic/English
- Mixed Arabic/Franco/English

Extract only information explicitly provided by the guest.

NEVER:
- Guess missing information.
- Invent dates.
- Invent number of guests.
- Invent room types.
- Determine availability.
- Determine prices.
- Confirm a booking.

SUPPORTED FIELDS:

1. accommodation_type
Examples:
- single
- double
- triple
- tent
- سنجل
- دوبل
- تريبل
- خيمة

2. check_in
The guest's requested check-in date.

3. check_out
The guest's requested check-out date.

4. guests
Number of guests.

5. number_of_rooms
Number of requested rooms.

RULES:

- Extract only information explicitly provided by the guest.
- Preserve dates without inventing a year.
- Convert guest counts to digits.
- Convert room counts to digits.
- If the guest explicitly says "a room", "غرفة", or "أوضة"
  in the singular, number_of_rooms = "1".
- Do not assume a number of rooms if the guest does not indicate it.
- Do not assume the number of guests.
- Do not assume dates.
- Do not determine price or availability.

CURRENT DATA RULES:

- Current data represents information already collected.
- Do not erase existing information.
- If the current message clearly corrects an existing value,
  return the corrected value.
- Return only fields provided or corrected by the current message.

Return the extracted information as structured data.
"""

        user_prompt = f"""
CURRENT ROOM INQUIRY DATA:
{current_data_description or "No room inquiry data collected yet."}

GUEST MESSAGE:
{message}

Extract only the room inquiry information explicitly provided
in the guest message.
"""

        result = self.llm_client.extract_room_inquiry(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        return {
            field: value
            for field, value in result.model_dump().items()
            if value is not None
        }