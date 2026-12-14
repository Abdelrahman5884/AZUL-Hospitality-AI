from app.config import get_settings
from app.llm.client import OpenAIClient
from app.llm.prompts import SYSTEM_PROMPT


def main():
    client = OpenAIClient()

    test_messages = [
        "عايز احجز أوضة",
        "I want to book a room",
        "3ayz a7gez room",
        "el check in emta?",
        "Do you have a swimming pool?",
    ]

    for index, message in enumerate(test_messages, start=1):
        print("\n" + "=" * 70)
        print(f"TEST {index}")
        print("=" * 70)

        result = client.decide(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=f"""
USER MESSAGE:
{message}

Determine the correct decision for this message.

Return:
- booking if the guest is trying to make a reservation.
- answer if the guest is asking a question that can be answered normally.
- handover if human assistance is required.
""",
        )

        print("USER:", message)
        print("DECISION:", result.decision)
        print("RESPONSE:", result.response)


if __name__ == "__main__":
    main()