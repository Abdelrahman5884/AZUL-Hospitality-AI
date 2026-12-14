from app.schemas.chat import ChatRequest
from app.services.chatbot import build_default_chatbot_service


hotel_slug = "qusour_el_arab"
CONVERSATION_ID = "001"


def main() -> None:
    print("=" * 70)
    print("HOTEL CHATBOT - TERMINAL CHAT")
    print("=" * 70)
    print("Type your message and press Enter.")
    print("Type 'exit' or 'quit' to stop.")
    print()

    print("Building chatbot service...")
    service = build_default_chatbot_service()

    print("\nChatbot is ready.\n")

    while True:
        try:
            message = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not message:
            continue

        if message.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            request = ChatRequest(
                hotel_id=hotel_slug,
                conversation_id=CONVERSATION_ID,
                message=message,
            )

            response = service.respond(
                request=request,
                conversation_id=CONVERSATION_ID,
            )

            print(f"Bot: {response.response or '[No direct response]'}")
            print(f"Decision: {response.decision}")

            if response.booking_request:
                print("Booking request:")
                print(
                    response.booking_request.model_dump(
                        mode="json"
                    )
                )

            print()

        except Exception as exc:
            print(f"ERROR: {exc}")
            print()


if __name__ == "__main__":
    main()
    