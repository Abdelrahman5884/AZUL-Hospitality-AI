from app.schemas.chat import ChatRequest
from app.services.chatbot import build_default_chatbot_service


def test_query(
    service,
    conversation_id: str,
    message: str,
) -> None:
    print("\n" + "=" * 70)
    print(f"USER: {message}")
    print("=" * 70)

    request = ChatRequest(
        hotel_id="qusour_el_arab",
        message=message,
    )

    response = service.respond(
        request=request,
        conversation_id=conversation_id,
    )

    print(f"Decision: {response.decision}")
    print(f"Knowledge ID: {response.knowledge_id}")
    print(f"Response: {response.response}")
    print(f"Sources retrieved: {len(response.sources or [])}")


def main():
    print("Building chatbot service...")

    service = build_default_chatbot_service()
    conversation_id = "test_clarification_success"

    conversation_id = "test_chatbot_service"

    test_query(
        service,
        conversation_id,
        "كنت عايز ارعف ايه اسعار الاكل عندكم",
    )

    test_query(
        service,
        conversation_id,
        "Do you have a swimming pool?",
    )


if __name__ == "__main__":
    main()