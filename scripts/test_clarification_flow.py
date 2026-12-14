from app.services.chatbot import build_default_chatbot_service
from app.schemas.chat import ChatRequest


def send_message(service, conversation_id, message):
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

    state = service.conversation_manager.get_state(
        conversation_id
    )

    print(f"DECISION: {response.decision}")
    print(f"RESPONSE: {response.response}")
    print(f"MODE: {state.mode}")
    print(
        f"CLARIFICATION ATTEMPTS: "
        f"{state.clarification_attempts}"
    )

    return response


def main():
    service = build_default_chatbot_service()

    conversation_id = "test_clarification_success"

    # 1. Unclear question
    send_message(
        service,
        conversation_id,
        "xyz something random",
    )

    # 2. User clarifies with another unclear message
    send_message(
        service,
        conversation_id,
        "I mean something about the hotel",
    )

    # 3. User finally asks a known question
    send_message(
        service,
        conversation_id,
        "What time is check-in?",
    )


if __name__ == "__main__":
    main()