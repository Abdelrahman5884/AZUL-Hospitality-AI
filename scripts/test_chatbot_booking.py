from app.schemas.chat import ChatRequest
from app.services.chatbot import build_default_chatbot_service


def send_message(
    service,
    conversation_id: str,
    message: str,
):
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

    print("DECISION:", response.decision)
    print("RESPONSE:", response.response)

    if response.booking_request:
        print("\nBOOKING REQUEST:")
        print(
            response.booking_request.model_dump(
                mode="json"
            )
        )

    return response


def main():
    print("=" * 70)
    print("BOOKING CHATBOT TEST")
    print("=" * 70)

    service = build_default_chatbot_service()

    # نفس conversation_id لكل الرسائل
    conversation_id = "booking_test_002"

    # ------------------------------------------------
    # MESSAGE 1 - Start booking
    # ------------------------------------------------

    send_message(
        service,
        conversation_id,
        "عايز احجز أوضة",
    )

    # ------------------------------------------------
    # MESSAGE 2 - Dates + guests
    # ------------------------------------------------

    send_message(
        service,
        conversation_id,
        "من 10 لـ12 سبتمبر لشخصين",
    )

    # ------------------------------------------------
    # MESSAGE 3 - Room type
    # ------------------------------------------------

    response = send_message(
        service,
        conversation_id,
        "Double Room",
    )

    # السنة ناقصة، لذلك الطلب لم يكتمل بعد
    assert response.decision == "booking"
    assert response.booking_request is None

    # ------------------------------------------------
    # MESSAGE 4 - Year
    # ------------------------------------------------

    final_response = send_message(
        service,
        conversation_id,
        "2026",
    )

    # ------------------------------------------------
    # Final checks
    # ------------------------------------------------

    assert final_response.decision == "booking"

    assert final_response.booking_request is not None

    assert (
        final_response.booking_request.status.value
        == "pending"
    )

    print("\n" + "=" * 70)
    print("BOOKING CHATBOT TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()