from app.clients.backend_client import BackendClient


def test_get_staff_answers():
    client = BackendClient(
        base_url="https://toothlike-intermetatarsal-avah.ngrok-free.dev"
    )

    staff_answers = client.get_staff_answers()

    assert isinstance(staff_answers, list)

    for item in staff_answers:
        print("\n--- Staff Answer ---")
        print("Conversation:", item.conversation_id)
        print("Hotel:", item.hotel_id)
        print("Question:", item.question)
        print("Answer:", item.answer)

        assert item.conversation_id
        assert item.hotel_id
        assert item.question
        assert item.answer