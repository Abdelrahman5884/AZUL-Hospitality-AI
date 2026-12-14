from app.clients.backend_client import BackendClient
from app.schemas.booking import BookingRequest


client = BackendClient(
    base_url="https://toothlike-intermetatarsal-avah.ngrok-free.dev"
)

booking = BookingRequest(
    booking_id="test_booking_001",
    conversation_id="test_conversation_001",
    hotel_id="qusour_el_arab",
    data={
        "check_in": "10 September 2026",
        "check_out": "12 September 2026",
        "accommodation_type": "Double room",
        "number_of_rooms": "1",
        "guests": "2",
        "payment": "InstaPay",
        "id_card": "09090909090",
    },
)

result = client.create_booking(booking)

print("Booking created successfully:")
print(result.model_dump())