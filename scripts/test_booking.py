from app.clients.backend_client import BackendClient


client = BackendClient(
    "https://toothlike-intermetatarsal-avah.ngrok-free.dev"
)

status = client.get_booking_status(1)

print("BOOKING STATUS:", status)