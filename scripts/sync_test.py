from app.clients.backend_client import BackendClient

client = BackendClient(
    "https://toothlike-intermetatarsal-avah.ngrok-free.dev"
)

knowledge = client.get_all_knowledge()

print(knowledge)