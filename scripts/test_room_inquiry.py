from app.core.dependencies import (
    conversation_manager,
    handover_service,
    qdrant_manager,
    embedding_model,
)

from app.llm.client import OpenAIClient
from app.rag.retrieval import Retriever
from app.schemas.chat import ChatRequest
from app.services.chatbot import ChatbotService


# =========================
# Build services
# =========================

retriever = Retriever(
    qdrant=qdrant_manager,
    embedding_model=embedding_model,
)

llm_client = OpenAIClient()

chatbot = ChatbotService(
    retriever=retriever,
    llm_client=llm_client,
    conversation_manager=conversation_manager,
    handover_service=handover_service,
)


# =========================
# Test conversation
# =========================

conversation_id = "999998"
hotel_id = "qusour_el_arab"


messages = [
    "How much is a double room?",
    "September 15",
    "September 18",
    "2 adults",
]


for message in messages:

    print("\n" + "=" * 60)
    print("USER:", message)

    request = ChatRequest(
        conversation_id=conversation_id,
        hotel_id=hotel_id,
        message=message,
    )

    response = chatbot.respond(
        request=request,
        conversation_id=conversation_id,
    )

    print("BOT:", response.response)
    print("DECISION:", response.decision)

    state = conversation_manager.get_state(conversation_id)

    print("ROOM INQUIRY DATA:")
    print(getattr(state, "room_inquiry_data", {}))