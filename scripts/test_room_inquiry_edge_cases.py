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


def send(conversation_id: int, message: str):
    print("\n" + "=" * 70)
    print("USER:", message)

    request = ChatRequest(
        conversation_id=conversation_id,
        hotel_id="qusour_el_arab",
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

    print("BOOKING STATE:")
    print(state.booking_state)


# ==========================================================
# TEST 1
# All room inquiry information in ONE message
# ==========================================================

conversation_id = 100001

send(
    conversation_id,
    "How much is a double room from September 15 to September 18 for 2 adults?"
)


# ==========================================================
# TEST 2
# Availability question
# ==========================================================

conversation_id = 100002

send(
    conversation_id,
    "Is a double room available from September 15 to September 18?"
)


# ==========================================================
# TEST 3
# Two rooms
# ==========================================================

conversation_id = 100003

send(
    conversation_id,
    "How much are 2 double rooms from September 15 to September 18 for 4 adults?"
)


# ==========================================================
# TEST 4
# Change information during inquiry
# ==========================================================

conversation_id = 100004

send(
    conversation_id,
    "How much is a double room?"
)

send(
    conversation_id,
    "September 15"
)

send(
    conversation_id,
    "September 18"
)

send(
    conversation_id,
    "Actually, 3 adults"
)


# ==========================================================
# TEST 5
# User asks hotel question during room inquiry
# ==========================================================

conversation_id = 100005

send(
    conversation_id,
    "How much is a double room?"
)

send(
    conversation_id,
    "What time is check-in?"
)


# ==========================================================
# TEST 6
# User wants to book after inquiry
# ==========================================================

conversation_id = 100006

send(
    conversation_id,
    "How much is a double room from September 15 to September 18 for 2 adults?"
)

send(
    conversation_id,
    "I want to book it"
)