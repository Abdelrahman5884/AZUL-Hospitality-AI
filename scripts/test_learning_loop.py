from app.clients.backend_client import BackendClient
from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager
from app.schemas.knowledge import KnowledgeStatus
from app.services.knowledge_base import KnowledgeBaseService


def test_learning_loop():
    # Get staff answers from Laravel
    backend_client = BackendClient(
        base_url="https://toothlike-intermetatarsal-avah.ngrok-free.dev"
    )

    staff_answers = backend_client.get_staff_answers()

    assert staff_answers

    # Qdrant
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    # Embedding model
    embedding_model = BGE_M3_Embedding()

    # Knowledge Base Service
    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    # Process staff answers
    for staff_answer in staff_answers:
        entry = service.create_from_staff_answer(
            staff_answer
        )

        print("\n--- Knowledge Draft ---")
        print("ID:", entry.id)
        print("Conversation:", staff_answer.conversation_id)
        print("Hotel:", entry.hotel_id)
        print("Question:", entry.question)
        print("Answer:", entry.answer)
        print("Status:", entry.status)

        assert entry.status == KnowledgeStatus.draft
        assert entry.hotel_id == staff_answer.hotel_id
        assert entry.question == staff_answer.question
        assert entry.answer == staff_answer.answer

        # Verify it was actually saved in Qdrant
        saved = service.get(entry.id)

        assert saved is not None
        assert saved.status == KnowledgeStatus.draft
        assert saved.hotel_id == staff_answer.hotel_id
        assert saved.question == staff_answer.question
        assert saved.answer == staff_answer.answer