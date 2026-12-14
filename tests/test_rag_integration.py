from uuid import uuid4

from qdrant_client.models import PointStruct

from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager
from app.rag.retrieval import Retriever


def test_rag_retrieval_integration() -> None:
    hotel_id = "test_hotel"
    collection_name = f"test_rag_{uuid4().hex}"

    embedding_model = BGE_M3_Embedding()

    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key="",
        collection_name=collection_name,
    )

    qdrant.create_collection(vector_size=1024)

    knowledge = [
        {
            "id": "kb_checkin",
            "question": "What time is check-in?",
            "answer": "Check-in is at 13:00.",
            "category": "check_in_out",
            "subcategory": "check_in",
            "language": "en",
            "priority": "high",
        },
        {
            "id": "kb_breakfast",
            "question": "What time is breakfast?",
            "answer": "Breakfast is served from 07:00 to 10:00.",
            "category": "food_and_beverage",
            "subcategory": "breakfast",
            "language": "en",
            "priority": "high",
        },
    ]

    texts = [
        f"Question: {item['question']}\nAnswer: {item['answer']}"
        for item in knowledge
    ]

    vectors = embedding_model.embed_documents(texts)

    points = [
        PointStruct(
            id=str(uuid4()),
            vector=vector.tolist(),
            payload={
                "knowledge_id": item["id"],
                "hotel_id": hotel_id,
                "status": "approved",
                "question": item["question"],
                "answer": item["answer"],
                "category": item["category"],
                "subcategory": item["subcategory"],
                "language": item["language"],
                "priority": item["priority"],
            },
        )
        for item, vector in zip(knowledge, vectors)
    ]

    qdrant.upsert_points(points)

    retriever = Retriever(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    results = retriever.retrieve(
        query="What time can I check in?",
        hotel_id=hotel_id,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["knowledge_id"] == "kb_checkin"
    assert results[0]["question"] == "What time is check-in?"
    assert results[0]["answer"] == "Check-in is at 13:00."