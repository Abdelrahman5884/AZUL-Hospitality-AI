from app.rag.reranker import BGE_Reranker


reranker = BGE_Reranker()

query = "عايز رقم التليفون"

documents = [
    {
        "knowledge_id": "1",
        "question": "What is the hotel phone number?",
        "answer": "0123456789",
    },
    {
        "knowledge_id": "2",
        "question": "What is the hotel email address?",
        "answer": "info@hotel.com",
    },
    {
        "knowledge_id": "3",
        "question": "What time is check-in?",
        "answer": "Check-in starts at 2 PM.",
    },
]

results = reranker.rerank(
    query=query,
    documents=documents,
    top_k=3,
)

for i, result in enumerate(results, 1):
    print(
        i,
        "|",
        result["knowledge_id"],
        "|",
        result["reranker_score"],
        "|",
        result["question"],
    )