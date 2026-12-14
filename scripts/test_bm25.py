from app.rag.bm25 import BM25Index
from app.rag.qdrant import QdrantManager
from app.config import get_settings


settings = get_settings()

HOTEL_ID = "qusour_el_arab"

qdrant = QdrantManager(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
    collection_name=settings.qdrant_collection,
)

points = qdrant.list_by_hotel(HOTEL_ID)

documents = []

for point in points:
    payload = point.payload or {}

    if payload.get("status") != "approved":
        continue

    documents.append(
        {
            "knowledge_id": payload.get("knowledge_id"),
            "question": payload.get("question"),
            "answer": payload.get("answer"),
        }
    )
    
for document in documents:
    if "wifi" in (
        f'{document["question"]} {document["answer"]}'
    ).lower():
        print(
            document["knowledge_id"],
            "|",
            document["question"],
            "|",
            document["answer"],
        )

bm25 = BM25Index()
bm25.build(documents)

queries = [
    "3andoko wifi?",
    "wifi",
    "هل عندكم واي فاي؟",
    "do you have wifi?",
]

for query in queries:
    print("\nQUERY:", query)

    results = bm25.search(
        query=query,
        top_k=5,
    )

    for result in results:
        print(
            result["knowledge_id"],
            "|",
            result["bm25_score"],
            "|",
            result["question"],
        )