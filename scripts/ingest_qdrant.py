import json
import uuid
from pathlib import Path

from qdrant_client.models import PointStruct

from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager


PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "knowledge_entries.json"
)


def load_knowledge() -> list[dict]:
    with open(KNOWLEDGE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def knowledge_to_text(entry: dict) -> str:
    return (
        f"Question: {entry['question']}\n"
        f"Answer: {entry['answer']}"
    )


def main():
    print("Loading knowledge base...")

    entries = load_knowledge()

    print(f"Loaded {len(entries)} KnowledgeEntry objects.")

    # ---------------------------------
    # Initialize embedding model
    # ---------------------------------

    print("\nLoading BGE-M3...")

    embedding_model = BGE_M3_Embedding()

    # ---------------------------------
    # Initialize Qdrant
    # ---------------------------------

    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="hotel_knowledge_base",
    )

    qdrant.create_collection(vector_size=1024)

    # ---------------------------------
    # Prepare texts
    # ---------------------------------

    texts = [
        knowledge_to_text(entry)
        for entry in entries
    ]

    print("\nCreating embeddings...")

    vectors = embedding_model.embed_documents(texts)

    print(f"Created {len(vectors)} embeddings.")

    # ---------------------------------
    # Create Qdrant points
    # ---------------------------------

    points = []

    for entry, vector in zip(entries, vectors):

        payload = {
            "knowledge_id": entry["id"],
            "hotel_id": entry["hotel_id"],
            "category": entry["category"],
            "subcategory": entry.get("subcategory"),
            "question": entry["question"],
            "answer": entry["answer"],
            "language": entry["language"],
            "status": entry["status"],
            "source_type": entry.get("source_type"),
            "source_name": entry.get("source_name"),
            "priority": entry.get("priority"),
        }

        # Qdrant Point ID must be UUID or unsigned integer.
        # We keep the original KnowledgeEntry ID inside the payload.
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                entry["id"],
            )
        )

        point = PointStruct(
            id=point_id,
            vector=vector,
            payload=payload,
        )

        points.append(point)

    # ---------------------------------
    # Upload to Qdrant
    # ---------------------------------

    print("\nUploading points to Qdrant...")

    qdrant.upsert_points(points)

    print(
        f"\nSuccessfully inserted "
        f"{len(points)} KnowledgeEntry vectors into Qdrant."
    )


if __name__ == "__main__":
    main()