from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager
from app.rag.retrieval import Retriever
from app.llm.client import OpenAIClient
from app.llm.prompts import SYSTEM_PROMPT


HOTEL_ID = "qusour_el_arab"


def build_context(results: list[dict]) -> str:
    context_parts = []

    for index, result in enumerate(results, start=1):
        context_parts.append(
            f"""
Knowledge {index}
Knowledge ID: {result["knowledge_id"]}
Question: {result["question"]}
Answer: {result["answer"]}
Category: {result["category"]}
Similarity Score: {result["score"]:.4f}
"""
        )

    return "\n".join(context_parts)


def test_query(
    retriever: Retriever,
    llm: OpenAIClient,
    query: str,
) -> None:

    print("\n" + "=" * 70)
    print(f"USER QUESTION: {query}")
    print("=" * 70)

    # -----------------------------------------
    # Retrieve Top 5
    # -----------------------------------------

    results = retriever.retrieve(
        query=query,
        hotel_id=HOTEL_ID,
        top_k=5,
    )

    print(f"\nRetrieved: {len(results)}")

    # -----------------------------------------
    # Build context
    # -----------------------------------------

    context = build_context(results)

    user_prompt = f"""
USER QUESTION:
{query}

RETRIEVED HOTEL KNOWLEDGE:
{context}

Determine whether the retrieved knowledge is sufficient
to answer the user's question.

If sufficient:
- decision = "answer"
- select the most relevant knowledge entry
- provide a concise answer

If insufficient:
- decision = "handover"
- knowledge_id = null
- response = null
"""

    # -----------------------------------------
    # Structured LLM decision
    # -----------------------------------------

    print("\nCalling OpenAI...")

    decision = llm.decide(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    # -----------------------------------------
    # Display result
    # -----------------------------------------

    print("\nLLM DECISION:")
    print(f"Decision: {decision.decision}")
    print(f"Knowledge ID: {decision.knowledge_id}")
    print(f"Response: {decision.response}")


def main():

    # -----------------------------------------
    # Initialize BGE-M3
    # -----------------------------------------

    print("Loading BGE-M3...")

    embedding_model = BGE_M3_Embedding()

    # -----------------------------------------
    # Initialize Qdrant
    # -----------------------------------------

    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="hotel_knowledge_base",
    )

    # -----------------------------------------
    # Initialize Retriever
    # -----------------------------------------

    retriever = Retriever(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    # -----------------------------------------
    # Initialize OpenAI
    # -----------------------------------------

    llm = OpenAIClient()

    # -----------------------------------------
    # Test 1: Known question
    # -----------------------------------------

    test_query(
        retriever=retriever,
        llm=llm,
        query="el check in emta?",
    )

    # -----------------------------------------
    # Test 2: Unknown question
    # -----------------------------------------

    test_query(
        retriever=retriever,
        llm=llm,
        query="Do you have a swimming pool?",
    )


if __name__ == "__main__":
    main()