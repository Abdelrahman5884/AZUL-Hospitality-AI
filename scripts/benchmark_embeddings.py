import json
from pathlib import Path

import numpy as np

from app.rag.embeddings import (
    BGE_M3_Embedding,
    E5_Multilingual_Embedding,
    Qwen3_Embedding,
)


# =========================
# Paths
# =========================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "knowledge_entries.json"
)

BENCHMARK_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "retrieval_benchmark.json"
)


# =========================
# Load data
# =========================

def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def knowledge_to_text(entry: dict) -> str:
    return (
        f"Question: {entry['question']}\n"
        f"Answer: {entry['answer']}"
    )


# =========================
# Similarity
# =========================

def cosine_similarity(
    query_vector: np.ndarray,
    document_vectors: np.ndarray,
) -> np.ndarray:
    """
    Both query and document vectors are already normalized.
    Therefore cosine similarity = dot product.
    """
    return np.dot(document_vectors, query_vector)


# =========================
# Evaluate one model
# =========================

def evaluate_model(
    model_name: str,
    model,
    entries: list[dict],
    benchmark_queries: list[dict],
):
    print("\n" + "=" * 80)
    print(f"MODEL: {model_name}")
    print("=" * 80)

    # Create document texts
    texts = [
        knowledge_to_text(entry)
        for entry in entries
    ]

    # Embed all KB entries ONCE
    print("\nEmbedding knowledge base...")
    document_vectors = model.embed_documents(texts)

    results = []

    for index, item in enumerate(benchmark_queries, start=1):
        query = item["query"]
        expected_id = item["expected_knowledge_id"]
        language = item["language"]

        # Embed query
        query_vector = model.embed_query(query)

        # Calculate similarity
        scores = cosine_similarity(
            query_vector,
            document_vectors,
        )

        # Sort from highest similarity to lowest
        ranked_indices = np.argsort(scores)[::-1]

        ranked_ids = [
            entries[i]["id"]
            for i in ranked_indices
        ]

        # Find rank of correct knowledge entry
        try:
            correct_rank = ranked_ids.index(expected_id) + 1
        except ValueError:
            correct_rank = None

        results.append(
            {
                "query": query,
                "language": language,
                "expected_id": expected_id,
                "correct_rank": correct_rank,
                "top_1_id": ranked_ids[0],
                "top_1_score": float(scores[ranked_indices[0]]),
            }
        )

        status = (
            "OK"
            if correct_rank is not None and correct_rank <= 5
            else "MISS"
        )

        print(
            f"[{index:02d}/{len(benchmark_queries)}] "
            f"{status:4} | "
            f"rank={correct_rank} | "
            f"{language:15} | "
            f"{query}"
        )

    # =========================
    # Metrics
    # =========================

    total = len(results)

    recall_at_1 = sum(
        r["correct_rank"] is not None
        and r["correct_rank"] <= 1
        for r in results
    ) / total

    recall_at_3 = sum(
        r["correct_rank"] is not None
        and r["correct_rank"] <= 3
        for r in results
    ) / total

    recall_at_5 = sum(
        r["correct_rank"] is not None
        and r["correct_rank"] <= 5
        for r in results
    ) / total

    print("\n" + "-" * 80)
    print(f"{model_name} RESULTS")
    print("-" * 80)

    print(f"Recall@1: {recall_at_1:.2%}")
    print(f"Recall@3: {recall_at_3:.2%}")
    print(f"Recall@5: {recall_at_5:.2%}")

    return {
        "model": model_name,
        "recall@1": recall_at_1,
        "recall@3": recall_at_3,
        "recall@5": recall_at_5,
        "details": results,
    }


# =========================
# Main
# =========================

def main():
    print("Loading knowledge base...")
    entries = load_json(KNOWLEDGE_PATH)

    print(f"Knowledge entries: {len(entries)}")

    print("\nLoading benchmark...")
    benchmark_queries = load_json(BENCHMARK_PATH)

    print(f"Benchmark queries: {len(benchmark_queries)}")

    # =========================
    # Models
    # =========================

    models = {
        "BGE-M3": BGE_M3_Embedding(),
        "E5-large": E5_Multilingual_Embedding(),
        "Qwen3-Embedding-0.6B": Qwen3_Embedding(),
    }

    all_results = []

    # =========================
    # Run benchmark
    # =========================

    for model_name, model in models.items():
        result = evaluate_model(
            model_name=model_name,
            model=model,
            entries=entries,
            benchmark_queries=benchmark_queries,
        )

        all_results.append(result)

    # =========================
    # Final comparison
    # =========================

    print("\n")
    print("=" * 80)
    print("FINAL COMPARISON")
    print("=" * 80)

    print(
        f"{'Model':25}"
        f"{'Recall@1':12}"
        f"{'Recall@3':12}"
        f"{'Recall@5':12}"
    )

    print("-" * 80)

    for result in all_results:
        print(
            f"{result['model']:25}"
            f"{result['recall@1']:.2%}       "
            f"{result['recall@3']:.2%}       "
            f"{result['recall@5']:.2%}"
        )


if __name__ == "__main__":
    main()