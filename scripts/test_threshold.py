import json
from pathlib import Path

from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager


PROJECT_ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "data"
    / "retrieval_benchmark.json"
)

HOTEL_ID = "qusour_el_arab"


THRESHOLDS = [
    0.30,
    0.32,
    0.34,
    0.36,
    0.38,
    0.40,
    0.42,
    0.44,
    0.46,
    0.48,
    0.50,
]


# Questions that are intentionally NOT covered
# by the current hotel knowledge base.
UNKNOWN_QUERIES = [
    "Do you have a swimming pool?",
    "Is there a gym?",
    "Do you have a tennis court?",
    "Do you have a spa?",
    "Is there a kids club?",
    "Do you have a private beach?",
    "Can I rent bicycles from the hotel?",
    "Do you have a laundry service?",
    "Is there a business center?",
    "Do you have a conference room?",
    "Do you offer room service?",
    "Can I order food to my room?",
    "Do you have a rooftop restaurant?",
    "Is there a jacuzzi?",
    "Do you have a sauna?",
    "هل عندكم حمام سباحة؟",
    "هل يوجد جيم؟",
    "في سبا؟",
    "3andoko tennis court?",
    "momken a7جز airport transfer?",
]


def load_benchmark() -> list[dict]:
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    # ==================================================
    # LOAD DATA
    # ==================================================

    print("Loading benchmark...")

    benchmark = load_benchmark()

    print(
        f"Loaded {len(benchmark)} known benchmark queries."
    )

    print(
        f"Added {len(UNKNOWN_QUERIES)} unknown queries."
    )

    print(
        f"Total queries: "
        f"{len(benchmark) + len(UNKNOWN_QUERIES)}"
    )

    # ==================================================
    # LOAD MODEL
    # ==================================================

    print("\nLoading BGE-M3...")

    embedding_model = BGE_M3_Embedding()

    # ==================================================
    # CONNECT TO QDRANT
    # ==================================================

    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="hotel_knowledge_base",
    )

    query_results = []

    # ==================================================
    # KNOWN QUERIES
    # ==================================================

    print("\n" + "=" * 80)
    print("KNOWN QUERIES")
    print("=" * 80)

    for index, item in enumerate(benchmark, start=1):

        query = item["query"]
        expected_id = item["expected_knowledge_id"]

        query_vector = embedding_model.embed_query(query)

        results = qdrant.search(
            query_vector=query_vector,
            hotel_id=HOTEL_ID,
            top_k=5,
        )

        if results:
            top_result = results[0]

            top_score = float(top_result.score)

            top_id = top_result.payload.get(
                "knowledge_id"
            )
        else:
            top_score = 0.0
            top_id = None

        correct = top_id == expected_id

        query_results.append(
            {
                "query": query,
                "type": "known",
                "expected_id": expected_id,
                "top_id": top_id,
                "top_score": top_score,
                "correct": correct,
            }
        )

        print(
            f"[KNOWN {index:02d}/{len(benchmark)}] "
            f"score={top_score:.4f} | "
            f"{'CORRECT' if correct else 'WRONG'} | "
            f"{query}"
        )

    # ==================================================
    # UNKNOWN QUERIES
    # ==================================================

    print("\n" + "=" * 80)
    print("UNKNOWN / OUT-OF-KB QUERIES")
    print("=" * 80)

    for index, query in enumerate(
        UNKNOWN_QUERIES,
        start=1,
    ):

        query_vector = embedding_model.embed_query(query)

        results = qdrant.search(
            query_vector=query_vector,
            hotel_id=HOTEL_ID,
            top_k=5,
        )

        if results:
            top_result = results[0]

            top_score = float(top_result.score)

            top_id = top_result.payload.get(
                "knowledge_id"
            )
        else:
            top_score = 0.0
            top_id = None

        query_results.append(
            {
                "query": query,
                "type": "unknown",
                "expected_id": None,
                "top_id": top_id,
                "top_score": top_score,
                "correct": None,
            }
        )

        print(
            f"[UNKNOWN {index:02d}/{len(UNKNOWN_QUERIES)}] "
            f"score={top_score:.4f} | "
            f"{query}"
        )

    # ==================================================
    # SPLIT RESULTS
    # ==================================================

    known_results = [
        result
        for result in query_results
        if result["type"] == "known"
    ]

    unknown_results = [
        result
        for result in query_results
        if result["type"] == "unknown"
    ]

    # ==================================================
    # THRESHOLD ANALYSIS
    # ==================================================

    print("\n\n" + "=" * 80)
    print("THRESHOLD ANALYSIS")
    print("=" * 80)

    for threshold in THRESHOLDS:

        # ----------------------------------------------
        # Known queries
        # ----------------------------------------------

        known_accepted = 0
        known_rejected = 0
        known_correct_accepted = 0
        known_wrong_accepted = 0

        for result in known_results:

            if result["top_score"] >= threshold:

                known_accepted += 1

                if result["correct"]:
                    known_correct_accepted += 1
                else:
                    known_wrong_accepted += 1

            else:
                known_rejected += 1

        # ----------------------------------------------
        # Unknown queries
        # ----------------------------------------------

        unknown_accepted = 0
        unknown_rejected = 0

        for result in unknown_results:

            if result["top_score"] >= threshold:
                unknown_accepted += 1
            else:
                unknown_rejected += 1

        # ----------------------------------------------
        # Metrics
        # ----------------------------------------------

        known_total = len(known_results)
        unknown_total = len(unknown_results)

        known_recall = (
            known_correct_accepted / known_total
            if known_total
            else 0.0
        )

        unknown_rejection = (
            unknown_rejected / unknown_total
            if unknown_total
            else 0.0
        )

        false_accept_rate = (
            unknown_accepted / unknown_total
            if unknown_total
            else 0.0
        )

        # ----------------------------------------------
        # Print
        # ----------------------------------------------

        print("\n" + "-" * 70)

        print(
            f"Threshold: {threshold:.2f}"
        )

        print(
            f"Known correctly accepted: "
            f"{known_correct_accepted}/{known_total} "
            f"({known_recall:.2%})"
        )

        print(
            f"Known rejected: "
            f"{known_rejected}/{known_total}"
        )

        print(
            f"Known wrongly accepted: "
            f"{known_wrong_accepted}/{known_total}"
        )

        print(
            f"Unknown correctly rejected: "
            f"{unknown_rejected}/{unknown_total} "
            f"({unknown_rejection:.2%})"
        )

        print(
            f"Unknown falsely accepted: "
            f"{unknown_accepted}/{unknown_total} "
            f"({false_accept_rate:.2%})"
        )

    # ==================================================
    # SCORE RANGES
    # ==================================================

    known_scores = [
        result["top_score"]
        for result in known_results
    ]

    unknown_scores = [
        result["top_score"]
        for result in unknown_results
    ]

    print("\n\n" + "=" * 80)
    print("SCORE RANGES")
    print("=" * 80)

    print(
        f"Known minimum score: "
        f"{min(known_scores):.4f}"
    )

    print(
        f"Known maximum score: "
        f"{max(known_scores):.4f}"
    )

    print(
        f"Unknown minimum score: "
        f"{min(unknown_scores):.4f}"
    )

    print(
        f"Unknown maximum score: "
        f"{max(unknown_scores):.4f}"
    )


if __name__ == "__main__":
    main()