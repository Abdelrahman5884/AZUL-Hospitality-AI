from unittest.mock import Mock

from app.rag.retrieval import Retriever


def make_retriever():
    qdrant = Mock()
    embedding_model = Mock()

    embedding_model.embed_query.return_value = [
        0.1,
        0.2,
        0.3,
    ]

    qdrant.search.return_value = []

    return Retriever(
        qdrant=qdrant,
        embedding_model=embedding_model,
    ), qdrant, embedding_model


def make_result(
    knowledge_id="kb_1",
    question="What time is check-in?",
    answer="Check-in is at 13:00.",
    category="check_in_out",
    subcategory="check_in",
    language="en",
    priority="high",
    score=0.95,
):
    result = Mock()
    result.payload = {
        "knowledge_id": knowledge_id,
        "question": question,
        "answer": answer,
        "category": category,
        "subcategory": subcategory,
        "language": language,
        "priority": priority,
    }
    result.score = score
    return result


def test_retrieve_embeds_query():
    retriever, qdrant, embedding_model = make_retriever()

    retriever.retrieve(
        query="What time is check-in?",
        hotel_id="qusour_el_arab",
        top_k=5,
    )

    embedding_model.embed_query.assert_called_once_with(
        "What time is check-in?"
    )


def test_retrieve_passes_embedding_to_qdrant():
    retriever, qdrant, embedding_model = make_retriever()

    retriever.retrieve(
        query="What time is check-in?",
        hotel_id="qusour_el_arab",
        top_k=5,
    )

    qdrant.search.assert_called_once_with(
        query_vector=[0.1, 0.2, 0.3],
        hotel_id="qusour_el_arab",
        top_k=5,
    )


def test_retrieve_passes_top_k_to_qdrant():
    retriever, qdrant, embedding_model = make_retriever()

    retriever.retrieve(
        query="Where is the hotel?",
        hotel_id="qusour_el_arab",
        top_k=2,
    )

    qdrant.search.assert_called_once_with(
        query_vector=[0.1, 0.2, 0.3],
        hotel_id="qusour_el_arab",
        top_k=2,
    )


def test_retrieve_returns_clean_dictionary():
    retriever, qdrant, embedding_model = make_retriever()

    qdrant.search.return_value = [
        make_result(
            knowledge_id="kb_checkin",
            question="What time is check-in?",
            answer="Check-in is at 13:00.",
            score=0.91,
        )
    ]

    results = retriever.retrieve(
        query="When can I check in?",
        hotel_id="qusour_el_arab",
        top_k=5,
    )

    assert results == [
        {
            "knowledge_id": "kb_checkin",
            "question": "What time is check-in?",
            "answer": "Check-in is at 13:00.",
            "category": "check_in_out",
            "subcategory": "check_in",
            "language": "en",
            "priority": "high",
            "score": 0.91,
        }
    ]


def test_retrieve_returns_multiple_results():
    retriever, qdrant, embedding_model = make_retriever()

    qdrant.search.return_value = [
        make_result(
            knowledge_id="kb_1",
            score=0.95,
        ),
        make_result(
            knowledge_id="kb_2",
            question="What time is breakfast?",
            answer="Breakfast is from 07:00 to 10:00.",
            category="food_and_beverage",
            subcategory="breakfast",
            priority="high",
            score=0.88,
        ),
    ]

    results = retriever.retrieve(
        query="What are the hotel timings?",
        hotel_id="qusour_el_arab",
        top_k=5,
    )

    assert len(results) == 2
    assert results[0]["knowledge_id"] == "kb_1"
    assert results[1]["knowledge_id"] == "kb_2"


def test_retrieve_handles_missing_payload():
    retriever, qdrant, embedding_model = make_retriever()

    result = Mock()
    result.payload = None
    result.score = 0.75

    qdrant.search.return_value = [result]

    results = retriever.retrieve(
        query="test",
        hotel_id="qusour_el_arab",
    )

    assert results == [
        {
            "knowledge_id": None,
            "question": None,
            "answer": None,
            "category": None,
            "subcategory": None,
            "language": None,
            "priority": None,
            "score": 0.75,
        }
    ]


def test_retrieve_converts_score_to_float():
    retriever, qdrant, embedding_model = make_retriever()

    qdrant.search.return_value = [
        make_result(score=1),
    ]

    results = retriever.retrieve(
        query="test",
        hotel_id="qusour_el_arab",
    )

    assert results[0]["score"] == 1.0
    assert isinstance(results[0]["score"], float)


def test_retrieve_returns_empty_list_when_nothing_matches():
    retriever, qdrant, embedding_model = make_retriever()

    qdrant.search.return_value = []

    results = retriever.retrieve(
        query="Something unrelated",
        hotel_id="qusour_el_arab",
    )

    assert results == []