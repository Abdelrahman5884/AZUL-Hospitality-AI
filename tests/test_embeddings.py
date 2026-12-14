import numpy as np

from app.rag.embeddings import BGE_M3_Embedding


def test_embed_documents_returns_numpy_array():
    embedding = BGE_M3_Embedding()

    result = embedding.embed_documents([
        "What time is check-in?",
        "What time is check-out?",
    ])

    assert isinstance(result, np.ndarray)
    assert result.shape[0] == 2


def test_embed_query_returns_numpy_array():
    embedding = BGE_M3_Embedding()

    result = embedding.embed_query(
        "What time is check-in?"
    )

    assert isinstance(result, np.ndarray)
    assert result.ndim == 1


def test_embed_documents_returns_one_vector_per_text():
    embedding = BGE_M3_Embedding()

    texts = [
        "What time is check-in?",
        "Do you have free WiFi?",
        "Is breakfast included?",
    ]

    result = embedding.embed_documents(texts)

    assert result.shape[0] == len(texts)


def test_embedding_dimension_is_1024():
    embedding = BGE_M3_Embedding()

    result = embedding.embed_query(
        "What time is check-in?"
    )

    assert result.shape[0] == 1024


def test_embeddings_are_normalized():
    embedding = BGE_M3_Embedding()

    result = embedding.embed_query(
        "What time is check-in?"
    )

    norm = np.linalg.norm(result)

    assert np.isclose(norm, 1.0, atol=1e-5)