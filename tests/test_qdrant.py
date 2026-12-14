from qdrant_client.models import PointStruct

from app.rag.qdrant import QdrantManager


def create_manager() -> QdrantManager:
    manager = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_collection",
    )

    # Make tests isolated when using the persistent Qdrant Docker container.
    collections = manager.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_collection" in names:
        manager.client.delete_collection("test_collection")

    return manager


def test_create_collection():
    manager = create_manager()

    manager.create_collection(vector_size=3)

    collections = manager.client.get_collections()

    names = [collection.name for collection in collections.collections]

    assert "test_collection" in names


def test_create_collection_is_idempotent():
    manager = create_manager()

    manager.create_collection(vector_size=3)
    manager.create_collection(vector_size=3)

    collections = manager.client.get_collections()

    names = [collection.name for collection in collections.collections]

    assert names.count("test_collection") == 1


def test_upsert_points():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    points = [
        PointStruct(
            id="00000000-0000-0000-0000-000000000001",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_1",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
                "question": "What time is check-in?",
                "answer": "Check-in is at 13:00.",
            },
        )
    ]

    manager.upsert_points(points)

    results = manager.client.retrieve(
        collection_name="test_collection",
        ids=["00000000-0000-0000-0000-000000000001"],
    )

    assert len(results) == 1
    assert results[0].payload["knowledge_id"] == "kb_1"


def test_search_filters_by_hotel_id():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    points = [
        PointStruct(
            id="00000000-0000-0000-0000-000000000010",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_a",
                "hotel_id": "hotel_a",
                "status": "approved",
            },
        ),
        PointStruct(
            id="00000000-0000-0000-0000-000000000011",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_b",
                "hotel_id": "hotel_b",
                "status": "approved",
            },
        ),
    ]

    manager.upsert_points(points)

    results = manager.search(
        query_vector=[1.0, 0.0, 0.0],
        hotel_id="hotel_a",
        top_k=5,
    )

    assert len(results) == 1
    assert results[0].payload["knowledge_id"] == "kb_a"


def test_search_returns_only_approved_entries():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    points = [
        PointStruct(
            id="00000000-0000-0000-0000-000000000020",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_approved",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
            },
        ),
        PointStruct(
            id="00000000-0000-0000-0000-000000000021",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_draft",
                "hotel_id": "qusour_el_arab",
                "status": "draft",
            },
        ),
        PointStruct(
            id="00000000-0000-0000-0000-000000000022",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_archived",
                "hotel_id": "qusour_el_arab",
                "status": "archived",
            },
        ),
    ]

    manager.upsert_points(points)

    results = manager.search(
        query_vector=[1.0, 0.0, 0.0],
        hotel_id="qusour_el_arab",
        top_k=5,
    )

    knowledge_ids = {
        result.payload["knowledge_id"]
        for result in results
    }

    assert knowledge_ids == {"kb_approved"}


def test_search_respects_top_k():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    points = [
        PointStruct(
            id=f"00000000-0000-0000-0000-{index:012d}",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": f"kb_{index}",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
            },
        )
        for index in range(5)
    ]

    manager.upsert_points(points)

    results = manager.search(
        query_vector=[1.0, 0.0, 0.0],
        hotel_id="qusour_el_arab",
        top_k=2,
    )

    assert len(results) == 2

def test_upsert_updates_existing_point():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    point_id = "00000000-0000-0000-0000-000000000100"

    manager.upsert_points([
        PointStruct(
            id=point_id,
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_100",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
                "answer": "Check-in is at 13:00.",
            },
        )
    ])

    manager.upsert_points([
        PointStruct(
            id=point_id,
            vector=[0.0, 1.0, 0.0],
            payload={
                "knowledge_id": "kb_100",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
                "answer": "Check-in is at 14:00.",
            },
        )
    ])

    results = manager.client.retrieve(
        collection_name="test_collection",
        ids=[point_id],
    )

    assert len(results) == 1
    assert results[0].payload["answer"] == "Check-in is at 14:00."

def test_search_respects_score_threshold():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    points = [
        PointStruct(
            id="00000000-0000-0000-0000-000000000030",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_exact",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
            },
        ),
        PointStruct(
            id="00000000-0000-0000-0000-000000000031",
            vector=[0.0, 1.0, 0.0],
            payload={
                "knowledge_id": "kb_different",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
            },
        ),
    ]

    manager.upsert_points(points)

    results = manager.search(
        query_vector=[1.0, 0.0, 0.0],
        hotel_id="qusour_el_arab",
        top_k=5,
        score_threshold=0.9,
    )

    knowledge_ids = {
        result.payload["knowledge_id"]
        for result in results
    }

    assert knowledge_ids == {"kb_exact"}

def test_search_returns_empty_when_hotel_has_no_knowledge():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    manager.upsert_points([
        PointStruct(
            id="00000000-0000-0000-0000-000000000040",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_1",
                "hotel_id": "hotel_a",
                "status": "approved",
            },
        )
    ])

    results = manager.search(
        query_vector=[1.0, 0.0, 0.0],
        hotel_id="hotel_b",
        top_k=5,
    )

    assert results == []

def test_search_returns_empty_when_hotel_has_no_knowledge():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    manager.upsert_points([
        PointStruct(
            id="00000000-0000-0000-0000-000000000040",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_1",
                "hotel_id": "hotel_a",
                "status": "approved",
            },
        )
    ])

    results = manager.search(
        query_vector=[1.0, 0.0, 0.0],
        hotel_id="hotel_b",
        top_k=5,
    )

    assert results == []

def test_search_ignores_high_score_draft():
    manager = create_manager()
    manager.create_collection(vector_size=3)

    manager.upsert_points([
        PointStruct(
            id="00000000-0000-0000-0000-000000000050",
            vector=[1.0, 0.0, 0.0],
            payload={
                "knowledge_id": "kb_draft",
                "hotel_id": "qusour_el_arab",
                "status": "draft",
            },
        ),
        PointStruct(
            id="00000000-0000-0000-0000-000000000051",
            vector=[0.9, 0.1, 0.0],
            payload={
                "knowledge_id": "kb_approved",
                "hotel_id": "qusour_el_arab",
                "status": "approved",
            },
        ),
    ])

    results = manager.search(
        query_vector=[1.0, 0.0, 0.0],
        hotel_id="qusour_el_arab",
        top_k=5,
    )

    knowledge_ids = {
        result.payload["knowledge_id"]
        for result in results
    }

    assert knowledge_ids == {"kb_approved"}