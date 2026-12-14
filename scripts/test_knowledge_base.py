import pytest

from app.rag.embeddings import BGE_M3_Embedding
from app.rag.qdrant import QdrantManager
from app.schemas.knowledge import KnowledgeEntry
from app.schemas.knowledge import KnowledgeEntry, KnowledgeStatus
from app.services.knowledge_base import KnowledgeBaseService
from app.rag.retrieval import Retriever


def test_create_prevents_duplicate_question():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    # Clean test collection
    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    first_entry = KnowledgeEntry(
        id="kb_test_001",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-in?",
        answer="Check-in is at 13:00.",
        language="en",
        status="approved",
    )

    second_entry = KnowledgeEntry(
        id="kb_test_002",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="  what   time is check-in?  ",
        answer="Check-in is at 13:00.",
        language="en",
        status="approved",
    )

    # First one should be created
    service.create(first_entry)

    # Second one should be rejected
    with pytest.raises(ValueError, match="same question"):
        service.create(second_entry)



def test_get_knowledge_by_id():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entry = KnowledgeEntry(
        id="kb_test_003",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-in?",
        answer="Check-in is at 13:00.",
        language="en",
        status="approved",
    )

    service.create(entry)

    result = service.get("kb_test_003")

    assert result is not None
    assert result.id == "kb_test_003"
    assert result.hotel_id == "qusour_el_arab"
    assert result.question == "What time is check-in?"
    assert result.answer == "Check-in is at 13:00."


def test_list_knowledge_by_hotel():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entries = [
        KnowledgeEntry(
            id="kb_test_010",
            hotel_id="qusour_el_arab",
            category="check_in_out",
            question="What time is check-in?",
            answer="Check-in is at 13:00.",
            language="en",
            status="approved",
        ),
        KnowledgeEntry(
            id="kb_test_011",
            hotel_id="qusour_el_arab",
            category="check_in_out",
            question="What time is check-out?",
            answer="Check-out is at 11:00.",
            language="en",
            status="approved",
        ),
        KnowledgeEntry(
            id="kb_test_012",
            hotel_id="another_hotel",
            category="hotel_info",
            question="Where is the hotel?",
            answer="Cairo.",
            language="en",
            status="approved",
        ),
    ]

    for entry in entries:
        service.create(entry)

    result = service.list_by_hotel("qusour_el_arab")

    assert len(result) == 2

    knowledge_ids = {entry.id for entry in result}

    assert knowledge_ids == {
        "kb_test_010",
        "kb_test_011",
    }



def test_update_knowledge_answer():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entry = KnowledgeEntry(
        id="kb_update_001",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-in?",
        answer="Check-in is at 13:00.",
        language="en",
        status="approved",
    )

    service.create(entry)

    updated_entry = KnowledgeEntry(
        id="kb_update_001",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-in?",
        answer="Check-in is at 14:00.",
        language="en",
        status="approved",
    )

    result = service.update(updated_entry)

    assert result.answer == "Check-in is at 14:00."

    stored = service.get("kb_update_001")

    assert stored is not None
    assert stored.answer == "Check-in is at 14:00."


def test_update_knowledge_question():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entry = KnowledgeEntry(
        id="kb_update_002",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-in?",
        answer="Check-in is at 13:00.",
        language="en",
        status="approved",
    )

    service.create(entry)

    updated_entry = KnowledgeEntry(
        id="kb_update_002",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time does check-in start?",
        answer="Check-in is at 13:00.",
        language="en",
        status="approved",
    )

    service.update(updated_entry)

    stored = service.get("kb_update_002")

    assert stored is not None
    assert stored.question == "What time does check-in start?"


def test_update_prevents_duplicate_question():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    first_entry = KnowledgeEntry(
        id="kb_update_003",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-in?",
        answer="Check-in is at 13:00.",
        language="en",
        status="approved",
    )

    second_entry = KnowledgeEntry(
        id="kb_update_004",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-out?",
        answer="Check-out is at 11:00.",
        language="en",
        status="approved",
    )

    service.create(first_entry)
    service.create(second_entry)

    duplicate_update = KnowledgeEntry(
        id="kb_update_004",
        hotel_id="qusour_el_arab",
        category="check_in_out",
        question="What time is check-in?",
        answer="Some other answer.",
        language="en",
        status="approved",
    )

    with pytest.raises(ValueError, match="same question"):
        service.update(duplicate_update)

def test_delete_knowledge():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entry = KnowledgeEntry(
        id="kb_delete_test_001",
        hotel_id="qusour_el_arab",
        category="test",
        question="What is the delete test question?",
        answer="Delete me",
        language="en",
        status=KnowledgeStatus.approved,
    )

    service.create(entry)

    # تأكد إن الـ entry موجود
    assert service.get(entry.id) is not None

    # Delete
    service.delete(entry.id)

    # تأكد إنه اتمسح
    assert service.get(entry.id) is None


def test_approve_knowledge():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entry = KnowledgeEntry(
        id="kb_approve_test_001",
        hotel_id="qusour_el_arab",
        category="test",
        question="What is the approve test question?",
        answer="This answer is waiting for approval.",
        language="en",
        status=KnowledgeStatus.draft,
    )

    service.create(entry)

    # Before approval
    created = service.get(entry.id)
    assert created is not None
    assert created.status == KnowledgeStatus.draft

    # Approve
    approved = service.approve(entry.id)

    assert approved.status == KnowledgeStatus.approved

    # Verify from Qdrant / service
    result = service.get(entry.id)

    assert result is not None
    assert result.status == KnowledgeStatus.approved


def test_reject_knowledge():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entry = KnowledgeEntry(
        id="kb_reject_test_001",
        hotel_id="qusour_el_arab",
        category="test",
        question="What is the reject test question?",
        answer="This answer will be rejected.",
        language="en",
        status=KnowledgeStatus.draft,
    )

    service.create(entry)

    # قبل الـ Reject
    created = service.get(entry.id)
    assert created is not None
    assert created.status == KnowledgeStatus.draft

    # Reject
    rejected = service.reject(entry.id)

    assert rejected.status == KnowledgeStatus.archived

    # نتأكد إن الحالة اتحدثت فعلًا في Qdrant
    result = service.get(entry.id)

    assert result is not None
    assert result.status == KnowledgeStatus.archived



def test_archived_knowledge_is_not_retrieved():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    retriever = Retriever(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    approved_entry = KnowledgeEntry(
        id="kb_retrieval_approved_001",
        hotel_id="qusour_el_arab",
        category="test",
        question="What time does the hotel restaurant open?",
        answer="The restaurant opens at 7 AM.",
        language="en",
        status=KnowledgeStatus.approved,
    )

    archived_entry = KnowledgeEntry(
        id="kb_retrieval_archived_001",
        hotel_id="qusour_el_arab",
        category="test",
        question="What time does the hotel restaurant close?",
        answer="The restaurant closes at 11 PM.",
        language="en",
        status=KnowledgeStatus.archived,
    )

    service.create(approved_entry)
    service.create(archived_entry)

    results = retriever.retrieve(
        query="What time does the hotel restaurant open?",
        hotel_id="qusour_el_arab",
        top_k=5,
    )

    knowledge_ids = [result["knowledge_id"] for result in results]

    assert approved_entry.id in knowledge_ids
    assert archived_entry.id not in knowledge_ids

def test_create_from_handover():
    qdrant = QdrantManager(
        url="http://localhost:6333",
        api_key=None,
        collection_name="test_knowledge_base",
    )

    collections = qdrant.client.get_collections()
    names = [collection.name for collection in collections.collections]

    if "test_knowledge_base" in names:
        qdrant.client.delete_collection("test_knowledge_base")

    qdrant.create_collection(vector_size=1024)

    embedding_model = BGE_M3_Embedding()

    service = KnowledgeBaseService(
        qdrant=qdrant,
        embedding_model=embedding_model,
    )

    entry = service.create_from_handover(
        hotel_id="test_hotel",
        guest_question="Do you offer airport pickup?",
        staff_answer="Yes, airport pickup is available for $20.",
    )

    assert entry.status == KnowledgeStatus.draft
    assert entry.hotel_id == "test_hotel"
    assert entry.question == "Do you offer airport pickup?"
    assert entry.answer == "Yes, airport pickup is available for $20."

    saved = service.get(entry.id)

    assert saved is not None
    assert saved.status == KnowledgeStatus.draft
    assert saved.question == "Do you offer airport pickup?"
    assert saved.answer == "Yes, airport pickup is available for $20."