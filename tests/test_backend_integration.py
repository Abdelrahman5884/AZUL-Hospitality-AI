from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.clients.backend_client import BackendClient
from app.main import app
from app.schemas.knowledge import KnowledgeEntry, KnowledgeStatus


def test_backend_client_sends_auth_and_ngrok_headers_and_parses_multi_hotel_knowledge():
    client = BackendClient(
        base_url="http://127.0.0.1:8000/",
        api_key="azul_ai_shared_secret_2026",
    )

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "success": True,
        "data": {
            "count": 1,
            "knowledge": [
                {
                    "id": 10,
                    "hotel_id": 1,
                    "category": "dining",
                    "title": "Breakfast",
                    "content": "Served 7-10 AM",
                    "metadata": None,
                    "status": "active",
                    "priority": 8,
                    "qdrant_knowledge_id": None,
                    "synced_to_ai": False,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "hotel": {"id": 1, "name": "Qusour", "slug": "qusour_el_arab"},
                }
            ],
        },
    }

    with patch("app.clients.backend_client.requests.get", return_value=mock_response) as mock_get:
        items = client.get_all_knowledge()

    assert len(items) == 1
    assert items[0].id == 10
    assert items[0].hotel.slug == "qusour_el_arab"

    call_args, call_kwargs = mock_get.call_args
    assert call_args[0] == "http://127.0.0.1:8000/api/v1/ai/knowledge"
    assert call_kwargs["params"] == {"all": "true"}
    assert call_kwargs["headers"]["X-AI-API-KEY"] == "azul_ai_shared_secret_2026"
    assert call_kwargs["headers"]["Authorization"] == "Bearer azul_ai_shared_secret_2026"
    assert call_kwargs["headers"]["ngrok-skip-browser-warning"] == "true"


def test_knowledge_webhook_enforces_secret_and_syncs_and_deletes():
    test_client = TestClient(app)

    payload = {
        "event_id": "11111111-1111-1111-1111-111111111111",
        "event": "created",
        "knowledge": {
            "id": 42,
            "hotel_id": 1,
            "category": "dining",
            "title": "Breakfast",
            "content": "Daily 7-10 AM",
            "metadata": None,
            "status": "active",
            "priority": 8,
            "created_at": "2026-12-12T10:00:00+00:00",
            "updated_at": "2026-12-12T10:00:00+00:00",
            "hotel": {"id": 1, "name": "Qusour", "slug": "qusour_el_arab"},
        },
    }

    # 1. Reject invalid secret
    res_unauth = test_client.post(
        "/api/v1/webhooks/knowledge",
        json=payload,
        headers={"X-Webhook-Secret": "wrong-secret"},
    )
    assert res_unauth.status_code == 401

    fake_entry = KnowledgeEntry(
        knowledge_id=42,
        hotel_slug="qusour_el_arab",
        category="dining",
        question="Breakfast",
        answer="Daily 7-10 AM",
        language="en",
        status=KnowledgeStatus.approved,
    )

    with (
        patch("app.api.webhooks.qdrant_manager.create_collection") as mock_create_col,
        patch("app.api.webhooks.knowledge_base_service.sync_entry", return_value=fake_entry) as mock_sync,
        patch("app.api.webhooks.knowledge_base_service.delete") as mock_delete,
    ):
        # 2. Created event
        res_ok = test_client.post(
            "/api/v1/webhooks/knowledge",
            json=payload,
            headers={"X-Webhook-Secret": "azul_knowledge_webhook_secret_2026"},
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["knowledge_id"] == 42
        assert res_ok.json()["entry_status"] == "approved"
        mock_create_col.assert_called()
        mock_sync.assert_called_once()

        # 3. Deleted event
        del_payload = {
            "event_id": "22222222-2222-2222-2222-222222222222",
            "event": "deleted",
            "knowledge": {
                "id": 42,
                "hotel_id": 1,
                "hotel": {"id": 1, "slug": "qusour_el_arab"},
            },
        }
        res_del = test_client.post(
            "/api/v1/webhooks/knowledge",
            json=del_payload,
            headers={"X-Webhook-Secret": "azul_knowledge_webhook_secret_2026"},
        )
        assert res_del.status_code == 200
        assert res_del.json()["deleted"] is True
        mock_delete.assert_called_once_with(42)


def test_handover_response_and_return_are_resilient_to_fresh_state():
    test_client = TestClient(app)

    res_reply = test_client.post(
        "/handover/77701/response",
        json={"answer": "Breakfast is free!", "staff_id": 5},
    )
    assert res_reply.status_code == 200
    assert res_reply.json()["mode"] == "staff_active"
    assert res_reply.json()["staff_answer"] == "Breakfast is free!"

    res_return = test_client.post("/handover/77701/return")
    assert res_return.status_code == 200
    assert res_return.json()["mode"] == "ai_active"

    # Calling return again is idempotent (no 400 crash)
    res_return_again = test_client.post("/handover/77701/return")
    assert res_return_again.status_code == 200
    assert res_return_again.json()["mode"] == "ai_active"
