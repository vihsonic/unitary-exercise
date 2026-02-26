"""Integration tests for the FastAPI endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient

from moderation.api.routes import app, service
from moderation.repository import InMemoryJobRepository
from moderation.schemas import JobStatus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
async def client():
    """Provide an async HTTP client wired to the FastAPI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture(autouse=True)
def _reset_repository():
    """Ensure each test starts with a clean job store."""
    repo = service._repository
    if isinstance(repo, InMemoryJobRepository):
        repo._store.clear()


# ---------------------------------------------------------------------------
# POST /moderate
# ---------------------------------------------------------------------------


class TestPostModerate:
    async def test_text_request_returns_202(self, client):
        payload = {
            "text": "Hello world",
            "customer": "test",
            "modality": "text",
            "prediction_type": "policy",
        }
        resp = await client.post("/moderate", json=payload)
        assert resp.status_code == 202

    async def test_text_request_returns_pending_status(self, client):
        payload = {
            "text": "Hello world",
            "customer": "test",
            "modality": "text",
            "prediction_type": "policy",
        }
        resp = await client.post("/moderate", json=payload)
        data = resp.json()
        assert data["status"] == "pending"
        assert data["customer"] == "test"
        assert data["modality"] == "text"
        assert "job_id" in data

    async def test_image_request_returns_202(self, client):
        payload = {
            "url": "https://example.com/img.jpg",
            "customer": "acme",
            "modality": "image",
            "prediction_type": "policy",
        }
        resp = await client.post("/moderate", json=payload)
        assert resp.status_code == 202

    async def test_missing_text_for_text_modality_returns_422(self, client):
        payload = {
            "customer": "test",
            "modality": "text",
            "prediction_type": "policy",
        }
        resp = await client.post("/moderate", json=payload)
        assert resp.status_code == 422

    async def test_missing_url_for_image_modality_returns_422(self, client):
        payload = {
            "customer": "test",
            "modality": "image",
            "prediction_type": "policy",
        }
        resp = await client.post("/moderate", json=payload)
        assert resp.status_code == 422

    async def test_invalid_modality_returns_422(self, client):
        payload = {
            "text": "hello",
            "customer": "test",
            "modality": "audio",
            "prediction_type": "policy",
        }
        resp = await client.post("/moderate", json=payload)
        assert resp.status_code == 422

    async def test_missing_customer_returns_422(self, client):
        payload = {
            "text": "hello",
            "modality": "text",
            "prediction_type": "policy",
        }
        resp = await client.post("/moderate", json=payload)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /moderate/{job_id}
# ---------------------------------------------------------------------------


class TestGetModerate:
    async def test_nonexistent_job_returns_404(self, client):
        resp = await client.get("/moderate/nonexistent-id")
        assert resp.status_code == 404

    async def test_get_after_submit_returns_job(self, client):
        payload = {
            "text": "Test content",
            "customer": "test",
            "modality": "text",
            "prediction_type": "policy",
        }
        post_resp = await client.post("/moderate", json=payload)
        job_id = post_resp.json()["job_id"]

        get_resp = await client.get(f"/moderate/{job_id}")
        assert get_resp.status_code == 200
        data = get_resp.json()
        assert data["job_id"] == job_id
        assert data["customer"] == "test"


# ---------------------------------------------------------------------------
# End-to-end: submit + process + poll
# ---------------------------------------------------------------------------


class TestEndToEnd:
    async def test_submit_process_and_poll(self, client):
        """Submit a job, manually run the background task, then poll."""
        payload = {
            "text": "Check this content",
            "customer": "acme",
            "modality": "text",
            "prediction_type": "policy",
        }
        # Submit
        post_resp = await client.post("/moderate", json=payload)
        job_id = post_resp.json()["job_id"]

        # Manually trigger processing (background tasks don't run in tests)
        from moderation.schemas import ModerationRequest

        request = ModerationRequest(**payload)
        await service.process(job_id, request)

        # Poll
        get_resp = await client.get(f"/moderate/{job_id}")
        data = get_resp.json()
        assert data["status"] == "completed"
        assert data["scores"] is not None
        assert data["policy"] is not None
        assert data["policy"]["hate_speech"] in ["low", "medium", "high"]
        assert data["policy"]["violence"] in ["low", "medium", "high"]
        assert data["policy"]["sexual"] in ["low", "medium", "high"]
        assert data["error"] is None
