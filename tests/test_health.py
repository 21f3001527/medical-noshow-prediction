from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_status_code():
    """
    Test that the /health endpoint returns HTTP 200.
    """
    response = client.get("/health")

    assert response.status_code == 200


def test_health_response_body():
    """
    Test that the /health endpoint returns the expected status field.
    """
    response = client.get("/health")
    data = response.json()

    assert data == {"status": "healthy"}


def test_health_response_content_type():
    """
    Test that the /health endpoint returns JSON content.
    """
    response = client.get("/health")

    assert "application/json" in response.headers["content-type"]


def test_health_only_accepts_get():
    """
    Test that /health does not accept POST requests.
    """
    response = client.post("/health")

    assert response.status_code == 405


def test_health_response_time_is_fast():
    """
    Test that the /health endpoint responds quickly, as expected for a
    lightweight liveness check (should not depend on model inference).
    """
    import time

    start = time.time()
    client.get("/health")
    elapsed = time.time() - start

    assert elapsed < 1.0