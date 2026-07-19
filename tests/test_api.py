from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_home_status_code():
    """
    Test that the root endpoint returns HTTP 200.
    """
    response = client.get("/")

    assert response.status_code == 200


def test_home_response_message():
    """
    Test that the root endpoint returns the expected message.
    """
    response = client.get("/")

    assert response.json() == {
        "message": "Medical No-Show Prediction API is running."
    }


def test_docs_endpoint():
    """
    Test that Swagger UI is available.
    """
    response = client.get("/docs")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_openapi_schema():
    """
    Test that the OpenAPI schema is generated successfully.
    """
    response = client.get("/openapi.json")

    assert response.status_code == 200

    data = response.json()

    assert "openapi" in data
    assert "paths" in data
    assert "/predict" in data["paths"]


def test_openapi_schema_has_health_endpoint():
    """
    Test that the /health endpoint is registered in the OpenAPI schema.
    """
    response = client.get("/openapi.json")
    data = response.json()

    assert "/health" in data["paths"]


def test_predict_endpoint_registered_as_post():
    """
    Test that /predict only accepts POST requests, not GET.
    """
    response = client.get("/predict")

    assert response.status_code == 405


def test_nonexistent_endpoint_returns_404():
    """
    Test that requesting an undefined route returns HTTP 404.
    """
    response = client.get("/this-route-does-not-exist")

    assert response.status_code == 404


def test_response_headers_content_type():
    """
    Test that the root endpoint returns a JSON content type.
    """
    response = client.get("/")

    assert "application/json" in response.headers["content-type"]