


import pytest
from fastapi.testclient import TestClient
from app.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["models_loaded"] is True

def test_predict(client):
    response = client.post(
        "/predict",
        json={
            "text": "I was charged twice. This is extremely urgent."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["category"] == "Billing"
    assert data["priority"] == "High"
    assert 0 <= data["confidence"] <= 1

def test_empty_text(client):
    response = client.post(
        "/predict",
        json={"text": ""}
    )

    assert response.status_code == 422

def test_missing_text(client):
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422

def test_whitespace_text(client):
    response = client.post(
        "/predict",
        json={"text": "   "}
    )

    assert response.status_code == 422
