from fastapi.testclient import TestClient
from src.api.main import app

def test_health():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_short_question_validation():
    response = TestClient(app).post("/ask", json={"question": "x"})
    assert response.status_code == 422
