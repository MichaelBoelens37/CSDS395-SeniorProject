from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_ok():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_echo_returns_message_and_length():
    res = client.post("/api/echo", json={"message": "hello"})
    assert res.status_code == 200
    assert res.json() == {"message": "hello", "length": 5}


def test_echo_rejects_empty_message():
    res = client.post("/api/echo", json={"message": ""})
    assert res.status_code == 422


def test_echo_rejects_missing_field():
    res = client.post("/api/echo", json={})
    assert res.status_code == 422
