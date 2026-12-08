from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_index():
    res = client.get("/")
    assert res.status_code == 200
    assert "Kolam Studio" in res.text


def test_generate_diamond():
    res = client.post(
        "/api/v1/generate",
        json={"n": 19, "count": 2, "symmetry": "d2", "method": "learned", "single_stroke": True, "liked": []},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["designs"]) == 2
    for d in data["designs"]:
        assert d["lines"] == 1
        assert d["svg"].startswith("<svg")
        assert isinstance(d["choices"], list)


def test_generate_square():
    res = client.post(
        "/api/v1/kolams/generate",
        json={"grid": 5, "count": 4, "symmetry": "full", "single_line": False, "seed": 42},
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["kolams"]) == 4
    for k in data["kolams"]:
        assert k["grid"] == 5
        assert k["svg"].startswith("<svg")
