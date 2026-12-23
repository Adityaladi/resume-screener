import pytest


def test_demo_access_and_isolation(monkeypatch):
    from app import demo

    monkeypatch.delenv("DEMO_PASSWORD", raising=False)
    with pytest.raises(RuntimeError):
        demo.create_app()
    monkeypatch.setenv("DEMO_PASSWORD", "x" * 40)
    monkeypatch.setattr(demo, "examples", list)
    client = demo.create_app().test_client()
    assert client.get("/").status_code == 401
    assert client.get("/", auth=("viewer", "wrong")).status_code == 401
    result = client.get("/", auth=("viewer", "x" * 40))
    assert result.status_code == 200 and b"unavailable" in result.data
    assert result.headers["Cache-Control"] == "no-store"
    assert client.post("/", data=b"synthetic").status_code == 405
    for path in ("/match", "/predict", "/batch", "/static/file"):
        assert client.get(path).status_code == 404
