import csv
import io
import threading
from time import perf_counter
from unittest.mock import patch

import pytest


def test_long_unbroken_keyword_is_not_quadratic():
    from utils.keywords import terms

    token = "x" * 30000
    start = perf_counter()
    assert terms(token + " user@example.org SQL") == {token, "SQL"}
    assert perf_counter() - start < 1


def test_download_stops_before_exceeding_size_budget(tmp_path):
    from utils import runtime_assets

    path = tmp_path / "label_encoder.pkl"
    with patch.object(runtime_assets.requests, "get") as get:
        get.return_value.__enter__.return_value.iter_content.return_value = [b"x" * 764]
        with pytest.raises(RuntimeError, match="size"):
            runtime_assets.download("https://example.invalid", path)
    assert path.stat().st_size == 0


@pytest.mark.parametrize(
    "payload,status",
    [
        ([], 400),
        (["resume_text"], 400),
        ({"resume_text": 4}, 400),
        ({"resume_text": "x" * 500001}, 413),
    ],
)
def test_invalid_json_stops_before_inference(flask_client, payload, status):
    with patch("app.app.predict_role", side_effect=AssertionError) as predict:
        response = flask_client.post("/predict", json=payload)
        assert response.status_code == status
        predict.assert_not_called()


def test_ready_missing_assets(flask_client, tmp_path, monkeypatch):
    monkeypatch.setenv("SCREENER_RUNTIME_DIR", str(tmp_path))
    assert flask_client.get("/health").status_code == 200
    assert flask_client.get("/ready").status_code == 503
    assert (
        flask_client.post("/predict", json={"resume_text": "Python SQL"}).status_code
        == 503
    )


@pytest.mark.parametrize(
    "failure,status", [(RuntimeError, 503), (TimeoutError, 504), (Exception, 500)]
)
def test_batch_outage_is_not_a_parse_failure(
    flask_client, sample_pdf_bytes, failure, status, caplog
):
    with (
        patch("app.app.extract_text", return_value="Python SQL"),
        patch("app.app.predict_role", side_effect=failure("sensitive-marker")),
    ):
        response = flask_client.post(
            "/batch",
            data={
                "files": (io.BytesIO(sample_pdf_bytes), "cv.pdf"),
                "job_description": "Python",
            },
        )
    assert response.status_code == status
    assert "sensitive-marker" not in response.text + caplog.text


def test_repeated_timeouts_do_not_free_running_capacity():
    from utils.inference import Busy, run

    started, release, cancelled = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def hold():
        started.set()
        release.wait(5)

    try:
        with pytest.raises(TimeoutError):
            run(hold, timeout=0.2)
        assert started.is_set()
        with pytest.raises(TimeoutError):
            run(cancelled.set, timeout=0.03)
        with pytest.raises(Busy):
            run(cancelled.set)
    finally:
        release.set()
    for _ in range(100):
        try:
            assert run(int, "7") == 7
            break
        except Busy:
            cancelled.wait(0.01)
    else:
        pytest.fail("queue never recovered")
    assert not cancelled.is_set()


def test_zero_ties_above_failure_and_safe_csv(flask_client, sample_pdf_bytes):
    from utils.batch import ranked_csv

    with (
        patch("app.app.extract_text", side_effect=["", "Python", "SQL"]),
        patch("app.app.predict_role", return_value={"predicted_role": "SALES"}),
        patch("app.app.match_score", return_value={"score": "0.0%"}),
    ):
        result = flask_client.post(
            "/batch",
            data={
                "files": [
                    (io.BytesIO(sample_pdf_bytes), name)
                    for name in ("bad.pdf", "-a.pdf", "b.pdf")
                ],
                "job_description": "Chef",
            },
        ).get_json()
    assert (result["successful"], result["failed"]) == (2, 1)
    ranked = result["sorted_by_score"]
    assert [row["match_score"] for row in ranked] == [0, 0, None]
    rows = list(csv.reader(io.StringIO(ranked_csv(ranked).decode("utf-8-sig"))))
    assert [row[0] for row in rows[1:]] == ["'-a.pdf", "b.pdf", "bad.pdf"]


def test_http_exceptions_keep_status(flask_client):
    with patch.dict(flask_client.application.config, MAX_CONTENT_LENGTH=12):
        assert (
            flask_client.post("/predict", json={"resume_text": "Python"}).status_code
            == 413
        )
    assert flask_client.get("/match").status_code == 405


def test_batch_deadline_stops_remaining_work():
    from utils.batch import screen_batch

    with (
        patch("utils.batch.monotonic", side_effect=[1, 3]),
        patch("app.app._process_single_resume") as process,
    ):
        with pytest.raises(TimeoutError):
            screen_batch(
                [("a.pdf", b""), ("b.pdf", b"")], "Python", process, deadline=2
            )
        process.assert_called_once_with(b"", "a.pdf", "Python")
