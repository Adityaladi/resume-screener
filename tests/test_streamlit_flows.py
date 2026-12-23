"""Streamlit sessions using synthetic uploads and stubbed inference/HTTP only."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from utils import screener

RESUME = "Software engineer developing Python web services and SQL databases. " * 4
JOB = "Develop Python services and design SQL databases for web applications."
PREDICTION = {
    "predicted_role": "Engineer",
    "confidence": "32%",
    "top_3": [{"role": "Analyst", "confidence": "40%"}],
}
MATCH = {
    "score": "83%",
    "matching_keywords": ["SQL"],
    "missing_keywords": [],
    "recommendation": "Strong match in wording.",
}
ZERO = {
    "filename": "zero.pdf",
    "match_score": 0,
    "status": "Success",
    "predicted_role": "Engineer",
    "error": None,
}
FAILED = {
    "filename": "bad.pdf",
    "match_score": None,
    "status": "Failed",
    "predicted_role": None,
    "error": "Unreadable",
}
BATCH = {
    "results": [FAILED, ZERO],
    "sorted_by_score": [ZERO, FAILED],
    "successful": 1,
    "failed": 1,
}


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.delenv("USE_API", raising=False)
    monkeypatch.setenv("API_CLIENT_KEY", "synthetic")
    monkeypatch.setenv("API_KEY_HEADER", "X-Test")
    monkeypatch.setattr(
        requests, "get", Mock(side_effect=AssertionError("unexpected GET"))
    )
    monkeypatch.setattr(
        requests, "post", Mock(side_effect=AssertionError("unexpected POST"))
    )
    monkeypatch.setattr(
        screener, "_load_models", Mock(side_effect=AssertionError("model load"))
    )
    # Both initial rendering and widget reruns exceeded 3 s on Docker.
    # This harness budget is independent of the tested request deadlines.
    return AppTest.from_file(
        str(Path(__file__).parents[1] / "app/streamlit_app.py"), default_timeout=20
    )


def upload(monkeypatch, key, name, data):
    file = SimpleNamespace(name=name, size=len(data), getvalue=Mock(return_value=data))
    monkeypatch.setattr(
        st, "file_uploader", lambda *a, **kw: file if kw["key"] == key else None
    )
    return file


def test_standalone_predict_vote_and_probability(ui, monkeypatch):
    predict = Mock(return_value=PREDICTION)
    monkeypatch.setattr(screener, "predict_role", predict)
    ui.run().text_area(key="text_predict").input(RESUME)
    ui.button[0].click().run()
    assert not ui.exception
    predict.assert_called_once_with(RESUME.strip())
    assert ui.metric[0].value == "32%"
    assert any("vote" in item.value.lower() for item in ui.info)
    assert any("probability" in item.value.lower() for item in ui.markdown)


def test_invalid_standalone_pdf(ui, monkeypatch):
    upload(monkeypatch, "pdf_match", "invalid.pdf", b"private")
    ui.run().text_area(key="jd_text").input(JOB)
    ui.button[1].click().run()
    assert not ui.exception and ui.error
    assert "private" not in ui.error[0].value


@pytest.mark.parametrize("failure", [TimeoutError, RuntimeError])
def test_inference_error_is_safe(ui, monkeypatch, failure):
    from utils import inference

    run = Mock(side_effect=failure("private"))
    monkeypatch.setattr(inference, "run", run)
    ui.run().text_area(key="text_match").input(RESUME)
    ui.text_area(key="jd_text").input(JOB)
    ui.button[1].click().run()
    assert not ui.exception and ui.error
    assert "private" not in ui.error[0].value
    run.assert_called_once_with(screener.match_score, RESUME.strip(), JOB, timeout=30)


def test_standalone_batch_csv_matches_table(ui, monkeypatch):
    from utils import batch, inference, validation

    files = [("bad.pdf", b"bad"), ("zero.pdf", b"zero")]
    unpack = Mock(return_value=files)
    monkeypatch.setattr(validation, "zip_pdfs", unpack)
    screen = Mock(return_value=BATCH)
    monkeypatch.setattr(batch, "screen_batch", screen)
    run = Mock(wraps=inference.run)
    monkeypatch.setattr(inference, "run", run)
    download = Mock()
    monkeypatch.setattr(st, "download_button", download)
    upload(monkeypatch, "zip_batch", "example.zip", b"synthetic")
    ui.run().text_area(key="batch_jd_text").input(JOB)
    ui.button[2].click().run()
    assert not ui.exception and not ui.error
    unpack.assert_called_once_with(b"synthetic", "example.zip")
    assert run.call_count == 1 and run.call_args.kwargs["timeout"] == 120
    assert screen.call_args.args == (files, JOB)
    assert screen.call_args.kwargs["deadline"] > 0
    assert ui.dataframe[0].value["Filename"].tolist() == ["zero.pdf", "bad.pdf"]
    csv = download.call_args.kwargs["data"]
    assert csv.index(b"zero.pdf") < csv.index(b"bad.pdf")


def test_api_failure_never_runs_local_prediction(ui, monkeypatch):
    monkeypatch.setenv("USE_API", "true")
    monkeypatch.setattr(requests, "post", Mock(return_value=Mock(status_code=503)))
    predict = Mock()
    monkeypatch.setattr(screener, "predict_role", predict)
    ui.run().text_area(key="text_predict").input(RESUME)
    ui.button[0].click().run()
    assert not ui.exception and "503" in ui.error[0].value
    predict.assert_not_called()


@pytest.mark.parametrize("remote", [True, False])
def test_requirement_review(ui, monkeypatch, remote):
    cv = "Used Git for 2 years."
    job = "Use Git for 3 years."
    row = {
        "requirement": job,
        "status": "partially evidenced",
        "evidence": cv,
        "start": 0,
        "end": len(cv),
    }
    send = Mock(
        return_value=Mock(
            status_code=200, json=lambda: {**MATCH, "requirements": [row]}
        )
    )
    monkeypatch.setenv("USE_API", str(remote).lower())
    monkeypatch.setattr(requests, "post", send)
    monkeypatch.setattr(screener, "match_score", Mock(return_value=MATCH))
    ui.run().text_area(key="text_match").input(cv)
    ui.text_area(key="jd_text").input(job)
    ui.checkbox(key="include_evidence").check()
    ui.button[1].click().run()
    assert ui.text_area(key="text_match").value == cv
    assert ui.text_area(key="jd_text").value == job
    assert not ui.exception
    assert {cv, job, "partially evidenced"} <= {item.value for item in ui.text}
    assert any("Check the duration" in item.value for item in ui.caption)
    if remote:
        assert send.call_args.kwargs["json"]["include_evidence"] is True
    else:
        send.assert_not_called()


def test_api_match_text(ui, monkeypatch):
    monkeypatch.setenv("USE_API", "true")
    send = Mock(return_value=Mock(status_code=200, json=lambda: MATCH))
    monkeypatch.setattr(requests, "post", send)
    ui.run().text_area(key="text_match").input(RESUME.strip())
    ui.text_area(key="jd_text").input(JOB)
    ui.button[1].click().run()
    assert not ui.exception and ui.success
    assert send.call_args.kwargs["json"] == {
        "resume_text": RESUME.strip(),
        "job_description": JOB,
    }


@pytest.mark.parametrize(
    "route, result", [("predict", PREDICTION), ("match", MATCH), ("batch", BATCH)]
)
def test_api_upload_original_bytes(ui, monkeypatch, route, result):
    monkeypatch.setenv("USE_API", "true")
    send = Mock(return_value=Mock(status_code=200, json=lambda: result))
    monkeypatch.setattr(requests, "post", send)
    batch = route == "batch"
    ext = "zip" if batch else "pdf"
    data = b"PK\x03\x04synthetic" if batch else b"%PDF-1.4\nsynthetic"
    file = upload(monkeypatch, f"{ext}_{route}", "test." + ext, data)
    ui.run()
    if route != "predict":
        ui.text_area(key="batch_jd_text" if batch else "jd_text").input(JOB)
    ui.button[["predict", "match", "batch"].index(route)].click().run()
    assert not ui.exception and not ui.error
    file.getvalue.assert_called_once()
    assert send.call_args.args[0].endswith("/" + route)
    options = send.call_args.kwargs
    assert options["headers"] == {"X-Test": "synthetic"}
    assert options["timeout"] == (120 if batch else 30)
    assert options["files"] == {
        "zip_file" if batch else "file": (file.name, data, "application/" + ext)
    }
    if route != "predict":
        assert options["data"] == {"job_description": JOB}
    if batch:
        assert ui.dataframe[0].value["Filename"].tolist() == ["zero.pdf", "bad.pdf"]
        assert (
            "1 successful" in ui.success[-1].value
            and "1 failed" in ui.success[-1].value
        )
        assert "0.0%" in ui.info[-1].value
