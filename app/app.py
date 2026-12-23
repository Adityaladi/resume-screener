"""Flask adapter for the shared screening pipeline."""

import os
import sys
from pathlib import Path
from time import monotonic

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

if not __package__:  # Direct invocation: python app/app.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import diagnostics
from app.monitoring import DriftMonitor
from app.security import SecurityConfig, init_security, rate_limit, require_api_key
from config.categories import VALID_CATEGORIES
from utils.batch import screen_batch, screen_one
from utils.evidence import analyze
from utils.inference import run
from utils.parser import extract_resume as extract_text
from utils.screener import match_score, predict_role, runtime_labels
from utils.validation import (
    InputValidationError,
    TooLarge,
    pdf_text,
    validate_filename,
    validate_job,
    validate_resume,
    zip_pdfs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
init_security(app)
DRIFT_BASELINE_PATH = Path(
    os.environ.get("DRIFT_BASELINE_PATH", PROJECT_ROOT / "models" / "baseline.json")
)
_drift_monitor = DriftMonitor(
    VALID_CATEGORIES, runtime_labels=runtime_labels, window=10000
)
BATCH_SECONDS = 120

app.add_url_rule("/health", view_func=diagnostics.health)
app.add_url_rule("/ready", view_func=diagnostics.ready)


@app.get("/monitoring/drift")
@rate_limit
@require_api_key
def monitoring_drift():
    return diagnostics.monitoring_drift(_drift_monitor, DRIFT_BASELINE_PATH)


@app.errorhandler(Exception)
def handle_error(error):
    if isinstance(error, HTTPException):
        response = error.get_response()
        response.set_data(app.json.dumps({"error": error.name}))
        response.content_type = "application/json"
        return response
    if isinstance(error, TooLarge):
        return jsonify(error="Upload too large."), 413
    if isinstance(error, InputValidationError):
        return jsonify(error=str(error)), 400
    if isinstance(error, ValueError):
        return jsonify(error="Invalid input. Check PDF text or job_description."), 400
    if isinstance(error, TimeoutError):
        return jsonify(error="Inference timed out."), 504
    if isinstance(error, RuntimeError):
        return jsonify(error="Inference unavailable. Retry later."), 503
    app.logger.error("Unexpected screening failure")
    return jsonify(error="Internal server error."), 500


def _screen(resume, job, include_evidence=False):
    text = (
        pdf_text(*resume, extractor=extract_text)
        if isinstance(resume, tuple)
        else resume
    )
    if job is not None:
        result = match_score(text, job)
        if include_evidence:
            return {**result, "requirements": analyze(text, job)}
        return result
    result = predict_role(text)
    _drift_monitor.record_prediction(result["predicted_role"])
    return result


def _single(matching: bool):
    if request.is_json:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise InputValidationError("Expected a JSON object.")
        resume = validate_resume(data.get("resume_text"))
    else:
        data = request.form
        files = request.files.getlist("file")
        if len(files) != 1 or not files[0].filename:
            raise InputValidationError("Provide one PDF file or JSON resume_text.")
        resume = (files[0].read(), files[0].filename)
    job = validate_job(data.get("job_description")) if matching else None
    if matching and "include_evidence" in data:
        flag = data["include_evidence"]
        if not request.is_json and flag in ("true", "false"):
            flag = flag == "true"
        if type(flag) is not bool:
            raise InputValidationError("include_evidence must be true or false.")
        if flag:
            # Keep requirement, status and excerpt together in raw HTTP viewers.
            review = run(_screen, resume, job, True)
            body = app.json.dumps(review, indent=2, sort_keys=False, ensure_ascii=False)
            return app.response_class(
                body.encode("utf-8", errors="backslashreplace"),
                mimetype="application/json",
            )
    return jsonify(run(_screen, resume, job))


@app.post("/predict")
@rate_limit
@require_api_key
def predict():
    return _single(False)


@app.post("/match")
@rate_limit
@require_api_key
def match():
    return _single(True)


def _process_single_resume(
    file_bytes: bytes, filename: str, job_description: str
) -> dict:
    return screen_one(
        file_bytes,
        filename,
        job_description,
        extractor=extract_text,
        predict=predict_role,
        match=match_score,
        record=_drift_monitor.record_prediction,
    )


def _batch(files, archive, job, deadline):
    if archive:
        files = zip_pdfs(*archive)
    return screen_batch(files, job, _process_single_resume, deadline)


@app.post("/batch")
@rate_limit
@require_api_key
def batch():
    deadline = monotonic() + BATCH_SECONDS
    job = validate_job(request.form.get("job_description"))
    archives = request.files.getlist("zip_file")
    uploads = request.files.getlist("files")
    if len(archives) > 1 or (archives and uploads):
        raise InputValidationError("Provide one ZIP or PDF files.")
    if len(uploads) > SecurityConfig.MAX_BATCH_FILES:
        raise InputValidationError("Too many files.")
    archive = (archives[0].read(), archives[0].filename) if archives else None
    files = [
        (validate_filename(f.filename), f.read())
        for f in uploads
        if f.filename and f.filename.lower().endswith(".pdf")
    ]
    if not archive and not files:
        raise InputValidationError("Provide PDF files or a ZIP.")
    return jsonify(
        run(_batch, files, archive, job, deadline, timeout=deadline - monotonic())
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")))
