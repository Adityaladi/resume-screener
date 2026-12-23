"""Server-side HTTP client for the optional Streamlit API mode."""

import os
import re

import requests


class APIError(RuntimeError):
    """A message safe to display without exposing request or response data."""


_ERRORS = {
    400: "Check the resume, file format and job description.",
    401: "Authentication failed. Check the server-side client key.",
    413: "Upload too large. Reduce the file size.",
    429: "Too many requests. Try again later.",
    503: "Screening is unavailable. Try again later.",
    504: "Screening timed out. Try again later.",
}


def _headers() -> dict[str, str]:
    key = os.getenv("API_CLIENT_KEY", "").strip()
    if key:
        return {os.getenv("API_KEY_HEADER", "X-API-Key"): key}
    if os.getenv("API_KEY_REQUIRED", "true").strip().lower() in {
        "false",
        "0",
        "no",
        "off",
    }:
        return {}
    raise APIError("Configure API_CLIENT_KEY on the Streamlit server.")


def _percentage(value: object) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"\d{1,3}(?:\.\d+)?%", value) is not None
        and float(value[:-1]) <= 100
    )


def _batch_row(row: object) -> bool:
    if not isinstance(row, dict) or not isinstance(row.get("filename"), str):
        return False
    if not isinstance(row.get("status"), str):
        return False
    score = row["match_score"]
    if score is None:
        return row["predicted_role"] is None
    return (
        type(score) in (int, float)
        and 0 <= score <= 100
        and isinstance(row["predicted_role"], str)
    )


def _valid(route: str, body: dict) -> bool:
    if not isinstance(body, dict):
        return False
    if route == "predict":
        return (
            isinstance(body["predicted_role"], str)
            and _percentage(body["confidence"])
            and isinstance(body.get("warning", ""), str)
            and isinstance(body["top_3"], list)
            and all(
                isinstance(item["role"], str) and _percentage(item["confidence"])
                for item in body["top_3"]
            )
        )
    if route == "match":
        return (
            _percentage(body["score"])
            and isinstance(body["recommendation"], str)
            and all(
                isinstance(body[field], list)
                and all(isinstance(k, str) for k in body[field])
                for field in ("matching_keywords", "missing_keywords")
            )
        )
    rows = body["sorted_by_score"]
    return (
        isinstance(rows, list)
        and isinstance(body["results"], list)
        and len(body["results"]) == len(rows)
        and all(_batch_row(row) for row in rows + body["results"])
        and all(type(body[k]) is int for k in ("successful", "failed"))
        and body["successful"] == sum(row["match_score"] is not None for row in rows)
        and body["failed"] == len(rows) - body["successful"]
    )


def _valid_evidence(rows, text: str | None) -> bool:
    if not isinstance(rows, list) or len(rows) > 12:
        return False
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row["requirement"], str):
            return False
        status, span = row["status"], row["evidence"]
        start, end = row["start"], row["end"]
        if status == "insufficient evidence":
            if not (span is None and start is None and end is None):
                return False
        elif not (
            status in ("evidenced", "partially evidenced")
            and isinstance(span, str)
            and 0 < len(span) <= 400
            and type(start) is int
            and type(end) is int
            and start >= 0
            and end - start == len(span)
            and (text is None or text[start:end] == span)
        ):
            return False
    return True


def submit(
    route: str,
    *,
    text: str = "",
    job: str = "",
    upload: tuple[str, bytes] | None = None,
    include_evidence: bool = False,
) -> dict:
    """Send one submission, without redirecting credentials or retrying uploads."""
    if route not in {"predict", "match", "batch"}:
        raise ValueError("Unknown screening route")
    base = os.getenv("API_BASE_URL", "http://localhost:5000").rstrip("/")
    fields = {} if route == "predict" else {"job_description": job}
    if include_evidence:
        if route != "match":
            raise ValueError("Evidence is available only for matching")
        fields["include_evidence"] = True if upload is None else "true"
    if upload is None:
        payload = {"json": {"resume_text": text, **fields}}
    else:
        field, mime = (
            ("zip_file", "application/zip")
            if route == "batch"
            else ("file", "application/pdf")
        )
        payload = {"files": {field: (*upload, mime)}, "data": fields}
    timeout = 120 if route == "batch" else 30
    try:
        response = requests.post(
            f"{base}/{route}",
            headers=_headers(),
            timeout=timeout,
            allow_redirects=False,
            **payload,
        )
    except requests.Timeout:
        raise APIError("API request timed out. Please retry.") from None
    except (requests.RequestException, ValueError, UnicodeError):
        raise APIError("API unreachable. Check the server configuration.") from None
    if response.status_code != 200:
        message = _ERRORS.get(response.status_code, "Request failed.")
        raise APIError(f"API {response.status_code}: {message}")
    try:
        body = response.json()
        if _valid(route, body):
            if include_evidence and not _valid_evidence(
                body.get("requirements"), text.strip() if upload is None else None
            ):
                raise APIError("API returned invalid requirement evidence.")
            return body
    except (ValueError, KeyError, TypeError, RecursionError):
        raise APIError("API returned an invalid response.") from None
    raise APIError("API returned an invalid response.")
