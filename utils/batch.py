"""Batch processing and export, independent of web framework state."""

import csv
import io
from time import monotonic

from utils.validation import pdf_text, validate_job


def screen_one(
    data,
    name,
    job,
    *,
    extractor=None,
    predict=None,
    match=None,
    record=None,
):
    from utils import screener

    predict = predict or screener.predict_role
    match = match or screener.match_score
    row = {
        "filename": name,
        "predicted_role": None,
        "match_score": None,
        "status": "Failed to parse",
        "error": "Unable to extract usable PDF text.",
    }
    try:
        text = pdf_text(data, name, extractor=extractor)
    except (ValueError, OSError):
        return row
    try:
        role = predict(text)["predicted_role"]
        score = float(match(text, job)["score"].removesuffix("%")) if job else None
    except ValueError:
        return row
    if record:
        record(role)
    row.update(predicted_role=role, match_score=score, status="Success", error=None)
    return row


def screen_batch(
    files: list[tuple[str, bytes]],
    job: str,
    process=screen_one,
    deadline: float | None = None,
) -> dict:
    job = validate_job(job)
    if deadline is None:
        deadline = monotonic() + 120
    results = []
    for name, data in files:
        if monotonic() >= deadline:
            raise TimeoutError("Batch deadline exceeded.")
        results.append(process(data, name, job))
    if monotonic() >= deadline:
        raise TimeoutError("Batch deadline exceeded.")
    ranked = sorted(
        results,
        key=lambda row: (row["match_score"] is None, -(row["match_score"] or 0)),
    )
    successful = sum(row["status"] == "Success" for row in results)
    return {
        "results": results,
        "sorted_by_score": ranked,
        "successful": successful,
        "failed": len(results) - successful,
    }


def ranked_csv(rows: list[dict]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["Filename", "Predicted Role", "Match Score (%)", "Status"])
    for row in rows:
        cells = [
            row[key] for key in ("filename", "predicted_role", "match_score", "status")
        ]
        writer.writerow(
            [
                (
                    "'" + cell
                    if isinstance(cell, str)
                    and cell.lstrip().startswith(("=", "+", "-", "@"))
                    else cell
                )
                for cell in cells
            ]
        )
    return output.getvalue().encode("utf-8-sig")
