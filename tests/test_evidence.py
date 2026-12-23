"""Synthetic requirement evidence and opt-in HTTP contract."""

import io

import pytest


@pytest.mark.parametrize(
    "job,cv",
    [
        ("Develop services in Java.", "Developed JavaScript services."),
        ("Deploy workloads on Kubernetes.", "Reviewed Kubernetes vendor invoices."),
        ("Create dashboards with Power BI.", "Created sales dashboards in Excel."),
        (
            "Design schemas for PostgreSQL.",
            "Design schemas for PostgreSQL write migrations using Python.",
        ),
        (
            "Write migrations using Python.",
            "Design schemas for PostgreSQL write migrations using Python.",
        ),
        ("Use Git.", "My colleague used Git."),
        ("Use Git.", "Never used Git."),
        ("Use Git.", "Used Git only in a tutorial."),
        ("Use Go.", "Used go to navigate."),
        ("Use C.", "Used C++ for firmware."),
        ("Use SQL.", "Plan to use SQL."),
        ("Use SQL.", "SQL SQL SQL"),
        ("Use Python.", "Used Python?"),
        ("Use Git.", "Used Git without training."),
        ("Use Git.", "Used Git.\nNever used Git."),
        ("Use Git.", "Used GitHub."),
        ("Use Git.", "Used Git for documentation, not development."),
        ("Use Git.", "Used Git for a course."),
        ("Use Git.", "Used Git for a project that was cancelled before starting."),
        ("3 years of Python experience.", "3 years of Java, basic Python."),
        ("Use Git for 3 years.", "Used Git for 3 years ago."),
        ("Use Git or Java.", "Used Git."),
        ("Use Git for 2 years and 3 years.", "Used Git for 3 years."),
        ("Deploy Git.", "Used Git."),
        ("3 years of Git experience.", "Reviewed Git for 3 years."),
        ("3 years of Git experience.", "3 years of Git experience."),
        ("Use Git.", "Spent 3 years.\nSpent 3 years with Git.\n..."),
    ],
)
def test_abstain(job, cv):
    from utils.evidence import analyze

    assert analyze(cv, job) == [
        {
            "requirement": job,
            "status": "insufficient evidence",
            "evidence": None,
            "start": None,
            "end": None,
        }
    ]


def test_offsets_partial_and_best():
    from utils.evidence import analyze

    cv = "Résumé\r\n  • Used Git for 2 years. \r\nUsed Git for 4 years."
    rows = analyze(
        cv,
        "Requirements:\nUse Git for 3 years.\nUse Git for 5 years.\nBenefits:\nPaid leave.",
    )
    assert [r["status"] for r in rows] == ["evidenced", "partially evidenced"]
    for row in rows:
        assert (
            cv[row["start"] : row["end"]] == row["evidence"] == "Used Git for 4 years."
        )


def test_scope_and_limits():
    from utils.evidence import analyze

    assert analyze("Used Python to document Java.", "Use Java.")[0]["evidence"] is None
    assert analyze("Used Git with no downtime.", "Use Git.")[0]["status"] == "evidenced"
    assert len(analyze("Used Git.", "Use Git.\n" * 20)) == 12
    assert analyze("Used Git." + "x" * 500, "Use Git.")[0]["evidence"] is None


def test_title_and_duration_review():
    from utils.evidence import analyze

    cv = "I spent 4 years mapping roads.\nI studied maps."
    rows = analyze(cv, "Analyst\nMapping roads for 3 years.\nStudy maps.")
    assert [row["evidence"] for row in rows] == cv.splitlines()


def test_readable_review_json(flask_client, monkeypatch):
    from app import app as api

    monkeypatch.setattr(api, "match_score", lambda *_: {"score": "67%"})
    response = flask_client.post(
        "/match",
        json={
            "resume_text": "Used Git for 2 years.",
            "job_description": "Use Git for 3 years.",
            "include_evidence": True,
        },
    )
    assert response.is_json
    assert '\n      "status": "partially evidenced"' in response.get_data(as_text=True)


def test_serving_parity(models_dir, flask_client):
    payload = {
        "resume_text": "Used Python for 2 years.",
        "job_description": "Use Python for 3 years.",
    }
    baseline = flask_client.post("/match", json=payload)
    review = flask_client.post("/match", json={**payload, "include_evidence": True})
    assert baseline.status_code == review.status_code == 200
    result = review.get_json()
    assert result.pop("requirements")[0]["status"] == "partially evidenced"
    assert result == baseline.get_json()


@pytest.mark.parametrize("pdf", [False, True])
def test_opt_in(flask_client, monkeypatch, pdf):
    from app import app as api

    cv = "Built Java services for customers."
    job = "Build Java services."
    monkeypatch.setattr(api, "match_score", lambda text, jd: {"score": "67%"})
    monkeypatch.setattr(api, "pdf_text", lambda *args, **kwargs: cv)

    def post(**options):
        data = {"job_description": job, **options}
        if pdf:
            data["file"] = (io.BytesIO(b"synthetic"), "demo.pdf")
            return flask_client.post("/match", data=data)
        return flask_client.post("/match", json={**data, "resume_text": cv})

    plain = post().get_json()
    assert plain == {"score": "67%"}
    response = post(include_evidence="true" if pdf else True)
    assert "no-store" in response.headers["Cache-Control"]
    body = response.get_json()
    assert body.pop("requirements")[0]["evidence"] == cv
    assert body == plain
    assert post(include_evidence="invalid").status_code == 400
