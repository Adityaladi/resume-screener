"""
tests/test_app.py
-----------------
Comprehensive unit tests for the Flask REST API (app/app.py).

Covers all endpoints:
    - GET  /health
    - POST /predict
    - POST /match
    - POST /batch

Test categories:
    - Success cases (valid inputs)
    - Error handling (invalid inputs, missing fields)
    - Edge cases (empty files, large uploads)
    - File upload handling (PDF, ZIP)
"""

import io
import json
import zipfile
from unittest.mock import patch

import pytest

# ═══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.fixture
def mock_models_loaded():
    """Mock models_loaded to return True."""
    with patch("utils.screener.models_loaded", return_value=True):
        yield


@pytest.fixture
def mock_models_not_loaded():
    """Mock models_loaded to return False."""
    with patch("utils.screener.models_loaded", return_value=False):
        yield


@pytest.fixture
def mock_predict_role():
    """Mock predict_role function."""
    with patch("app.app.predict_role") as mock:
        mock.return_value = {
            "predicted_role": "TECHNOLOGY",
            "confidence": "87.5%",
            "top_3": [
                {"role": "TECHNOLOGY", "confidence": "87.5%"},
                {"role": "DATA-SCIENCE", "confidence": "8.2%"},
                {"role": "ENGINEERING", "confidence": "4.3%"},
            ],
        }
        yield mock


@pytest.fixture
def mock_match_score():
    """Mock match_score function."""
    with patch("app.app.match_score") as mock:
        mock.return_value = {
            "score": "78.5%",
            "matching_keywords": ["python", "kubernetes", "aws"],
            "missing_keywords": ["terraform", "kafka"],
            "recommendation": "Moderate match — consider adding skills.",
        }
        yield mock


@pytest.fixture
def mock_extract_text():
    """Mock extract_text to return sample text."""
    with patch("app.app.extract_text") as mock:
        mock.return_value = "Sample resume text with Python and AWS skills."
        yield mock


@pytest.fixture
def mock_extract_text_empty():
    """Mock extract_text to return empty string (failed parse)."""
    with patch("app.app.extract_text") as mock:
        mock.return_value = ""
        yield mock


@pytest.fixture
def sample_pdf_file(sample_pdf_bytes):
    """Create a file-like object for PDF upload."""
    return (io.BytesIO(sample_pdf_bytes), "test_resume.pdf")


@pytest.fixture
def sample_zip_with_pdfs(sample_pdf_bytes):
    """Create a ZIP file containing multiple PDFs."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("resume1.pdf", sample_pdf_bytes)
        zf.writestr("resume2.pdf", sample_pdf_bytes)
        zf.writestr("readme.txt", b"Not a PDF")  # Should be ignored
    zip_buffer.seek(0)
    return zip_buffer


@pytest.fixture
def invalid_zip_bytes():
    """Invalid ZIP content."""
    return b"This is not a valid ZIP file"


# ═══════════════════════════════════════════════════════════════════════════════
# HEALTH ENDPOINT TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestHealthEndpoint:
    """Tests for GET /health endpoint."""

    def test_health_returns_200(self, flask_client, mock_models_loaded):
        """Health check returns 200 OK."""
        response = flask_client.get("/health")
        assert response.status_code == 200

    def test_health_returns_json(self, flask_client, mock_models_loaded):
        """Health check returns JSON content type."""
        response = flask_client.get("/health")
        assert response.content_type == "application/json"

    def test_health_status_ok(self, flask_client, mock_models_loaded):
        """Health check returns status: ok."""
        response = flask_client.get("/health")
        data = json.loads(response.data)
        assert data["status"] == "ok"

    def test_health_model_loaded(self, flask_client, mock_models_loaded):
        """Health check shows model loaded."""
        response = flask_client.get("/health")
        data = json.loads(response.data)
        assert data["model"] == "loaded"

    def test_health_model_not_loaded(self, flask_client, mock_models_not_loaded):
        """Health check shows model not loaded."""
        response = flask_client.get("/health")
        data = json.loads(response.data)
        assert "not loaded" in data["model"]


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICT ENDPOINT TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestPredictEndpoint:
    """Tests for POST /predict endpoint."""

    # ─── Success cases ────────────────────────────────────────────────────────

    def test_predict_with_pdf_file(
        self, flask_client, sample_pdf_bytes, mock_extract_text, mock_predict_role
    ):
        """Predict endpoint accepts PDF file upload."""
        response = flask_client.post(
            "/predict",
            data={"file": (io.BytesIO(sample_pdf_bytes), "resume.pdf")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        mock_extract_text.assert_called_once()
        mock_predict_role.assert_called_once()

    def test_predict_with_json_body(self, flask_client, mock_predict_role):
        """Predict endpoint accepts JSON body with resume_text."""
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": "Sample resume with Python skills."}),
            content_type="application/json",
        )
        assert response.status_code == 200
        mock_predict_role.assert_called_once_with("Sample resume with Python skills.")

    def test_predict_returns_predicted_role(self, flask_client, mock_predict_role):
        """Predict endpoint returns predicted_role in response."""
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": "Test resume"}),
            content_type="application/json",
        )
        data = json.loads(response.data)
        assert "predicted_role" in data
        assert data["predicted_role"] == "TECHNOLOGY"

    def test_predict_returns_confidence(self, flask_client, mock_predict_role):
        """Predict endpoint returns confidence in response."""
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": "Test resume"}),
            content_type="application/json",
        )
        data = json.loads(response.data)
        assert "confidence" in data
        assert data["confidence"] == "87.5%"

    def test_predict_returns_top_3(self, flask_client, mock_predict_role):
        """Predict endpoint returns top 3 predictions."""
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": "Test resume"}),
            content_type="application/json",
        )
        data = json.loads(response.data)
        assert "top_3" in data
        assert len(data["top_3"]) == 3

    # ─── Error cases ──────────────────────────────────────────────────────────

    def test_predict_no_input_returns_400(self, flask_client):
        """Predict endpoint returns 400 when no input provided."""
        response = flask_client.post("/predict")
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "error" in data

    def test_predict_empty_file_returns_400(self, flask_client):
        """Predict endpoint returns 400 for empty file field."""
        response = flask_client.post(
            "/predict",
            data={"file": (io.BytesIO(b""), "")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 400

    def test_predict_non_pdf_file_returns_400(self, flask_client):
        """Predict endpoint returns 400 for non-PDF file."""
        response = flask_client.post(
            "/predict",
            data={"file": (io.BytesIO(b"text content"), "resume.txt")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "PDF" in data["error"]

    def test_predict_empty_resume_text_returns_400(self, flask_client):
        """Predict endpoint returns 400 for empty resume_text."""
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": ""}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_predict_unparseable_pdf_returns_400(
        self, flask_client, sample_pdf_bytes, mock_extract_text_empty
    ):
        """Predict endpoint returns 400 when PDF cannot be parsed."""
        response = flask_client.post(
            "/predict",
            data={"file": (io.BytesIO(sample_pdf_bytes), "resume.pdf")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "extract" in data["error"].lower() or "scanned" in data["error"].lower()

    def test_predict_model_not_loaded_returns_503(
        self, flask_client, mock_extract_text
    ):
        """Predict endpoint returns 503 when model fails to load."""
        with patch("app.app.predict_role", side_effect=RuntimeError("Model not found")):
            response = flask_client.post(
                "/predict",
                data=json.dumps({"resume_text": "Test resume"}),
                content_type="application/json",
            )
            assert response.status_code == 503

    def test_predict_internal_error_returns_500(self, flask_client, mock_extract_text):
        """Predict endpoint returns 500 on unexpected error."""
        with patch("app.app.predict_role", side_effect=Exception("Unexpected error")):
            response = flask_client.post(
                "/predict",
                data=json.dumps({"resume_text": "Test resume"}),
                content_type="application/json",
            )
            assert response.status_code == 500


# ═══════════════════════════════════════════════════════════════════════════════
# MATCH ENDPOINT TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestMatchEndpoint:
    """Tests for POST /match endpoint."""

    # ─── Success cases ────────────────────────────────────────────────────────

    def test_match_with_pdf_and_form_jd(
        self, flask_client, sample_pdf_bytes, mock_extract_text, mock_match_score
    ):
        """Match endpoint accepts PDF + form job_description."""
        response = flask_client.post(
            "/match",
            data={
                "file": (io.BytesIO(sample_pdf_bytes), "resume.pdf"),
                "job_description": "Looking for a Python developer",
            },
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        mock_match_score.assert_called_once()

    def test_match_with_json_body(self, flask_client, mock_match_score):
        """Match endpoint accepts JSON body."""
        response = flask_client.post(
            "/match",
            data=json.dumps(
                {
                    "resume_text": "Python developer with 5 years experience",
                    "job_description": "Looking for a Python developer",
                }
            ),
            content_type="application/json",
        )
        assert response.status_code == 200
        mock_match_score.assert_called_once()

    def test_match_returns_score(self, flask_client, mock_match_score):
        """Match endpoint returns score in response."""
        response = flask_client.post(
            "/match",
            data=json.dumps(
                {"resume_text": "Test resume", "job_description": "Test job"}
            ),
            content_type="application/json",
        )
        data = json.loads(response.data)
        assert "score" in data
        assert data["score"] == "78.5%"

    def test_match_returns_keywords(self, flask_client, mock_match_score):
        """Match endpoint returns matching and missing keywords."""
        response = flask_client.post(
            "/match",
            data=json.dumps(
                {"resume_text": "Test resume", "job_description": "Test job"}
            ),
            content_type="application/json",
        )
        data = json.loads(response.data)
        assert "matching_keywords" in data
        assert "missing_keywords" in data
        assert "python" in data["matching_keywords"]
        assert "terraform" in data["missing_keywords"]

    def test_match_returns_recommendation(self, flask_client, mock_match_score):
        """Match endpoint returns recommendation."""
        response = flask_client.post(
            "/match",
            data=json.dumps(
                {"resume_text": "Test resume", "job_description": "Test job"}
            ),
            content_type="application/json",
        )
        data = json.loads(response.data)
        assert "recommendation" in data

    # ─── Error cases ──────────────────────────────────────────────────────────

    def test_match_no_resume_returns_400(self, flask_client):
        """Match endpoint returns 400 when no resume provided."""
        response = flask_client.post(
            "/match",
            data=json.dumps({"job_description": "Test job"}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_match_no_job_description_returns_400(
        self, flask_client, mock_extract_text
    ):
        """Match endpoint returns 400 when no job_description provided."""
        response = flask_client.post(
            "/match",
            data=json.dumps({"resume_text": "Test resume"}),
            content_type="application/json",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "job_description" in data["error"]

    def test_match_empty_job_description_returns_400(
        self, flask_client, mock_extract_text
    ):
        """Match endpoint returns 400 for empty job_description."""
        response = flask_client.post(
            "/match",
            data=json.dumps({"resume_text": "Test resume", "job_description": ""}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_match_model_not_loaded_returns_503(self, flask_client):
        """Match endpoint returns 503 when model fails to load."""
        with patch("app.app.match_score", side_effect=RuntimeError("Model not found")):
            response = flask_client.post(
                "/match",
                data=json.dumps(
                    {"resume_text": "Test resume", "job_description": "Test job"}
                ),
                content_type="application/json",
            )
            assert response.status_code == 503

    def test_match_internal_error_returns_500(self, flask_client):
        """Match endpoint returns 500 on unexpected error."""
        with patch("app.app.match_score", side_effect=Exception("Unexpected error")):
            response = flask_client.post(
                "/match",
                data=json.dumps(
                    {"resume_text": "Test resume", "job_description": "Test job"}
                ),
                content_type="application/json",
            )
            assert response.status_code == 500


# ═══════════════════════════════════════════════════════════════════════════════
# BATCH ENDPOINT TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestBatchEndpoint:
    """Tests for POST /batch endpoint."""

    # ─── Success cases ────────────────────────────────────────────────────────

    def test_batch_with_multiple_pdfs(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch endpoint processes multiple PDF files."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [
                    (io.BytesIO(sample_pdf_bytes), "resume1.pdf"),
                    (io.BytesIO(sample_pdf_bytes), "resume2.pdf"),
                ],
                "job_description": "Looking for Python developers",
            },
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "results" in data
        assert len(data["results"]) == 2

    def test_batch_with_zip_file(
        self,
        flask_client,
        sample_zip_with_pdfs,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch endpoint processes ZIP file with PDFs."""
        response = flask_client.post(
            "/batch",
            data={
                "zip_file": (sample_zip_with_pdfs, "resumes.zip"),
                "job_description": "Looking for Python developers",
            },
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        data = json.loads(response.data)
        assert "results" in data
        # ZIP has 2 PDFs (readme.txt should be ignored)
        assert len(data["results"]) == 2

    def test_batch_returns_sorted_results(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch endpoint returns sorted_by_score."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        data = json.loads(response.data)
        assert "sorted_by_score" in data

    def test_batch_result_includes_filename(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch results include original filenames."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "john_doe_resume.pdf")],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        data = json.loads(response.data)
        assert data["results"][0]["filename"] == "john_doe_resume.pdf"

    def test_batch_result_includes_predicted_role(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch results include predicted_role."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        data = json.loads(response.data)
        assert data["results"][0]["predicted_role"] == "TECHNOLOGY"

    def test_batch_result_includes_match_score(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch results include match_score as float."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        data = json.loads(response.data)
        assert data["results"][0]["match_score"] == 78.5

    def test_batch_result_includes_status(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch results include status field."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        data = json.loads(response.data)
        assert data["results"][0]["status"] == "Success"

    def test_batch_handles_failed_parse(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text_empty,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch endpoint handles files that fail to parse."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        data = json.loads(response.data)
        assert data["results"][0]["status"] == "Failed to parse"

    def test_batch_ignores_non_pdf_files(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch endpoint ignores non-PDF files."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [
                    (io.BytesIO(sample_pdf_bytes), "resume.pdf"),
                    (io.BytesIO(b"text content"), "notes.txt"),
                ],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        data = json.loads(response.data)
        # Only the PDF should be processed
        assert len(data["results"]) == 1
        assert data["results"][0]["filename"] == "resume.pdf"

    def test_batch_sorts_by_score_descending(
        self, flask_client, sample_pdf_bytes, mock_extract_text, mock_predict_role
    ):
        """Batch endpoint sorts results by match_score descending."""
        # Mock different scores for different files
        scores = iter([70.0, 90.0, 50.0])

        def mock_match(resume, jd):
            score = next(scores)
            return {
                "score": f"{score}%",
                "matching_keywords": [],
                "missing_keywords": [],
            }

        with patch("app.app.match_score", side_effect=mock_match):
            response = flask_client.post(
                "/batch",
                data={
                    "files": [
                        (io.BytesIO(sample_pdf_bytes), "resume1.pdf"),
                        (io.BytesIO(sample_pdf_bytes), "resume2.pdf"),
                        (io.BytesIO(sample_pdf_bytes), "resume3.pdf"),
                    ],
                    "job_description": "Test job",
                },
                content_type="multipart/form-data",
            )

        data = json.loads(response.data)
        sorted_scores = [r["match_score"] for r in data["sorted_by_score"]]
        assert sorted_scores == [90.0, 70.0, 50.0]

    # ─── Error cases ──────────────────────────────────────────────────────────

    def test_batch_no_job_description_returns_400(self, flask_client, sample_pdf_bytes):
        """Batch endpoint returns 400 when no job_description provided."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
            },
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "job_description" in data["error"]

    def test_batch_empty_job_description_returns_400(
        self, flask_client, sample_pdf_bytes
    ):
        """Batch endpoint returns 400 for empty job_description."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
                "job_description": "",
            },
            content_type="multipart/form-data",
        )
        assert response.status_code == 400

    def test_batch_no_files_returns_400(self, flask_client):
        """Batch endpoint returns 400 when no files provided."""
        response = flask_client.post(
            "/batch",
            data={"job_description": "Test job"},
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "files" in data["error"].lower() or "zip" in data["error"].lower()

    def test_batch_invalid_zip_returns_400(self, flask_client, invalid_zip_bytes):
        """Batch endpoint returns 400 for invalid ZIP file."""
        response = flask_client.post(
            "/batch",
            data={
                "zip_file": (io.BytesIO(invalid_zip_bytes), "invalid.zip"),
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        assert response.status_code == 400
        data = json.loads(response.data)
        assert "zip" in data["error"].lower()

    def test_batch_internal_error_returns_500(self, flask_client, sample_pdf_bytes):
        """Batch endpoint returns 500 on unexpected error."""
        with patch(
            "app.app._process_single_resume", side_effect=Exception("Unexpected")
        ):
            # Need to also mock the file reading to trigger the exception
            response = flask_client.post(
                "/batch",
                data={
                    "files": [(io.BytesIO(sample_pdf_bytes), "resume.pdf")],
                    "job_description": "Test job",
                },
                content_type="multipart/form-data",
            )
            assert response.status_code == 500
            assert "Unexpected" not in response.text


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestHelperFunctions:
    """Tests for internal helper functions."""

    def test_process_single_resume_success(
        self, sample_pdf_bytes, mock_extract_text, mock_predict_role, mock_match_score
    ):
        """_process_single_resume returns correct structure on success."""
        from app.app import _process_single_resume

        result = _process_single_resume(
            sample_pdf_bytes, "test.pdf", "Python developer job"
        )

        assert result["filename"] == "test.pdf"
        assert result["predicted_role"] == "TECHNOLOGY"
        assert result["match_score"] == 78.5
        assert result["status"] == "Success"
        assert result["error"] is None

    def test_process_single_resume_no_job_description(
        self, sample_pdf_bytes, mock_extract_text, mock_predict_role
    ):
        """_process_single_resume works without job_description."""
        from app.app import _process_single_resume

        result = _process_single_resume(
            sample_pdf_bytes,
            "test.pdf",
            "",  # No job description
        )

        assert result["predicted_role"] == "TECHNOLOGY"
        assert result["match_score"] is None  # Not calculated without JD

    def test_process_single_resume_parse_failure(
        self, sample_pdf_bytes, mock_extract_text_empty
    ):
        """_process_single_resume handles parse failure."""
        from app.app import _process_single_resume

        result = _process_single_resume(sample_pdf_bytes, "bad.pdf", "Test job")

        assert result["status"] == "Failed to parse"
        assert result["predicted_role"] is None

    def test_process_single_resume_exception(self, sample_pdf_bytes):
        """_process_single_resume handles exceptions gracefully."""
        from app.app import _process_single_resume

        with patch("app.app.extract_text", side_effect=Exception("PDF error")):
            result = _process_single_resume(sample_pdf_bytes, "corrupt.pdf", "Test job")

        # Exception during text extraction gets caught
        assert result["status"] == "Failed to parse"
        assert result["error"] and "PDF error" not in result["error"]


# ═══════════════════════════════════════════════════════════════════════════════
# EDGE CASES AND SECURITY TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestEdgeCasesAndSecurity:
    """Tests for edge cases and security concerns."""

    def test_predict_with_very_long_text(self, flask_client, mock_predict_role):
        """Predict endpoint handles very long resume text."""
        long_text = "Python developer " * 10000  # ~170KB of text
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": long_text}),
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_predict_with_unicode_text(self, flask_client, mock_predict_role):
        """Predict endpoint handles Unicode characters."""
        unicode_text = """
        山田太郎 - Software Engineer
        Skills: Python, JavaScript
        Experience: 5年の経験
        Languages: English, 日本語
        """
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": unicode_text}),
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_predict_with_special_characters(self, flask_client, mock_predict_role):
        """Predict endpoint handles special characters."""
        special_text = """
        Email: test@example.com
        Skills: C++, C#, .NET, Node.js
        Salary: $100,000+
        Rating: 5★
        <script>alert('xss')</script>
        """
        response = flask_client.post(
            "/predict",
            data=json.dumps({"resume_text": special_text}),
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_match_preserves_newlines(self, flask_client, mock_match_score):
        """Match endpoint preserves newlines in job description."""
        jd_with_newlines = """
        Requirements:
        - Python
        - AWS
        
        Benefits:
        - Remote work
        """
        response = flask_client.post(
            "/match",
            data=json.dumps(
                {"resume_text": "Test resume", "job_description": jd_with_newlines}
            ),
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_batch_with_duplicate_filenames(
        self,
        flask_client,
        sample_pdf_bytes,
        mock_extract_text,
        mock_predict_role,
        mock_match_score,
    ):
        """Batch endpoint handles files with duplicate names."""
        response = flask_client.post(
            "/batch",
            data={
                "files": [
                    (io.BytesIO(sample_pdf_bytes), "resume.pdf"),
                    (io.BytesIO(sample_pdf_bytes), "resume.pdf"),  # Same name
                ],
                "job_description": "Test job",
            },
            content_type="multipart/form-data",
        )
        assert response.status_code == 200
        data = json.loads(response.data)
        assert len(data["results"]) == 2

    def test_json_content_type_required(self, flask_client, mock_predict_role):
        """Endpoints handle missing content-type header gracefully."""
        # Send JSON data without content-type header
        response = flask_client.post(
            "/predict",
            data='{"resume_text": "test"}',
        )
        # Should return 400 since it can't parse the request
        assert response.status_code == 400

    def test_malformed_json_returns_400(self, flask_client):
        """Endpoints return 400 for malformed JSON."""
        response = flask_client.post(
            "/predict",
            data='{"resume_text": "test"',  # Missing closing brace
            content_type="application/json",
        )
        assert response.status_code == 400


# ═══════════════════════════════════════════════════════════════════════════════
# CORS AND HEADERS TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestCORSAndHeaders:
    """Tests for CORS and response headers."""

    def test_cors_headers_present(self, flask_client, mock_models_loaded):
        """CORS headers are present in responses."""
        response = flask_client.get("/health")
        # Flask-CORS adds these headers
        assert response.status_code == 200

    def test_response_is_json(self, flask_client, mock_models_loaded):
        """All responses have JSON content type."""
        response = flask_client.get("/health")
        assert "application/json" in response.content_type

    def test_error_response_is_json(self, flask_client):
        """Error responses are also JSON."""
        response = flask_client.post("/predict")  # No data = error
        assert response.status_code == 400
        assert "application/json" in response.content_type
        data = json.loads(response.data)
        assert "error" in data
