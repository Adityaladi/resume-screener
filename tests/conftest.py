"""
tests/conftest.py
-----------------
Pytest fixtures and configuration for AI Resume Screener test suite.
"""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ─── Defense-in-Depth: Environment Guard ─────────────────────────────────────


@pytest.fixture(autouse=True, scope="function")
def reset_screener_models():
    """
    Layer 3 (Environment Guard): Reset module-level model state before each test.

    Prevents the cached runtime from leaking between tests.

    Related: TestDefenseInDepthLayer3 in tests/test_screener.py
    """
    from utils.screener import reset_models

    reset_models()
    yield
    # Optional teardown: reset_models() again after test
    # Not strictly necessary since autouse runs before next test anyway


# ─── Sample Data Fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def sample_resume_text():
    """Sample software engineer resume text."""
    return """
    John Doe
    Senior Software Engineer
    john.doe@example.org | (202) 555-0101 | San Francisco, CA
    Profile: example.org/profile | Code: example.org/code

    SUMMARY
    Experienced software engineer with 8 years of expertise in Python, JavaScript,
    and cloud technologies. Proven track record of building scalable microservices
    and leading engineering teams.

    EXPERIENCE

    Senior Software Engineer | TechCorp Inc. | 2019 - Present
    - Architected and deployed microservices handling 10M+ requests/day using Python and FastAPI
    - Led migration from monolithic architecture to Kubernetes-based microservices
    - Implemented CI/CD pipelines reducing deployment time by 70%
    - Mentored team of 5 junior developers

    Software Engineer | StartupXYZ | 2016 - 2019
    - Built RESTful APIs using Node.js and Express serving 500K daily active users
    - Developed React front-end components with TypeScript
    - Optimized PostgreSQL queries reducing response time by 40%

    SKILLS
    Languages: Python, JavaScript, TypeScript, Go, SQL
    Frameworks: FastAPI, Django, React, Node.js, Express
    Cloud: AWS (EC2, S3, Lambda, ECS), Docker, Kubernetes
    Databases: PostgreSQL, MongoDB, Redis
    Tools: Git, Jenkins, Terraform, Prometheus, Grafana

    EDUCATION
    B.S. Computer Science | Stanford University | 2016
    GPA: 3.8/4.0

    CERTIFICATIONS
    - AWS Solutions Architect Professional
    - Kubernetes Administrator (CKA)
    """


@pytest.fixture
def sample_job_description():
    """Sample software engineering job description."""
    return """
    Senior Software Engineer - Backend

    About the Role:
    We're looking for an experienced backend engineer to join our platform team.
    You'll be responsible for building and maintaining our core APIs and microservices.

    Requirements:
    - 5+ years of experience in software development
    - Strong proficiency in Python or Go
    - Experience with REST APIs and microservices architecture
    - Familiarity with cloud platforms (AWS preferred)
    - Experience with containerization (Docker, Kubernetes)
    - Strong understanding of databases (PostgreSQL, Redis)

    Nice to Have:
    - Experience with event-driven architecture (Kafka, RabbitMQ)
    - Familiarity with infrastructure as code (Terraform)
    - Experience with monitoring tools (Prometheus, Grafana)

    Benefits:
    - Competitive salary ($150K - $200K)
    - Remote-friendly environment
    - Health insurance and 401k matching
    """


@pytest.fixture
def sample_sales_resume_text():
    """Sample sales professional resume text."""
    return """
    Jane Smith
    Sales Director
    jane.smith@example.org | (202) 555-0102

    SUMMARY
    Dynamic sales leader with 10+ years driving revenue growth in B2B SaaS.
    Consistently exceeded quota by 150%+ and built high-performing teams.

    EXPERIENCE

    Sales Director | SalesForce Inc. | 2018 - Present
    - Led team of 12 account executives generating $15M ARR
    - Developed enterprise sales strategy increasing deal size by 200%
    - Implemented Salesforce CRM customizations improving pipeline visibility
    - Negotiated and closed Fortune 500 accounts

    Account Executive | CloudTech | 2014 - 2018
    - Exceeded annual quota by 175% for 3 consecutive years
    - Managed full sales cycle from prospecting to close
    - Built relationships with C-level executives

    SKILLS
    Sales: Enterprise sales, Account management, Negotiation, Prospecting
    Tools: Salesforce, HubSpot, LinkedIn Sales Navigator, Outreach
    Industries: SaaS, Cloud, Technology

    EDUCATION
    MBA | Wharton School of Business | 2014
    B.A. Business Administration | UCLA | 2010
    """


@pytest.fixture
def empty_text():
    """Empty string for edge case testing."""
    return ""


@pytest.fixture
def special_chars_text():
    """Text with special characters and URLs."""
    return """
    Contact: test@example.com
    Website: https://www.example.com/portfolio
    Skills: C++, C#, .NET, Node.js, React.js, Vue.js
    Experience: 5+ years @ tech companies
    Salary: $100,000/year
    Rating: 4.5★
    """


# ─── PDF Fixtures ─────────────────────────────────────────────────────────────


@pytest.fixture
def sample_pdf_bytes():
    """
    Minimal valid PDF bytes for testing.
    This creates a simple PDF with "Test Resume Content" text.
    """
    # Minimal PDF structure with text content
    pdf_content = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj
2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj
3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>
endobj
4 0 obj
<< /Length 44 >>
stream
BT /F1 12 Tf 100 700 Td (Test Resume Content) Tj ET
endstream
endobj
5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000359 00000 n 
trailer
<< /Size 6 /Root 1 0 R >>
startxref
434
%%EOF"""
    return pdf_content


@pytest.fixture
def temp_pdf_file(sample_pdf_bytes):
    """Create a temporary PDF file for testing."""
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".pdf", delete=False) as f:
        f.write(sample_pdf_bytes)
        temp_path = f.name
    yield temp_path
    # Cleanup
    if os.path.exists(temp_path):
        os.unlink(temp_path)


@pytest.fixture
def invalid_pdf_bytes():
    """Invalid PDF content for error testing."""
    return b"This is not a valid PDF file content"


# ─── Mock Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def mock_sentence_transformer():
    """Mock SentenceTransformer for fast testing without loading models."""
    with patch("sentence_transformers.SentenceTransformer") as mock_st:
        mock_model = MagicMock()
        # Return 384-dim embeddings (MiniLM size)
        mock_model.encode.return_value = [[0.1] * 384]
        mock_st.return_value = mock_model
        yield mock_model


@pytest.fixture
def mock_classifier():
    """Mock sklearn classifier for screener tests."""
    mock_clf = MagicMock()
    mock_clf.predict_proba.return_value = [[0.1, 0.7, 0.2]]  # 3 classes
    mock_clf.predict.return_value = [1]
    mock_clf.st_model_name_ = "all-MiniLM-L6-v2"
    return mock_clf


@pytest.fixture
def mock_label_encoder():
    """Mock LabelEncoder for screener tests."""
    mock_enc = MagicMock()
    mock_enc.inverse_transform.side_effect = lambda x: [
        "SOFTWARE-ENGINEER" if i == 1 else "OTHER" for i in x
    ]
    mock_enc.classes_ = ["HR", "SOFTWARE-ENGINEER", "SALES"]
    return mock_enc


# ─── Flask App Fixtures ───────────────────────────────────────────────────────


@pytest.fixture
def flask_app(monkeypatch):
    """Create Flask test client with security disabled for testing."""
    import importlib

    import app.security as security_module

    monkeypatch.setattr(security_module.SecurityConfig, "API_KEY_REQUIRED", False)
    monkeypatch.setattr(security_module.SecurityConfig, "RATE_LIMIT_ENABLED", False)

    # Import app after security config is set
    import app.app as app_module

    importlib.reload(app_module)

    from app.app import app

    app.config["TESTING"] = True

    return app


@pytest.fixture
def flask_client(flask_app):
    """Create Flask test client."""
    return flask_app.test_client()


# ─── Path Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture
def project_root():
    """Return project root path."""
    return PROJECT_ROOT


@pytest.fixture
def models_dir():
    """Skip only absent optional bundles, never broken or required ones."""
    from utils.screener import bundle_dir

    directory = bundle_dir()
    if os.environ.get("SCREENER_REQUIRE_MODELS") != "1" and not directory.exists():
        pytest.skip("Model bundle not available")
    return directory


@pytest.fixture
def data_dir(project_root):
    """Return data directory path."""
    return project_root / "data"
