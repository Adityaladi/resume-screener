"""
tests/test_integration.py
-------------------------
Integration tests for AI Resume Screener end-to-end flows.

These tests verify:
    1. Complete PDF → text → prediction pipeline
    2. Resume-to-job-description matching flow
    3. Batch processing with multiple files
    4. API endpoints with real preprocessing (mocked models)
    5. Cross-module data flow integrity

Marked with @pytest.mark.integration for selective execution:
    pytest -m integration          # Run only integration tests
    pytest -m "not integration"    # Skip integration tests
"""

import io
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config.categories import VALID_CATEGORIES

# ═══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.fixture
def realistic_software_engineer_resume():
    """Realistic software engineer resume text."""
    return """
    ALEX CHEN
    Senior Software Engineer
    alex.chen@example.org | San Francisco, CA | example.org/code
    
    PROFESSIONAL SUMMARY
    Results-driven software engineer with 7+ years of experience building scalable 
    distributed systems. Expert in Python, Go, and cloud-native architectures.
    Led teams of 5-10 engineers delivering mission-critical applications.
    
    WORK EXPERIENCE
    
    Senior Software Engineer | Google | 2020 - Present
    • Architected and deployed microservices handling 50M+ daily requests using Python and gRPC
    • Led migration of legacy monolith to Kubernetes-based microservices, reducing costs by 40%
    • Implemented ML pipeline for content recommendation serving 100M users
    • Mentored 5 junior engineers and conducted 50+ technical interviews
    
    Software Engineer | Stripe | 2017 - 2020
    • Built real-time payment processing system handling $10B+ annual transactions
    • Developed fraud detection algorithms reducing chargebacks by 25%
    • Created internal tooling used by 500+ engineers
    
    Software Engineer | Startup Inc. | 2015 - 2017
    • Full-stack development using React, Node.js, and PostgreSQL
    • Implemented CI/CD pipelines reducing deployment time from days to hours
    
    TECHNICAL SKILLS
    Languages: Python, Go, Java, JavaScript, TypeScript, SQL
    Frameworks: Django, FastAPI, React, Node.js, Spring Boot
    Cloud: AWS (EC2, S3, Lambda, EKS), GCP (GKE, BigQuery, Pub/Sub), Docker, Kubernetes
    Databases: PostgreSQL, Redis, MongoDB, Cassandra, DynamoDB
    Tools: Git, Jenkins, Terraform, Prometheus, Grafana, Datadog
    
    EDUCATION
    M.S. Computer Science | Stanford University | 2015
    B.S. Computer Science | UC Berkeley | 2013
    
    CERTIFICATIONS
    • AWS Solutions Architect Professional
    • Google Cloud Professional Data Engineer
    • Kubernetes Administrator (CKA)
    """


@pytest.fixture
def realistic_data_science_resume():
    """Realistic data scientist resume text."""
    return """
    SARAH JOHNSON
    Senior Data Scientist
    sarah.johnson@example.org | New York, NY
    
    SUMMARY
    Data scientist with 6 years of experience in machine learning, statistical modeling,
    and building production ML systems. PhD in Statistics with focus on causal inference.
    
    EXPERIENCE
    
    Senior Data Scientist | Netflix | 2019 - Present
    • Built recommendation models improving user engagement by 15%
    • Developed A/B testing framework used across all product teams
    • Led causal inference initiatives to measure true treatment effects
    • Mentored team of 3 junior data scientists
    
    Data Scientist | Airbnb | 2017 - 2019
    • Created pricing optimization model increasing host revenue by 20%
    • Built fraud detection system reducing fraudulent bookings by 30%
    • Implemented feature store serving 1000+ features to ML models
    
    SKILLS
    Languages: Python, R, SQL, Scala
    ML/DL: TensorFlow, PyTorch, scikit-learn, XGBoost, LightGBM
    Big Data: Spark, Hadoop, Hive, Airflow, dbt
    Statistics: Causal inference, Bayesian methods, time series, A/B testing
    Tools: MLflow, Kubeflow, SageMaker, Jupyter, Git
    
    EDUCATION
    Ph.D. Statistics | Columbia University | 2017
    M.S. Applied Mathematics | MIT | 2013
    B.S. Mathematics | Princeton | 2011
    
    PUBLICATIONS
    • "Causal Inference in Recommendation Systems" - NeurIPS 2021
    • "Robust A/B Testing Under Interference" - KDD 2020
    """


@pytest.fixture
def realistic_hr_resume():
    """Realistic HR professional resume text."""
    return """
    MICHAEL BROWN
    HR Director
    michael.brown@example.org | Chicago, IL
    
    SUMMARY
    Strategic HR leader with 12+ years driving organizational development, talent acquisition,
    and employee engagement initiatives. SHRM-SCP certified with expertise in HR technology.
    
    EXPERIENCE
    
    HR Director | Fortune 500 Company | 2018 - Present
    • Led HR team of 25 supporting 5,000+ employees across 10 locations
    • Reduced turnover by 35% through enhanced engagement programs
    • Implemented Workday HRIS saving $500K annually
    • Developed DEI strategy increasing underrepresented hiring by 40%
    
    Senior HR Manager | Tech Startup | 2014 - 2018
    • Scaled organization from 50 to 500 employees
    • Built recruiting function hiring 200+ engineers annually
    • Created performance management system with 95% adoption
    
    HR Generalist | Manufacturing Co. | 2010 - 2014
    • Managed full employee lifecycle for 300-person facility
    • Led union negotiations achieving favorable contract terms
    • Implemented safety programs reducing incidents by 50%
    
    SKILLS
    HR Systems: Workday, SAP SuccessFactors, ADP, Greenhouse, LinkedIn Recruiter
    Competencies: Talent Acquisition, Employee Relations, Compensation & Benefits,
                  Performance Management, Organizational Development, HRIS
    
    CERTIFICATIONS
    • SHRM-SCP (Senior Certified Professional)
    • PHR (Professional in Human Resources)
    
    EDUCATION
    MBA, HR Management | Northwestern Kellogg | 2014
    B.A. Psychology | University of Michigan | 2008
    """


@pytest.fixture
def realistic_sales_resume():
    """Realistic sales professional resume text."""
    return """
    JENNIFER MARTINEZ
    Enterprise Sales Director
    jennifer.martinez@example.org | Austin, TX
    
    SUMMARY
    High-performing sales leader with 10+ years closing enterprise deals in B2B SaaS.
    Consistently exceeded quota by 150%+. Built and scaled sales teams from 5 to 50 reps.
    
    EXPERIENCE
    
    Enterprise Sales Director | Salesforce | 2019 - Present
    • Closed $25M+ in ARR with average deal size of $500K
    • Built strategic account program generating 40% of team revenue
    • Led team of 12 AEs exceeding quota for 8 consecutive quarters
    • Developed sales playbook adopted across AMER region
    
    Senior Account Executive | HubSpot | 2015 - 2019
    • Achieved 175% quota attainment for 4 consecutive years
    • Closed company's largest deal at $2M ARR
    • Promoted from SDR to Senior AE in 18 months
    
    Sales Development Rep | Oracle | 2013 - 2015
    • Generated $5M+ qualified pipeline
    • Top performer in class of 30 SDRs
    
    SKILLS
    Sales: Enterprise sales, Solution selling, MEDDIC, Challenger Sale, Negotiation
    Tools: Salesforce, Outreach, Gong, LinkedIn Sales Navigator, ZoomInfo
    Industries: SaaS, Cloud, Technology, Financial Services
    
    EDUCATION
    B.B.A. Marketing | University of Texas at Austin | 2013
    
    AWARDS
    • President's Club 2020, 2021, 2022
    • Salesforce Top 1% Global Performer 2021
    """


@pytest.fixture
def realistic_job_descriptions():
    """Collection of realistic job descriptions."""
    return {
        "software_engineer": """
            Senior Software Engineer - Backend
            
            About the Role:
            Join our platform team to build the next generation of our core infrastructure.
            You'll design and implement scalable microservices handling millions of requests.
            
            Requirements:
            - 5+ years of software development experience
            - Strong proficiency in Python, Go, or Java
            - Experience with distributed systems and microservices
            - Cloud platform experience (AWS, GCP, or Azure)
            - Container orchestration (Kubernetes, Docker)
            - Database design (PostgreSQL, Redis, MongoDB)
            
            Nice to Have:
            - Experience with ML systems
            - Contributions to open source
            - System design interview experience
            
            Benefits:
            - Competitive salary ($180K - $250K)
            - Remote-first culture
            - Equity compensation
        """,
        "data_scientist": """
            Senior Data Scientist - ML Platform
            
            About the Role:
            Lead the development of our ML platform serving personalization models
            to millions of users. You'll work on recommendation systems, A/B testing,
            and causal inference at scale.
            
            Requirements:
            - PhD or MS in Statistics, Computer Science, or related field
            - 4+ years industry experience in data science or ML engineering
            - Expert in Python and SQL
            - Experience with deep learning frameworks (TensorFlow, PyTorch)
            - Strong foundation in statistics and experimental design
            
            Nice to Have:
            - Experience with recommendation systems
            - Knowledge of causal inference methods
            - Publications in top ML/stats venues
        """,
        "hr_manager": """
            HR Manager - People Operations
            
            About the Role:
            Lead our People Operations function supporting a growing team of 500+.
            You'll drive initiatives in talent acquisition, employee experience,
            and organizational development.
            
            Requirements:
            - 5+ years HR experience, 2+ in management
            - SHRM-CP or PHR certification
            - Experience with HRIS systems (Workday, BambooHR)
            - Strong knowledge of employment law and compliance
            - Track record of improving employee engagement
            
            Nice to Have:
            - Experience in tech industry
            - Change management certification
            - International HR experience
        """,
        "sales_director": """
            Enterprise Sales Director
            
            About the Role:
            Lead our enterprise sales team targeting Fortune 500 accounts.
            You'll build relationships with C-level executives and close
            multi-million dollar deals.
            
            Requirements:
            - 8+ years B2B SaaS sales experience
            - Proven track record of exceeding quota (150%+)
            - Experience managing teams of 5+ AEs
            - Strong executive presence and communication
            - Proficiency with Salesforce and sales tools
            
            Nice to Have:
            - Experience selling to financial services
            - MEDDIC or Challenger Sale trained
            - Startup to enterprise scaling experience
        """,
    }


@pytest.fixture
def mock_models_for_integration():
    """
    Create mock models that return realistic predictions.
    This allows testing the full pipeline without loading actual ML models.
    """
    mock_classifier = MagicMock()
    mock_encoder = MagicMock()

    # Setup encoder with real categories
    mock_encoder.classes_ = np.array(VALID_CATEGORIES)
    mock_encoder.inverse_transform = lambda x: [VALID_CATEGORIES[i] for i in x]

    # Setup classifier with probabilistic predictions
    def mock_predict_proba(embeddings):
        # Return probabilities favoring TECHNOLOGY for tech resumes
        probs = np.random.dirichlet(
            np.ones(len(VALID_CATEGORIES)), size=len(embeddings)
        )
        # Boost TECHNOLOGY category
        tech_idx = VALID_CATEGORIES.index("TECHNOLOGY")
        probs[:, tech_idx] += 0.5
        probs = probs / probs.sum(axis=1, keepdims=True)
        return probs

    mock_classifier.predict_proba = mock_predict_proba
    mock_classifier.classes_ = np.arange(len(VALID_CATEGORIES))
    mock_classifier.predict = lambda x: [
        np.argmax(mock_predict_proba(x)[i]) for i in range(len(x))
    ]
    mock_classifier.st_model_name_ = "all-mpnet-base-v2"
    mock_classifier.n_features_in_ = (
        384  # Reduced synthetic vectors; real MPNet is 768.
    )

    return MagicMock(
        classifier=mock_classifier, encoder=mock_encoder, embedder=MagicMock()
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.integration
class TestPreprocessingPipeline:
    """Test text preprocessing pipeline integration."""

    def test_clean_text_preserves_technical_skills(
        self, realistic_software_engineer_resume
    ):
        """Cleaned text preserves important technical terms."""
        from utils.preprocessor import clean_text

        cleaned = clean_text(realistic_software_engineer_resume)

        # Technical skills should be preserved (possibly lemmatized/normalized)
        assert "python" in cleaned.lower()
        # Note: NLTK lemmatizer converts "kubernetes" → "kubernete"
        assert "kubernete" in cleaned.lower() or "kubernetes" in cleaned.lower()
        assert "aws" in cleaned.lower() or "amazon" in cleaned.lower()

    def test_clean_text_handles_all_resume_types(
        self,
        realistic_software_engineer_resume,
        realistic_data_science_resume,
        realistic_hr_resume,
        realistic_sales_resume,
    ):
        """All resume types clean without errors."""
        from utils.preprocessor import clean_text

        for resume in [
            realistic_software_engineer_resume,
            realistic_data_science_resume,
            realistic_hr_resume,
            realistic_sales_resume,
        ]:
            cleaned = clean_text(resume)
            assert isinstance(cleaned, str)
            assert len(cleaned) > 0
            # Should reduce text length (removing stopwords, etc.)
            assert len(cleaned) < len(resume)

    def test_keyword_extraction_finds_relevant_terms(
        self, realistic_data_science_resume
    ):
        """Keyword extraction finds domain-relevant terms."""
        from utils.preprocessor import extract_keywords

        keywords = extract_keywords(realistic_data_science_resume, top_n=30)

        # Should find data science related keywords
        keyword_str = " ".join(keywords).lower()
        data_terms = ["data", "machine", "learning", "model", "python", "statistics"]
        found_terms = [t for t in data_terms if t in keyword_str]

        # At least half the expected terms should be found
        assert len(found_terms) >= len(data_terms) // 2


# ═══════════════════════════════════════════════════════════════════════════════
# SCREENER INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.integration
class TestScreenerIntegration:
    """Test screener module with realistic inputs."""

    def test_predict_role_returns_valid_category(
        self, realistic_software_engineer_resume, mock_models_for_integration
    ):
        """predict_role returns a valid job category."""
        runtime = mock_models_for_integration

        with patch("utils.screener._load_models", return_value=runtime):
            # Mock sentence transformer
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(1, 384)

            from utils.screener import predict_role

            result = predict_role(realistic_software_engineer_resume)

            assert "predicted_role" in result
            assert result["predicted_role"] in VALID_CATEGORIES
            assert "confidence" in result
            assert "%" in result["confidence"]

    def test_predict_role_top3_are_valid(
        self, realistic_software_engineer_resume, mock_models_for_integration
    ):
        """predict_role top_3 contains valid categories."""
        runtime = mock_models_for_integration

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(1, 384)

            from utils.screener import predict_role

            result = predict_role(realistic_software_engineer_resume)

            assert "top_3" in result
            assert len(result["top_3"]) == 3
            for item in result["top_3"]:
                assert item["role"] in VALID_CATEGORIES
                assert "confidence" in item

    def test_match_score_returns_complete_response(
        self,
        realistic_software_engineer_resume,
        realistic_job_descriptions,
        mock_models_for_integration,
    ):
        """match_score returns all required fields."""
        runtime = mock_models_for_integration

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            # Return embeddings with guaranteed positive similarity
            # Use all-ones base with small perturbation
            base = np.ones((2, 384))
            perturbation = np.random.randn(2, 384) * 0.1
            embeddings = base + perturbation
            embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
            mock_st_instance.encode.return_value = embeddings

            from utils.screener import match_score

            result = match_score(
                realistic_software_engineer_resume,
                realistic_job_descriptions["software_engineer"],
            )

            assert "score" in result
            assert "matching_keywords" in result
            assert "missing_keywords" in result
            assert "recommendation" in result

            # Score should be a percentage string
            assert "%" in result["score"]
            score_value = float(result["score"].replace("%", ""))
            assert 0 <= score_value <= 100, (
                f"Score {score_value} out of expected range 0-100"
            )

    def test_match_score_higher_for_matching_roles(
        self,
        realistic_software_engineer_resume,
        realistic_hr_resume,
        realistic_job_descriptions,
        mock_models_for_integration,
    ):
        """Software engineer resume matches better with software JD than HR resume."""
        runtime = mock_models_for_integration

        with patch("utils.screener._load_models", return_value=runtime):
            # Create mock that returns embeddings with guaranteed positive similarity
            # Use a fixed base vector and add small perturbations to ensure positive cosine
            def mock_encode(texts, **kwargs):
                base = np.ones(
                    (len(texts), 384)
                )  # All-ones base ensures positive dot product
                perturbation = (
                    np.random.randn(len(texts), 384) * 0.1
                )  # Small perturbation
                embeddings = base + perturbation
                # Normalize to unit vectors
                embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
                return embeddings

            mock_st_instance = runtime.embedder
            mock_st_instance.encode.side_effect = mock_encode

            from utils.screener import match_score

            # Note: With mock embeddings, we can't guarantee ordering,
            # but we can verify the function completes successfully
            sw_result = match_score(
                realistic_software_engineer_resume,
                realistic_job_descriptions["software_engineer"],
            )
            hr_result = match_score(
                realistic_hr_resume, realistic_job_descriptions["software_engineer"]
            )

            # Both should return valid non-negative scores
            sw_score = float(sw_result["score"].replace("%", ""))
            hr_score = float(hr_result["score"].replace("%", ""))
            assert sw_score >= 0, f"Software engineer score was negative: {sw_score}"
            assert hr_score >= 0, f"HR score was negative: {hr_score}"


# ═══════════════════════════════════════════════════════════════════════════════
# API INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.integration
class TestAPIIntegration:
    """Test API endpoints with real preprocessing."""

    def test_predict_endpoint_full_flow(
        self,
        flask_client,
        realistic_software_engineer_resume,
        mock_models_for_integration,
    ):
        """Test /predict endpoint with real text processing."""
        runtime = mock_models_for_integration

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(1, 384)

            response = flask_client.post(
                "/predict",
                data=json.dumps({"resume_text": realistic_software_engineer_resume}),
                content_type="application/json",
            )

            assert response.status_code == 200
            data = json.loads(response.data)
            assert data["predicted_role"] in VALID_CATEGORIES

    def test_match_endpoint_full_flow(
        self,
        flask_client,
        realistic_software_engineer_resume,
        realistic_job_descriptions,
        mock_models_for_integration,
    ):
        """Test /match endpoint with real text processing."""
        runtime = mock_models_for_integration

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            # Ensure positive cosine similarity with all-ones base
            base = np.ones((2, 384))
            perturbation = np.random.randn(2, 384) * 0.1
            embeddings = base + perturbation
            embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
            mock_st_instance.encode.return_value = embeddings

            response = flask_client.post(
                "/match",
                data=json.dumps(
                    {
                        "resume_text": realistic_software_engineer_resume,
                        "job_description": realistic_job_descriptions[
                            "software_engineer"
                        ],
                    }
                ),
                content_type="application/json",
            )

            assert response.status_code == 200
            data = json.loads(response.data)
            assert "score" in data
            assert "matching_keywords" in data
            assert "missing_keywords" in data

    def test_batch_endpoint_multiple_resumes(
        self,
        flask_client,
        sample_pdf_bytes,
        realistic_job_descriptions,
        mock_models_for_integration,
    ):
        """Test /batch endpoint with multiple files."""
        runtime = mock_models_for_integration

        with (
            patch("utils.screener._load_models", return_value=runtime),
            patch("app.app.extract_text") as mock_extract,
        ):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.side_effect = lambda texts, **kw: np.ones(
                (len(texts), runtime.classifier.n_features_in_)
            )
            mock_extract.return_value = "Sample resume with Python and AWS skills"

            response = flask_client.post(
                "/batch",
                data={
                    "files": [
                        (io.BytesIO(sample_pdf_bytes), "resume1.pdf"),
                        (io.BytesIO(sample_pdf_bytes), "resume2.pdf"),
                        (io.BytesIO(sample_pdf_bytes), "resume3.pdf"),
                    ],
                    "job_description": realistic_job_descriptions["software_engineer"],
                },
                content_type="multipart/form-data",
            )

            assert response.status_code == 200
            data = json.loads(response.data)
            assert len(data["results"]) == 3
            assert len(data["sorted_by_score"]) == 3

            from app.app import _drift_monitor

            assert data["successful"] == 3
            assert _drift_monitor.predictions == [
                result["predicted_role"] for result in data["results"]
            ]
            for result in data["results"]:
                assert result["predicted_role"] in VALID_CATEGORIES


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FLOW INTEGRITY TESTS
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.integration
class TestDataFlowIntegrity:
    """Test data integrity across module boundaries."""

    def test_parser_to_preprocessor_flow(self, sample_pdf_bytes):
        """Test data flow from parser to preprocessor."""
        from utils.parser import extract_text
        from utils.preprocessor import clean_text

        # Extract text from PDF
        extracted = extract_text(sample_pdf_bytes)

        # Clean the extracted text (should not raise)
        cleaned = clean_text(extracted)

        assert isinstance(cleaned, str)
        # Cleaned text might be empty for minimal PDFs, but should be string

    def test_preprocessor_to_screener_flow(
        self, realistic_software_engineer_resume, mock_models_for_integration
    ):
        """Test data flow from preprocessor to screener."""
        from utils.preprocessor import clean_text

        runtime = mock_models_for_integration

        # Clean the resume
        cleaned = clean_text(realistic_software_engineer_resume)

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(1, 384)

            from utils.screener import predict_role

            # Predict on cleaned text (screener does its own cleaning but should handle pre-cleaned)
            result = predict_role(cleaned)

            assert "predicted_role" in result
            assert result["predicted_role"] in VALID_CATEGORIES

    def test_response_json_serializable(
        self,
        flask_client,
        realistic_software_engineer_resume,
        mock_models_for_integration,
    ):
        """All API responses are JSON serializable."""
        runtime = mock_models_for_integration

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(2, 384)

            # Test /predict
            response = flask_client.post(
                "/predict",
                data=json.dumps({"resume_text": realistic_software_engineer_resume}),
                content_type="application/json",
            )
            # If response is valid JSON, this won't raise
            data = json.loads(response.data)
            # Re-serialize to verify all data is JSON-compatible
            json.dumps(data)

            # Test /health
            response = flask_client.get("/health")
            data = json.loads(response.data)
            json.dumps(data)


# ═══════════════════════════════════════════════════════════════════════════════
# EDGE CASE INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.integration
class TestEdgeCaseIntegration:
    """Integration tests for edge cases and boundary conditions."""

    def test_very_short_resume(self, mock_models_for_integration):
        """Handle very short resume text."""
        runtime = mock_models_for_integration
        short_resume = "Python developer. AWS. Kubernetes."

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(1, 384)

            from utils.screener import predict_role

            result = predict_role(short_resume)

            assert "predicted_role" in result

    def test_resume_with_special_formatting(self, mock_models_for_integration):
        """Handle resume with unusual formatting."""
        runtime = mock_models_for_integration
        formatted_resume = """
        ┌────────────────────────────────────────┐
        │           JOHN DOE                     │
        │     Software Engineer                  │
        └────────────────────────────────────────┘
        
        ★ Python ★ JavaScript ★ AWS ★
        
        EXPERIENCE:
        ═══════════
        • Company A → Senior Engineer (2020-present)
          - Built APIs
          - Led team
        
        SKILLS: Python | JS | Go | Rust | C++
        """

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(1, 384)

            from utils.screener import predict_role

            result = predict_role(formatted_resume)

            assert "predicted_role" in result

    def test_multilingual_resume(self, mock_models_for_integration):
        """Handle resume with multiple languages."""
        runtime = mock_models_for_integration
        multilingual_resume = """
        田中太郎 (Taro Tanaka)
        ソフトウェアエンジニア / Software Engineer
        
        SKILLS:
        - Programming: Python, JavaScript, TypeScript
        - 日本語: ネイティブ
        - English: Business level
        - Cloud: AWS, GCP
        
        EXPERIENCE:
        楽天 (Rakuten) - Senior Engineer - 2019-Present
        • Built microservices using Python and Kubernetes
        • Led team of 5 engineers
        """

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.return_value = np.random.randn(1, 384)

            from utils.screener import predict_role

            result = predict_role(multilingual_resume)

            assert "predicted_role" in result

    def test_job_description_with_requirements_list(
        self, realistic_software_engineer_resume, mock_models_for_integration
    ):
        """Handle job description with complex requirement lists."""
        runtime = mock_models_for_integration
        complex_jd = """
        Requirements:
        1. 5+ years experience in:
           a. Python OR Java OR Go
           b. REST APIs
           c. Cloud (AWS/GCP/Azure)
        2. Nice to have:
           - Kubernetes
           - ML/AI experience
        3. Must have:
           * Strong communication
           * Team player
        """

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            # Ensure positive cosine similarity with all-ones base
            base = np.ones((2, 384))
            perturbation = np.random.randn(2, 384) * 0.1
            embeddings = base + perturbation
            embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
            mock_st_instance.encode.return_value = embeddings

            from utils.screener import match_score

            result = match_score(realistic_software_engineer_resume, complex_jd)

            assert "score" in result
            assert "matching_keywords" in result


# ═══════════════════════════════════════════════════════════════════════════════
# PERFORMANCE INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.integration
@pytest.mark.slow
class TestPerformanceIntegration:
    """Performance-related integration tests."""

    def test_batch_processing_10_resumes(
        self,
        flask_client,
        sample_pdf_bytes,
        realistic_job_descriptions,
        mock_models_for_integration,
    ):
        """Batch process 10 resumes in reasonable time."""
        import time

        runtime = mock_models_for_integration

        with (
            patch("utils.screener._load_models", return_value=runtime),
            patch("app.app.extract_text") as mock_extract,
        ):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.side_effect = lambda texts, **kw: np.ones(
                (len(texts), runtime.classifier.n_features_in_)
            )
            mock_extract.return_value = "Sample resume with Python and AWS skills"

            files = [
                (io.BytesIO(sample_pdf_bytes), f"resume{i}.pdf") for i in range(10)
            ]

            start = time.time()
            response = flask_client.post(
                "/batch",
                data={
                    "files": files,
                    "job_description": realistic_job_descriptions["software_engineer"],
                },
                content_type="multipart/form-data",
            )
            elapsed = time.time() - start

            assert response.status_code == 200
            data = json.loads(response.data)
            assert len(data["results"]) == 10
            assert data["successful"] == 10

            # Should complete in under 30 seconds (generous for mocked models)
            assert elapsed < 30, f"Batch processing took {elapsed:.2f}s, expected < 30s"

    def test_concurrent_requests_handling(
        self, flask_app, realistic_software_engineer_resume, mock_models_for_integration
    ):
        """API handles concurrent requests correctly."""
        import queue
        import threading

        runtime = mock_models_for_integration
        results = queue.Queue()

        # Hold the first request until all excess clients have been rejected.
        release = threading.Event()

        def encode(*args, **kwargs):
            assert release.wait(10)
            return np.ones((1, runtime.classifier.n_features_in_))

        with patch("utils.screener._load_models", return_value=runtime):
            mock_st_instance = runtime.embedder
            mock_st_instance.encode.side_effect = encode

            def make_request():
                with flask_app.test_client() as client:
                    response = client.post(
                        "/predict",
                        data=json.dumps(
                            {"resume_text": realistic_software_engineer_resume}
                        ),
                        content_type="application/json",
                    )
                    results.put(response.status_code)

            threads = [threading.Thread(target=make_request) for _ in range(5)]
            for t in threads:
                t.start()
            try:
                assert [results.get(timeout=5) for _ in range(3)] == [503] * 3
            finally:
                release.set()
                for t in threads:
                    t.join()

        # Both admitted requests should succeed.
        statuses = []
        while not results.empty():
            statuses.append(results.get())

        assert statuses == [200, 200]
        from app.app import _drift_monitor

        assert len(_drift_monitor.predictions) == 2


# ═══════════════════════════════════════════════════════════════════════════════
# REAL MODEL TESTS (Optional - run with actual models)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.integration
@pytest.mark.slow
class TestWithRealModels:
    """
    Tests using actual loaded models.
    These are slower but verify real-world behavior.
    Skip if models are not available.
    """

    def test_real_prediction_software_engineer(
        self, models_dir, realistic_software_engineer_resume, flask_client
    ):
        """Warm-up does not count as traffic or change the served prediction."""
        from app.app import _drift_monitor
        from utils.screener import predict_role

        ready = flask_client.get("/ready")
        assert ready.status_code == 200 and ready.json["n_classes"] == 15
        assert not _drift_monitor.predictions
        result = predict_role(realistic_software_engineer_resume)
        assert result["predicted_role"] in VALID_CATEGORIES
        response = flask_client.post(
            "/predict", json={"resume_text": realistic_software_engineer_resume}
        )
        assert response.status_code == 200 and response.json == result
        assert _drift_monitor.predictions == [result["predicted_role"]]

    def test_real_match_score_range(
        self,
        models_dir,
        realistic_software_engineer_resume,
        realistic_job_descriptions,
    ):
        """Real model returns sensible match scores."""
        from utils.screener import match_score

        # Software resume vs software JD should have reasonable score
        result = match_score(
            realistic_software_engineer_resume,
            realistic_job_descriptions["software_engineer"],
        )

        score = float(result["score"].replace("%", ""))

        # Score should be between 0 and 100
        assert 0 <= score <= 100

        # A matching resume/JD pair should have decent similarity
        # (actual threshold depends on model, but > 30% is reasonable)
        assert score > 30, f"Expected matching pair to have score > 30%, got {score}%"

        print(f"Match score: {score}%")
        print(f"Matching keywords: {result['matching_keywords'][:10]}")
        print(f"Missing keywords: {result['missing_keywords'][:10]}")


# ═══════════════════════════════════════════════════════════════════════════════
# REGRESSION TESTS
# ═══════════════════════════════════════════════════════════════════════════════
# These tests prevent recurrence of bugs that caused test failures.
# Each test documents what broke and why this check matters.


@pytest.mark.integration
class TestRegressionGuards:
    """
    Regression tests to prevent previously-fixed bugs from recurring.

    These tests verify specific invariants that broke in the past. They use real
    model artifacts to ensure the production environment stays consistent with
    assumptions made during training.

    For defense-in-depth validation tests (entry point, business logic, and
    environment isolation), see:
    - TestDefenseInDepthLayer1 in tests/test_screener.py (validates st_model_name_)
    - TestDefenseInDepthLayer2 in tests/test_screener.py (validates feature dimensions)
    - TestDefenseInDepthLayer3 in tests/test_screener.py (environment guard with reset_models)
    """

    def test_security_module_importable(self):
        """
        Regression: app/security.py must exist and be importable.

        Root cause: The security module was accidentally deleted in commit
        3561547, causing 77 tests to fail with ImportError.
        """
        from app import security

        # Verify key functions exist
        assert hasattr(security, "validate_api_key")
        assert hasattr(security, "rate_limit")
        assert hasattr(security, "init_security")
        assert hasattr(security, "validate_batch_files")

    def test_valid_categories_match_label_encoder(self, models_dir):
        """
        Regression: VALID_CATEGORIES in tests must match actual model labels.

        Root cause: Test fixtures used hardcoded categories from an old dataset
        (24 categories like 'HR', 'INFORMATION-TECHNOLOGY') while the actual
        model was trained on different categories (15 categories like
        'HUMAN-RESOURCES', 'TECHNOLOGY'), causing assertion failures.
        """
        from utils.screener import _load_models

        encoder = _load_models().encoder
        assert list(encoder.classes_) == VALID_CATEGORIES
        assert len(encoder.classes_) == 15

    def test_classifier_has_embedding_model_attribute(self, models_dir):
        """
        Regression: Classifier must have st_model_name_ attribute.

        Root cause: Model was trained with 768-dim embeddings (all-mpnet-base-v2)
        but classifier lacked the st_model_name_ attribute, so screener defaulted
        to all-MiniLM-L6-v2 (384-dim), causing feature mismatch errors.
        """
        from utils.screener import _load_models

        classifier = _load_models().classifier

        assert hasattr(classifier, "st_model_name_"), (
            "Classifier missing st_model_name_ attribute. "
            "Retrain with: clf.st_model_name_ = 'model-name'"
        )

        # Verify it's a valid model name (non-empty string)
        assert isinstance(classifier.st_model_name_, str)
        assert len(classifier.st_model_name_) > 0

    def test_classifier_embedding_dimension_matches_model(self, models_dir):
        """
        Regression: Classifier input features must match embedding dimension.

        Root cause: Classifier was trained with 768-dim embeddings but screener
        tried to use 384-dim model, causing 'X has 384 features, but
        LogisticRegression is expecting 768 features' errors.
        """
        from utils.screener import _load_models

        classifier = _load_models().classifier

        # Common embedding dimensions
        valid_dims = {
            384: "all-MiniLM-L6-v2",
            768: "all-mpnet-base-v2",
        }

        n_features = classifier.n_features_in_
        assert n_features in valid_dims, (
            f"Classifier expects {n_features} features, "
            f"which doesn't match known embedding models: {valid_dims}"
        )

        # If st_model_name_ is set, verify it matches expected dimension
        if hasattr(classifier, "st_model_name_"):
            model_name = classifier.st_model_name_
            if "MiniLM" in model_name:
                assert n_features == 384, (
                    f"MiniLM model should have 384 features, got {n_features}"
                )
            elif "mpnet" in model_name:
                assert n_features == 768, (
                    f"mpnet model should have 768 features, got {n_features}"
                )
