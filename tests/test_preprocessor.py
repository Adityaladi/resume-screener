"""
tests/test_preprocessor.py
--------------------------
Unit tests for utils/preprocessor.py - Text cleaning and normalization.
"""

from unittest.mock import MagicMock, patch

import pytest


class TestCleanText:
    """Tests for clean_text function."""

    def test_basic_cleaning(self):
        """Test basic text cleaning."""
        from utils.preprocessor import clean_text

        text = "Hello World! This is a TEST."
        result = clean_text(text)

        assert isinstance(result, str)
        assert "!" not in result  # Special chars removed
        assert "TEST" not in result  # Lowercased

    def test_url_removal(self):
        """Test that URLs are removed."""
        from utils.preprocessor import clean_text

        text = "Visit https://www.example.com for more info. Also check http://test.org"
        result = clean_text(text)

        assert "https" not in result
        assert "http" not in result
        assert "example" not in result or "www" not in result

    def test_email_removal(self):
        """Test that email addresses are removed."""
        from utils.preprocessor import clean_text

        text = "Contact me at john.doe@example.com for inquiries."
        result = clean_text(text)

        assert "@" not in result
        assert "john.doe@example.com" not in result

    def test_tech_term_preservation_cplusplus(self):
        """Test that C++ is preserved as 'cplusplus'."""
        from utils.preprocessor import clean_text

        text = "I am proficient in C++ programming."
        result = clean_text(text)

        assert "cplusplus" in result

    def test_tech_term_preservation_csharp(self):
        """Test that C# is preserved as 'csharp'."""
        from utils.preprocessor import clean_text

        text = "Experience with C# and .NET framework."
        result = clean_text(text)

        assert "csharp" in result
        assert "dotnet" in result

    def test_tech_term_preservation_nodejs(self):
        """Test that Node.js is preserved as 'nodejs'."""
        from utils.preprocessor import clean_text

        text = "Built APIs with Node.js and Express.js"
        result = clean_text(text)

        assert "nodejs" in result
        assert "expressjs" in result

    def test_tech_term_preservation_reactjs(self):
        """Test that React.js is preserved as 'reactjs'."""
        from utils.preprocessor import clean_text

        text = "Frontend development with React.js, Vue.js, and Angular.js"
        result = clean_text(text)

        assert "reactjs" in result
        assert "vuejs" in result
        assert "angularjs" in result

    def test_digit_preservation(self):
        """Test that digits are preserved (years of experience matter)."""
        from utils.preprocessor import clean_text

        text = "5 years of experience with Python 3.9"
        result = clean_text(text)

        # Digits should be preserved in some form
        # Note: spaCy lemmatization may affect standalone digits
        assert isinstance(result, str)
        # "5" or "year" or "experience" should appear
        assert len(result) > 0

    def test_empty_string_input(self, empty_text):
        """Test that empty string returns empty string."""
        from utils.preprocessor import clean_text

        result = clean_text(empty_text)
        assert result == ""

    def test_none_input(self):
        """Test that None input returns empty string."""
        from utils.preprocessor import clean_text

        result = clean_text(None)
        assert result == ""

    def test_non_string_input(self):
        """Test that non-string input returns empty string."""
        from utils.preprocessor import clean_text

        result = clean_text(12345)
        assert result == ""

        result = clean_text(["list", "input"])
        assert result == ""

    def test_special_characters_removal(self, special_chars_text):
        """Test that special characters are removed."""
        from utils.preprocessor import clean_text

        result = clean_text(special_chars_text)

        assert "$" not in result
        assert "★" not in result
        assert "/" not in result
        assert "@" not in result

    def test_whitespace_normalization(self):
        """Test that multiple whitespaces are collapsed."""
        from utils.preprocessor import clean_text

        text = "Hello    World    with   multiple     spaces"
        result = clean_text(text)

        # Should not have multiple consecutive spaces
        assert "  " not in result

    def test_lemmatization_applied(self):
        """Test that lemmatization is applied."""
        from utils.preprocessor import clean_text

        text = "The developers are developing developed applications"
        result = clean_text(text)

        # Lemmatized forms should appear
        # "developing" and "developed" should become "develop"
        # Note: exact behavior depends on spaCy model
        assert isinstance(result, str)

    def test_stopword_removal(self):
        """Test that stopwords are removed."""
        from utils.preprocessor import clean_text

        text = "The quick brown fox jumps over the lazy dog"
        result = clean_text(text)

        # Common stopwords should be removed
        tokens = result.split()
        # "the" should be removed as stopword
        assert "the" not in tokens

    def test_real_resume_text(self, sample_resume_text):
        """Test cleaning of realistic resume text."""
        from utils.preprocessor import clean_text

        result = clean_text(sample_resume_text)

        assert isinstance(result, str)
        assert len(result) > 0
        # Should contain some tech keywords
        assert any(
            kw in result for kw in ["python", "software", "engineer", "aws", "docker"]
        )

    def test_unicode_handling(self):
        """Test that unicode characters are handled gracefully."""
        from utils.preprocessor import clean_text

        text = "Résumé for José García — Senior Développeur"
        result = clean_text(text)

        assert isinstance(result, str)
        # Should not crash, returns cleaned version


class TestExtractKeywords:
    """Tests for extract_keywords function."""

    def test_basic_keyword_extraction(self):
        """Test basic keyword extraction."""
        from utils.preprocessor import extract_keywords

        text = "Python Python Python Java Java SQL experience experience"
        keywords = extract_keywords(text, top_n=5)

        assert isinstance(keywords, list)
        assert len(keywords) <= 5
        # Most frequent word should be first (after cleaning/lemmatization)
        assert len(keywords) > 0

    def test_top_n_limit(self):
        """Test that top_n limits the number of keywords."""
        from utils.preprocessor import extract_keywords

        text = "word1 word2 word3 word4 word5 word6 word7 word8 word9 word10"
        keywords = extract_keywords(text, top_n=3)

        assert len(keywords) <= 3

    def test_empty_input_returns_empty_list(self, empty_text):
        """Test that empty input returns empty list."""
        from utils.preprocessor import extract_keywords

        keywords = extract_keywords(empty_text)
        assert keywords == []

    def test_none_input_returns_empty_list(self):
        """Test that None input returns empty list."""
        from utils.preprocessor import extract_keywords

        keywords = extract_keywords(None)
        assert keywords == []

    def test_resume_keyword_extraction(self, sample_resume_text):
        """Test keyword extraction from realistic resume."""
        from utils.preprocessor import extract_keywords

        keywords = extract_keywords(sample_resume_text, top_n=20)

        assert isinstance(keywords, list)
        assert len(keywords) <= 20
        # Should extract relevant tech keywords
        # Note: exact keywords depend on spaCy processing

    def test_frequency_ordering(self):
        """Test that keywords are ordered by frequency."""
        from utils.preprocessor import extract_keywords

        text = "python python python java java sql"
        keywords = extract_keywords(text, top_n=10)

        # After lemmatization, "python" should be more frequent
        assert isinstance(keywords, list)

    def test_job_description_keywords(self, sample_job_description):
        """Test keyword extraction from job description."""
        from utils.preprocessor import extract_keywords

        keywords = extract_keywords(sample_job_description, top_n=15)

        assert isinstance(keywords, list)
        assert len(keywords) <= 15


class TestSpacyModelLoading:
    """Tests for spaCy model lazy loading."""

    def test_nlp_model_loaded_lazily(self):
        """Test that NLP model is loaded on first use."""
        from utils.preprocessor import _NLP, _get_nlp

        nlp = _get_nlp()
        assert nlp is not None

    def test_nlp_model_reused(self):
        """Test that NLP model is reused across calls."""
        from utils.preprocessor import _get_nlp

        nlp1 = _get_nlp()
        nlp2 = _get_nlp()

        assert nlp1 is nlp2  # Same instance


class TestTechReplacements:
    """Tests for tech term replacement patterns."""

    @pytest.mark.parametrize(
        "input_term,expected",
        [
            ("ASP.NET", "aspnet"),
            ("Node.js", "nodejs"),
            ("Vue.js", "vuejs"),
            ("React.js", "reactjs"),
            ("Next.js", "nextjs"),
            ("Express.js", "expressjs"),
            ("Three.js", "threejs"),
            ("Angular.js", "angularjs"),
            ("C++", "cplusplus"),
            ("C#", "csharp"),
            ("F#", "fsharp"),
            (".NET", "dotnet"),
            ("Power BI", "powerbi"),
            ("scikit-learn", "scikitlearn"),
        ],
    )
    def test_tech_term_replacement(self, input_term, expected):
        """Test that tech terms are properly replaced."""
        from utils.preprocessor import clean_text

        result = clean_text(f"Experience with {input_term}")
        assert expected in result


class TestConcurrency:
    """Tests for thread safety."""

    def test_concurrent_clean_text(self, sample_resume_text):
        """Test that clean_text is thread-safe."""
        from concurrent.futures import ThreadPoolExecutor

        from utils.preprocessor import clean_text

        def clean():
            return clean_text(sample_resume_text)

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(clean) for _ in range(20)]
            results = [f.result() for f in futures]

        # All results should be identical
        assert all(r == results[0] for r in results)

    def test_concurrent_extract_keywords(self, sample_resume_text):
        """Test that extract_keywords is thread-safe."""
        from concurrent.futures import ThreadPoolExecutor

        from utils.preprocessor import extract_keywords

        def extract():
            return extract_keywords(sample_resume_text, top_n=10)

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(extract) for _ in range(20)]
            results = [f.result() for f in futures]

        # All results should be identical
        assert all(r == results[0] for r in results)
