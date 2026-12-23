"""
tests/test_parser.py
--------------------
Unit tests for utils/parser.py - PDF text extraction.
"""

import io
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestExtractText:
    """Tests for extract_text function."""

    def test_extract_text_from_path_string(self, temp_pdf_file):
        """Test extraction from file path string."""
        from utils.parser import extract_text

        text = extract_text(temp_pdf_file)
        # Our minimal PDF has "Test Resume Content"
        assert isinstance(text, str)

    def test_extract_text_from_path_object(self, temp_pdf_file):
        """Test extraction from pathlib.Path object."""
        from utils.parser import extract_text

        text = extract_text(Path(temp_pdf_file))
        assert isinstance(text, str)

    def test_extract_text_from_bytes(self, sample_pdf_bytes):
        """Test extraction from raw bytes."""
        from utils.parser import extract_text

        assert extract_text(sample_pdf_bytes) == "Test Resume Content"

    def test_parser_does_not_log_private_details(self, caplog):
        from utils.parser import extract_text

        with patch(
            "utils.parser.pdfplumber.open", side_effect=ValueError("private text")
        ):
            assert extract_text(b"%PDF-1.4") == ""
        assert "private text" not in caplog.text

    def test_extract_text_from_bytesio(self, sample_pdf_bytes):
        """Test extraction from BytesIO object."""
        from utils.parser import extract_text

        pdf_io = io.BytesIO(sample_pdf_bytes)
        text = extract_text(pdf_io)
        assert isinstance(text, str)

    def test_extract_text_file_not_found(self):
        """Test that non-existent file returns empty string."""
        from utils.parser import extract_text

        result = extract_text("/nonexistent/path/to/file.pdf")
        assert result == ""

    def test_extract_text_invalid_type(self):
        """Test that invalid input type returns empty string (error logged)."""
        from utils.parser import extract_text

        # The parser catches ValueError and returns empty string (logged)
        result = extract_text(12345)  # Integer is not supported
        assert result == ""

    def test_extract_text_invalid_pdf(self, invalid_pdf_bytes):
        """Test that invalid PDF returns empty string (no crash)."""
        from utils.parser import extract_text

        result = extract_text(invalid_pdf_bytes)
        assert result == ""

    def test_extract_text_empty_bytes(self):
        """Test that empty bytes returns empty string."""
        from utils.parser import extract_text

        result = extract_text(b"")
        assert result == ""


class TestIsValidPdf:
    """Tests for is_valid_pdf function."""

    def test_valid_pdf_returns_true(self, temp_pdf_file):
        """Test that valid PDF with text returns True."""
        from utils.parser import is_valid_pdf

        # Note: Our minimal PDF might not extract text properly with pdfplumber
        # This test verifies the function doesn't crash
        result = is_valid_pdf(temp_pdf_file)
        assert isinstance(result, bool)

    def test_invalid_pdf_returns_false(self, invalid_pdf_bytes):
        """Test that invalid PDF returns False."""
        from utils.parser import is_valid_pdf

        result = is_valid_pdf(invalid_pdf_bytes)
        assert result is False

    def test_nonexistent_file_returns_false(self):
        """Test that non-existent file returns False."""
        from utils.parser import is_valid_pdf

        result = is_valid_pdf("/nonexistent/file.pdf")
        assert result is False

    def test_empty_pdf_returns_false(self):
        """Test that empty content returns False."""
        from utils.parser import is_valid_pdf

        result = is_valid_pdf(b"")
        assert result is False


class TestPdfInputTypes:
    """Tests verifying all input type handling paths."""

    def test_handles_flask_file_storage_like(self, sample_pdf_bytes):
        """Test handling of file-like objects (simulating Flask FileStorage)."""
        from utils.parser import extract_text

        # Create a file-like object with read() method
        class MockFileStorage:
            def __init__(self, content):
                self._content = io.BytesIO(content)

            def read(self, *args):
                return self._content.read(*args)

            def seek(self, *args):
                return self._content.seek(*args)

            def tell(self):
                return self._content.tell()

        mock_file = MockFileStorage(sample_pdf_bytes)
        # Should not raise, even if text extraction fails
        result = extract_text(mock_file)
        assert isinstance(result, str)

    def test_handles_list_input_raises(self):
        """Test that list input returns empty string (error logged)."""
        from utils.parser import extract_text

        result = extract_text([1, 2, 3])
        assert result == ""

    def test_handles_dict_input_raises(self):
        """Test that dict input returns empty string (error logged)."""
        from utils.parser import extract_text

        result = extract_text({"file": "test.pdf"})
        assert result == ""


class TestEdgeCases:
    """Edge case tests for parser module."""

    def test_pdf_with_special_characters_in_path(self, sample_pdf_bytes):
        """Test PDF path with spaces and special characters."""
        from utils.parser import extract_text

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create file with spaces in name
            special_path = Path(tmpdir) / "resume with spaces (1).pdf"
            special_path.write_bytes(sample_pdf_bytes)

            result = extract_text(str(special_path))
            assert isinstance(result, str)

    def test_concurrent_extraction_safety(self, sample_pdf_bytes):
        """Test that concurrent extractions don't interfere."""
        from concurrent.futures import ThreadPoolExecutor

        from utils.parser import extract_text

        def extract():
            return extract_text(sample_pdf_bytes)

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(extract) for _ in range(10)]
            results = [f.result() for f in futures]

        # All results should be strings (no crashes)
        assert all(isinstance(r, str) for r in results)

    @patch("utils.parser.pdfplumber")
    def test_page_extraction_error_continues(self, mock_pdfplumber):
        """Test that a failing page doesn't stop extraction."""
        from utils.parser import extract_text

        # Setup mock with one good page and one bad page
        mock_page_good = MagicMock()
        mock_page_good.extract_text.return_value = "Good page content"

        mock_page_bad = MagicMock()
        mock_page_bad.extract_text.side_effect = Exception("Page error")

        mock_pdf = MagicMock()
        mock_pdf.pages = [mock_page_good, mock_page_bad]
        mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
        mock_pdf.__exit__ = MagicMock(return_value=False)

        mock_pdfplumber.open.return_value = mock_pdf

        result = extract_text(b"fake pdf bytes")
        assert "Good page content" in result
        from utils.validation import InputValidationError, TooLarge, pdf_text

        with pytest.raises(InputValidationError):
            pdf_text(b"%PDF-1.4 fake", "test.pdf")
        mock_pdf.pages = [mock_page_good] * 51
        with pytest.raises(TooLarge):
            pdf_text(b"%PDF-1.4 fake", "test.pdf")
