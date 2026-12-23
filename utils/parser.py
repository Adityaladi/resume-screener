"""
utils/parser.py
---------------
PDF text extraction utilities using pdfplumber.
Accepts both file paths (str/Path) and file-like objects.
"""

import io
import logging
from pathlib import Path
from typing import Union

import pdfplumber

from app.settings import SecurityConfig
from utils.validation import TooLarge

logger = logging.getLogger(__name__)


def extract_resume(data: bytes) -> str:
    """Never rank a partially parsed upload."""
    return extract_text(data, strict=True)


def _open_pdf(source):
    if isinstance(source, (str, Path)):
        return pdfplumber.open(str(source))
    if isinstance(source, bytes):
        return pdfplumber.open(io.BytesIO(source))
    if hasattr(source, "read"):
        return pdfplumber.open(source)
    raise ValueError("Unsupported PDF input type")


def extract_text(
    pdf_input: Union[str, Path, io.IOBase, bytes], *, strict: bool = False
) -> str:
    """
    Extract plain text from a PDF file or file-like object.

    Handles:
    - File path strings (e.g., "/path/to/resume.pdf")
    - pathlib.Path objects
    - File-like objects (e.g., from Flask's request.files)
    - Raw bytes

    Args:
        pdf_input: A file path, Path object, file-like object, or bytes.
        strict: Limit screening to 50 pages and reject page extraction errors.

    Returns:
        Extracted text as a single string. Returns empty string on failure.

    Raises:
        TooLarge: If extracted text exceeds the resume limit.
    """
    text_parts: list[str] = []
    length = 0

    try:
        with _open_pdf(pdf_input) as pdf:
            if strict and len(pdf.pages) > 50:
                raise TooLarge("Resume exceeds 50 pages")
            for page_num, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text()
                except Exception:
                    logger.warning("Could not extract page %d", page_num)
                    if strict:
                        return ""
                    continue
                if page_text:
                    length += len(page_text) + bool(text_parts)
                    if length > SecurityConfig.MAX_RESUME_TEXT_LENGTH:
                        raise TooLarge("Extracted resume exceeds maximum length")
                    text_parts.append(page_text)

    except TooLarge:
        raise
    except Exception:
        logger.error("Error reading PDF")
        return ""

    full_text = "\n".join(text_parts).strip()

    if not full_text:
        logger.warning("No text extracted from PDF (possibly scanned/image-based).")

    return full_text


def is_valid_pdf(pdf_input: Union[str, Path, io.IOBase, bytes]) -> bool:
    """
    Check if the provided input is a readable, non-empty PDF.

    Args:
        pdf_input: A file path, Path object, file-like object, or bytes.

    Returns:
        True if text can be extracted successfully, False otherwise.
    """
    try:
        text = extract_text(pdf_input)
    except TooLarge:
        return False
    return len(text.strip()) > 0
