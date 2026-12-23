"""Framework-independent validation of text, uploads and in-memory batches."""

import io
import re
import stat
import struct
import zipfile
import zlib
from collections.abc import Callable
from typing import Any

from app.settings import SecurityConfig

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_COMPRESSION_RATIO = 100


class InputValidationError(ValueError):
    """Raised when input validation fails."""


class TooLarge(InputValidationError):
    """An input exceeds a byte or text limit (HTTP 413)."""


def validate_resume(text: Any) -> str:
    return validate_text_input(
        text, "resume_text", SecurityConfig.MAX_RESUME_TEXT_LENGTH
    )


def validate_job(text: Any) -> str:
    return validate_text_input(
        text, "job_description", SecurityConfig.MAX_JOB_DESC_LENGTH
    )


def validate_text_input(
    text: Any, field_name: str, max_length: int, allow_empty: bool = False
) -> str:
    """
    Validate text input.

    Args:
        text: The input to validate
        field_name: Name of the field (for error messages)
        max_length: Maximum allowed length
        allow_empty: Whether empty strings are allowed

    Returns:
        Sanitized text string

    Raises:
        InputValidationError: If validation fails
    """
    if text is None:
        if allow_empty:
            return ""
        raise InputValidationError(f"{field_name} is required")

    if not isinstance(text, str):
        raise InputValidationError(f"{field_name} must be a string")

    if len(text) > max_length:
        raise TooLarge(
            f"{field_name} exceeds maximum length of {max_length:,} characters"
        )

    text = text.strip()
    if not text and not allow_empty:
        raise InputValidationError(f"{field_name} cannot be empty")

    return text


def validate_filename(filename: str) -> str:
    """
    Validate and sanitize a filename.

    Prevents path traversal and other filename attacks.

    Returns:
        Sanitized filename

    Raises:
        InputValidationError: If filename is invalid
    """
    if not isinstance(filename, str) or not filename.strip():
        raise InputValidationError("Filename is required")

    # Validate the whole upload path before discarding either kind of separator.
    if "\x00" in filename:
        raise InputValidationError("Invalid filename: contains null byte")
    path = re.sub(r"^[A-Za-z]:/", "", filename.replace("\\", "/"))
    parts = path.removeprefix("/").split("/")
    if any(".." in part or part.strip() == "." for part in parts):
        raise InputValidationError("Invalid filename: path traversal detected")
    if any(
        not part.strip(" .") or not re.fullmatch(r"[\w. -]+", part) for part in parts
    ):
        raise InputValidationError("Invalid filename: contains disallowed characters")
    filename = parts[-1]

    # Check length
    if len(filename) > SecurityConfig.MAX_FILENAME_LENGTH:
        raise InputValidationError(
            f"Filename exceeds maximum length of {SecurityConfig.MAX_FILENAME_LENGTH}"
        )

    return filename


def _check_upload(data: bytes) -> None:
    if not isinstance(data, bytes):
        raise InputValidationError("Expected uploaded bytes")
    if len(data) > MAX_UPLOAD_BYTES:
        raise TooLarge("Upload too large")


def validate_pdf_file(file_bytes: bytes, filename: str) -> None:
    """
    Validate a PDF file.

    Checks:
        - File signature (magic bytes)
        - File size
        - Filename extension

    Raises:
        InputValidationError: If validation fails
    """
    _check_upload(file_bytes)
    validate_filename(filename)

    if not filename.lower().endswith(".pdf"):
        raise InputValidationError("Only PDF files are supported")

    # Check PDF magic bytes
    if not file_bytes.startswith(b"%PDF-"):
        raise InputValidationError("Invalid PDF file: missing PDF signature")


def pdf_text(
    data: bytes, filename: str, extractor: Callable[[bytes], str] | None = None
) -> str:
    validate_pdf_file(data, filename)
    if extractor is None:
        from utils.parser import extract_resume

        extractor = extract_resume
    try:
        text = extractor(data)
    except TooLarge:
        raise
    except Exception as exc:
        # Parser diagnostics may contain uploaded text or filenames.
        raise InputValidationError("Unable to extract PDF text") from exc
    return validate_text_input(
        text, "PDF extracted text", SecurityConfig.MAX_RESUME_TEXT_LENGTH
    )


def _check_members(entries: list[zipfile.ZipInfo], archive_size: int) -> None:
    if len(entries) > SecurityConfig.MAX_ZIP_FILES:
        raise InputValidationError("ZIP contains too many files")
    total = sum(entry.file_size for entry in entries)
    if total > SecurityConfig.MAX_ZIP_UNCOMPRESSED:
        raise TooLarge("ZIP file too large when extracted")
    if total > archive_size * MAX_COMPRESSION_RATIO:
        raise InputValidationError("ZIP file has suspicious compression ratio")

    seen = set()
    for entry in entries:
        if entry.flag_bits & 1:
            raise InputValidationError("Encrypted ZIP files are not supported")
        if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise InputValidationError("Unsupported ZIP compression")
        if entry.file_size > entry.compress_size * MAX_COMPRESSION_RATIO:
            raise InputValidationError("ZIP member has suspicious compression ratio")
        if entry.file_size > MAX_UPLOAD_BYTES:
            raise TooLarge("ZIP member too large")

        # Check original names before zipfile's NUL and separator normalization.
        name = entry.orig_filename.removesuffix("/")
        kind = stat.S_IFMT(entry.external_attr >> 16)
        if (
            name.startswith("/")
            or "\\" in name
            or ":" in name
            or len(name) > SecurityConfig.MAX_FILENAME_LENGTH
            or name.casefold() in seen
            or kind not in (0, stat.S_IFDIR if entry.is_dir() else stat.S_IFREG)
            or (entry.is_dir() and entry.file_size)
        ):
            raise InputValidationError("Invalid filename in ZIP")
        try:
            validate_filename(name)
        except InputValidationError:
            raise InputValidationError("Invalid filename in ZIP") from None
        seen.add(name.casefold())


def zip_pdfs(data: bytes, filename: str) -> list[tuple[str, bytes]]:
    """Check the entire archive before returning any rows, including unreadable PDFs."""
    _check_upload(data)
    if not validate_filename(filename).lower().endswith(".zip"):
        raise InputValidationError("Only ZIP files are supported")
    rows = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            _check_members(entries, len(data))
            for entry in entries:
                with archive.open(entry) as member:
                    content = member.read(entry.file_size + 1)
                if len(content) != entry.file_size:
                    raise InputValidationError("Invalid ZIP file")
                if entry.filename.lower().endswith(".pdf"):
                    rows.append((entry.filename, content))
    except InputValidationError:
        raise
    except (
        zipfile.BadZipFile,
        zlib.error,
        struct.error,
        OSError,
        EOFError,
        RuntimeError,
        ValueError,
    ):
        raise InputValidationError("Invalid ZIP file") from None
    if not rows:
        raise InputValidationError("ZIP file contains no PDF files")
    return rows


def validate_zip_file(zip_bytes: bytes, filename: str) -> list[str]:
    return [name for name, _ in zip_pdfs(zip_bytes, filename)]


def validate_batch_files(files: list) -> list[tuple[str, bytes]]:
    """
    Validate batch file upload.

    Returns:
        List of (filename, file_bytes) tuples

    Raises:
        InputValidationError: If validation fails
    """
    if not files:
        raise InputValidationError("No files provided")

    if len(files) > SecurityConfig.MAX_BATCH_FILES:
        raise InputValidationError(
            f"Too many files (max {SecurityConfig.MAX_BATCH_FILES})"
        )

    validated = []
    remaining = MAX_UPLOAD_BYTES
    for f in files:
        if not f or not f.filename:
            continue

        try:
            file_bytes = f.read(remaining + 1)
            remaining -= len(file_bytes)
            if remaining < 0:
                raise TooLarge("Batch upload too large")
            validate_pdf_file(file_bytes, f.filename)
            validated.append((f.filename, file_bytes))
        except InputValidationError:
            raise
        except (OSError, ValueError, TypeError):
            raise InputValidationError("Error reading uploaded file") from None

    return validated
