"""Synthetic inputs for the shared upload boundary."""

import io
import stat
import zipfile

import pytest

from utils import validation as v


def archive(*entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "kind,limit",
    [
        ("validate_resume", "MAX_RESUME_TEXT_LENGTH"),
        ("validate_job", "MAX_JOB_DESC_LENGTH"),
    ],
)
def test_text_boundary(kind, limit, monkeypatch):
    monkeypatch.setattr(v.SecurityConfig, limit, 8)
    validate = getattr(v, kind)
    assert validate(" SQL ") == "SQL"
    for invalid in [None, False, [], {}, 123, " \n"]:
        with pytest.raises(ValueError):
            validate(invalid)
    with pytest.raises(v.TooLarge):
        validate("x" * 9)
    with pytest.raises(v.TooLarge):
        validate("x" + " " * 8)


def test_pdf_checks_before_and_after_extraction(sample_pdf_bytes, monkeypatch):
    def extract(data):
        assert data == sample_pdf_bytes
        return " Python "

    assert v.pdf_text(sample_pdf_bytes, r"C:\fakepath\CV.PDF", extract) == "Python"
    for data, name in [(b"invalid", "cv.pdf"), (sample_pdf_bytes, "cv.txt")]:
        with pytest.raises(ValueError):
            v.pdf_text(data, name, lambda _: pytest.fail("unexpected extraction"))
    with pytest.raises(ValueError, match="extract"):
        v.pdf_text(sample_pdf_bytes, "cv.pdf", lambda _: " \t")
    monkeypatch.setattr(v.SecurityConfig, "MAX_RESUME_TEXT_LENGTH", 5)
    with pytest.raises(v.TooLarge):
        v.pdf_text(sample_pdf_bytes, "cv.pdf", extract)
    with pytest.raises(v.TooLarge):
        v.pdf_text(sample_pdf_bytes, "cv.pdf")


def test_upload_limit(monkeypatch, sample_pdf_bytes):
    monkeypatch.setattr(v, "MAX_UPLOAD_BYTES", 12)
    with pytest.raises(v.TooLarge):
        v.pdf_text(sample_pdf_bytes, "cv.pdf")
    with pytest.raises(v.TooLarge):
        v.zip_pdfs(archive(("cv.pdf", sample_pdf_bytes)), "batch.zip")


def test_safe_zip_preserves_order_and_bad_rows(sample_pdf_bytes):
    entries = [("broken.pdf", b"broken"), ("valid.PDF", sample_pdf_bytes)]
    assert v.zip_pdfs(archive(*entries), "batch.zip") == entries
    assert v.pdf_text(sample_pdf_bytes, "valid.PDF") == "Test Resume Content"


@pytest.mark.parametrize(
    "name",
    [
        "/cv.pdf",
        r"C:\cv.pdf",
        r"..\bad.txt",
        "../",
        "cv<script>.pdf",
        "CV.PDF",
        "a//cv.pdf",
        "a/./cv.pdf",
    ],
)
def test_unsafe_entry_rejects_whole_zip(name):
    with pytest.raises(ValueError):
        v.zip_pdfs(archive(("cv.pdf", b"ok"), (name, b"")), "batch.zip")


def test_zip_rejects_link():
    link = zipfile.ZipInfo("link.pdf")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError):
        v.zip_pdfs(archive((link, b"cv.pdf")), "batch.zip")


def test_zip_limits_include_non_pdfs(monkeypatch):
    data = archive(("cv.pdf", b"abc"), ("notes.txt", b"def"))
    monkeypatch.setattr(v.SecurityConfig, "MAX_ZIP_UNCOMPRESSED", 5)
    with pytest.raises(v.TooLarge):
        v.zip_pdfs(data, "batch.zip")
    monkeypatch.setattr(v.SecurityConfig, "MAX_ZIP_UNCOMPRESSED", 6)
    monkeypatch.setattr(v.SecurityConfig, "MAX_ZIP_FILES", 1)
    with pytest.raises(ValueError, match="too many files"):
        v.zip_pdfs(data, "batch.zip")


def test_zip_ratio_checked_per_member():
    data = archive(("cv.pdf", b"x" * 20000), ("pad.txt", bytes(range(256))))
    with pytest.raises(ValueError, match="compression ratio"):
        v.zip_pdfs(data, "batch.zip")


def test_zip_corruption_is_sanitized():
    data = archive(("private.pdf", b"bad"))
    with pytest.raises(ValueError, match="Invalid ZIP file") as error:
        v.zip_pdfs(data.replace(b"private", b"changed", 1), "batch.zip")
    assert "private" not in str(error.value)
