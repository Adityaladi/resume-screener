"""Pinned runtime inputs. Only the explicit preparation CLI may download."""

import hashlib
import io
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from zipfile import ZipFile

import joblib
import requests

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads(
    (PROJECT / "config/model_manifest.json").read_text(encoding="utf8")
)
PAIR = MANIFEST["pair"]
MPNET = MANIFEST["mpnet"]
HELP = "Run python scripts/prepare_runtime.py --fetch in a fresh SCREENER_RUNTIME_DIR."


def _plain(path: Path) -> None:
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise RuntimeError("Linked runtime assets are not supported.")


def runtime_root() -> Path:
    root = Path(os.getenv("SCREENER_RUNTIME_DIR", PROJECT.parent / "Runtime-Assets"))
    if not root.is_absolute():
        raise RuntimeError("SCREENER_RUNTIME_DIR must be absolute.")
    root = Path(os.path.abspath(root))
    for part in (*reversed(root.parents), root):
        if part.exists():
            _plain(part)
    if root.is_relative_to(PROJECT):
        raise RuntimeError("Keep SCREENER_RUNTIME_DIR outside the project.")
    return root


def bundle_dir() -> Path:
    return runtime_root() / MANIFEST["version"]


def matching_dir() -> Path:
    return runtime_root() / ("matching-" + MANIFEST["revision"])


def download(url: str, path: Path) -> None:
    # Bound staging writes before hash verification, even for chunked HTTP.
    remaining = (
        512 * 1024 * 1024 if path.name == "model.safetensors" else 8 * 1024 * 1024
    )
    if path.name in PAIR:
        remaining = PAIR[path.name]["bytes"]
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with path.open("xb") as out:
            for chunk in response.iter_content(1024 * 1024):
                remaining -= len(chunk)
                if remaining < 0:
                    raise RuntimeError("Runtime download exceeds size limit.")
                out.write(chunk)


def _verify(path: Path, digest: str) -> None:
    _plain(path)
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hasher.update(chunk)
    if hasher.hexdigest() != digest:
        raise RuntimeError(f"SHA-256 mismatch: {path.name}. {HELP}")


def prepare_nlp(fetch: bool = False) -> None:
    from utils.preprocessor import _get_nlp

    _get_nlp()
    spec = MANIFEST["stopwords"]
    directory = runtime_root() / ("nlp-" + spec["revision"])
    path = directory / "corpora/stopwords.zip"
    if fetch and not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            stage = Path(tmp) / "nlp"
            (stage / "corpora").mkdir(parents=True)
            archive = stage / "corpora/stopwords.zip"
            download(
                f"https://raw.githubusercontent.com/nltk/nltk_data/{spec['revision']}/packages/corpora/stopwords.zip",
                archive,
            )
            _verify(archive, spec["sha256"])
            _publish(stage, directory)
    for entry in (directory, path.parent):
        _plain(entry)
    _verify(path, spec["sha256"])
    with ZipFile(path) as corpus:
        if not corpus.read("stopwords/english").strip():
            raise RuntimeError("Missing English stopwords.")


def read_pair(source: Path) -> dict[str, bytes]:
    """Verify both bounded buffers before allowing either to be unpickled."""
    contents = {}
    try:
        _plain(source)
        for name, spec in PAIR.items():
            path = source / name
            _plain(path)
            with path.open("rb") as stream:
                data = stream.read(spec["bytes"] + 1)
            if (
                len(data) != spec["bytes"]
                or hashlib.sha256(data).hexdigest() != spec["sha256"]
            ):
                raise RuntimeError(f"Size or SHA-256 mismatch: {name}. {HELP}")
            contents[name] = data
    except OSError as exc:
        raise RuntimeError(f"Model files not found or unreadable. {HELP}") from exc
    return contents


def verify(directory: Path) -> dict[str, bytes]:
    pair = read_pair(directory)
    verify_mpnet(directory)
    return pair


def verify_mpnet(directory: Path) -> None:
    mpnet = directory / "mpnet"
    try:
        _plain(directory)
        _plain(mpnet)
        expected = {mpnet / name for name in MPNET}
        parents = {path.parent for path in expected}
        for folder in parents:
            _plain(folder)
            for child in folder.iterdir():
                if child not in expected | parents:
                    raise RuntimeError(f"Unexpected MPNet asset. {HELP}")
        for name, digest in MPNET.items():
            _verify(mpnet / name, digest)
    except OSError as exc:
        raise RuntimeError(f"Missing or unreadable MPNet files. {HELP}") from exc


def load_pair(directory: Path) -> tuple:
    pair = verify(directory)
    return tuple(
        joblib.load(io.BytesIO(pair[name]))
        for name in ("classifier.pkl", "label_encoder.pkl")
    )


def _publish(stage: Path, target: Path) -> None:
    try:
        stage.rename(target)
    except OSError:
        if not target.is_dir():
            raise
        # A concurrent publisher won. The caller validates that directory too.


def install(
    source: Path | None, weights: Path | None = None, *, matching_only: bool = False
) -> None:
    if matching_only and source is not None:
        raise ValueError("Matching mode does not accept a classifier.")
    target = matching_dir() if matching_only else bundle_dir()
    check = verify_mpnet if matching_only else verify
    local = read_pair(source) if source is not None else None
    if weights is not None:
        _verify(weights, MPNET["model.safetensors"])
    if target.exists():
        check(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        if local is not None:
            for name, data in local.items():
                (stage / name).write_bytes(data)
        elif not matching_only:
            base = f"https://huggingface.co/spaces/{MANIFEST['space']}/resolve/{MANIFEST['space_revision']}/models"
            for name in PAIR:
                download(f"{base}/{name}", stage / name)
            read_pair(stage)
        base = (
            f"https://huggingface.co/{MANIFEST['model']}/resolve/{MANIFEST['revision']}"
        )
        for name in MPNET:
            path = stage / "mpnet" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == "model.safetensors" and weights is not None:
                shutil.copyfile(weights, path)
            else:
                download(f"{base}/{name}", path)
        check(stage)
        _publish(stage, target)
    check(target)
