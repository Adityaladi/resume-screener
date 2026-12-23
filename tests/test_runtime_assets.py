"""Integrity, publication and cold-start regressions, without real weights."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from unittest.mock import Mock

import pytest

from utils import screener


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("SCREENER_RUNTIME_DIR", str(tmp_path))
    return tmp_path


def test_cold_start_retry_and_switch(root, monkeypatch):
    builds = []

    def build(directory):
        builds.append(directory)
        if len(builds) == 1:
            raise RuntimeError("warmup failed")
        return screener.Runtime(directory, object(), object(), object())

    monkeypatch.setattr(screener, "_build_runtime", build, raising=False)
    with pytest.raises(RuntimeError, match="warmup failed"):
        screener._load_models()
    assert not screener.models_loaded()
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: screener._load_models(), range(18)))
    assert len(builds) == 2 and all(r is results[0] for r in results)
    assert screener.models_loaded()
    monkeypatch.setenv("SCREENER_RUNTIME_DIR", str(root / "other"))
    assert not screener.models_loaded()
    second = screener._load_models()
    assert second.embedder is not results[0].embedder
    screener.reset_models()
    assert not screener.models_loaded()
    assert screener._load_models().embedder is not second.embedder


def test_missing_assets_explain_provisioning(root):
    with pytest.raises(RuntimeError, match="prepare_runtime.py"):
        screener._load_models()
    assert not screener.models_loaded()


@pytest.fixture
def tiny(root, monkeypatch):
    from utils import runtime_assets as assets

    data = {"classifier.pkl": b"classifier", "label_encoder.pkl": b"encoder"}
    monkeypatch.setattr(
        assets,
        "PAIR",
        {
            k: {"bytes": len(v), "sha256": sha256(v).hexdigest()}
            for k, v in data.items()
        },
    )
    monkeypatch.setattr(
        assets, "MPNET", {"model.safetensors": sha256(b"weights").hexdigest()}
    )
    source = root / "models"
    source.mkdir()
    for name, contents in data.items():
        (source / name).write_bytes(contents)
    return assets, source


def test_matching_install_never_requests_pair(tiny, monkeypatch):
    assets, _ = tiny

    def fetch(url, path):
        assert "/spaces/" not in url
        path.write_bytes(b"weights")

    monkeypatch.setattr(assets, "download", fetch)
    assets.install(None, matching_only=True)
    target = assets.matching_dir()
    assert not assets.bundle_dir().exists()
    assert list(target.iterdir()) == [target / "mpnet"]
    (target / "mpnet/model.safetensors").write_bytes(b"bad")
    with pytest.raises(RuntimeError, match="SHA-256"):
        assets.install(None, matching_only=True)


@pytest.mark.parametrize("bad", [None, b"short", b"corrupt"])
def test_both_verified_before_deserialization(tiny, bad, monkeypatch):
    assets, source = tiny
    load = Mock(side_effect=AssertionError("unsafe deserialization"))
    monkeypatch.setattr(assets.joblib, "load", load)
    encoder = source / "label_encoder.pkl"
    (source / "mpnet").mkdir()
    (source / "mpnet/model.safetensors").write_bytes(b"weights")
    if bad is None:
        encoder.unlink()
    else:
        encoder.write_bytes(bad)
    with pytest.raises(RuntimeError):
        assets.load_pair(source)
    load.assert_not_called()


def test_partial_download_recovery_offline_hit_and_experiment_isolation(
    tiny, monkeypatch
):
    assets, source = tiny
    target = assets.bundle_dir()
    monkeypatch.setattr(
        assets, "download", lambda url, path: path.write_bytes(b"partial")
    )
    with pytest.raises(RuntimeError):
        assets.install(source)
    assert not target.exists()
    monkeypatch.setattr(
        assets, "download", lambda url, path: path.write_bytes(b"weights")
    )
    assets.install(source)
    for file in source.iterdir():
        file.write_bytes(b"experimental")
    monkeypatch.setattr(assets, "download", Mock(side_effect=AssertionError("network")))
    assets.install(None)
    assert (target / "classifier.pkl").read_bytes() == b"classifier"
    assert (target / "label_encoder.pkl").read_bytes() == b"encoder"
    with pytest.raises(RuntimeError, match="SHA-256"):
        assets.install(source)
    (target / "mpnet" / "pytorch_model.bin").write_bytes(b"unexpected")
    with pytest.raises(RuntimeError):
        assets.install(None)
    assert (target / "mpnet" / "pytorch_model.bin").exists()


def test_local_mismatch_prevents_download(tiny, monkeypatch):
    assets, source = tiny
    (source / "label_encoder.pkl").write_bytes(b"corrupt")
    monkeypatch.setattr(assets, "download", Mock(side_effect=AssertionError("network")))
    with pytest.raises(RuntimeError):
        assets.install(source)
    assert not assets.bundle_dir().exists()


def test_cli_bad_source_before_nlp_download(tiny, monkeypatch):
    import sys

    from scripts import prepare_runtime

    assets, source = tiny
    (source / "classifier.pkl").write_bytes(b"bad")
    monkeypatch.setattr(
        sys, "argv", ["prepare_runtime.py", "--from-local", str(source)]
    )
    monkeypatch.setattr(assets, "download", Mock(side_effect=AssertionError("network")))
    with pytest.raises(SystemExit) as failure:
        prepare_runtime.main()
    assert failure.value.code == 1


def test_python310_hashing(tiny, monkeypatch):
    import hashlib

    assets, source = tiny
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    assets._verify(source / "classifier.pkl", assets.PAIR["classifier.pkl"]["sha256"])


def test_fetch_only_pinned_sources_and_cold_load(tiny, monkeypatch):
    assets, source = tiny
    urls = []

    def download(url, path):
        urls.append(url)
        path.write_bytes(
            (source / path.name).read_bytes()
            if path.name in assets.PAIR
            else b"weights"
        )

    monkeypatch.setattr(assets, "download", download)
    assets.install(None)
    assert len(urls) == 3
    assert all(assets.MANIFEST["space_revision"] in url for url in urls[:2])
    assert assets.MANIFEST["revision"] in urls[2]
    monkeypatch.setattr(assets, "download", Mock(side_effect=AssertionError("network")))
    monkeypatch.setattr(assets.joblib, "load", lambda stream: stream.read())
    assert assets.load_pair(assets.bundle_dir()) == (b"classifier", b"encoder")


def test_nlp_only_install_offline_reuse_and_corruption(root, monkeypatch):
    from io import BytesIO
    from zipfile import ZipFile

    from utils import runtime_assets as assets

    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("stopwords/english", "the\nand\n")
    content = stream.getvalue()
    monkeypatch.setitem(
        assets.MANIFEST["stopwords"], "sha256", sha256(content).hexdigest()
    )
    fetch = Mock(side_effect=lambda url, path: path.write_bytes(content))
    monkeypatch.setattr(assets, "download", fetch)
    assets.prepare_nlp(fetch=True)
    assets.prepare_nlp()
    assert not assets.bundle_dir().exists()
    assert fetch.call_count == 1
    next(root.rglob("stopwords.zip")).write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256"):
        assets.prepare_nlp()
    assert fetch.call_count == 1


def test_offline_verify_never_fetches_missing_mpnet(tiny, monkeypatch):
    import sys

    from scripts import prepare_runtime

    assets, source = tiny
    source.rename(assets.bundle_dir())
    monkeypatch.setattr(assets, "download", Mock(side_effect=AssertionError("network")))
    monkeypatch.setattr(
        assets.joblib, "load", Mock(side_effect=AssertionError("unpickle"))
    )
    monkeypatch.setattr(sys, "argv", ["prepare_runtime.py", "--verify"])
    with pytest.raises(SystemExit) as failure:
        prepare_runtime.main()
    assert failure.value.code == 1
    assert not screener.models_loaded()


def test_failed_embedder_does_not_publish_verified_pair(root, monkeypatch):
    import numpy as np
    from sklearn.preprocessing import LabelEncoder
    from sklearn.svm import SVC

    clf = SVC(C=10, probability=True, class_weight="balanced")
    clf.st_model_name_ = "all-mpnet-base-v2"
    clf.classes_ = np.arange(15)
    clf.n_features_in_ = 768
    encoder = LabelEncoder()
    from config.categories import VALID_CATEGORIES

    encoder.classes_ = np.array(VALID_CATEGORIES)
    monkeypatch.setattr(screener, "load_pair", lambda directory: (clf, encoder))
    monkeypatch.setattr(screener, "prepare_nlp", lambda: None)
    embedder = Mock()
    embedder.encode.return_value = np.zeros((1, 384))
    monkeypatch.setattr(screener, "_load_embedder", lambda directory: embedder)
    with pytest.raises(RuntimeError, match="Incompatible embedding"):
        screener._load_models()
    assert not screener.models_loaded()
    encoder.classes_ = encoder.classes_[::-1]
    with pytest.raises(RuntimeError, match="label mapping"):
        screener._load_models()
    encoder.classes_[1] = encoder.classes_[0]
    with pytest.raises(RuntimeError, match="label mapping"):
        screener._load_models()
    assert not screener.models_loaded()


def test_experiment_directory_cannot_be_selected(monkeypatch):
    from utils import runtime_assets as assets

    monkeypatch.setenv("SCREENER_RUNTIME_DIR", str(assets.PROJECT / "models"))
    with pytest.raises(RuntimeError, match="outside"):
        assets.bundle_dir()
