"""Synthetic feature identity and numeric payload regressions."""

from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest


def test_raw_vs_train_then_test():
    from evaluation.features import require_order

    ids = ("a", "b", "c", "d")
    raw = np.array([[1], [2], [3], [4]])
    train, test = [0, 2], [1, 3]
    split = raw[train + test]
    split_ids = tuple(ids[i] for i in train + test)
    assert split.shape == raw.shape and split.tolist() != raw.tolist()
    require_order(split_ids, split_ids)
    with pytest.raises(ValueError, match="order"):
        require_order(ids, split_ids)


@pytest.mark.parametrize("ids", [(), ("a", "a"), (" ",), (1,), ("a" * 257,)])
def test_ambiguous_order(ids):
    from evaluation.features import require_order

    with pytest.raises(ValueError):
        require_order(ids, ids)


def digest(data):
    return sha256(data).hexdigest()


def npy(values):
    buffer = BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return buffer.getvalue()


def artifact(family="embedding", order=(0, 1, 2)):
    from evaluation.lineage import LABELS, TAXONOMY

    ids = ["a", "b", "c"]
    labels = ["SALES", "SALES", "BUSINESS"]
    values = {
        "embedding": [[1, 2], [3, 4], [5, 6]],
        "structured": [[7], [8], [9]],
        "tfidf": [[10], [11], [12]],
        "labels": [[LABELS.index(label)] for label in labels],
    }
    dtype = "<i4" if family == "labels" else "<f4"
    matrix = np.array(values[family], dtype=dtype)[list(order)]
    payload = npy(matrix)
    manifest = {
        "schema": "features-v1",
        "dataset_sha256": digest(b"synthetic source"),
        "row_ids": tuple(ids[i] for i in order),
        "text_hashes": tuple(digest(ids[i].encode()) for i in order),
        "labels": tuple(labels[i] for i in order),
        "taxonomy": TAXONOMY,
        "mapping": LABELS,
        "transform": "clean-v1",
        "family": family,
        "split": "split42:validation",
        "fold": "fold1",
        "model_revision": "model-v1",
        "tokenizer_revision": "tok-v1",
        "normalization": "l2",
        "token_limit": 64,
        "truncation": "right",
        "fitted_groups_sha256": (digest(b"train") if family == "tfidf" else None),
        "shape": matrix.shape,
        "dtype": dtype,
        "file_sha256": digest(payload),
    }
    return manifest, payload


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema", "features-v2"),
        ("dataset_sha256", digest(b"changed")),
        ("row_ids", ("b", "a", "c")),
        ("text_hashes", (digest(b"x"),) * 3),
        ("labels", ("SALES",) * 3),
        ("taxonomy", "merged"),
        ("mapping", ("SALES",)),
        ("transform", "old"),
        ("family", "structured"),
        ("split", "test"),
        ("fold", "2"),
        ("model_revision", "old"),
        ("tokenizer_revision", "old"),
        ("normalization", "none"),
        ("token_limit", 63),
        ("truncation", "left"),
        ("fitted_groups_sha256", digest(b"test")),
        ("shape", (3, 3)),
        ("dtype", "<f8"),
        ("file_sha256", digest(b"stale")),
    ],
)
def test_expected_identity_is_independent(key, value):
    from evaluation.features import load_feature

    expected, payload = artifact()
    with pytest.raises(ValueError):
        load_feature(expected, {**expected, key: value}, payload)
    incomplete = expected.copy()
    del incomplete[key]
    with pytest.raises(ValueError):
        load_feature(incomplete, incomplete, payload)


@pytest.mark.parametrize(
    "changes",
    [
        {"row_ids": ("a", "a", "c")},
        {"text_hashes": ("bad",) * 3},
        {"labels": ("UNKNOWN",) * 3},
        {"labels": ("SALES",)},
        {"taxonomy": "merged"},
        {"mapping": ()},
        {"token_limit": True},
        {"token_limit": 0},
        {"token_limit": 10**9},
        {"model_revision": " "},
        {"split": None},
        {"family": "other"},
        {"family": "tfidf"},
        {"fitted_groups_sha256": "bad"},
        {"shape": (3, True)},
        {"shape": (2, 2)},
        {"shape": (3, 10**12)},
        {"shape": (3, 0)},
        {"dtype": "|O"},
        {"extra": 1},
        {"dataset_sha256": "x" * 64},
        {"file_sha256": None},
        {"truncation": "maybe"},
    ],
)
def test_invalid_even_when_metadata_agrees(changes):
    from evaluation.features import load_feature

    manifest, payload = artifact()
    manifest.update(changes)
    with pytest.raises(ValueError, match="manifest|identities"):
        load_feature(manifest, manifest, payload)


@pytest.mark.parametrize(
    "damage",
    [
        lambda p: p[:-1],
        lambda p: p + b"x",
        lambda p: b"PK" + p[2:],
        lambda p: p[:8] + b"\xff\xff" + p[10:],
        lambda p: p.replace(b"<f4", b"|O "),
        lambda p: p.replace(b"(3, 2)", b"(3, 9)"),
        lambda p: p.replace(b"(3, 2)" + b", }" + b" " * 10, b"(3, 9999999999999)"),
        lambda p: npy(np.zeros((3, 2), dtype="<i4")),
        lambda p: npy(np.zeros((2, 3), dtype="<f4")),
    ],
)
def test_malformed_rejected_before_numpy_load(monkeypatch, damage):
    from evaluation.features import load_feature

    manifest, payload = artifact()
    damaged = damage(payload)
    assert damaged != payload
    manifest["file_sha256"] = digest(damaged)
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("unsafe load"))
    with pytest.raises(ValueError):
        load_feature(manifest, manifest, damaged)


def test_damaged_content_even_with_valid_header():
    from evaluation.features import load_feature

    manifest, payload = artifact()
    with pytest.raises(ValueError, match="digest"):
        load_feature(manifest, manifest, payload[:-1] + bytes([payload[-1] ^ 1]))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite(value):
    from evaluation.features import load_feature

    manifest, _ = artifact()
    payload = npy(np.full((3, 2), value, dtype="<f4"))
    manifest["file_sha256"] = digest(payload)
    with pytest.raises(ValueError, match="finite"):
        load_feature(manifest, manifest, payload)


def test_wrong_numeric_labels_with_matching_digest():
    from evaluation.features import load_feature

    manifest, payload = artifact("labels")
    payload = payload[:-4] + payload[-12:-8]
    manifest["file_sha256"] = digest(payload)
    with pytest.raises(ValueError, match="labels"):
        load_feature(manifest, manifest, payload)


def blocks():
    return {
        name: artifact(name) for name in ("labels", "structured", "tfidf", "embedding")
    }


def join(parts):
    from evaluation.features import join_features

    return join_features({k: m.copy() for k, (m, _) in parts.items()}, parts)


def test_join_exact_values_and_mapped_labels():
    from evaluation.lineage import LABELS

    x, y = join(blocks())
    assert x.tolist() == [[1, 2, 7, 10], [3, 4, 8, 11], [5, 6, 9, 12]]
    assert y.tolist() == [
        LABELS.index(label) for label in ("SALES", "SALES", "BUSINESS")
    ]


@pytest.mark.parametrize("family", ["embedding", "structured", "tfidf", "labels"])
def test_individually_valid_same_label_swap_rejected(family):
    parts = blocks()
    swapped = artifact(family, (1, 0, 2))
    assert parts[family][0]["labels"] == swapped[0]["labels"]
    parts[family] = swapped
    with pytest.raises(ValueError, match="order"):
        join(parts)


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_sha256", digest(b"other")),
        ("text_hashes", (digest(b"other"),) * 3),
        ("labels", ("BUSINESS",) * 3),
        ("split", "other"),
        ("fold", "other"),
        ("transform", "other"),
        ("fitted_groups_sha256", digest(b"other")),
    ],
)
def test_join_rejects_mixed_provenance(field, value):
    parts = blocks()
    parts["structured"][0][field] = value
    with pytest.raises(ValueError):
        join(parts)


def test_join_missing_family_and_wrong_slot():
    parts = blocks()
    del parts["tfidf"]
    with pytest.raises(ValueError):
        join(parts)
    parts["tfidf"] = parts["embedding"]
    with pytest.raises(ValueError):
        join(parts)


@pytest.mark.parametrize(
    "changes",
    [
        {"shape": (3, 16385)},
        {"token_limit": 64.0},
        {"shape": (3, 2.0)},
        {"dtype": np.dtype("<f4")},
        {"labels": ("SALES", None, "BUSINESS")},
        {"mapping": list(range(15))},
        {"row_ids": ["a", "b", "c"]},
    ],
)
def test_type_and_dimension_guards(changes):
    from evaluation.features import load_feature

    manifest, payload = artifact()
    with pytest.raises(ValueError, match="manifest|identities"):
        load_feature(manifest, {**manifest, **changes}, payload)


def test_total_bytes_bounded_independently_of_dimensions():
    from evaluation.features import load_feature

    manifest, _ = artifact()
    count = 1025
    manifest.update(
        row_ids=tuple(map(str, range(count))),
        labels=("SALES",) * count,
        text_hashes=(digest(b"x"),) * count,
        shape=(count, 16384),
    )
    with pytest.raises(ValueError, match="manifest"):
        load_feature(manifest, manifest, b"")


def test_join_checks_received_block_against_pinned_order():
    from evaluation.features import join_features

    parts = blocks()
    expected = {k: m.copy() for k, (m, _) in parts.items()}
    parts["tfidf"] = artifact("tfidf", (1, 0, 2))
    with pytest.raises(ValueError, match="order"):
        join_features(expected, parts)
