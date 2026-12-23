"""Strict evaluation-only feature alignment; never infer order from labels."""

import re
from hashlib import sha256
from io import BytesIO
from typing import Any

import numpy as np

from evaluation.lineage import LABELS, TAXONOMY

MAX_BYTES = 64 * 1024 * 1024
MAX_COLUMNS = 16_384
FAMILIES = ("embedding", "structured", "tfidf", "labels")
SHARED = (
    "dataset_sha256",
    "row_ids",
    "text_hashes",
    "labels",
    "taxonomy",
    "mapping",
    "transform",
    "split",
    "fold",
)
REVISIONS = (
    "transform",
    "split",
    "fold",
    "model_revision",
    "tokenizer_revision",
    "normalization",
)
FIELDS = set(SHARED + REVISIONS) | {
    "schema",
    "family",
    "token_limit",
    "truncation",
    "fitted_groups_sha256",
    "shape",
    "dtype",
    "file_sha256",
}
Manifest = dict[str, Any]  # Untrusted input; validated before use.

MAX_ROWS = 50_000


def _identifier(value: object) -> bool:
    return type(value) is str and 0 < len(value) <= 256 and value.strip() == value


def require_order(expected: tuple[str, ...], actual: tuple[str, ...]) -> None:
    """Reject incomplete lineage, even if counts and class sequences match."""
    for ids in (expected, actual):
        if (
            type(ids) is not tuple
            or not 0 < len(ids) <= MAX_ROWS
            or not all(map(_identifier, ids))
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("invalid or duplicate row identities")
    if expected != actual:
        raise ValueError("row order mismatch")


def _digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and bool(re.fullmatch("[0-9a-f]+", value))
    )


def _check(condition: bool) -> None:
    if not condition:
        raise ValueError("invalid feature manifest")


def _validate(m: Manifest) -> None:
    _check(type(m) is dict and len(m) == len(FIELDS) and m.keys() == FIELDS)
    _check(
        all(
            _identifier(m[key])
            for key in ("schema", "taxonomy", "family", "dtype", "truncation")
        )
    )
    _check(m["schema"] == "features-v1" and m["taxonomy"] == TAXONOMY)
    mapping = m["mapping"]
    _check(
        type(mapping) is tuple
        and len(mapping) == len(LABELS)
        and all(map(_identifier, mapping))
        and mapping == LABELS
    )
    _check(all(_identifier(m[key]) for key in REVISIONS))
    _check(_digest(m["dataset_sha256"]) and _digest(m["file_sha256"]))
    ids = m["row_ids"]
    require_order(ids, ids)
    hashes, labels = m["text_hashes"], m["labels"]
    _check(
        type(hashes) is tuple and len(hashes) == len(ids) and all(map(_digest, hashes))
    )
    _check(
        type(labels) is tuple
        and len(labels) == len(ids)
        and all(_identifier(label) and label in LABELS for label in labels)
    )

    family, fitted = m["family"], m["fitted_groups_sha256"]
    _check(family in FAMILIES)
    _check(_digest(fitted) or (fitted is None and family != "tfidf"))
    limit = m["token_limit"]
    _check(type(limit) is int and 0 < limit <= 65_536)
    _check(m["truncation"] in ("left", "right", "none"))
    shape = m["shape"]
    _check(
        type(shape) is tuple and len(shape) == 2 and all(type(n) is int for n in shape)
    )
    _check(shape[0] == len(ids) and 0 < shape[1] <= MAX_COLUMNS)
    _check(shape[0] * shape[1] * 4 <= MAX_BYTES)
    if family == "labels":
        _check(shape[1] == 1 and m["dtype"] == "<i4" and fitted is None)
    else:
        _check(m["dtype"] == "<f4")


def load_feature(expected: Manifest, manifest: Manifest, payload: bytes) -> np.ndarray:
    """Check against an independent pinned manifest, never a cache's own assertion."""
    _validate(expected)
    _validate(manifest)
    require_order(expected["row_ids"], manifest["row_ids"])
    if expected != manifest:
        raise ValueError("feature manifest mismatch")

    # Generate the sole accepted header from bounded dimensions. Never parse a
    # supplied descriptor, header length or shape to decide what to allocate.
    rows, cols = expected["shape"]
    header = BytesIO()
    np.lib.format.write_array_header_1_0(
        header,
        {
            "descr": expected["dtype"],
            "fortran_order": False,
            "shape": (rows, cols),
        },
    )
    prefix = header.getvalue()
    if (
        type(payload) is not bytes
        or len(payload) != len(prefix) + rows * cols * 4
        or not payload.startswith(prefix)
    ):
        raise ValueError("invalid NPY header or payload size")
    if sha256(payload).hexdigest() != expected["file_sha256"]:
        raise ValueError("feature digest mismatch")
    array = np.load(BytesIO(payload), allow_pickle=False, max_header_size=1024)
    if not np.isfinite(array).all():
        raise ValueError("non-finite feature values")
    if expected["family"] == "labels":
        codes = [LABELS.index(label) for label in expected["labels"]]
        if array[:, 0].tolist() != codes:
            raise ValueError("encoded labels disagree with manifest")
    return array


def join_features(
    expected: dict[str, Manifest],
    parts: dict[str, tuple[Manifest, bytes]],
) -> tuple[np.ndarray, np.ndarray]:
    """Join verified blocks in fixed order and return the target separately."""
    if expected.keys() != set(FAMILIES) or parts.keys() != expected.keys():
        raise ValueError("missing or unexpected feature family")
    reference = expected["labels"]
    fitted = set()
    for family in FAMILIES:
        m = expected[family]
        _validate(m)
        if m["family"] != family:
            raise ValueError("wrong family slot")
        if m["fitted_groups_sha256"] is not None:
            fitted.add(m["fitted_groups_sha256"])
    for m in expected.values():
        require_order(reference["row_ids"], m["row_ids"])
        if len(fitted) != 1 or any(m[key] != reference[key] for key in SHARED):
            raise ValueError("mixed feature provenance")
    arrays = [load_feature(expected[name], *parts[name]) for name in FAMILIES]
    return np.concatenate(arrays[:-1], axis=1), arrays[-1][:, 0]
