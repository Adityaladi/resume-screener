"""Private split manifest and fold-scoped preprocessing boundary."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass
from hashlib import sha256

from evaluation.lineage import LABELS, TAXONOMY, Record, canonical, group

Partition = tuple[tuple[str, ...], ...]
Rows = tuple[Record, ...]


def _digest(value: object) -> str:
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _snapshot(part: Partition, index: dict[str, Record]) -> str:
    return _digest([astuple(index[uid]) for g in part for uid in g])


@dataclass(frozen=True)
class Split:
    seed: int
    train: Partition
    validation: Partition
    test: Partition
    snapshots: tuple[str, ...]
    digest: str

    @property
    def proportions(self) -> tuple[float, ...]:
        counts = [sum(map(len, p)) for p in (self.train, self.validation, self.test)]
        return tuple(n / sum(counts) for n in counts)


def lock(records: Sequence[Record], seed: int = 42) -> Split:
    """Allocate by independent group count per class; keep every eligible ID."""
    audit = group(records)
    index = {r.uid: r for r in records}
    parts: list[list[tuple[str, ...]]] = [[], [], []]
    for label in LABELS:
        groups = [tuple(r.uid for r in g) for g in audit.groups if g[0].label == label]
        if len(groups) < 3:
            raise ValueError(f"insufficient group coverage for {label}")
        groups.sort(key=lambda ids: _digest((seed, ids)))
        size = max(1, round(0.15 * len(groups)))
        parts[0].extend(groups[2 * size :])
        parts[1].extend(groups[:size])
        parts[2].extend(groups[size : 2 * size])
    # Break class blocks without splitting groups or depending on source order.
    for part in parts:
        part.sort(key=lambda ids: _digest(("order", seed, ids)))
    train, validation, test = map(tuple, parts)
    snapshots = tuple(_snapshot(p, index) for p in (train, validation, test))
    digest = _digest((TAXONOMY, seed, parts, snapshots))
    return Split(seed, train, validation, test, snapshots, digest)


def _unique_rows(part: Partition, index: dict[str, Record]) -> Rows:
    """Use the lowest stable ID per normalized duplicate within each group."""
    rows = []
    for ids in part:
        seen = set()
        for uid in ids:
            row = index[uid]
            key = canonical(row.text)
            if key not in seen:
                rows.append(row)
                seen.add(key)
    return tuple(rows)


def develop(
    records: Sequence[Record],
    split: Split,
    stages: Mapping[str, Callable[[Rows], object]],
    select: Callable[[dict[str, object], Rows], object],
    *,
    excluded: Partition = (),
) -> tuple[dict[str, object], object]:
    """Only trusted fresh stage factories. No holdout callback or final scoring."""
    parts = (split.train, split.validation, split.test)
    ids = [uid for p in parts for g in p for uid in g]
    index = {r.uid: r for r in records}
    if (
        len(index) != len(records)
        or len(ids) != len(set(ids))
        or not set(ids) <= index.keys()
        or split.digest != _digest((TAXONOMY, split.seed, parts, split.snapshots))
        or tuple(_snapshot(p, index) for p in parts[:2]) != split.snapshots[:2]
    ):
        raise ValueError("invalid locked split or changed development data")
    omitted = set(excluded)
    if not omitted <= set(split.train):
        raise ValueError("fold exclusion outside training")
    training = _unique_rows(tuple(g for g in split.train if g not in omitted), index)
    if {r.label for r in training} != set(LABELS):
        raise ValueError("training fold lacks coverage")
    artifacts = {name: fit(training) for name, fit in stages.items()}
    return artifacts, select(artifacts, _unique_rows(split.validation, index))
