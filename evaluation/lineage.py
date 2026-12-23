"""Group before deduplication. Effective token IDs must come from one frozen recipe."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from unicodedata import normalize

from utils.runtime_assets import MANIFEST

LABELS = tuple(MANIFEST["labels"])
TAXONOMY = f"{MANIFEST['version']}:roles-15-v1"
MERGED = "research:sales-into-business-14-v1"


def require_taxonomy(value: str) -> None:
    if value != TAXONOMY:
        raise ValueError("incompatible taxonomy")


@dataclass(frozen=True)
class Record:
    uid: str
    text: str
    label: str | None
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Audit:
    groups: tuple[tuple[Record, ...], ...]
    rejected: Counter[str]
    conflicts: int
    exact_repeats: int
    normalized_repeats: int


def canonical(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def _components(rows: list[Record]) -> list[list[Record]]:
    parent = list(range(len(rows)))
    seen: dict[object, int] = {}

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, row in enumerate(rows):
        text = canonical(row.text)
        words = text.split()
        keys: list[object] = [text, row.tokens]
        # Synthetic near-match: equally long documents differing at one position.
        if len(words) >= 5:
            if len(words) > 128:
                raise ValueError("outside synthetic near-match budget")
            keys.extend(
                (j, tuple(words[:j] + words[j + 1 :])) for j in range(len(words))
            )
        for key in keys:
            parent[root(i)] = root(seen.setdefault(key, i))

    groups: dict[int, list[Record]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[root(i)].append(row)
    return list(groups.values())


def group(records: Sequence[Record]) -> Audit:
    if any(not isinstance(r.uid, str) or not r.uid.strip() for r in records) or len(
        {r.uid for r in records}
    ) != len(records):
        raise ValueError("missing or duplicate record identity")
    rejected: Counter[str] = Counter()
    rows = []
    for row in sorted(records, key=lambda r: r.uid):
        if not isinstance(row.text, str) or not canonical(row.text):
            rejected["blank"] += 1
        elif (
            not isinstance(row.tokens, tuple)
            or not row.tokens
            or any(type(t) is not int or t < 0 for t in row.tokens)
        ):
            raise ValueError("invalid effective tokens")
        else:
            rows.append(row)
    groups = []
    conflicts = 0
    for component in _components(rows):
        valid = []
        for row in component:
            if not isinstance(row.label, str) or not row.label.strip():
                rejected["missing"] += 1
            elif row.label not in LABELS:
                rejected["unknown"] += 1
            else:
                valid.append(row)
        if not valid:
            continue
        if len({r.label for r in valid}) > 1:
            conflicts += 1
            rejected["conflict"] += len(valid)
        elif len(valid) != len(component):
            rejected["ambiguous"] += len(valid)
        else:
            groups.append(tuple(component))
    return Audit(
        tuple(groups),
        rejected,
        conflicts,
        len(rows) - len({r.text for r in rows}),
        len(rows) - len({canonical(r.text) for r in rows}),
    )
