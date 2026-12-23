"""Offline synthetic checkpoint. No real-data reader or authorization override."""

import json
import sys

from evaluation.lineage import LABELS, TAXONOMY, Record, group
from evaluation.split import lock


def _dry_run() -> dict[str, object]:
    rows = [
        Record(str(i), f"fixture {i}", LABELS[i // 20], (i,))
        for i in range(20 * len(LABELS))
    ]
    # An unlabeled bridge links different labels by text and token identity.
    rows.extend(
        [
            Record("a", "left", "SALES", (900,)),
            Record("b", "LEFT", None, (901,)),
            Record("c", "PRIVATE_SENTINEL", "BUSINESS", (901,)),
        ]
    )
    audit = group(rows)
    split = lock(rows, seed=42)
    parts = (split.train, split.validation, split.test)
    return {
        "fixture": "synthetic-v1",
        "taxonomy": TAXONOMY,
        "classes": len(LABELS),
        "input": len(rows),
        "rejected": audit.rejected,
        "partitions": [sum(map(len, part)) for part in parts],
        "seed": split.seed,
        "split": split.digest,
    }


def main(args: list[str]) -> int:
    if args != ["--dry-run"]:
        print("Real preparation blocked; use --dry-run alone.", file=sys.stderr)
        return 2
    try:
        result = _dry_run()
    except ValueError:
        print("Synthetic preparation validation failed.", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
