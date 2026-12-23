"""Score aligned decisions and probabilities without fitting or model access."""

from collections.abc import Sequence

from .lineage import LABELS, require_taxonomy


def _ordered(values: object) -> bool:
    return isinstance(values, Sequence) and not isinstance(
        values, (str, bytes, bytearray)
    )


def evaluate(
    truth: Sequence[str],
    decisions: Sequence[str],
    probabilities: Sequence[Sequence[float]],
    *,
    taxonomy: str,
    columns: Sequence[str],
    expected_columns: Sequence[str],
) -> dict[str, object]:
    """Compare decoded producer columns against an independently locked order.

    Inputs must already share row identity and order. Output vectors and both
    matrix axes follow LABELS, not producer order. Undefined ratios count as zero.
    """
    require_taxonomy(taxonomy)
    size = len(LABELS)
    if (
        not _ordered(columns)
        or not _ordered(expected_columns)
        or len(columns) != size
        or not all(isinstance(c, str) for c in columns)
        or set(columns) != set(LABELS)
        or tuple(columns) != tuple(expected_columns)
    ):
        raise ValueError("probability columns must match the complete locked order")
    if not all(_ordered(items) for items in (truth, decisions, probabilities)):
        raise ValueError("ordered input sequences required")
    count = len(truth)
    if not count or len(decisions) != count or len(probabilities) != count:
        raise ValueError("nonempty inputs with matching row counts required")

    index = {label: i for i, label in enumerate(LABELS)}
    matrix = [[0] * size for _ in LABELS]
    ranked_top3 = []
    decision_probabilities = []
    hits = 0
    for actual, decision, row in zip(truth, decisions, probabilities, strict=True):
        if not all(isinstance(x, str) and x in index for x in (actual, decision)):
            raise ValueError("unknown truth or decision label")
        if (
            not _ordered(row)
            or len(row) != size
            or not all(type(p) in (int, float) and 0 <= p <= 1 for p in row)
            or abs(sum(row) - 1) > 1e-6
        ):
            raise ValueError("invalid probability distribution")
        scores = dict(zip(columns, row, strict=True))
        # Stable sorting breaks ties in taxonomy order, even at the cutoff.
        ranking = tuple(sorted(LABELS, key=scores.__getitem__, reverse=True)[:3])
        ranked_top3.append(ranking)
        decision_probabilities.append(scores[decision])
        hits += actual in ranking
        matrix[index[actual]][index[decision]] += 1

    support = [sum(row) for row in matrix]
    predicted = [sum(column) for column in zip(*matrix, strict=True)]
    correct = [row[i] for i, row in enumerate(matrix)]
    f1 = [
        2 * tp / (n + m) if n + m else 0.0
        for tp, n, m in zip(correct, support, predicted, strict=True)
    ]
    return {
        "taxonomy": taxonomy,
        "labels": LABELS,
        "top1": sum(correct) / count,
        "top3": hits / count,
        "ranked_top3": ranked_top3,
        "decision_probabilities": decision_probabilities,
        "confusion_matrix": matrix,
        "support": support,
        "precision": [
            tp / n if n else 0.0 for tp, n in zip(correct, predicted, strict=True)
        ],
        "recall": [
            tp / n if n else 0.0 for tp, n in zip(correct, support, strict=True)
        ],
        "macro_f1": sum(f1) / size,
        "weighted_f1": sum(f * n for f, n in zip(f1, support, strict=True)) / count,
    }
