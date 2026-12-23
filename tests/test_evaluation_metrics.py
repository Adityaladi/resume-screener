"""Hand-calculated metric checks; no classifier or corpus."""

import pytest

from evaluation.lineage import LABELS, TAXONOMY
from evaluation.metrics import evaluate


def test_vote_probability_is_not_the_probability_maximum():
    columns = LABELS[::-1]
    scores = {"TECHNOLOGY": 0.328, "DATA-SCIENCE": 0.283, "BUSINESS": 0.117}
    row = [scores.get(label, 0.272 / 12) for label in columns]
    result = evaluate(
        ["DATA-SCIENCE"],
        ["DATA-SCIENCE"],
        [row],
        taxonomy=TAXONOMY,
        columns=columns,
        expected_columns=columns,
    )
    assert result["top1"] == result["top3"] == 1
    assert result["decision_probabilities"] == [0.283]
    assert result["ranked_top3"] == [("TECHNOLOGY", "DATA-SCIENCE", "BUSINESS")]


def test_asymmetric_confusion_and_fixed_macro_denominator():
    a, b, _, d = LABELS[:4]
    result = evaluate(
        [a, a, a, b, d],
        [a, a, b, b, b],
        [[0.5, 0.3, 0.2] + [0] * 12] * 5,
        taxonomy=TAXONOMY,
        columns=LABELS,
        expected_columns=LABELS,
    )
    assert result["taxonomy"] == TAXONOMY
    assert result["labels"] == LABELS
    assert result["top1"] == 3 / 5
    assert result["top3"] == 4 / 5
    matrix = [[0] * 15 for _ in LABELS]
    matrix[0][:2] = [2, 1]
    matrix[1][1] = matrix[3][1] = 1
    assert result["confusion_matrix"] == matrix
    assert result["support"] == [3, 1, 0, 1] + [0] * 11
    assert result["precision"] == [1, 1 / 3] + [0] * 13
    assert result["recall"] == [2 / 3, 1] + [0] * 13
    assert result["macro_f1"] == pytest.approx((0.8 + 0.5) / 15)
    assert result["weighted_f1"] == pytest.approx((3 * 0.8 + 0.5) / 5)


def test_tied_third_place_uses_taxonomy_order_not_column_order_or_vote():
    columns = LABELS[::-1]
    result = evaluate(
        [LABELS[3]],
        [LABELS[3]],
        [[0] * 11 + [0.25] * 4],
        taxonomy=TAXONOMY,
        columns=columns,
        expected_columns=columns,
    )
    assert result["ranked_top3"] == [LABELS[:3]]
    assert result["top1"] == 1
    assert result["top3"] == 0


@pytest.mark.parametrize("field", ["taxonomy", "columns", "expected_columns"])
def test_mapping_and_taxonomy_must_be_explicit(field):
    options = {"taxonomy": TAXONOMY, "columns": LABELS, "expected_columns": LABELS}
    del options[field]
    with pytest.raises(TypeError, match=field):
        evaluate(["CHEF"], ["CHEF"], [[1] + [0] * 14], **options)


def test_misordered_or_incomplete_mapping_rejected_even_when_width_matches():
    for columns, expected in (
        (LABELS[::-1], LABELS),
        (LABELS[:-1], LABELS[:-1]),
        (LABELS[:1] * 15, LABELS[:1] * 15),
        (set(LABELS), set(LABELS)),
        (LABELS[:-1] + ("OTHER",), LABELS[:-1] + ("OTHER",)),
    ):
        with pytest.raises(ValueError, match="columns"):
            evaluate(
                ["CHEF"],
                ["CHEF"],
                [[1] + [0] * (len(columns) - 1)],
                taxonomy=TAXONOMY,
                columns=columns,
                expected_columns=expected,
            )


@pytest.mark.parametrize(
    "changes",
    [
        {"taxonomy": "merged-14"},
        {"truth": []},
        {"truth": None},
        {"truth": ["🚫"]},
        {"decisions": [1]},
        {"decisions": ["CHEF"] * 2},
        {"probabilities": []},
        {"probabilities": [None]},
        {"probabilities": [[1]]},
        {"probabilities": [[0] * 15]},
        {"probabilities": [[1.1, -0.1] + [0] * 13]},
        *(
            {"probabilities": [[x] + [0] * 14]}
            for x in (True, "1", float("nan"), float("inf"))
        ),
    ],
)
def test_invalid_inputs_never_produce_scores(changes):
    options = {
        "truth": ["CHEF"],
        "decisions": ["CHEF"],
        "probabilities": [[1] + [0] * 14],
        "taxonomy": TAXONOMY,
        "columns": LABELS,
        "expected_columns": LABELS,
    }
    with pytest.raises(ValueError):
        evaluate(**(options | changes))
