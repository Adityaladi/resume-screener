"""Enforce the exact model-test contract on a fresh pytest JUnit report."""

import argparse
from collections import Counter
from pathlib import Path

from defusedxml import ElementTree

MODEL_TESTS = {
    "tests.test_evidence.test_serving_parity",
    "tests.test_integration.TestWithRealModels.test_real_prediction_software_engineer",
    "tests.test_integration.TestWithRealModels.test_real_match_score_range",
    "tests.test_integration.TestRegressionGuards.test_valid_categories_match_label_encoder",
    "tests.test_integration.TestRegressionGuards.test_classifier_has_embedding_model_attribute",
    "tests.test_integration.TestRegressionGuards.test_classifier_embedding_dimension_matches_model",
    "tests.test_screener.TestIntegration.test_predict_role_integration",
    "tests.test_screener.TestIntegration.test_match_score_integration",
}


def check(report: Path, mode: str) -> None:
    root = ElementTree.parse(report, forbid_dtd=True).getroot()
    seen: Counter[str] = Counter()
    skipped = set()
    for case in root.iter("testcase"):
        name = f"{case.get('classname')}.{case.get('name')}"
        seen[name] += 1
        if case.find("error") is not None or case.find("failure") is not None:
            raise SystemExit(f"Unsuccessful test: {name}")
        skip = case.find("skipped")
        if skip is not None:
            if (skip.get("type"), skip.get("message")) != (
                "pytest.skip",
                "Model bundle not available",
            ):
                raise SystemExit(f"Unexpected skip reason: {name}")
            skipped.add(name)

    missing = {name for name in MODEL_TESTS if seen[name] != 1}
    if missing:
        raise SystemExit(f"Missing or duplicated model tests: {sorted(missing)}")
    expected = MODEL_TESTS if mode == "fast" else set()
    if skipped != expected:
        raise SystemExit(f"Unexpected skip differences: {sorted(skipped ^ expected)}")
    print(f"{mode}: {sum(seen.values())} results, {len(skipped)} expected skips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fast", "verified"))
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check(args.report, args.mode)
