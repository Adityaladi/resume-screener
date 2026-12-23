"""Synthetic evaluation only. No classifier or model bundle is needed."""

import pytest


def test_experiment_writes(tmp_path, monkeypatch):
    from evaluation import artifacts

    project = tmp_path / "project"
    project.mkdir()
    serving = tmp_path / "bundle"
    serving.mkdir()
    monkeypatch.setattr(artifacts, "PROJECT", project)
    monkeypatch.setattr(artifacts, "bundle_dir", lambda: serving)
    files = [serving / name for name in ("classifier.pkl", "label_encoder.pkl")]
    for file in files:
        file.write_bytes(b"original")
    first, second = artifacts.new_run(), artifacts.new_run()
    assert first != second
    for run in (first, second):
        artifacts.write(run, "result.json", b"{}")
        with pytest.raises(FileExistsError):
            artifacts.write(run, "result.json", b"changed")
        assert (run / "result.json").read_bytes() == b"{}"
    for file in files:
        for path in [str(file), file.name.upper(), "../" + file.name, "a:b", "NUL.txt"]:
            with pytest.raises(ValueError):
                artifacts.write(first, path, b"changed")
        for root in (
            serving,
            first / ".." / ".." / ".." / "bundle",
            project / "models",
        ):
            with pytest.raises(ValueError):
                artifacts.write(root, "result.json", b"changed")
        assert file.read_bytes() == b"original"
    assert set(serving.iterdir()) == set(files)
    monkeypatch.setattr(artifacts, "bundle_dir", lambda: project / ".experiments")
    with pytest.raises(ValueError):
        artifacts.new_run()
    with pytest.raises(ValueError):
        artifacts.write(first, "unexpected.json", b"changed")


@pytest.mark.parametrize("name", ["optimized_train", "simplified_train"])
def test_retired_cli(name):
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    guard = ast.parse(path.read_text(encoding="utf8")).body[-1]
    assert isinstance(guard, ast.If)
    assert isinstance(guard.body[0], ast.Raise)


def corpus():
    from evaluation.lineage import LABELS, Record

    return [
        Record(
            str(i),
            f"synthetic term{i} topic{i % 7}",
            LABELS[i // 20],
            (i,) * (1 + i % 2),
        )
        for i in range(300)
    ]


def test_split():
    from dataclasses import replace

    from evaluation.lineage import LABELS
    from evaluation.split import lock

    rows = corpus()
    frozen = lock(rows)
    assert frozen == lock(rows[::-1])
    assert frozen != lock(rows, seed=7)
    assert frozen.proportions == (0.70, 0.15, 0.15)
    assert len(frozen.digest) == 64
    for partition in (frozen.train, frozen.validation, frozen.test):
        labels = [rows[int(g[0])].label for g in partition]
        assert labels != sorted(labels)
    rows.extend(
        [
            replace(rows[0], uid="duplicate"),
            replace(rows[0], uid="collision", text="token prefix"),
        ]
    )
    split = lock(rows)
    parts = [split.train, split.validation, split.test]
    assert sorted(uid for part in parts for g in part for uid in g) == sorted(
        r.uid for r in rows
    )
    assert any(g == ("0", "collision", "duplicate") for part in parts for g in part)
    for part in parts:
        ids = {uid for g in part for uid in g}
        assert {r.label for r in rows if r.uid in ids} == set(LABELS)
    with pytest.raises(ValueError, match="coverage"):
        lock(rows[:282])


def test_fold_boundary():
    from dataclasses import replace

    from evaluation.split import develop, lock

    rows = corpus()
    split = lock(rows)
    test = {uid for g in split.test for uid in g}
    validation = {uid for g in split.validation for uid in g}
    changed = [
        (
            replace(r, text="holdoutmarker", label="CHEF", tokens=(999,) * 4)
            if r.uid in test
            else r
        )
        for r in rows
    ]

    def run(records, fold):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.feature_selection import SelectKBest, chi2
        from sklearn.preprocessing import StandardScaler

        calls = []

        def fit(training):
            calls.append(tuple(r.uid for r in training))
            return calls[-1]

        def preprocess(training):
            fit(training)
            vectorizer = TfidfVectorizer()
            matrix = vectorizer.fit_transform(r.text for r in training)
            selector = SelectKBest(chi2, k=10)
            selected = selector.fit_transform(matrix, [r.label for r in training])
            svd = TruncatedSVD(n_components=2, random_state=42)
            scaler = StandardScaler().fit(svd.fit_transform(selected))
            return (
                vectorizer.vocabulary_,
                vectorizer.idf_.tolist(),
                selector.get_support().tolist(),
                svd.components_.tolist(),
                scaler.mean_.tolist(),
                scaler.scale_.tolist(),
            )

        def select(artifacts, valid):
            assert {r.uid for r in valid} == validation
            sizes = (2, 4)
            return min(sizes, key=lambda k: sum(abs(len(r.tokens) - k) for r in valid))

        stages = {
            "preprocess": preprocess,
            "resample": fit,
            "calibrate": fit,
            "threshold": fit,
        }
        result = develop(records, split, stages, select, excluded=fold)
        assert len(calls) == 4 and len(set(calls)) == 1
        assert set(calls[0]) == {g[0] for g in split.train if g not in fold}
        assert "holdoutmarker" not in result[0]["preprocess"][0]
        assert result[1] == 2
        assert (
            select(
                result[0],
                [replace(r, tokens=(99,) * 4) for r in records if r.uid in validation],
            )
            == 4
        )
        return result

    for fold in (split.train[:1], split.train[-1:]):
        assert run(rows, fold) == run(changed, fold)
    with pytest.raises(ValueError, match="fold"):
        run(rows, split.test)
    with pytest.raises(ValueError, match="coverage"):
        run(rows, split.train)
    with pytest.raises(ValueError, match="locked"):
        run(
            [replace(r, text="changed") if r.uid in validation else r for r in rows], ()
        )


def test_lineage():
    from evaluation.lineage import (
        LABELS,
        MERGED,
        TAXONOMY,
        Record,
        group,
        require_taxonomy,
    )

    assert len(set(LABELS)) == 15
    assert (LABELS[3], LABELS[12]) == ("BUSINESS", "SALES")
    require_taxonomy(TAXONOMY)
    with pytest.raises(ValueError, match="taxonomy"):
        require_taxonomy(MERGED)
    rows = [
        Record("a", "one two three four five", "SALES", (1,)),
        Record("b", "one two three four six", "SALES", (2,)),
        Record("c", "one two three seven six", "SALES", (3,)),
        Record("d", "different suffix", "SALES", (3,)),
        Record("e", "different suffix", "SALES", (3,)),
        Record("f", " DIFFERENT  suffix", "SALES", (3,)),
        Record("g", " ", "CHEF", (4,)),
        Record("h", "missing", None, (5,)),
        Record("i", "unknown", "OTHER", (6,)),
    ]
    result = group(rows)
    assert result == group(rows[::-1])
    assert result.rejected == {"blank": 1, "missing": 1, "unknown": 1}
    assert result.groups == (tuple(rows[:6]),)
    assert result.exact_repeats == 1 and result.normalized_repeats == 2
    for text, tokens in [("DIFFERENT suffix", (7,)), ("collision", (1,))]:
        disputed = rows + [Record("z", text, "BUSINESS", tokens)]
        blocked = group(disputed)
        assert blocked == group(disputed[::-1])
        assert not blocked.groups and blocked.rejected["conflict"] == 7
        assert blocked.conflicts == 1
    with pytest.raises(ValueError, match="identity"):
        group(rows * 2)
    with pytest.raises(ValueError, match="token"):
        group([Record("a", "valid", "SALES", ())])
    with pytest.raises(ValueError, match="budget"):
        group([Record("a", "word " * 129, "SALES", (0,))])


@pytest.mark.parametrize("label", [None, "UNKNOWN"])
def test_invalid_label_cannot_hide_conflict(label):
    from evaluation.lineage import Record, group

    rows = [
        Record("a", "one two three four five", "SALES", (1,)),
        Record("b", "one two three four six", label, (2,)),
        Record("c", "one two three seven six", "BUSINESS", (3,)),
    ]
    result = group(rows)
    assert group(rows[::-1]) == result
    assert result.conflicts == 1 and not result.groups
    assert sum(result.rejected.values()) == 3
    assert group(rows[:2]).rejected["ambiguous"] == 1


def test_duplicates_count_once_in_development():
    from dataclasses import replace

    from evaluation.split import develop, lock

    rows = corpus()
    rows += [replace(row, uid="copy" + row.uid, text=row.text.upper()) for row in rows]
    split = lock(rows)
    fitted, validation_size = develop(
        rows, split, {"count": len}, lambda _, valid: len(valid)
    )
    assert (fitted["count"], validation_size) == (210, 45)
    with pytest.raises(ValueError, match="locked"):
        develop(rows, replace(split, train=split.train + split.test), {}, len)
