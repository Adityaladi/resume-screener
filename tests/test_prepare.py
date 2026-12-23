"""Stage 4A: no source access, including on invalid invocations."""

import json

import pytest


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--real"],
        ["--real", "--authorized", "--source-status", "unknown"],
        ["--real", "--authorized", "--source-status", "approved"],
        ["--dry-run", "PRIVATE_SENTINEL"],
    ],
)
def test_denied_before_read(args, monkeypatch, capsys, caplog):
    from evaluation import prepare

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected file access")

    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", forbidden)
        patch.setattr("io.open", forbidden)
        patch.setattr("os.open", forbidden)
        assert prepare.main(args) == 2
    out, err = capsys.readouterr()
    assert not out and "blocked" in err
    assert "PRIVATE_SENTINEL" not in err + caplog.text


def test_synthetic_accounting(capsys, caplog):
    from evaluation import prepare

    assert prepare.main(["--dry-run"]) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["partitions"] == [210, 45, 45]
    assert result["rejected"] == {"missing": 1, "conflict": 2}
    assert result["input"] == 303
    assert result["classes"] == 15
    assert len(result["split"]) == 64
    assert not err and "PRIVATE_SENTINEL" not in out + caplog.text


def test_failure_redacts_record(monkeypatch, capsys, caplog):
    from evaluation import prepare

    def reject(rows, seed):
        raise ValueError(rows[-1].text)

    monkeypatch.setattr(prepare, "lock", reject)
    assert prepare.main(["--dry-run"]) == 1
    out, err = capsys.readouterr()
    assert not out and err and "PRIVATE_SENTINEL" not in err + caplog.text
