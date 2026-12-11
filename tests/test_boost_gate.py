"""Unit tests for the gate (`nh compare`) on synthetic scores."""

import json

import pytest

from nano_harness.boost.cli import main
from nano_harness.boost.gate import compare, load_runs


def rules(c):
    return {r.name: r.passed for r in c.rules}


def test_clear_gain_is_kept():
    before = {f"t{i}": [0.4] for i in range(10)}
    after = {f"t{i}": [0.6 + 0.02 * i] for i in range(10)}
    c = compare(before, after, threshold=0.05)
    assert c.keep
    assert rules(c) == {"gain": True, "noise": True, "hidden": None}
    assert c.gain == 0.29
    assert (c.before, c.after) == (0.4, 0.69)
    assert c.interval is not None and c.interval[0] > 0
    assert c.tasks["t0"] == (0.4, 0.6)


def test_gain_below_threshold_is_rejected():
    before = {f"t{i}": [0.5] for i in range(10)}
    after = {f"t{i}": [0.52] for i in range(10)}
    c = compare(before, after, threshold=0.05)
    assert not c.keep
    assert rules(c)["gain"] is False
    assert "is below the threshold 0.05" in c.rules[0].detail


def test_noisy_gain_is_rejected():
    # Mean gain +0.075 passes the threshold, but two tasks got much worse
    before = {t: [0.5] for t in "abcd"}
    after = {"a": [1.0], "b": [0.3], "c": [1.0], "d": [0.0]}
    c = compare(before, after, threshold=0.05)
    assert not c.keep
    assert rules(c) == {"gain": True, "noise": False, "hidden": None}
    assert "could be noise" in c.rules[1].detail


def test_worse_candidate_says_so():
    before = {f"t{i}": [0.8] for i in range(10)}
    after = {f"t{i}": [0.3] for i in range(10)}
    c = compare(before, after, threshold=0.05)
    assert not c.keep
    assert "is below 0: clearly worse" in c.rules[1].detail


def test_hidden_task_regression_is_rejected():
    before = {f"t{i}": [0.3] for i in range(10)}
    after = {f"t{i}": [0.8] for i in range(8)} | {"t8": [0.1], "t9": [0.1]}
    c = compare(before, after, threshold=0.05, hidden={"t8", "t9"})
    assert not c.keep
    assert rules(c) == {"gain": True, "noise": True, "hidden": False}
    assert c.hidden_gain == -0.2
    assert "t8" not in c.tasks and "t0" in c.tasks  # hidden tasks aren't listed


def test_one_task_one_run_skips_the_noise_rule():
    c = compare({"a": [0.5]}, {"a": [0.8]}, threshold=0.05)
    assert c.keep
    assert rules(c) == {"gain": True, "noise": None, "hidden": None}
    assert c.interval is None
    assert "can't tell gain from noise" in c.rules[1].detail


def test_one_task_with_repeats_resamples_runs():
    c = compare({"a": [0.2, 0.3, 0.2]}, {"a": [0.9, 1.0, 0.9]}, threshold=0.05)
    assert c.keep
    assert rules(c)["noise"] is True
    noisy = compare({"a": [0.2, 0.9, 0.2]}, {"a": [1.0, 0.1, 0.9]}, threshold=0.05)
    assert rules(noisy)["noise"] is False


def test_compares_only_tasks_both_benches_scored():
    before = {"a": [0.5], "b": [0.5], "c": []}  # c: no run could be graded
    after = {"a": [1.0], "b": [1.0], "d": [1.0]}
    c = compare(before, after, threshold=0.05)
    assert set(c.tasks) == {"a", "b"}
    assert c.notes == ["compared on the 2 tasks both benches scored; 2 left out"]
    with pytest.raises(ValueError, match="no scored tasks in common"):
        compare({"a": [0.5]}, {"b": [0.5]}, threshold=0.05)


def test_interval_is_reproducible():
    before = {f"t{i}": [0.1 * i] for i in range(8)}
    after = {f"t{i}": [0.1 * i + (0.3 if i % 2 else -0.1)] for i in range(8)}
    a = compare(before, after, threshold=0.05)
    b = compare(before, after, threshold=0.05)
    assert a.interval == b.interval


# --- results.json and the CLI ---


def write_results(folder, scores, hidden=()):
    folder.mkdir()
    tasks = {
        task_id: {"runs": [{"score": s} for s in runs]}
        for task_id, runs in scores.items()
    }
    data = {"tasks": tasks, "hidden": list(hidden)}
    (folder / "results.json").write_text(json.dumps(data), encoding="utf-8")
    return folder


def test_load_runs_drops_ungraded_runs(tmp_path):
    folder = write_results(tmp_path / "a", {"x": [0.5, None], "y": [None]}, ["y"])
    assert load_runs(folder) == ({"x": [0.5], "y": []}, {"y"})
    assert load_runs(folder / "results.json")[0]["x"] == [0.5]
    with pytest.raises(ValueError, match="No bench results"):
        load_runs(tmp_path / "missing")


def test_cli_compare_keep_and_reject(tmp_path, capsys):
    low = write_results(tmp_path / "low", {f"t{i}": [0.2] for i in range(6)})
    high = write_results(
        tmp_path / "high", {f"t{i}": [0.9 - 0.1 * i] for i in range(6)}
    )

    assert main(["compare", str(low), str(high), "--threshold", "0.05"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("keep · score 0.20 → 0.65 (+0.45)")
    assert "✓ gain +0.45 reaches the threshold 0.05" in out
    assert "- no hidden tasks" in out
    assert out.index("t0  0.20 → 0.90  +0.70") < out.index("t5  0.20 → 0.40  +0.20")

    assert main(["compare", str(high), str(low), "--threshold", "0.05"]) == 1
    assert capsys.readouterr().out.startswith("reject")

    assert main(["compare", str(low), str(high), "--threshold", "0.5", "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["keep"] is False
    assert data["rules"][0] == {
        "name": "gain",
        "passed": False,
        "detail": "gain +0.45 is below the threshold 0.50",
    }


def test_cli_compare_needs_a_threshold(tmp_path, capsys):
    a = write_results(tmp_path / "a", {"x": [0.5]})
    assert main(["compare", str(a), str(a), "-c", str(tmp_path / "none.toml")]) == 2
    assert "No config found" in capsys.readouterr().err
