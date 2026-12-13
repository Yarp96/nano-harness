"""Unit tests for the gate (`nh compare`) on synthetic scores."""

import json

import pytest

from nano_harness.cli import main
from nano_harness.evals.gate import compare, load_runs


def rules(c):
    return {r.name: r.passed for r in c.rules}


def detail(c, name):
    return next(r.detail for r in c.rules if r.name == name)


# A gain of +0.08 whose runs disagree a lot: it could be luck
NOISY_BEFORE = {t: [0.5, 0.5, 0.5] for t in "abcd"}
NOISY_AFTER = {
    "a": [1.0, 0.0, 1.0],
    "b": [0.0, 1.0, 1.0],
    "c": [0.5, 0.5, 1.0],
    "d": [0.0, 0.5, 0.5],
}


def test_clear_gain_is_kept():
    before = {f"t{i}": [0.4, 0.4, 0.4] for i in range(10)}
    after = {f"t{i}": [0.6 + 0.02 * i] * 3 for i in range(10)}
    c = compare(before, after, threshold=0.05, clear_win=0.10)
    assert c.keep
    assert rules(c) == {"gain": True, "luck": True, "hidden": None}
    assert c.gain == 0.29
    assert (c.before, c.after) == (0.4, 0.69)
    assert c.interval is not None and c.interval[0] > 0
    assert "is above 0: not luck" in detail(c, "luck")
    assert c.tasks["t0"] == (0.4, 0.6)
    assert c.to_confirm == []


def test_gain_below_threshold_is_rejected():
    before = {f"t{i}": [0.5] for i in range(10)}
    after = {f"t{i}": [0.52] for i in range(10)}
    c = compare(before, after, threshold=0.05)
    assert not c.keep
    assert rules(c)["gain"] is False
    assert "is below the threshold 0.050" in detail(c, "gain")


def test_lucky_gain_is_rejected():
    c = compare(NOISY_BEFORE, NOISY_AFTER, threshold=0.05, clear_win=0.10)
    assert c.gain == 0.0833
    assert not c.keep
    assert rules(c) == {"gain": True, "luck": False, "hidden": None}
    assert "includes 0: could be luck" in detail(c, "luck")


def test_clear_win_is_kept_even_if_luck_isnt_ruled_out():
    c = compare(NOISY_BEFORE, NOISY_AFTER, threshold=0.05, clear_win=0.08)
    assert c.keep
    assert rules(c)["luck"] is True
    assert "but a gain of +0.08 is a clear win (≥ 0.08): kept anyway" in detail(
        c, "luck"
    )


def test_worse_candidate_says_so():
    before = {f"t{i}": [0.8, 0.8] for i in range(10)}
    after = {f"t{i}": [0.3, 0.3] for i in range(10)}
    c = compare(before, after, threshold=0.05, clear_win=0.10)
    assert not c.keep
    assert "is below 0: clearly worse" in detail(c, "luck")


def test_hidden_task_regression_is_rejected():
    before = {f"t{i}": [0.3, 0.3] for i in range(10)}
    after = {f"t{i}": [0.8, 0.8] for i in range(8)} | {
        "t8": [0.1, 0.1],
        "t9": [0.1, 0.1],
    }
    c = compare(before, after, threshold=0.05, hidden={"t8", "t9"})
    assert not c.keep
    assert rules(c) == {"gain": True, "luck": True, "hidden": False}
    assert c.hidden_gain == -0.2
    assert "t8" not in c.tasks and "t0" in c.tasks  # hidden tasks aren't listed


def test_hidden_margin_lets_a_small_dip_pass_but_not_a_drift():
    visible_before = {f"t{i}": [0.3, 0.3] for i in range(10)}
    visible_after = {f"t{i}": [0.8, 0.8] for i in range(10)}
    hidden = {f"h{i}" for i in range(10)}
    before = visible_before | {h: [0.5] for h in hidden}
    dip = visible_after | {h: [0.5] for h in hidden} | {"h0": [0.4]}  # -0.01 mean

    c = compare(before, dip, threshold=0.05, hidden=hidden)
    assert rules(c)["hidden"] is False  # no margin: any dip fails, as before
    c = compare(before, dip, threshold=0.05, hidden=hidden, hidden_margin=0.01)
    assert rules(c)["hidden"] is True
    assert "changed -0.010 (a dip within the margin 0.010)" in detail(c, "hidden")

    # The same dip after earlier ones: 0.03 below the start, so it fails
    start = {h: [0.53] for h in hidden}
    c = compare(
        before,
        dip,
        threshold=0.05,
        hidden=hidden,
        hidden_margin=0.01,
        hidden_start=start,
    )
    assert rules(c)["hidden"] is False
    assert "changed -0.010, -0.040 since the start: the change may only fit" in (
        detail(c, "hidden")
    )
    big = visible_after | {h: [0.4] for h in hidden}  # -0.1: a clear drop
    c = compare(before, big, threshold=0.05, hidden=hidden, hidden_margin=0.01)
    assert rules(c)["hidden"] is False


def test_gain_and_luck_count_visible_tasks_only():
    before = {"a": [0.0, 0.0], "b": [0.0, 0.0], "h": [1.0, 1.0]}
    after = {"a": [1.0, 1.0], "b": [1.0, 1.0], "h": [1.0, 0.0]}
    c = compare(before, after, threshold=0.05, hidden={"h"})
    assert (c.gain, c.before, c.after) == (1.0, 0.0, 1.0)  # h's -0.5 isn't in it
    assert c.interval == (1.0, 1.0)  # h's noisy runs aren't either
    assert c.hidden_gain == -0.5
    with pytest.raises(ValueError, match="no visible tasks in common"):
        compare({"h": [0.5]}, {"h": [1.0]}, threshold=0.05, hidden={"h"})


def test_v3_replay_one_run_then_confirmed():
    """The B4 run: v3 fixed 3 of 16 tasks and made none worse, with 1 run each."""
    before = {f"ok{i}": [1.0] for i in range(13)} | {f"fix{i}": [0.0] for i in range(3)}
    after = {t: [1.0] for t in before}
    c = compare(before, after, threshold=0.05, clear_win=0.10)
    assert c.gain == 0.1875
    assert rules(c) == {"gain": True, "luck": None, "hidden": None}
    assert "3 of the 3 changed tasks ran once on a side" in detail(c, "luck")
    assert c.to_confirm == ["fix0", "fix1", "fix2"]
    assert c.keep  # a skipped rule doesn't block (`nh compare` can't run tasks)

    # What `nh boost decide` does: run the changed tasks twice more on both sides
    for t in c.to_confirm:
        before[t] += [0.0, 0.0]
        after[t] += [1.0, 1.0]
    c = compare(before, after, threshold=0.05, clear_win=0.10)
    assert c.keep
    assert rules(c)["luck"] is True
    assert "is above 0: not luck" in detail(c, "luck")


def test_no_change():
    c = compare({"a": [0.5]}, {"a": [0.5]}, threshold=0.05)
    assert not c.keep
    assert rules(c) == {"gain": False, "luck": None, "hidden": None}
    assert detail(c, "luck") == "no task changed"


def test_one_task_with_repeats_redraws_runs():
    c = compare({"a": [0.2, 0.3, 0.2]}, {"a": [0.9, 1.0, 0.9]}, threshold=0.05)
    assert c.keep
    assert rules(c)["luck"] is True
    noisy = ({"a": [0.2, 0.9, 0.2]}, {"a": [1.0, 0.1, 0.9]})
    assert rules(compare(*noisy, threshold=0.05))["luck"] is False
    assert compare(*noisy, threshold=0.05, clear_win=0.10).keep  # +0.23: clear win


def test_compares_only_tasks_both_benches_scored():
    before = {"a": [0.5], "b": [0.5], "c": []}  # c: no run could be graded
    after = {"a": [1.0], "b": [1.0], "d": [1.0]}
    c = compare(before, after, threshold=0.05)
    assert set(c.tasks) == {"a", "b"}
    assert c.notes == ["compared on the 2 tasks both benches scored; 2 left out"]
    with pytest.raises(ValueError, match="no scored tasks in common"):
        compare({"a": [0.5]}, {"b": [0.5]}, threshold=0.05)


def test_interval_is_reproducible():
    a = compare(NOISY_BEFORE, NOISY_AFTER, threshold=0.05)
    b = compare(NOISY_BEFORE, NOISY_AFTER, threshold=0.05)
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


def test_load_runs_reads_the_hidden_tasks_benched_apart(tmp_path):
    folder = write_results(tmp_path / "v1", {"x": [0.5]})
    write_results(folder / "holdout", {"h": [1.0]}, ["h"])
    assert load_runs(folder) == ({"x": [0.5], "h": [1.0]}, {"h"})
    with pytest.raises(ValueError, match="No bench results"):
        load_runs(tmp_path / "missing")


def test_cli_compare_keep_and_reject(tmp_path, capsys):
    low = write_results(tmp_path / "low", {f"t{i}": [0.2] for i in range(6)})
    high = write_results(
        tmp_path / "high", {f"t{i}": [0.9 - 0.1 * i] for i in range(6)}
    )
    gate = ["--threshold", "0.05", "--clear-win", "0.1"]

    assert main(["compare", str(low), str(high), *gate]) == 0
    out = capsys.readouterr().out
    assert out.startswith("keep · score 0.20 → 0.65 (+0.45)")
    assert "✓ gain +0.450 reaches the threshold 0.050" in out
    assert "- 6 of the 6 changed tasks ran once on a side" in out
    assert "- no hidden tasks" in out
    assert out.index("t0  0.20 → 0.90  +0.70") < out.index("t5  0.20 → 0.40  +0.20")

    assert main(["compare", str(high), str(low), *gate]) == 1
    assert capsys.readouterr().out.startswith("reject")

    gate = ["--threshold", "0.5", "--clear-win", "0.6", "--json"]
    assert main(["compare", str(low), str(high), *gate]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["keep"] is False
    assert data["rules"][0] == {
        "name": "gain",
        "passed": False,
        "detail": "gain +0.450 is below the threshold 0.500",
    }
    assert data["to_confirm"] == [f"t{i}" for i in range(6)]


def test_cli_compare_needs_a_threshold(tmp_path, capsys):
    a = write_results(tmp_path / "a", {"x": [0.5]})
    assert main(["compare", str(a), str(a), "-c", str(tmp_path / "none.toml")]) == 2
    assert "No config found" in capsys.readouterr().err
