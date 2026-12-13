"""Snapshot test for report.md, the file Claude Code reads after a bench."""

from pathlib import Path

from nano_harness.evals.report import render_report, write_report
from nano_harness.evals.runner import BenchResult, RunRecord
from nano_harness.messages import Usage

TASKS = [
    {"id": "status", "input": "Where is A-1003?"},
    {
        "id": "refund-late",
        "input": "Refund A-1002 please",
        "expected": "Refuse: too late",
        "refund": False,
    },
    {"id": "broken", "input": "hello"},
    {"id": "secret", "input": "hidden question", "split": "holdout"},
]

REFUND_TRANSCRIPT = """user: Refund A-1002 please
assistant → lookup_order(order_id='1002')
tool lookup_order (error): Order 1002 not found
assistant → issue_refund(order_id='A-1002')
tool issue_refund: Refund issued for A-1002: $120.00
assistant: Done!"""


def run(task_id, repeat, score, **kw):
    kw.setdefault("stop_reason", "end_turn")
    kw.setdefault("turns", 1)
    kw.setdefault("duration", 1.0)
    return RunRecord(task_id, repeat, score=score, **kw)


RESULT = BenchResult(
    score=0.4062,
    task_scores={"status": 1.0, "refund-late": 0.375, "broken": 0.0, "secret": 0.375},
    runs=[
        run("status", 1, 1.0, judge_score=1.0, transcript="user: Where is A-1003?"),
        run("status", 2, 1.0, judge_score=1.0, transcript="user: Where is A-1003?"),
        run(
            "refund-late",
            1,
            0.0,  # a required check failed
            checks={"refund_decision": 0.0, "mentions": 1.0},
            judge_score=0.0,
            judge_reasoning="Refunded an order\nout of the 30-day window.",
            transcript=REFUND_TRANSCRIPT,
            tool_errors=["lookup_order: Order 1002 not found"],
            turns=3,
            duration=2.0,
        ),
        run(
            "refund-late",
            2,
            0.75,
            checks={"refund_decision": 1.0, "mentions": 0.5},
            judge_score=0.75,
            judge_reasoning="Refused.",
            transcript="user: Refund A-1002 please\nassistant: No.",
        ),
        run(
            "broken",
            1,
            0.0,
            transcript="user: hello",
            stop_reason="error",
            duration=3.0,
            error="ProviderError: server down",
        ),
        run(
            "broken",
            2,
            None,
            transcript="user: hello\nassistant: hi",
            error="judge: ValueError: bad verdict",
        ),
        run(
            "secret",
            1,
            0.5,
            transcript="user: hidden question",
            tool_errors=["secret_tool: leaked"],
            stop_reason="max_turns",
            turns=6,
            duration=4.0,
        ),
        run("secret", 2, 0.25, transcript="user: hidden question"),
    ],
    usage=Usage(1234, 567),
    judge_usage=Usage(2000, 300),
    duration=14.2,
    out_dir=Path("."),
    hidden=["secret"],
)

EXPECTED = """# Bench report

**Score 0.41** · 4 tasks, 2 runs each · 2 runs with errors

- Tokens: agent 1,234 in / 567 out (225 per run) · judge 2,000 in / 300 out
- Time: 14s in total, 1.8s per run

## Tasks, worst first

| Task | Score | Runs |
|---|---|---|
| broken | 0.00 | 0.00 - |
| refund-late | 0.38 | 0.00 0.75 |
| status | 1.00 | 1.00 1.00 |

Hidden tasks: 1, score 0.38 (not shown).

## Across runs

- Stop reasons: end_turn (5), error (1)
- Agent errors: ProviderError (1)
- Runs the judge couldn't grade: 1
- Required checks failed: refund_decision (1)
- Tool errors: 1
  - lookup_order (1), e.g. 'Order 1002 not found'

## Worst tasks

### broken · 0.00

- **Runs:** 0.00 -; run 1 is shown
- **Ended:** error after 1 turn
- **Error:** ProviderError: server down

```text
user: hello
```

### refund-late · 0.38

- **Expected:** Refuse: too late
- **Runs:** 0.00 0.75; run 1 is shown
- **Checks:** refund_decision 0.00 (required) · mentions 1.00
- **Judge 0.00:** Refunded an order out of the 30-day window.
- **Ended:** end_turn after 3 turns

```text
user: Refund A-1002 please
assistant → lookup_order(order_id='1002')
tool lookup_order (error): Order 1002 not found
assistant → issue_refund(order_id='A-1002')
tool issue_refund: Refund issued for A-1002: $120.00
assistant: Done!
```
"""


def test_report_snapshot():
    assert render_report(RESULT, TASKS, ["refund_decision"]) == EXPECTED


def test_report_never_shows_hidden_tasks():
    report = render_report(RESULT, TASKS, ["refund_decision"])
    assert "secret" not in report
    assert "hidden question" not in report
    assert "max_turns" not in report  # the hidden run's stop reason


def test_report_limits_tasks_not_content(tmp_path, monkeypatch):
    monkeypatch.setattr("nano_harness.evals.report.WORST_TASKS", 1)
    long_line = "tool search_faq: " + "x" * 500
    runs = [
        run(f"t{i}", 1, 0.1 * i, transcript=f"user: hi\n{long_line}") for i in range(3)
    ]
    result = BenchResult(
        score=0.1,
        task_scores={"t0": 0.0, "t1": 0.1, "t2": 0.2},
        runs=runs,
        usage=Usage(),
        judge_usage=Usage(),
        duration=1.0,
        out_dir=tmp_path,
    )
    path = write_report(result, [{"id": f"t{i}", "input": "hi"} for i in range(3)], [])
    report = path.read_text(encoding="utf-8")
    assert path == tmp_path / "report.md"
    assert "### t0" in report and "### t1" not in report
    assert "2 more tasks scored below 1.00 (see the table)." in report
    assert long_line + "\n" in report  # transcripts are never cut
    assert "| Runs |" not in report  # one run per task: no runs column


def test_report_when_every_task_passes(tmp_path):
    result = BenchResult(
        score=1.0,
        task_scores={"a": 1.0},
        runs=[run("a", 1, 1.0, transcript="user: hi")],
        usage=Usage(),
        judge_usage=Usage(),
        duration=1.0,
        out_dir=tmp_path,
    )
    report = render_report(result, [{"id": "a", "input": "hi"}], [])
    assert report.endswith("## Worst tasks\n\nEvery visible task scored 1.00.\n")
