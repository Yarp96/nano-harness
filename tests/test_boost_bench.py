"""Unit tests for `nh bench`: config, tasks, checks, judge, runner and CLI.

The agent and the judge use fake providers, so nothing touches the network.
"""

import json
import re
import sys
import uuid
from pathlib import Path

import pytest

from nano_harness import providers, tracing
from nano_harness.cli import main
from nano_harness.errors import AuthError
from nano_harness.evals import judge_cases
from nano_harness.evals.config import Config, load_agent, load_config
from nano_harness.evals.judge import judge
from nano_harness.evals.runner import bench
from nano_harness.evals.tasks import load_checks, load_tasks
from nano_harness.messages import Message, RunResult, TextPart, transcript
from nano_harness.providers.fake import make_response

# The agent under test: answers "answer: <input>", fails on some inputs
AGENT_MODULE = """
import asyncio

from nano_harness import Agent
from nano_harness.errors import AuthError, ProviderError
from nano_harness.providers.fake import make_response

class Echo:
    name = "echo"

    async def complete(self, req):
        text = req.messages[0].parts[0].text
        if text == "fail":
            raise ProviderError("server down")
        if text == "bad key":
            raise AuthError("invalid api key")
        if text == "hang":
            await asyncio.sleep(60)
        return make_response(text="answer: " + text)

agent = Agent(model=Echo(), max_retries=0)
"""

CHECKS = """
def check_answered(task, result):
    return result.text.startswith("answer:")

def check_long(task, result):
    if "long" not in task:
        return None  # doesn't apply
    return len(result.text) > 20

def helper():  # not a check
    return 1
"""


class JudgeProvider:
    """Fake judge: replies with a fixed JSON verdict."""

    name = "judge"

    def __init__(self, reply: str):
        self.reply = reply

    async def complete(self, req):
        return make_response(text=self.reply)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))  # load_agent adds to it
    yield
    providers.clear()


def make_project(
    tmp_path: Path,
    tasks: list[dict],
    *,
    judge_reply: str | None = '{"reasoning": "fine", "score": 0.5}',
    checks: str | None = CHECKS,
    extra: str = "",
    evals_extra: str = "",
    holdout: list[dict] | None = None,
) -> Path:
    """Write a small project (agent, evals, harness.toml); return the config path."""
    module = f"agent_{uuid.uuid4().hex[:8]}"  # unique: modules are cached by name
    (tmp_path / f"{module}.py").write_text(AGENT_MODULE, encoding="utf-8")
    (tmp_path / "tasks.jsonl").write_text(
        "\n".join(json.dumps(t) for t in tasks), encoding="utf-8"
    )
    evals = 'tasks = "tasks.jsonl"\n' + evals_extra
    if holdout is not None:
        (tmp_path / "holdout.jsonl").write_text(
            "\n".join(json.dumps(t) for t in holdout), encoding="utf-8"
        )
        evals += 'holdout = "holdout.jsonl"\n'
    if checks is not None:
        (tmp_path / "checks.py").write_text(checks, encoding="utf-8")
        evals += 'checks = "checks.py"\n'
    judge_section = ""
    if judge_reply is not None:
        prefix = f"judge{uuid.uuid4().hex[:8]}"
        providers.register(prefix, lambda **kw: JudgeProvider(judge_reply))
        (tmp_path / "judge_prompt.md").write_text("Be correct.", encoding="utf-8")
        judge_section = f'[judge]\nmodel = "{prefix}:m"\nprompt = "judge_prompt.md"\n'
    config = tmp_path / "harness.toml"
    config.write_text(
        f'agent = "{module}.py"\n\n[evals]\n{evals}\n{judge_section}\n{extra}',
        encoding="utf-8",
    )
    return config


# --- config ---


def test_load_config(tmp_path):
    path = make_project(
        tmp_path,
        [{"id": "a", "input": "hi"}],
        extra="[boost]\nrepeats = 5\nconcurrency = 6\nthreshold = 0.1\n",
        evals_extra='required = ["answered"]\nrepeats = 3\n',
    )
    config = load_config(path)
    assert config.root == tmp_path.resolve()
    assert config.tasks == tmp_path.resolve() / "tasks.jsonl"
    assert config.repeats == 3  # [evals] wins
    assert config.concurrency == 6  # an older file's [boost] still counts
    assert config.threshold == 0.1
    assert config.required == ["answered"]
    assert config.timeout == 300.0
    assert (config.token_budget, config.patience) == (None, None)
    assert load_agent(config).max_retries == 0


@pytest.mark.parametrize(
    ("toml", "message"),
    [
        ('[evals]\ntasks = "tasks.jsonl"\nchecks = "checks.py"', "missing `agent"),
        ('agent = "agent.py"\n[evals]\nchecks = "checks.py"', "missing `tasks`"),
        ('agent = "agent.py"\n[evals]\ntasks = "tasks.jsonl"', "needs a judge prompt"),
        (
            'agent = "agent.py"\n[evals]\ntasks = "tasks.jsonl"\n'
            '[judge]\nprompt = "r.md"',
            "a judge prompt needs",
        ),
        (
            'agent = "agent.py"\n[evals]\ntasks = "tasks.jsonl"\nrubric = "r.md"',
            "is now `prompt`",
        ),
        (
            'agent = "agent.py"\n[evals]\ntasks = "nope.jsonl"\nchecks = "checks.py"',
            "not found",
        ),
        (
            'agent = "agent.py"\n[evals]\ntasks = "tasks.jsonl"\nrequired = ["x"]\n'
            '[judge]\nmodel = "a:b"\nprompt = "r.md"',
            "need a `checks` file",
        ),
        (
            'agent = "agent.py"\n[evals]\ntasks = "tasks.jsonl"\nchecks = "checks.py"'
            "\ntimeout = 0",
            "timeout must be more than 0",
        ),
        (
            'agent = "agent.py"\n[evals]\ntasks = "tasks.jsonl"\nchecks = "checks.py"'
            "\n[boost]\npatience = 0",
            "patience must be at least 1",
        ),
        (
            'agent = "agent.py"\n[evals]\ntasks = "tasks.jsonl"\nchecks = "checks.py"'
            "\n[boost]\ntoken_budget = 0",
            "token_budget must be at least 1",
        ),
    ],
)
def test_load_config_errors(tmp_path, toml, message):
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "input": "x"}', encoding="utf-8")
    (tmp_path / "checks.py").write_text(CHECKS, encoding="utf-8")
    (tmp_path / "harness.toml").write_text(toml, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(tmp_path / "harness.toml")


def test_load_agent_from_a_file_in_a_package(tmp_path):
    package = f"pkg_{uuid.uuid4().hex[:8]}"  # unique: modules are cached by name
    (tmp_path / package).mkdir()
    (tmp_path / package / "tools.py").write_text("RETRIES = 3\n", encoding="utf-8")
    (tmp_path / package / "agent.py").write_text(
        "from nano_harness import Agent\n"
        f"from {package}.tools import RETRIES\n"  # resolves from the project folder
        "support = Agent(model='fake:m', max_retries=RETRIES)\n",
        encoding="utf-8",
    )
    config = load_config(make_project(tmp_path, [{"id": "a", "input": "hi"}]))
    config.agent = f"{package}/agent.py:support"
    assert load_agent(config).max_retries == 3


def test_load_agent_reads_each_copy_fresh(tmp_path):
    """Two copies of a project (say an earlier version and a worktree): each load
    uses its own files, including modules outside the agent's package."""
    package = f"pkg_{uuid.uuid4().hex[:8]}"
    prompts = f"prompts_{uuid.uuid4().hex[:8]}"
    configs = {}
    for copy in ("old", "new"):
        root = tmp_path / copy
        (root / package).mkdir(parents=True)  # no __init__.py: a namespace package
        (root / f"{prompts}.py").write_text(f'SYSTEM = "{copy}"\n', encoding="utf-8")
        (root / package / "agent.py").write_text(
            "from nano_harness import Agent\n"
            f"from {prompts} import SYSTEM\n"
            "agent = Agent(model='fake:m', system=SYSTEM)\n",
            encoding="utf-8",
        )
        configs[copy] = Config(
            root=root.resolve(), agent=f"{package}/agent.py", tasks=root / "t"
        )
    for copy in ("new", "old", "new"):
        assert load_agent(configs[copy]).system == copy


def test_load_agent_errors(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    config = load_config(make_project(project, [{"id": "a", "input": "hi"}]))
    not_agent = f"notagent_{uuid.uuid4().hex[:8]}"
    (project / f"{not_agent}.py").write_text("agent = 42\n", encoding="utf-8")
    (tmp_path / "outside.py").write_text("agent = 42\n", encoding="utf-8")
    cases = {
        "missing.py": "no Python file",
        "tasks.jsonl": "no Python file",
        "../outside.py": "outside the project folder",
        config.agent + ":nope": "has no variable `nope`",
        f"{not_agent}.py": "is a int, not an Agent",
    }
    for agent, message in cases.items():
        config.agent = agent
        with pytest.raises(ValueError, match=message):
            load_agent(config)


# --- adapters ---

ADAPTER = """
import asyncio

from nano_harness.evals.adapter import Run
from nano_harness.errors import ProviderError
from nano_harness.messages import Usage


def tasks():
    return [{"id": "good"}, {"id": "bad", "expected": "a refund"}, {"id": "slow"},
            {"id": "broken"}, {"id": "quit"}]


def holdout():
    return [{"id": "secret"}]


async def run(agent, task):
    if task["id"] == "slow":
        await asyncio.sleep(60)
    if task["id"] == "broken":
        raise ProviderError("customer simulator down")
    if task["id"] == "quit":
        return Run(score=None, error="the simulated customer quit")
    score = {"good": 1, "bad": 0, "secret": 1}[task["id"]]
    return Run(
        score=score,
        transcript="customer: hi\\nagent: " + task["id"],
        answer=task["id"],
        details={"database": "matches" if score else "differs"},
        usage=Usage(10, 5),
        eval_usage=Usage(3, 1),
        stop_reason="user_stop",
        turns=2,
    )
"""


def make_adapter_project(
    tmp_path: Path, adapter: str = ADAPTER, evals: str = ""
) -> Path:
    module = f"agent_{uuid.uuid4().hex[:8]}"
    bench_module = f"bench_{uuid.uuid4().hex[:8]}"
    (tmp_path / f"{module}.py").write_text(AGENT_MODULE, encoding="utf-8")
    (tmp_path / f"{bench_module}.py").write_text(adapter, encoding="utf-8")
    config = tmp_path / "harness.toml"
    config.write_text(
        f'agent = "{module}.py"\n\n[evals]\nadapter = "{bench_module}.py"\n'
        f"timeout = 0.5\n{evals}",
        encoding="utf-8",
    )
    return config


async def test_bench_with_an_adapter(tmp_path):
    config = load_config(make_adapter_project(tmp_path))
    out = tmp_path / "out"
    result = await bench(config, out)

    assert result.task_scores == {
        "good": 1.0,
        "bad": 0.0,
        "slow": 0.0,
        "broken": 0.0,
        "quit": None,  # not graded: left out of the score
        "secret": 1.0,
    }
    assert result.score == round(2 / 5, 4)
    assert result.hidden == ["secret"]
    runs = {r.task_id: r for r in result.runs}
    assert runs["slow"].error == "the run took longer than 0.5s"
    assert runs["broken"].error == "ProviderError: customer simulator down"
    good = runs["good"]
    assert (good.answer, good.stop_reason, good.turns) == ("good", "user_stop", 2)
    assert good.transcript == "customer: hi\nagent: good"
    assert good.details == {"database": "matches"}
    assert (good.usage.input_tokens, good.judge_usage.input_tokens) == (10, 3)
    assert result.duration < 5

    report = (out / "report.md").read_text(encoding="utf-8")
    assert "- **Expected:** a refund\n- **Details:**\n  - database: differs" in report
    assert "secret" not in report
    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert saved["tasks"]["bad"]["runs"][0]["details"] == {"database": "differs"}


@pytest.mark.parametrize(
    ("adapter", "evals", "message"),
    [
        (ADAPTER, 'tasks = "tasks.jsonl"\n', "with an `adapter`, it runs and scores"),
        ("def tasks():\n    return []\n", "", r"has no run\(\)"),
        (
            "def tasks():\n    return [{'id': 'a'}, {'id': 'a'}]\n"
            "async def run(agent, task): ...\n",
            "",
            "duplicate task ids",
        ),
    ],
)
async def test_adapter_errors(tmp_path, adapter, evals, message):
    (tmp_path / "tasks.jsonl").write_text('{"id": "a", "input": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        await bench(
            load_config(make_adapter_project(tmp_path, adapter, evals)), tmp_path
        )


# --- tasks and checks ---


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (['{"id": "a", "input": "x"}', "{oops"], "line 2: invalid JSON"),
        (['{"input": "x"}'], "missing `id`"),
        (['{"id": "a", "input": 3}'], "must be a string"),
        (['{"id": "a", "input": "x"}', '{"id": "a", "input": "y"}'], "duplicate"),
        ([""], "no tasks"),
    ],
)
def test_load_tasks_errors(tmp_path, lines, message):
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_tasks(path)


def test_load_tasks_keeps_extra_fields_and_skips_blank_lines(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text('{"id": "a", "input": "x", "refund": true}\n\n', encoding="utf-8")
    assert load_tasks(path) == [{"id": "a", "input": "x", "refund": True}]


def test_load_checks_collects_check_functions_in_order(tmp_path):
    path = tmp_path / "checks.py"
    path.write_text(CHECKS, encoding="utf-8")
    assert list(load_checks(path)) == ["answered", "long"]


# --- judge ---


async def test_judge_parses_and_clamps_the_verdict():
    providers.register(
        "judgetest", lambda **kw: JudgeProvider('{"reasoning": "great", "score": 1.7}')
    )
    result = RunResult(
        message=Message(role="assistant", parts=[TextPart("ok")]),
        history=[Message(role="user", parts=[TextPart("hi")])],
    )
    verdict, usage = await judge(
        "judgetest:m", "Prompt", {"id": "a", "input": "hi"}, transcript(result.history)
    )
    assert verdict.reasoning == "great"
    assert verdict.score == 1.0
    assert usage.input_tokens > 0


async def test_judge_rejects_unparsable_reply():
    providers.register("judgebad", lambda **kw: JudgeProvider("I think 0.8"))
    with pytest.raises(ValueError, match="not a valid verdict"):
        await judge("judgebad:m", "Prompt", {"id": "a", "input": "hi"}, "user: hi")


# --- runner ---


async def test_bench_scores_saves_results_and_traces(tmp_path):
    tasks = [
        {"id": "short", "input": "hi"},
        {"id": "long", "input": "a much longer question", "long": True},
        {"id": "broken", "input": "fail"},
    ]
    config = load_config(make_project(tmp_path, tasks))
    out = tmp_path / "out"
    result = await bench(config, out, repeats=2)

    # short: answered 1.0 + judge 0.5 -> 0.75 (the `long` check doesn't apply)
    # long: answered 1.0 + long 1.0 + judge 0.5 -> 0.8333
    # broken: the agent failed -> 0
    assert result.task_scores == {"short": 0.75, "long": 0.8333, "broken": 0.0}
    assert result.score == round((0.75 + 0.8333 + 0.0) / 3, 4)
    assert len(result.runs) == 6

    broken = [r for r in result.runs if r.task_id == "broken"]
    assert all(r.error == "ProviderError: server down" for r in broken)
    assert all(r.score == 0.0 and r.judge_score is None for r in broken)
    short = next(r for r in result.runs if r.task_id == "short")
    assert short.answer == "answer: hi"
    assert short.transcript == "user: hi\nassistant: answer: hi"
    assert short.judge_reasoning == "fine"
    assert short.usage.input_tokens == 10

    saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert saved["score"] == result.score
    assert saved["repeats"] == 2
    assert saved["hidden"] == []
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# Bench report")
    assert saved["tasks"]["long"]["runs"][0]["checks"] == {"answered": 1.0, "long": 1.0}

    events = [
        json.loads(line) for line in (out / "traces.jsonl").open(encoding="utf-8")
    ]
    assert events and all("task_id" in e for e in events)


async def test_bench_puts_the_callers_tracer_back(tmp_path):
    config = load_config(make_project(tmp_path, [{"id": "a", "input": "hi"}]))
    events = []

    class Mine:
        def on_event(self, event):
            events.append(event)

    mine = Mine()
    tracing.set_tracer(mine)
    try:
        await bench(config, tmp_path / "out")
        assert tracing.get_tracer() is mine
        assert events == []  # the bench's events went to its own traces
    finally:
        tracing.set_tracer(None)


async def test_bench_required_check_zeroes_the_run(tmp_path):
    tasks = [
        {"id": "short", "input": "hi"},  # `long` doesn't apply: scored as usual
        {"id": "too-short", "input": "hi", "long": True},  # `long` fails
    ]
    config = load_config(
        make_project(tmp_path, tasks, evals_extra='required = ["long"]\n')
    )
    result = await bench(config, tmp_path / "out")
    assert result.task_scores == {"short": 0.75, "too-short": 0.0}
    run = next(r for r in result.runs if r.task_id == "too-short")
    assert run.checks == {"answered": 1.0, "long": 0.0}
    assert run.judge_score == 0.5  # still graded, for the report


async def test_bench_rejects_unknown_required_check(tmp_path):
    config = load_config(
        make_project(
            tmp_path, [{"id": "a", "input": "hi"}], evals_extra='required = ["nope"]\n'
        )
    )
    with pytest.raises(ValueError, match=r"required checks not found: nope \(checks"):
        await bench(config, tmp_path / "out")


async def test_bench_keeps_holdout_tasks_apart(tmp_path):
    tasks = [{"id": "seen", "input": "hi"}]
    holdout = [{"id": "unseen", "input": "secret question"}]
    config = load_config(make_project(tmp_path, tasks, holdout=holdout))
    out = tmp_path / "out"
    result = await bench(config, out)
    assert result.hidden == ["unseen"]
    assert result.task_scores == {"seen": 0.75, "unseen": 0.75}  # both count
    assert all(r.hidden == (r.task_id == "unseen") for r in result.runs)

    # results.json and traces.jsonl, which the optimizer reads: scores only
    saved = (out / "results.json").read_text(encoding="utf-8")
    assert json.loads(saved)["tasks"]["unseen"] == {
        "score": 0.75,
        "runs": [{"repeat": 1, "score": 0.75}],
    }
    assert "secret question" not in saved
    traces = (out / "traces.jsonl").read_text(encoding="utf-8")
    assert "seen" in traces and "unseen" not in traces
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "unseen" not in report and "secret question" not in report

    # Their details are in hidden/
    hidden = json.loads((out / "hidden" / "results.json").read_text(encoding="utf-8"))
    assert hidden["tasks"]["unseen"]["runs"][0]["answer"] == "answer: secret question"
    assert "secret question" in (out / "hidden" / "traces.jsonl").read_text(
        encoding="utf-8"
    )


async def test_bench_refuses_a_task_in_both_files(tmp_path):
    tasks = [{"id": "a", "input": "hi"}]
    config = load_config(make_project(tmp_path, tasks, holdout=tasks))
    with pytest.raises(ValueError, match=r"in both tasks\.jsonl and holdout\.jsonl: a"):
        await bench(config, tmp_path / "out")


def test_cli_bench_hides_holdout_tasks(tmp_path, capsys):
    config = make_project(
        tmp_path, [{"id": "a", "input": "hi"}], holdout=[{"id": "h", "input": "fail"}]
    )
    assert main(["bench", "-c", str(config), "-o", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "✗ (hidden task) #1  0.00" in out  # no id, no error text
    assert "server down" not in out and " h " not in out
    assert "  hidden tasks (1)  0.00" in out
    assert "with fewer than 5 hidden tasks" in out


async def test_bench_stops_a_run_that_hangs(tmp_path):
    tasks = [{"id": "stuck", "input": "hang"}, {"id": "ok", "input": "hi"}]
    config = load_config(
        make_project(tmp_path, tasks, judge_reply=None, evals_extra="timeout = 0.2\n")
    )
    result = await bench(config, tmp_path / "out")
    stuck = next(r for r in result.runs if r.task_id == "stuck")
    assert stuck.error == "ProviderError: Agent run timed out after 0.2s"
    assert stuck.score == 0.0
    assert stuck.transcript == "user: hang"  # the partial run is kept
    assert result.task_scores["ok"] == 1.0
    assert result.duration < 5


async def test_bench_replaces_traces_in_the_same_folder(tmp_path):
    tasks = [{"id": "a", "input": "hi"}]
    config = load_config(make_project(tmp_path, tasks, judge_reply=None))
    for _ in range(2):  # e.g. a decide retried after a failure
        await bench(config, tmp_path / "out")
    traces = (tmp_path / "out" / "traces.jsonl").read_text(encoding="utf-8")
    events = [json.loads(line) for line in traces.splitlines()]
    assert sum(e["type"] == "run_end" for e in events) == 1  # this bench's run only


async def test_bench_filters_tasks(tmp_path):
    tasks = [{"id": f"t{i}", "input": "hi"} for i in range(4)]
    config = load_config(make_project(tmp_path, tasks, judge_reply=None))
    assert list((await bench(config, tmp_path / "a", limit=2)).task_scores) == [
        "t0",
        "t1",
    ]
    assert list((await bench(config, tmp_path / "b", task_ids=["t3"])).task_scores) == [
        "t3"
    ]
    with pytest.raises(ValueError, match="Unknown task ids: nope"):
        await bench(config, tmp_path / "c", task_ids=["nope"])


async def test_bench_unscorable_run_when_judge_reply_is_bad(tmp_path):
    config = load_config(
        make_project(tmp_path, [{"id": "a", "input": "hi"}], judge_reply="no json")
    )
    result = await bench(config, tmp_path / "out")
    run = result.runs[0]
    assert run.score is None
    assert run.error.startswith("judge: ValueError")
    assert result.score is None


async def test_bench_stops_on_setup_errors(tmp_path):
    config = load_config(make_project(tmp_path, [{"id": "a", "input": "bad key"}]))
    with pytest.raises(AuthError):
        await bench(config, tmp_path / "out")


async def test_bench_stops_when_a_check_crashes(tmp_path):
    checks = "def check_boom(task, result):\n    raise KeyError('x')\n"
    config = load_config(
        make_project(tmp_path, [{"id": "a", "input": "hi"}], checks=checks)
    )
    with pytest.raises(RuntimeError, match="check_boom failed on task 'a'"):
        await bench(config, tmp_path / "out")


# --- CLI ---


def test_cli_bench_prints_summary(tmp_path, capsys):
    config = make_project(
        tmp_path, [{"id": "a", "input": "hi"}, {"id": "b", "input": "fail"}]
    )
    code = main(["bench", "-c", str(config), "-o", str(tmp_path / "out"), "-r", "1"])
    out = capsys.readouterr().out
    assert code == 0
    assert "score 0.38  (2 tasks, 2 runs, 1 with errors)" in out
    assert out.index("  b  0.00") < out.index("  a  0.75")  # worst first
    assert (tmp_path / "out" / "results.json").is_file()

    assert main(["report", str(tmp_path / "out"), "-c", str(config)]) == 0
    assert capsys.readouterr().out.startswith("# Bench report")
    assert main(["report", "nonsense", "-c", str(config)]) == 2
    assert "Not a bench folder or a version:" in capsys.readouterr().err


def test_cli_reports_config_errors(tmp_path, capsys):
    assert main(["bench", "-c", str(tmp_path / "missing.toml")]) == 2
    assert "No config found" in capsys.readouterr().err


# --- judge cases ---


class PromptJudge:
    """Fake judge: 1.0 when the judge prompt says "lenient", else 0.0."""

    name = "promptjudge"

    async def complete(self, req):
        score = 1.0 if "lenient" in (req.system or "") else 0.0
        return make_response(text=json.dumps({"reasoning": "graded", "score": score}))


async def test_judge_cases_from_dispute_to_check(tmp_path):
    tasks = [{"id": "a", "input": "hi"}, {"id": "b", "input": "yo"}]
    config = load_config(make_project(tmp_path, tasks))
    out = tmp_path / "out"
    await bench(config, out)  # the judge gives 0.5 to every run

    with pytest.raises(ValueError, match="No visible run #2"):
        judge_cases.dispute(config, out, "a", 1.0, "it answered", repeat=2)
    with pytest.raises(ValueError, match="from 0 to 1"):
        judge_cases.dispute(config, out, "a", 2.0, "it answered")
    judge_cases.dispute(config, out, "a", 1.0, "it answered")
    judge_cases.dispute(config, out, "b", 1.0, "it answered too")
    with pytest.raises(ValueError, match="already disputed"):
        judge_cases.dispute(config, out, "a", 0.0, "again")
    disputes = judge_cases.load_disputes(config)
    assert [d["id"] for d in disputes] == ["a@out#1", "b@out#1"]
    assert disputes[0]["judge_score"] == 0.5
    assert disputes[0]["transcript"] == "user: hi\nassistant: answer: hi"

    cases = judge_cases.accept(config, 1)  # a becomes a judge case
    assert cases == config.root / "evals" / "judge_cases.jsonl"
    assert judge_cases.reject(config, 1)["id"] == "b@out#1"  # b is now number 1
    assert judge_cases.load_disputes(config) == []
    with pytest.raises(ValueError, match="No dispute 1"):
        judge_cases.accept(config, 1)

    # Boost versions are named per session: the same run of v1 in two sessions
    for session in ("s1", "s2"):
        (tmp_path / session).mkdir()
        out.rename(tmp_path / session / "v1")
        judge_cases.dispute(config, tmp_path / session / "v1", "b", 1.0, "again")
        out = tmp_path / session / "v1"
    assert [d["id"] for d in judge_cases.load_disputes(config)] == [
        "b@s1/v1#1",
        "b@s2/v1#1",
    ]
    for _ in range(2):
        judge_cases.reject(config, 1)

    # The user said 1.0: the strict prompt disagrees, a lenient one agrees
    providers.register("promptjudge", lambda **kw: PromptJudge())
    config.judge_model = "promptjudge:m"
    lenient = tmp_path / "lenient.md"
    lenient.write_text("Be lenient.", encoding="utf-8")
    now = await judge_cases.check_judge(config, repeats=2)
    new = await judge_cases.check_judge(config, lenient, repeats=2)
    assert [r.scores for r in now.results] == [[0.0, 0.0]]
    assert not now.results[0].agrees and new.results[0].agrees
    assert judge_cases.summary(new, hidden=False).startswith("agrees on 1 of 1")


def test_cli_judge_check_hides_holdout_cases(tmp_path, capsys):
    config_path = make_project(tmp_path, [{"id": "a", "input": "hi"}])
    case = {
        "task": {"id": "a", "input": "hi"},
        "transcript": "user: hi\nassistant: answer: hi",
        "should_be": 1.0,
    }
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "judge_cases.jsonl").write_text(
        json.dumps({"id": "seen", **case}) + "\n", encoding="utf-8"
    )
    (tmp_path / "judge_holdout.jsonl").write_text(
        json.dumps({"id": "secret-case", **case}) + "\n", encoding="utf-8"
    )
    providers.register("promptjudge", lambda **kw: PromptJudge())
    text = config_path.read_text(encoding="utf-8")
    text = re.sub(r'model = ".*"', 'model = "promptjudge:m"', text)
    text = text.replace("[judge]\n", '[judge]\nholdout = "judge_holdout.jsonl"\n')
    config_path.write_text(text, encoding="utf-8")
    lenient = tmp_path / "lenient.md"
    lenient.write_text("Be lenient.", encoding="utf-8")

    cfg = ["-c", str(config_path)]
    assert main(["judge", "check", "--prompt", str(lenient), "--runs", "1", *cfg]) == 0
    out = capsys.readouterr().out
    assert "✗ seen  you 1.00  judge 0.00" in out
    assert "✓ seen  you 1.00  judge 1.00" in out
    assert "secret-case" not in out  # hidden: counted, never shown
    assert "hidden:  agrees on 1 of 1" in out
    assert out.rstrip().endswith("the new judge prompt agrees with you more")

    assert main(["judge", "list", *cfg]) == 0
    assert "No open disputes." in capsys.readouterr().out


def test_cli_judge_dispute_list_accept(tmp_path, capsys):
    config_path = make_project(tmp_path, [{"id": "a", "input": "hi"}])
    cfg = ["-c", str(config_path)]
    out = tmp_path / "out"
    assert main(["bench", "-o", str(out), *cfg]) == 0
    dispute = ["judge", "dispute", str(out), "a", "--score", "1", "--why", "right"]
    assert main([*dispute, "--run", "1", *cfg]) == 0
    assert "dispute 1: a@out#1, judge 0.50, should be 1.00" in capsys.readouterr().out
    assert main([*dispute, *cfg]) == 2  # --run defaults to 1: the same run again
    assert "already disputed" in capsys.readouterr().err

    assert main(["judge", "list", *cfg]) == 0
    assert "1. a@out#1: judge 0.50, should be 1.00\n   why: right" in (
        capsys.readouterr().out
    )
    assert main(["judge", "accept", "1", "--score", "0.9", *cfg]) == 0
    assert "dispute 1 is now a judge case in" in capsys.readouterr().out
    case = json.loads((tmp_path / "evals" / "judge_cases.jsonl").read_text("utf-8"))
    assert case["should_be"] == 0.9
