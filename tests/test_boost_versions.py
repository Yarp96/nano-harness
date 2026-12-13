"""Integration tests for boost sessions (`nh boost ...`) on a temporary git repository.

The agent answers with a fake provider and the evals use a code check only, so the
scores are exact and nothing touches the network.
"""

import re
import subprocess
import sys
import uuid

import pytest

from nano_harness.cli import main
from nano_harness.errors import AuthError
from nano_harness.evals.config import load_config
from nano_harness.evals.gate import load_runs
from nano_harness.optimize import versions

# The agent: answers question "qN" with "aN" when RIGHT, else "dunno"
AGENT = """
from nano_harness import Agent
from nano_harness.errors import AuthError
from nano_harness.providers.fake import make_response

RIGHT = {right}


class Bot:
    name = "bot"

    async def complete(self, req):
        if RIGHT is None:
            raise AuthError("invalid api key")
        question = req.messages[0].parts[0].text
        return make_response(text="a" + question[1:] if RIGHT else "dunno")


agent = Agent(model=Bot(), max_retries=0)
"""

CHECKS = (
    "def check_correct(task, result):\n    return result.text == task['expected']\n"
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))  # load_agent adds to it


def git(cwd, *args):
    proc = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def commit(worktree, message):
    git(worktree, "add", "-A")
    git(worktree, "commit", "-q", "-m", message)


def make_repo(tmp_path, right=False, editable=None, commit=True, boost=""):
    """A git repo with the project in a subfolder: repo/proj/harness.toml.

    Returns (repo, config path, agent package name).
    """
    repo = tmp_path / "repo"
    proj = repo / "proj"
    package = f"bot_{uuid.uuid4().hex[:8]}"  # unique: modules are cached by name
    (proj / package).mkdir(parents=True)
    (proj / "evals").mkdir()
    (proj / package / "agent.py").write_text(AGENT.format(right=right))
    tasks = "\n".join(
        f'{{"id": "t{i}", "input": "q{i}", "expected": "a{i}"}}' for i in range(4)
    )
    (proj / "evals" / "tasks.jsonl").write_text(tasks)
    (proj / "evals" / "checks.py").write_text(CHECKS)
    editable = editable if editable is not None else [f"{package}/"]
    (proj / "harness.toml").write_text(
        f'agent = "{package}/agent.py"\n\n'
        '[evals]\ntasks = "evals/tasks.jsonl"\nchecks = "evals/checks.py"\n\n'
        f"[boost]\nversions = 3\neditable = {editable!r}\n".replace("'", '"')
        + boost
    )
    (repo / ".gitignore").write_text(".nh/\n")  # no __pycache__: nh must skip it
    git(repo, "-c", "init.defaultBranch=main", "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "commit.gpgsign", "false")
    if commit:
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "first")
    return repo, proj / "harness.toml", package


async def test_boost_session_keeps_better_versions_and_tags_every_one(tmp_path):
    repo, config_path, package = make_repo(tmp_path)
    config = load_config(config_path)
    runs = config.root / ".nh" / "runs" / "s1"
    assert versions.status(config).startswith("No boost session yet")
    assert versions.session_config(config).root == config.root

    session, result = await versions.start(config, "s1")
    worktree = (tmp_path / "repo.boost-s1").resolve()
    assert session.worktree == worktree
    assert session.harness == "proj"
    assert result.score == 0.0
    assert git(repo, "rev-parse", "boost/s1/v0") == git(repo, "rev-parse", "HEAD")
    assert "| v0 | 0.00 | baseline (best) | 60 | 15 | baseline |" in (
        runs / "v0" / "report.md"
    ).read_text(encoding="utf-8")
    agent_file = worktree / "proj" / package / "agent.py"

    with pytest.raises(ValueError, match="Nothing to decide"):
        await versions.decide(config)
    agent_file.write_text(AGENT.format(right=True))
    with pytest.raises(ValueError, match="uncommitted changes"):
        await versions.decide(config)

    # Locked files can't change, even in an earlier commit than the agent's change
    (worktree / "proj" / "evals" / "tasks.jsonl").write_text("{}")
    git(worktree, "commit", "-q", "-m", "Make the tasks easier", "--", "proj/evals")
    commit(worktree, "Answer the question")
    with pytest.raises(ValueError, match=r"locked:\n  proj/evals/tasks\.jsonl\n"):
        await versions.decide(config)
    git(worktree, "reset", "-q", "--soft", "boost/s1/v0")  # as the error suggests
    git(worktree, "checkout", "boost/s1/v0", "--", "proj/evals/tasks.jsonl")
    commit(worktree, "Answer the question")

    # v1: a real fix is kept
    status = versions.status(config)
    assert "versions: 0 of 3 used · tokens: 60 · best v0 (0.00)" in status
    assert status.endswith(
        "next: edit the agent in the worktree, commit, then nh boost decide"
    )
    assert versions.session_config(config).root == worktree / "proj"  # nh check
    decision = await versions.decide(config)
    v1 = decision.version
    assert git(repo, "rev-parse", "boost/s1/v1") == v1.commit
    assert (decision.version.status, decision.version.score) == ("kept", 1.0)
    assert decision.best.n == 1
    # 1 run per task can't show luck: the 4 changed tasks ran again on both sides
    assert decision.comparison.notes == [
        "ran the 4 changed tasks 2 more times on v0 and v1"
    ]
    luck = next(r for r in decision.comparison.rules if r.name == "luck")
    assert luck.passed is True and "not luck" in luck.detail
    assert (runs / "v1" / "confirm-v0" / "results.json").is_file()
    assert (runs / "v1" / "confirm" / "results.json").is_file()
    # v1 is now the best: next versions face its bench plus those reruns
    assert versions._best_runs(versions.open_session(config.root))[0]["t0"] == [1.0] * 3
    assert git(repo, "worktree", "list").count("\n") == 1  # the side checkout is gone

    # v2: code that doesn't load is rejected without a bench
    agent_file.write_text("def broken(:\n")
    commit(worktree, "Break the syntax")
    decision = await versions.decide(config)
    assert decision.version.status == "rejected"
    assert "the agent doesn't load: SyntaxError" in decision.version.error
    assert "RIGHT = True" in agent_file.read_text()  # back at v1

    # v3: a worse version is rejected, and stays reachable by its tag
    agent_file.write_text(AGENT.format(right=False))
    commit(worktree, "Answer vaguely")
    decision = await versions.decide(config)
    assert (decision.version.status, decision.version.score) == ("rejected", 0.0)
    assert git(repo, "rev-parse", "boost/s1") == v1.commit
    assert git(worktree, "status", "--porcelain", "--untracked-files=no") == ""
    assert "RIGHT = True" in agent_file.read_text()
    rejected = git(repo, "show", f"boost/s1/v3:proj/{package}/agent.py")
    assert "RIGHT = False" in rejected
    report = (runs / "v3" / "report.md").read_text(encoding="utf-8")
    assert "## Versus v1, the best so far" in report
    assert "Rejected: the branch is back at v1" in report
    assert "| v3 | 0.00 | rejected | 60 | 15 | Answer vaguely |" in report
    # v1's 4 changed tasks ran twice more on both sides: 60 + 4 x 2 x 2 x 15
    assert "| v1 | 1.00 | kept (best) | 300 | 15 | Answer the question |" in report

    # The budget (3 versions) is used up
    agent_file.write_text(AGENT.format(right=True) + "# again\n")
    commit(worktree, "One more")
    with pytest.raises(ValueError, match="All 3 versions of the budget are used"):
        await versions.decide(config)
    assert versions.status(config).endswith(
        "next: nh boost finish (all 3 versions of the budget are used)"
    )

    assert versions.report_path(config) == runs / "v3" / "report.md"
    assert (
        versions.report_path(config, 2)
        .read_text(encoding="utf-8")
        .startswith("# v2 wasn't benched")
    )

    with pytest.raises(ValueError, match="has commits that weren't decided"):
        versions.finish(config)  # the branch you'd merge must hold checked versions
    git(worktree, "reset", "-q", "--hard", "boost/s1/v1")

    summary = versions.finish(config, remove_worktree=True).read_text(encoding="utf-8")
    assert "**v0 0.00 → v1 1.00** · 3 versions tried, 1 kept · 420 tokens" in summary
    assert f"proj/{package}/agent.py" in summary  # the diff from v0 to the best
    assert "Merge: `git merge boost/s1`" in summary
    assert not worktree.exists()
    assert git(repo, "rev-parse", "boost/s1") == v1.commit  # the branch stays
    assert versions.status(config).startswith("No open boost session. The last one, s1")
    with pytest.raises(ValueError, match="No open boost session"):
        await versions.decide(config)


# An agent that answers only the questions in RIGHT correctly
PICKY_AGENT = """
from nano_harness import Agent
from nano_harness.providers.fake import make_response

RIGHT = {right!r}


class Bot:
    name = "bot"

    async def complete(self, req):
        question = req.messages[0].parts[0].text
        return make_response(text="a" + question[1:] if question in RIGHT else "x")


agent = Agent(model=Bot(), max_retries=0)
"""
VISIBLE = ["q0", "q1", "q2", "q3"]
HIDDEN = ["q8", "q9"]


async def test_hidden_tasks_run_only_for_versions_better_on_the_visible_ones(
    tmp_path,
):
    repo, config_path, package = make_repo(tmp_path, commit=False)
    proj = repo / "proj"
    (proj / package / "agent.py").write_text(PICKY_AGENT.format(right=HIDDEN))
    holdout = "\n".join(
        f'{{"id": "h{i}", "input": "q{i}", "expected": "a{i}"}}' for i in (8, 9)
    )
    (proj / "evals" / "holdout.jsonl").write_text(holdout)
    toml = (proj / "harness.toml").read_text()
    toml = toml.replace("[evals]\n", '[evals]\nholdout = "evals/holdout.jsonl"\n')
    (proj / "harness.toml").write_text(toml)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "first")
    config = load_config(config_path)
    runs = config.root / ".nh" / "runs" / "s1"
    session, _ = await versions.start(config, "s1")
    assert session.versions[0].score == 0.0  # the visible score: h8 and h9 don't count
    agent_file = tmp_path / "repo.boost-s1" / "proj" / package / "agent.py"
    worktree = tmp_path / "repo.boost-s1"

    # v1: better on the visible tasks, worse on the hidden ones: rejected by them
    agent_file.write_text(PICKY_AGENT.format(right=VISIBLE))
    commit(worktree, "Fit the visible tasks")
    decision = await versions.decide(config)
    assert (decision.version.status, decision.version.score) == ("rejected", 1.0)
    rules = {r.name: r.passed for r in decision.comparison.rules}
    assert rules == {"gain": True, "luck": True, "hidden": False}
    assert decision.comparison.gain == 1.0  # the visible tasks only
    assert decision.comparison.hidden_gain == -1.0
    assert decision.comparison.notes == [
        "ran the 4 changed tasks 2 more times on v0 and v1"
    ]
    assert set(load_runs(runs / "v1")[0]) == {"t0", "t1", "t2", "t3", "h8", "h9"}
    # v0 stays the best: the next version faces its bench plus v1's reruns of it
    best, hidden = versions._best_runs(versions.open_session(config.root))
    assert best["t0"] == [0.0, 0.0, 0.0] and best["h8"] == [1.0]
    assert hidden == {"h8", "h9"}

    # v2: no better on the visible tasks: the hidden ones never run
    agent_file.write_text(PICKY_AGENT.format(right=[]))
    commit(worktree, "Answer nothing")
    decision = await versions.decide(config)
    assert decision.version.status == "rejected"
    assert not (runs / "v2" / "holdout").exists()
    hidden_rule = next(r for r in decision.comparison.rules if r.name == "hidden")
    assert hidden_rule.passed is None  # skipped, not failed
    assert (
        hidden_rule.detail
        == "hidden tasks (2) didn't run: the visible ones aren't better"
    )
    assert decision.version.tokens == 60  # 4 visible tasks, not 6
    assert decision.version.agent_tokens == 15  # per run

    # v3: better on both: kept, and its hidden runs are the next comparison's
    agent_file.write_text(PICKY_AGENT.format(right=VISIBLE + HIDDEN))
    commit(worktree, "Answer everything")
    decision = await versions.decide(config)
    assert (decision.version.status, decision.version.score) == ("kept", 1.0)
    assert decision.comparison.hidden_gain == 0.0
    assert load_runs(runs / "v3") == (
        {t: [1.0] for t in ("t0", "t1", "t2", "t3", "h8", "h9")},
        {"h8", "h9"},
    )


async def test_start_checks_and_rolls_back(tmp_path):
    repo, config_path, package = make_repo(tmp_path, editable=["."])
    with pytest.raises(ValueError, match=r"includes harness\.toml"):
        await versions.start(load_config(config_path))

    config = load_config(config_path)
    config.editable = [f"{package}/"]
    (repo / "proj" / package / "agent.py").write_text(AGENT.format(right=None))
    git(repo, "commit", "-q", "-am", "agent with a bad key")
    with pytest.raises(AuthError):  # the baseline can't run: nothing is left behind
        await versions.start(config, "s1")
    assert git(repo, "branch", "--list", "boost/*") == ""
    assert git(repo, "tag", "--list") == ""
    assert not (tmp_path / "repo.boost-s1").exists()
    assert not (config.root / ".nh" / "runs" / "s1").exists()

    (repo / "proj" / package / "agent.py").write_text(AGENT.format(right=False))
    git(repo, "commit", "-q", "-am", "agent with a good key")
    await versions.start(config, "s2")
    with pytest.raises(ValueError, match="Boost session s2 is still open"):
        await versions.start(config, "s3")


async def test_decide_rejects_a_version_that_crashes(tmp_path):
    _, config_path, package = make_repo(tmp_path)
    config = load_config(config_path)
    await versions.start(config, "s1")
    worktree = tmp_path / "repo.boost-s1"
    agent_file = worktree / "proj" / package / "agent.py"

    # A bug outside the tools crashes every run: reject it, don't get stuck
    crashing = AGENT.format(right=True).replace(
        "        question =",
        "        raise TypeError('unexpected')\n        question =",
    )
    agent_file.write_text(crashing)
    commit(worktree, "Crash")
    decision = await versions.decide(config)
    assert decision.version.status == "rejected"
    assert decision.version.error == "the agent crashes: TypeError: unexpected"
    report = versions.report_path(config, 1).read_text(encoding="utf-8")
    assert report.startswith("# v1 wasn't benched\n\nthe agent crashes: TypeError")

    # A setup problem (here a rejected API key) stops; the version stays pending
    agent_file.write_text(AGENT.format(right=None))
    commit(worktree, "Bad key")
    with pytest.raises(AuthError):
        await versions.decide(config)
    assert versions.status(config).endswith("next: nh boost decide")
    agent_file.write_text(AGENT.format(right=True))
    commit(worktree, "A new idea before deciding")
    with pytest.raises(ValueError, match="v2 isn't decided yet, but the worktree has"):
        await versions.decide(config)  # v2 is decided as it was committed


@pytest.mark.parametrize(
    ("boost", "message"),
    [
        ("patience = 1\n", "1 rejected in a row (patience: 1)"),
        ("token_budget = 100\n", "The token budget is used (120 of 100)"),
    ],
)
async def test_session_stops_on_patience_and_token_budget(tmp_path, boost, message):
    _, config_path, package = make_repo(tmp_path, boost=boost)
    config = load_config(config_path)
    await versions.start(config, "s1")  # 60 tokens
    worktree = tmp_path / "repo.boost-s1"
    agent_file = worktree / "proj" / package / "agent.py"
    agent_file.write_text(AGENT.format(right=False) + "# no real change\n")
    commit(worktree, "Nothing better")
    assert (await versions.decide(config)).version.status == "rejected"  # 60 more
    agent_file.write_text(AGENT.format(right=True))
    commit(worktree, "Too late")
    with pytest.raises(ValueError, match=re.escape(message)):
        await versions.decide(config)
    assert versions.status(config).endswith(
        f"next: nh boost finish ({message[0].lower()}{message[1:]})"
    )


async def test_start_undoes_only_what_it_created(tmp_path):
    repo, config_path, _ = make_repo(tmp_path)
    config = load_config(config_path)

    git(repo, "tag", "boost/s1/v0")  # a tag already has the name start needs
    with pytest.raises(ValueError, match="git tag failed"):
        await versions.start(config, "s1")
    assert git(repo, "tag", "--list") == "boost/s1/v0"  # that tag stays
    assert git(repo, "branch", "--list", "boost/*") == ""  # start's branch is gone
    assert not (tmp_path / "repo.boost-s1").exists()  # and its worktree

    git(repo, "branch", "boost/s2")  # a branch already has the name start needs
    with pytest.raises(ValueError, match="git worktree failed"):
        await versions.start(config, "s2")
    assert git(repo, "branch", "--list", "boost/*") == "boost/s2"  # it stays
    assert git(repo, "worktree", "list").count("\n") == 0  # only the main checkout


async def test_start_needs_a_committed_harness(tmp_path):
    repo, config_path, _ = make_repo(tmp_path, commit=False)
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-q", "-m", "only the gitignore")
    config = load_config(config_path)
    with pytest.raises(ValueError, match=r"harness\.toml isn't committed"):
        await versions.start(config, "s1")
    assert git(repo, "branch", "--list", "boost/*") == ""  # rolled back


async def test_start_needs_git(tmp_path):
    _, config_path, _ = make_repo(tmp_path)
    config = load_config(config_path)
    config.root = tmp_path  # pretend the project is outside the repository
    with pytest.raises(ValueError, match="isn't in a git repository"):
        await versions.start(config, "s1")


def test_cli_boost_session(tmp_path, capsys):
    _, config_path, package = make_repo(tmp_path)
    cfg = ["-c", str(config_path)]

    assert main(["boost", "start", "--name", "c1", *cfg]) == 0
    out = capsys.readouterr().out
    assert "boost session c1: branch boost/c1, baseline v0" in out
    assert "then: commit it in the worktree (git add -A, git commit)" in out

    worktree = tmp_path / "repo.boost-c1"
    (worktree / "proj" / package / "agent.py").write_text(AGENT.format(right=True))
    commit(worktree, "Answer the question")

    assert main(["boost", "decide", *cfg]) == 0
    out = capsys.readouterr().out
    assert "keep · score 0.00 → 1.00 (+1.00)" in out
    assert out.rstrip().endswith("kept v1: the new best")

    assert main(["report", "v1", *cfg]) == 0
    assert "## Versus v0, the best so far" in capsys.readouterr().out

    assert main(["boost", "decide", *cfg]) == 2
    assert "Nothing to decide" in capsys.readouterr().err

    assert main(["boost", "finish", *cfg]) == 0
    assert "**v0 0.00 → v1 1.00** · 1 version tried, 1 kept" in capsys.readouterr().out


def test_reruns_when_luck_is_unclear():
    from nano_harness.evals.gate import compare

    once = compare({"a": [0.0], "b": [0.5]}, {"a": [1.0], "b": [0.5]}, threshold=0.05)
    assert versions._to_rerun(once) == ["a"]  # ran once: luck can't be measured
    noisy_before = {t: [0.5, 0.5, 0.5] for t in "abcd"} | {"e": [1.0, 1.0]}
    noisy_after = {
        "a": [1.0, 0.0, 1.0],
        "b": [0.0, 1.0, 1.0],
        "c": [0.5, 0.5, 1.0],
        "d": [0.0, 0.5, 0.5],
        "e": [1.0, 1.0],
    }
    noisy = compare(noisy_before, noisy_after, threshold=0.05)
    assert next(r for r in noisy.rules if r.name == "luck").passed is False
    assert versions._to_rerun(noisy) == ["a", "b", "c", "d"]  # e didn't change
    clear = compare({"a": [0.0, 0.0]}, {"a": [1.0, 1.0]}, threshold=0.05)
    assert versions._to_rerun(clear) == []  # not luck: nothing to settle
