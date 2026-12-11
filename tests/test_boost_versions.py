"""Integration tests for boost sessions (`nh boost ...`) on a temporary git repository.

The agent answers with a fake provider and the evals use a code check only, so the
scores are exact and nothing touches the network.
"""

import re
import subprocess
import sys
import uuid

import pytest

from nano_harness.boost import versions
from nano_harness.boost.cli import main
from nano_harness.boost.config import load_config
from nano_harness.errors import AuthError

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
    assert "| v0 | 0.00 | baseline (best) | 60 | baseline |" in (
        runs / "v0" / "report.md"
    ).read_text(encoding="utf-8")
    agent_file = worktree / "proj" / package / "agent.py"

    # Locked files can't change
    (worktree / "proj" / "evals" / "tasks.jsonl").write_text("{}")
    with pytest.raises(ValueError, match=r"locked:\n  proj/evals/tasks\.jsonl"):
        versions.commit(config, "Make the tasks easier")
    git(worktree, "checkout", "--", "proj/evals/tasks.jsonl")
    with pytest.raises(ValueError, match="Nothing to commit"):
        versions.commit(config, "No change")

    # A locked change committed with plain git can't sneak in with the next version
    (worktree / "proj" / "evals" / "tasks.jsonl").write_text("{}")
    git(worktree, "commit", "-qam", "Make the tasks easier, quietly")
    agent_file.write_text(AGENT.format(right=True))
    with pytest.raises(ValueError, match="should be at v0 but has moved"):
        versions.commit(config, "Answer the question")
    git(worktree, "reset", "-q", "--soft", "boost/s1/v0")  # as the error suggests
    with pytest.raises(ValueError, match="locked"):  # now the check sees it
        versions.commit(config, "Answer the question")
    git(worktree, "reset", "-q")
    git(worktree, "checkout", "--", "proj/evals/tasks.jsonl")

    # v1: a real fix is kept
    v1 = versions.commit(config, "Answer the question")
    assert git(repo, "rev-parse", "boost/s1/v1") == v1.commit
    status = versions.status(config)
    assert "versions: 1 of 3 used · tokens: 60 · best v0 (0.00)" in status
    assert status.endswith("next: nh boost decide")
    assert versions.session_config(config).root == worktree / "proj"  # nh check
    with pytest.raises(ValueError, match="v1 isn't decided yet"):
        versions.commit(config, "Too soon")
    (worktree / "proj" / "evals" / "checks.py").write_text(
        "def check_correct(task, result):\n    return True\n"
    )
    git(worktree, "commit", "-qam", "Easier checks, quietly")
    with pytest.raises(ValueError, match="should be at v1 but has moved"):
        await versions.decide(config)
    git(worktree, "reset", "-q", "--hard", "boost/s1/v1")
    decision = await versions.decide(config)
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
    assert git(repo, "worktree", "list").count("\n") == 1  # the side checkout is gone

    # v2: code that doesn't load is rejected without a bench
    agent_file.write_text("def broken(:\n")
    versions.commit(config, "Break the syntax")
    decision = await versions.decide(config)
    assert decision.version.status == "rejected"
    assert "the agent doesn't load: SyntaxError" in decision.version.error
    assert "RIGHT = True" in agent_file.read_text()  # back at v1

    # v3: a worse version is rejected, and stays reachable by its tag
    agent_file.write_text(AGENT.format(right=False))
    versions.commit(config, "Answer vaguely")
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
    assert "| v3 | 0.00 | rejected | 60 | Answer vaguely |" in report
    # v1's 4 changed tasks ran twice more on both sides: 60 + 4 x 2 x 2 x 15
    assert "| v1 | 1.00 | kept (best) | 300 | Answer the question |" in report

    # The budget (3 versions) is used up
    agent_file.write_text(AGENT.format(right=True) + "# again\n")
    with pytest.raises(ValueError, match="All 3 versions of the budget are used"):
        versions.commit(config, "One more")
    assert versions.status(config).endswith(
        "next: nh boost finish (all 3 versions of the budget are used)"
    )
    git(worktree, "checkout", "--", f"proj/{package}/agent.py")

    assert versions.report_path(config) == runs / "v3" / "report.md"
    assert (
        versions.report_path(config, 2)
        .read_text(encoding="utf-8")
        .startswith("# v2 wasn't benched")
    )

    (worktree / "proj" / "evals" / "tasks.jsonl").write_text("{}")
    git(worktree, "commit", "-qam", "A last change, quietly")
    with pytest.raises(ValueError, match="didn't go through `nh boost commit`"):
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
        versions.commit(config, "After the end")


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
    agent_file = tmp_path / "repo.boost-s1" / "proj" / package / "agent.py"

    # A bug outside the tools crashes every run: reject it, don't get stuck
    crashing = AGENT.format(right=True).replace(
        "        question =",
        "        raise TypeError('unexpected')\n        question =",
    )
    agent_file.write_text(crashing)
    versions.commit(config, "Crash")
    decision = await versions.decide(config)
    assert decision.version.status == "rejected"
    assert decision.version.error == "the agent crashes: TypeError: unexpected"
    report = versions.report_path(config, 1).read_text(encoding="utf-8")
    assert report.startswith("# v1 wasn't benched\n\nthe agent crashes: TypeError")

    # A setup problem (here a rejected API key) stops; the version stays pending
    agent_file.write_text(AGENT.format(right=None))
    versions.commit(config, "Bad key")
    with pytest.raises(AuthError):
        await versions.decide(config)
    assert versions.status(config).endswith("next: nh boost decide")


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
    agent_file = tmp_path / "repo.boost-s1" / "proj" / package / "agent.py"
    agent_file.write_text(AGENT.format(right=False) + "# no real change\n")
    versions.commit(config, "Nothing better")
    assert (await versions.decide(config)).version.status == "rejected"  # 60 more
    agent_file.write_text(AGENT.format(right=True))
    with pytest.raises(ValueError, match=re.escape(message)):
        versions.commit(config, "Too late")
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
    assert 'then: nh boost commit "<what changed and why>"' in out

    agent_file = tmp_path / "repo.boost-c1" / "proj" / package / "agent.py"
    agent_file.write_text(AGENT.format(right=True))
    assert main(["boost", "commit", "Answer the question", *cfg]) == 0
    assert "committed v1" in capsys.readouterr().out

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
