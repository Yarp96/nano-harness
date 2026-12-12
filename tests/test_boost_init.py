"""Unit tests for `nh init`, `nh check` and the /boost-agent skill file."""

import subprocess
import sys
import uuid

import pytest

from nano_harness import providers
from nano_harness.cli import main
from nano_harness.evals.check import check_agent
from nano_harness.evals.config import load_config
from nano_harness.optimize.starter import SKILL_DIR, init, skill_files

AGENT = """
from nano_harness import Agent, tool
from nano_harness.providers.fake import FakeProvider


@tool
def lookup(order_id: str) -> str:
    \"\"\"Look up an order.\"\"\"
    return order_id


{extra}

agent = Agent(model={model}, tools=[{tools}])
"""


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))  # load_agent adds to it
    yield
    providers.clear()


def make_agent(folder, model="FakeProvider()", tools="lookup", extra=""):
    package = f"bot_{uuid.uuid4().hex[:8]}"  # unique: modules are cached by name
    (folder / package).mkdir()
    (folder / package / "agent.py").write_text(
        AGENT.format(model=model, tools=tools, extra=extra), encoding="utf-8"
    )
    return f"{package}/agent.py"


# --- nh init ---


def test_init_creates_starter_files_and_installs_the_skill(tmp_path):
    agent = make_agent(tmp_path)
    done = dict(init(tmp_path, agent=agent))
    assert done[tmp_path / "harness.toml"] == "created"
    assert done[tmp_path / "evals" / "tasks.jsonl"] == "created"
    assert done[tmp_path / ".gitignore"] == "added .nh/"
    assert done[tmp_path / SKILL_DIR] == "installed"  # not a git repo: here

    config = load_config(tmp_path / "harness.toml")  # the starter files are valid
    assert config.agent == agent
    assert config.editable == [agent.split("/")[0] + "/"]
    assert check_agent(config) == []
    for name, text in skill_files().items():
        assert (tmp_path / SKILL_DIR / name).read_text(encoding="utf-8") == text


def test_init_never_overwrites_the_users_files(tmp_path):
    (tmp_path / "harness.toml").write_text("mine", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("*.log", encoding="utf-8")
    init(tmp_path)
    (tmp_path / "evals" / "judge_prompt.md").write_text("mine", encoding="utf-8")
    (tmp_path / SKILL_DIR / "evals.md").write_text("an old guide", encoding="utf-8")

    done = dict(init(tmp_path))
    assert done[tmp_path / "harness.toml"] == "kept (already there)"
    assert done[tmp_path / "evals" / "judge_prompt.md"] == "kept (already there)"
    assert done[tmp_path / ".gitignore"] == "kept (.nh/ already ignored)"
    assert done[tmp_path / SKILL_DIR] == "updated"  # the skill belongs to nh
    assert (tmp_path / "harness.toml").read_text(encoding="utf-8") == "mine"
    gitignore = (tmp_path / ".gitignore").read_text(encoding="utf-8")
    assert gitignore == "*.log\n# nano-harness results\n.nh/\n"
    assert dict(init(tmp_path))[tmp_path / SKILL_DIR] == "kept (up to date)"
    (tmp_path / SKILL_DIR / "adapter.md").unlink()  # a missing guide is put back
    assert dict(init(tmp_path))[tmp_path / SKILL_DIR] == "updated"


def test_init_without_an_agent_asks_to_set_it(tmp_path):
    init(tmp_path)
    text = (tmp_path / "harness.toml").read_text(encoding="utf-8")
    assert "# The file that defines `agent = Agent(...)` Set it.\n" in text
    assert 'editable  = ["my_agent/"]' in text


def test_init_installs_the_skill_at_the_repository_top(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text(".nh/\n", encoding="utf-8")
    project = tmp_path / "examples" / "bot"
    project.mkdir(parents=True)
    done = dict(init(project))
    assert (tmp_path / SKILL_DIR / "SKILL.md").is_file()
    assert not (project / ".claude").exists()
    # The repository's .gitignore already covers .nh/: no new .gitignore
    assert done[project / ".gitignore"] == "kept (.nh/ already ignored)"
    assert not (project / ".gitignore").exists()


def test_skill_has_its_name_description_and_guides():
    files = skill_files()
    assert set(files) == {"SKILL.md", "evals.md", "adapter.md", "optimize.md"}
    assert files["SKILL.md"].startswith("---\nname: boost-agent\ndescription: ")
    for guide in ("evals.md", "adapter.md", "optimize.md"):  # every guide is linked
        assert f"]({guide})" in files["SKILL.md"]
    assert "nh boost start" in files["optimize.md"]
    assert "nh boost decide" in files["optimize.md"]


def test_cli_init(tmp_path, capsys):
    assert main(["init", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "created" in out and "4. commit, then run /boost-agent" in out


# --- nh check ---


def check(tmp_path, **agent):
    path = make_agent(tmp_path, **agent)
    init(tmp_path, agent=path)
    return check_agent(load_config(tmp_path / "harness.toml"))


def test_check_finds_tool_problems(tmp_path):
    extra = '''
@tool
def nodoc(x: int) -> int:
    return x


@tool
def lookup2(order_id: str) -> str:
    """Look up another order."""
    return order_id
lookup2.name = "look up"


def plain(x: int) -> int:
    """Not a tool."""
    return x
'''
    problems = check(
        tmp_path, tools="lookup, lookup, nodoc, lookup2, plain", extra=extra
    )
    assert problems[:3] == [
        "tool 'lookup': two tools have this name",
        "tool 'nodoc': no description (add a docstring)",
        "tool 'look up': use only letters, digits, _ and - (64 at most)",
    ]
    assert problems[3].startswith("<function plain")
    assert problems[3].endswith("isn't a tool: decorate the function with @tool")
    assert len(problems) == 4


def test_check_reports_an_agent_that_doesnt_load(tmp_path):
    problems = check(tmp_path, tools="missing_tool")
    assert problems == [
        "the agent doesn't load: NameError: name 'missing_tool' is not defined"
    ]


def test_check_reports_an_unknown_model(tmp_path):
    (problem,) = check(tmp_path, model='"nope:model"')
    assert problem.startswith("model 'nope:model': ")


def test_cli_check(tmp_path, capsys):
    init(tmp_path, agent=make_agent(tmp_path))
    assert main(["check", "-c", str(tmp_path / "harness.toml")]) == 0
    assert "✓ the agent loads and its tools are valid" in capsys.readouterr().out

    (tmp_path / "harness.toml").write_text(
        (tmp_path / "harness.toml")
        .read_text(encoding="utf-8")
        .replace('agent = "', 'agent = "missing/'),
        encoding="utf-8",
    )
    assert main(["check", "-c", str(tmp_path / "harness.toml")]) == 1
    assert "✗ the agent doesn't load: ValueError: agent: no Python file" in (
        capsys.readouterr().out
    )
