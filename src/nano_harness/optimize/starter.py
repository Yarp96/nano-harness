"""`nh init`: starter files for a project, and the /boost-agent skill.

Never overwrites the user's files (harness.toml, evals). The skill belongs to
nano-harness, so it's installed or updated to the current version.
"""

from __future__ import annotations

import subprocess
from importlib import resources
from pathlib import Path

SKILL_DIR = Path(".claude") / "skills" / "boost-agent"  # SKILL.md and its guides

HARNESS = """\
# nano-harness: what to benchmark, and what /boost-agent may change.
# Paths are relative to this file.

# The file that defines `agent = Agent(...)`{todo}
agent = "{agent}"

[evals]
tasks  = "evals/tasks.jsonl"          # one task per line: {{"id": ..., "input": ...}}
checks = "evals/checks.py"            # optional code checks
repeats = 1                           # runs per task; more repeats, less noise
# required = ["answered"]             # checks that score a run 0 when they fail
# Hidden tasks, never shown to /boost-agent: they catch changes that only fit the
# tasks it can see. Worth it from about 30 tasks: move some lines into this file.
# holdout = "evals/holdout.jsonl"

[judge]
model  = "provider:model"             # set it: any "provider:model", e.g. "openai:..."
prompt = "evals/judge_prompt.md"      # how the judge grades a run

[boost]
versions  = 3                         # changes /boost-agent may try
threshold = 0.05                      # score gain needed to keep a version
# What /boost-agent may change; everything else is locked.{todo}
editable  = ["{editable}"]
"""

TASKS = """\
{"id": "example-1", "input": "A real request", "expected": "A good outcome"}
{"id": "example-2", "input": "A harder request", "expected": "A good outcome"}
"""

JUDGE_PROMPT = """\
# Judge prompt

What a good answer is for this agent. The judge reads this prompt, the task, its
expected outcome and the whole conversation (tool calls included), then scores the
run from 0 to 1.

- Correct: reaches the expected outcome.
- Uses its tools instead of guessing.
- Clear and polite; doesn't make up facts.
"""

CHECKS = '''\
"""Code checks: every `check_*` function runs on each task's result.

Return True/False or a score from 0 to 1, or None when the check doesn't apply.
`task` is the line from tasks.jsonl; `result` has .text, .tool_calls,
.tool_results, .history and .stop_reason.
"""


def check_answered(task, result):
    """The agent gave a final answer."""
    return bool(result.text.strip())
'''


def init(folder: Path, agent: str | None = None) -> list[tuple[Path, str]]:
    """Create the starter files in `folder`. Returns (path, what happened) pairs."""
    folder = folder.resolve()
    done: list[tuple[Path, str]] = []

    harness = folder / "harness.toml"
    if harness.exists():
        done.append((harness, "kept (already there)"))
    else:
        harness.write_text(_harness_text(agent), encoding="utf-8")
        done.append((harness, "created"))

    for name, text in (
        ("tasks.jsonl", TASKS),
        ("judge_prompt.md", JUDGE_PROMPT),
        ("checks.py", CHECKS),
    ):
        path = folder / "evals" / name
        if path.exists():
            done.append((path, "kept (already there)"))
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
            done.append((path, "created"))

    gitignore = folder / ".gitignore"
    lines = (
        gitignore.read_text(encoding="utf-8").splitlines() if gitignore.exists() else []
    )
    if ".nh/" in lines or ".nh" in lines or _git_ignores(folder / ".nh"):
        done.append((gitignore, "kept (.nh/ already ignored)"))
    else:
        prefix = "\n" if lines and lines[-1].strip() else ""
        with gitignore.open("a", encoding="utf-8") as f:
            f.write(f"{prefix}# nano-harness results\n.nh/\n")
        done.append((gitignore, "added .nh/"))

    # Coding agents look for skills where they're started: the repository's top
    skill = _repo_top(folder) / SKILL_DIR
    files = skill_files()
    installed = {
        name: (skill / name).read_text(encoding="utf-8")
        for name in files
        if (skill / name).is_file()
    }
    if installed == files:
        done.append((skill, "kept (up to date)"))
    else:
        action = "updated" if skill.exists() else "installed"
        skill.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (skill / name).write_text(text, encoding="utf-8")
        done.append((skill, action))
    return done


def skill_files() -> dict[str, str]:
    """The /boost-agent skill that ships with this version of nano-harness: SKILL.md
    and the guides it points to, by file name."""
    folder = resources.files("nano_harness.optimize") / "skill"
    return {
        f.name: f.read_text(encoding="utf-8")
        for f in folder.iterdir()
        if f.name.endswith(".md")
    }


# --- Helpers ---


def _harness_text(agent: str | None) -> str:
    if agent is None:
        return HARNESS.format(
            agent="my_agent/agent.py", editable="my_agent/", todo=" Set it."
        )
    path = Path(agent)
    # The agent's folder is editable, or only its file when it sits at the top
    editable = path.parent.as_posix() + "/" if path.parent != Path(".") else path.name
    return HARNESS.format(agent=path.as_posix(), editable=editable, todo="")


def _git_ignores(path: Path) -> bool:
    """Does a .gitignore anywhere in the repository already ignore `path`?"""
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-q", path.name + "/"],
            cwd=path.parent,
            capture_output=True,
        )
    except FileNotFoundError:
        return False
    return proc.returncode == 0


def _repo_top(folder: Path) -> Path:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=folder,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return folder
    return Path(proc.stdout.strip()).resolve() if proc.returncode == 0 else folder
