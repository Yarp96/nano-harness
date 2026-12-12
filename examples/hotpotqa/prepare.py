"""Build the example's data from HotpotQA (distractor setting, validation split).

Picks questions at random (fixed seed) and writes:
- wiki.jsonl: every paragraph given with the picked questions, one page per title
- evals/tasks.jsonl: the visible questions, with the reference answer
- evals/holdout.jsonl: hidden questions, scored but never shown to the coding agent

Run once from this folder: `python prepare.py`. The output is committed, so you
only need this to rebuild or resize the data.

HotpotQA is by Yang et al. (2018), CC BY-SA 4.0: https://hotpotqa.github.io
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
    "&config=distractor&split=validation&offset={}&length=1"
)
SPLIT_SIZE = 7405  # questions in the validation split
VISIBLE = 200
HIDDEN = 100
SEED = 7
HERE = Path(__file__).parent


def main() -> None:
    indices = random.Random(SEED).sample(range(SPLIT_SIZE), VISIBLE + HIDDEN)
    rows = [fetch_row(i) for i in indices]

    pages: dict[str, str] = {}
    for row in rows:
        titles, texts = row["context"]["title"], row["context"]["sentences"]
        for title, sentences in zip(titles, texts, strict=True):
            pages.setdefault(title, "".join(sentences).strip())

    tasks = [to_task(row) for row in rows]
    wiki = [{"title": title, "text": text} for title, text in pages.items()]
    write_jsonl(HERE / "wiki.jsonl", wiki)
    write_jsonl(HERE / "evals" / "tasks.jsonl", tasks[:VISIBLE])
    write_jsonl(HERE / "evals" / "holdout.jsonl", tasks[VISIBLE:])
    print(f"{len(pages)} pages, {VISIBLE} visible and {HIDDEN} hidden questions")


def fetch_row(index: int) -> dict:
    for wait in (5, 15, 30, 60, 120):
        try:
            with urllib.request.urlopen(ROWS_URL.format(index), timeout=30) as resp:
                return json.load(resp)["rows"][0]["row"]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(wait)  # rate limited
    raise RuntimeError(f"still rate limited on row {index}")


def to_task(row: dict) -> dict:
    return {
        "id": row["id"],
        "input": row["question"],
        "expected": row["answer"],
        "type": row["type"],  # bridge (find A, then B through A) or comparison
        "sources": sorted(set(row["supporting_facts"]["title"])),
    }


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(exist_ok=True)
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
