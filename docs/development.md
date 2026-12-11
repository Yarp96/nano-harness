# Development

In a clone of this repository: `uv sync --all-extras` installs every provider SDK and the
dev tools.

## Tests

```bash
uv run pytest                                    # unit tests, no network
uv run --env-file .env pytest -m live            # real APIs, ~2.5 min
uv run --env-file .env pytest -m live --record   # also re-record fixtures
```

`tests/fixtures/` holds real raw responses from each provider (tool calls, reasoning,
cut-off replies, structured output, images). The unit tests replay them through the
adapters with no network, so an SDK or API change shows up as a failing unit test
after re-recording. Which live tests get recorded is set in `tests/live/conftest.py`.

Live tests use the smallest current models by default; override with
`NH_ANTHROPIC_MODEL`, `NH_OPENAI_MODEL` and `NH_GOOGLE_MODEL`.

## Layout

```
src/nano_harness/
  messages.py  errors.py  events.py  tools.py  tracing.py  loop.py  chat.py
  providers/   base.py  anthropic.py  openai.py  google.py  fake.py
  evals/       measure an agent: config.py  tasks.py  adapter.py  judge.py  runner.py
               report.py  gate.py  check.py
  optimize/    improve it: versions.py  session.py  git.py  starter.py  skill/SKILL.md
  cli.py       the nh command
examples/support/   an agent with evals, to try /boost-agent on
examples/hotpotqa/  HotpotQA questions over a small wiki, with hidden questions
```
