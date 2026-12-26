# FPL Quant

A Fantasy Premier League decision tool. It reads a real FPL squad and says what to do this week: which transfers to make, who to captain, and whether to play a chip, with the reasons alongside.

**Live app:** https://ahmadrehman1.github.io/FPL-Analyser/

It is an installable web app on free infrastructure: a Python engine on GitHub Actions, and a static front end on GitHub Pages and Cloudflare. Nothing is ever submitted to FPL. The app is read-only.

## Is it any good?

Replayed over six past seasons, one continuous squad with real prices, transfers, hits and chips beat the median manager every time.

| Season | Engine | Median manager | Finish |
|---|---|---|---|
| 2020-21 | 2395 | 1843 | top 100k |
| 2021-22 | 2429 | 1821 | top 500k |
| 2022-23 | 2455 | 1961 | top 500k |
| 2023-24 | 2310 | 1945 | top 1m |
| 2024-25 | 2339 | 1976 | just outside the top 1m |
| 2025-26 | 2323 | 1867 | top 500k |

Each season was projected by a model trained only on earlier ones. This is still a backtest: luck moves a single season by about 100 points either way. The median also counts abandoned teams; among managers who still play today it was about 2086. The live record is on the [track record page](https://ahmadrehman1.github.io/FPL-Analyser/track-record.html), good weeks and bad.

## What it does

- **This week's call:** every transfer worth making together, captain and vice, and whether to play a chip
- **Chip plan:** when to use each chip you still have, before it expires
- **Six-week plan:** where the squad is heading on today's projections
- **What-ifs:** a planner for trying your own moves
- **Live tracking:** points and rank during matches, price changes and injury news

## How it works

| Step | What it does | Code (`src/fpl_quant/engine/`) |
|---|---|---|
| Team goals | Turns betting odds into expected goals, and into ratings for fixtures not priced yet | `odds.py`, `ratings.py` |
| Player history | Ten seasons of every player's matches, plus this season from the FPL API | `history.py`, `features.py` |
| Expected points | Predicts minutes, goals, assists, clean sheets, bonus and defensive points | `model.py` |
| Decisions | Plans transfers, line-up, hits and chips together over eight gameweeks | `planner.py`, `manager.py` |
| Proof | Plays the same decision code through whole past seasons | `replay.py` |

[`docs/ENGINE.md`](docs/ENGINE.md) covers the method, the evidence and the limits.

## Running it locally

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.lock          # .venv\Scripts\pip on Windows

export PYTHONPATH=src                               # $env:PYTHONPATH="src" in PowerShell
.venv/bin/python scripts/engine_run.py              # this week's plans; add an FPL entry id for your own team
.venv/bin/python -m pytest tests/engine             # the engine's tests; drop the path for everything
npm test                                            # the browser code's tests
python -m http.server                               # then open http://localhost:8000
```

`engine_run.py` needs nothing but an internet connection. The first run fits the model, which takes about two minutes.

## Repo layout

```
src/fpl_quant/engine/   the engine
scripts/engine_*.py     run it, backtest it, extend its history
data/engine/            its training history and results
index.html, planner/    the app
track-record.html       the public record
.github/workflows/      engine.yml (plans), live_data.yml and live_tracking.yml (live data), tests
docs/ENGINE.md          method, evidence, limits
```

Everything else under `src/fpl_quant/`, `scripts/`, `research/` and `schema/` belongs to the original model, which the engine replaced in December 2026. It no longer runs on a schedule. Its build notes are in [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md).
