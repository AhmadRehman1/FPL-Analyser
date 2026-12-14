# FPL Quant

A Fantasy Premier League decision tool. It reads a real FPL squad and gives a weekly second opinion on transfers, captaincy and chips, with the evidence behind each call shown alongside it.

**Live app:** https://ahmadrehman1.github.io/FPL-Analyser/

It runs as an installable web app on free infrastructure: a Python modelling pipeline on GitHub Actions, and a static front end on GitHub Pages and Cloudflare. Nothing is ever submitted to FPL - the app is read-only.

> **Status:** working end to end, but the model is still early. It hasn't been fully recalibrated or walk-forward backtested yet, and the public track record page says so. Treat its picks as decision support, not a points guarantee.

## What it does

- **Transfers** - hold vs. use the free transfer, ranked swaps, and the value of each move over the next few gameweeks
- **Captain and chips** - who gets the armband, and whether Wildcard, Free Hit, Triple Captain or Bench Boost is worth playing now
- **Planner** - projected points for the squad over upcoming gameweeks, with "what if" transfers
- **Live tracking** - live points and rank during matches, price changes and injury news
- **Track record** - a dated, per-gameweek log of what the model recommended and the data behind each run

## How the model works

The pipeline is split into modules that each feed the next:

| Step | What it does | Code |
|---|---|---|
| Data | Ingests FPL, Understat and evidence sources into DuckDB, with every query pinned to a `data_asof` date so nothing leaks from the future | `ingest_*.py`, `reconcile.py`, `snapshot.py` |
| Team strength | Dixon-Coles model fitted on recent Premier League results, with an Elo prior for promoted sides | `team_strength.py` |
| Minutes | Probability a player starts, plays under 60 or plays 60+, adjusted for injury and team news | `minutes_model.py` |
| Expected points | Each scoring category modelled separately (goals, assists, clean sheets, defensive contributions, bonus) | `expected_points.py` |
| Uncertainty | Variance per player and covariance between players in the same fixture | `uncertainty.py`, `monte_carlo.py` |
| Squad optimiser | Mixed-integer quadratic program (SCIP) that trades expected points against risk | `squad_optimizer.py` |
| Transfers and chips | Multi-week transfer plans, hold decisions and chip timing | `transfer_planner.py`, `forward_plan.py`, `chip_timing_analysis.py` |
| Backtesting | Gameweek-by-gameweek replay and recalibration checks | `backtest.py`, `calibration_diagnostics.py` |

All model code lives in `src/fpl_quant/`, and the database schema is in `schema/`.

## Tech stack

- **Python** - pandas, DuckDB, SciPy, PySCIPOpt
- **Front end** - plain HTML/JS progressive web app (`index.html`, `planner/`)
- **Automation** - GitHub Actions for the scheduled pipeline, live data, backtests and deploys
- **Hosting** - GitHub Pages and Cloudflare Workers (static assets)
- **Tests** - pytest for the pipeline, Node's built-in test runner for the browser code

## Running it locally

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# needs the source data under data/external/ first
.venv\Scripts\python scripts\run_ingestion.py
.venv\Scripts\python scripts\run_report.py

.venv\Scripts\python -m pytest tests/
npm test
```

(Commands are for Windows - swap `.venv\Scripts\` for `.venv/bin/` on Mac or Linux.)

## Repo layout

```
src/fpl_quant/   modelling pipeline
schema/          DuckDB schema migrations
scripts/         entry points for ingestion, reports, exports and diagnostics
tests/           pytest and JS tests
index.html       the app
planner/         multi-gameweek planner (browser JS)
.github/         scheduled workflows and deploys
docs/            design notes, plans and reports
```

The full module-by-module build notes (design decisions, verification steps and known limits) are in [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md).
