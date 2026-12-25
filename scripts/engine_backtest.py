"""Backtest the engine: one continuous manager through each past season, against real managers.

    PYTHONPATH=src python scripts/engine_backtest.py --seasons all [--live] [--jobs N]

Every season is projected by a model trained only on earlier seasons, then played by the production
decision code (see engine/replay.py). Writes data/engine/backtest.json, which the app's track record
shows. Takes about two minutes a season. `--live` replays the season in progress from the FPL API
and writes data/dashboard/leaderboard_latest.json, the app's "Model vs baselines" card.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fpl_quant.engine import features, history, model, replay  # noqa: E402

OUT = history.DATA_DIR / "backtest.json"
SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
# Real season totals by overall rank, interpolated from a random sample of 900 managers' FPL histories (Dec 2026).
REAL = {
    "2020-21": {"median": 1843, "top_1m": 2187, "top_500k": 2269, "top_100k": 2392},
    "2021-22": {"median": 1821, "top_1m": 2233, "top_500k": 2340, "top_100k": 2505},
    "2022-23": {"median": 1961, "top_1m": 2355, "top_500k": 2425, "top_100k": 2527},
    "2023-24": {"median": 1945, "top_1m": 2304, "top_500k": 2373, "top_100k": 2486},
    "2024-25": {"median": 1976, "top_1m": 2348, "top_500k": 2411, "top_100k": 2512},
    "2025-26": {"median": 1867, "top_1m": 2191, "top_500k": 2244, "top_100k": 2326},
}


def accuracy(proj: pd.DataFrame) -> dict:
    """How the this-week projections did on the players managers actually own."""
    g = proj[proj.h == 0].groupby(["gw", "element"], as_index=False).agg(
        ep=("ep", "sum"), points=("total_points", "sum"), own=("own", "first"))
    owned = g[g.own > 0.02]
    top = g.sort_values("ep", ascending=False).groupby("gw").head(20)
    return {
        "correlation_owned": round(float(owned.ep.corr(owned.points)), 3),
        "rmse_owned": round(float(np.sqrt(((owned.points - owned.ep) ** 2).mean())), 3),
        "bias_owned": round(float((owned.points - owned.ep).mean()), 3),
        "top20_projected": round(float(top.ep.mean()), 2), "top20_scored": round(float(top.points.mean()), 2),
    }


def one_season(job: tuple[str, int, bool]) -> tuple[str, dict]:
    season, threads, live = job
    hist = history.load()
    average = None
    if live:
        current = history.fetch_current()
        current.players = current.players[current.players.gw.isin(current.finished_gws)]     # whole gameweeks only
        players, _, matches = model.with_current(hist, current)
        hist = history.History(players, matches, hist.flags)
        average = {e: v["average_entry_score"] for e, v in current.events.items() if v["finished"]}
    state = features.player_state(hist.players, hist.fixtures)
    proj = replay.walk_forward(hist, season, threads=threads, state=state)
    log = replay.run(proj, season)
    row = {
        "points": int(log.points.sum()), "expected": round(float(log.expected.sum())), "gameweeks": len(log),
        "per_gw": round(float(log.points.mean()), 1), "hits": int(log.hits.sum()), "transfers": int(log.transfers.sum()),
        "captain_points_per_gw": round(float(log.captain_points.mean()), 2),
        "chips": [{"gw": int(r.gw), "chip": r.chip} for r in log[log.chip.notna()].itertuples()],
        "accuracy": accuracy(proj), "by_gw": [int(x) for x in log.points],
    }
    if average:
        row["real"] = {"average": int(sum(average[int(g)] for g in log.gw))}
        row["in_progress"] = True
    elif season in REAL:
        row["real"] = REAL[season]
    return season, row


def leaderboard(season: str, row: dict) -> dict:
    """leaderboard_latest.json: this season's replay against the average manager and the original model's live team."""
    ledger = json.loads((REPO_ROOT / "data" / "model_team" / "state.json").read_text(encoding="utf-8"))["ledger"]
    first = {r["gameweek"]: r["realized_points"] - (r.get("hit_cost") or 0) for r in ledger
             if "engine" not in r and r.get("realized_points") is not None}
    rows = [{"name": "FPL Quant engine", "total_points": float(row["points"]), "n_gameweeks": row["gameweeks"], "is_baseline": False},
            _baseline("Average manager", row["real"]["average"], row["gameweeks"], row["points"])]
    if first:
        rows.append(_baseline("Original model (its live team)", sum(first.values()), len(first), sum(row["by_gw"][:len(first)])))
    return {"status": "ok", "season": f"{season[:4]}-{season[:2]}{season[5:]}", "start_gameweek": 1, "end_gameweek": row["gameweeks"],
            "rows": rows, "honest_losses": [r["name"] for r in rows if r.get("model_beats_baseline_by", 0) < 0],
            "data_asof": datetime.now(timezone.utc).date().isoformat()}


def _baseline(name: str, points: float, gameweeks: int, engine: float) -> dict:
    return {"name": name, "total_points": float(points), "n_gameweeks": gameweeks, "n_gameweeks_skipped": 0,
            "model_beats_baseline_by": float(engine - points), "is_baseline": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="", help="past seasons to replay: 'all', or e.g. '2023-24 2024-25'")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    results = json.loads(OUT.read_text())["seasons"] if OUT.exists() else {}
    jobs = [(s, a.threads, False) for s in (SEASONS if a.seasons.strip() == "all" else a.seasons.split())]
    if a.live:
        jobs.append((history.season_of(history.get(f"{history.API}/bootstrap-static/").json()), a.threads, True))
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        for season, row in pool.map(one_season, jobs):
            results[season] = row
            print(season, {k: v for k, v in row.items() if k != "by_gw"}, flush=True)
            if row.get("in_progress"):
                (REPO_ROOT / "data" / "dashboard" / "leaderboard_latest.json").write_text(json.dumps(leaderboard(season, row), indent=1))
            OUT.write_text(json.dumps({
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "seasons": dict(sorted(results.items())),
            }, indent=1))


if __name__ == "__main__":
    main()
