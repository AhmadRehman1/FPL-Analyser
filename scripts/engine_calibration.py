"""Measure what the engine can't derive (data/engine/calibration.json), from out-of-sample projections.

    PYTHONPATH=src python scripts/engine_calibration.py [--seasons "2021-22 ... 2025-26"] [--jobs N]

  outcome      the spread of points behind a projection: 5th, 25th, 75th and 95th percentiles by level
  reliability  what players projected at each level went on to score
  chip_values  what each chip was worth in every week of those seasons, valued but never played, so
               the distribution isn't bent by the engine's own choices

Rerun it after a change to the model that moves the backtest, not every season. About three minutes a season.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fpl_quant.engine import history, manager, replay, rules  # noqa: E402
from fpl_quant.engine.planner import Settings  # noqa: E402

OUT = history.DATA_DIR / "calibration.json"
SEASONS = "2021-22 2022-23 2023-24 2024-25 2025-26"
LEVELS = [-1, 0.05, 0.3, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75, 5.5, 6.5, 8, 99]
BANDS = [0, 1, 2, 3, 4, 5, 6, 8, 30]
QUANTILES = (0.05, 0.25, 0.75, 0.95)


def chip_worth(proj: pd.DataFrame, season: str, cfg: Settings) -> list[dict]:
    """Play a season without chips, noting every week what each would have added."""
    squad, seen, rows = None, {}, []
    for gw, frame in proj.groupby("g0"):
        gw = int(gw)
        board = manager.Board.from_projections(frame, season, gw, cfg.horizon)
        if squad is None:
            d = manager.first_squad(board, cfg)
        else:
            board = board.with_missing({e: seen[e] for e in squad.paid})
            desk = manager.Desk(board, squad, cfg)
            last = rules.HALF if gw <= rules.HALF else rules.LAST_GW
            values = manager.value_chips(desk, desk.solve(), {c: last for c in rules.CHIPS})
            rows.append({"gw": gw, **{c: v["now"] for c, v in values.items()}})
            d = manager.decide(board, squad, cfg, use_chips=False, desk=desk)
        squad = d.after
        for i in board.rows(list(squad.paid)):
            seen[int(board.ids[i])] = (float(board.price[i]), int(board.posn[i]), board.team[i])
    return rows


def one_season(job: tuple[str, int]) -> tuple[pd.DataFrame, list[dict]]:
    season, threads = job
    proj = replay.walk_forward(history.load(), season, threads=threads)
    scores = proj[proj.h == 0].groupby(["gw", "element"], as_index=False)[["ep", "total_points"]].sum()
    return scores, chip_worth(proj, season, Settings(gap=4e-3, time_limit=3))


def spread(points: np.ndarray, q: float) -> float:
    """A quantile smoothed over its neighbours, because points come in whole numbers."""
    return float(np.mean([np.quantile(points, np.clip(q + d, 0, 1)) for d in np.linspace(-0.02, 0.02, 9)]))


def outcome_table(scores: pd.DataFrame) -> dict[str, list[float]]:
    rows = [[0.0] * 5]
    for _, g in list(scores.groupby(pd.cut(scores.ep, LEVELS), observed=True))[1:]:
        rows.append([g.ep.mean(), *(max(spread(g.total_points.to_numpy(), q), 0.0) for q in QUANTILES)])
    table = np.array(rows)
    table[:, 1:] = np.maximum.accumulate(table[:, 1:], axis=0)
    ceiling, beyond = table[-1], 14.0          # few projections go past the last level: carry the slopes on
    table = np.vstack([table, [beyond, *(ceiling[1:] + (beyond - ceiling[0]) * np.array([0.45, 0.75, 1.25, 1.6]))]])
    return {k: table[:, i].round(2).tolist() for i, k in enumerate(("ep", "p05", "p25", "p75", "p95"))}


def reliability(scores: pd.DataFrame) -> list[dict]:
    out = []
    for low, high in zip(BANDS, BANDS[1:]):
        g = scores[(scores.ep >= low) & (scores.ep < high)]
        if len(g):
            out.append({"from": low, "to": high, "players": len(g), "projected": round(float(g.ep.mean()), 2),
                        "scored": round(float(g.total_points.mean()), 2)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", default=SEASONS)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        done = list(pool.map(one_season, [(s, 2) for s in a.seasons.split()]))
    scores = pd.concat([s for s, _ in done], ignore_index=True)
    weeks = pd.DataFrame([r for _, rows in done for r in rows])
    worth = {}
    for chip in rules.CHIPS:
        for half, part in (("early", weeks[weeks.gw <= rules.HALF]), ("late", weeks[weeks.gw > rules.HALF])):
            worth[f"{chip}_{half}"] = np.quantile(part[chip], np.linspace(0.01, 0.99, 50)).round(2).tolist()
    a.out.write_text(json.dumps({"about": f"Written by scripts/engine_calibration.py from {a.seasons}.", "outcome": outcome_table(scores),
                                 "reliability": reliability(scores), "chip_values": worth}, indent=1))
    print(f"wrote {a.out}: {len(scores):,} player-gameweeks, {len(weeks)} deadlines")


if __name__ == "__main__":
    main()
