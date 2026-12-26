"""The track record: advice to real managers, logged before the deadline and scored after it.

Each file in `data/decision_log/` holds one manager's gameweek: the exact line-up the engine
recommended, and later what it scored against what the manager really got. The original model's
rows (no `engine` field) stay in the log and are reported on their own.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import history, planner, rules
from .feeds import ENGINE, Writer, app_season, timestamp
from .live import Entry
from .manager import Decision


def _path(folder: Path, entry_id: int, season: str, gw: int) -> Path:
    return folder / f"{entry_id}_{app_season(season)}_gw{gw}.json"


def advice(writer: Writer, entry: Entry, d: Decision) -> dict:
    """One manager's log row for the coming gameweek."""
    return {
        "entry_id": entry.entry_id, "target_season": app_season(writer.week.season), "target_gameweek": writer.week.gw, "engine": ENGINE,
        "logged_at": timestamp(), "deadline": writer.week.deadline.isoformat(),
        "recommended_action": rules.CHIP_NAMES[d.chip] if d.chip else ("transfer" if d.buy else "hold"),
        "recommended_transfers": [{"out": writer.name[o], "in": writer.name[i]} for o, i in writer.pairs(d)],
        "recommended_chip": rules.CHIP_NAMES[d.chip] if d.chip else None, "recommended_captain": writer.name[d.captain],
        "projected_points": round(d.expected, 1),
        "lineup": {"xi": d.xi, "bench": d.bench, "captain": d.captain, "vice": d.vice, "chip": d.chip, "hits": d.hits},
        "actual_action_taken": None, "realized_points_actual": None, "realized_points_if_recommendation_followed": None,
    }


def score_lineup(lineup: dict, current: history.Current, gw: int) -> float:
    """What a logged line-up scored, net of hits."""
    posn = {e["id"]: e["element_type"] - 1 for e in current.bootstrap["elements"]}
    ids = [*lineup["xi"], *lineup["bench"]]
    got = current.players[current.players.gw == gw].groupby("element")[["total_points", "minutes"]].sum().reindex(ids).fillna(0)
    spot = {e: i for i, e in enumerate(ids)}
    total, _, _ = planner.score(list(range(11)), spot[lineup["captain"]], spot[lineup["vice"]], list(range(11, len(ids))),
                                np.array([posn.get(e, 2) for e in ids]), got.total_points.to_numpy(float),
                                got.minutes.to_numpy(float), lineup["chip"])
    return total - rules.HIT * lineup["hits"]


def settle(folder: Path, current: history.Current) -> int:
    """Fill in results for logged gameweeks FPL has finished."""
    done, scored, past = set(current.finished_gws), 0, {}
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        gw = row["target_gameweek"]
        if "lineup" not in row or row["realized_points_actual"] is not None or gw not in done:
            continue
        entry = row["entry_id"]
        if entry not in past:
            past[entry] = history.get(f"{history.API}/entry/{entry}/history/").json()
        week = next((r for r in past[entry]["current"] if r["event"] == gw), None)
        if week is None:
            continue
        chip = next((rules.CHIP_NAMES[rules.API_CHIPS[c["name"]]] for c in past[entry]["chips"] if c["event"] == gw and c["name"] in rules.API_CHIPS), None)
        row |= {
            "actual_action_taken": chip or ("transfer" if week["event_transfers"] else "hold"),
            "realized_points_actual": week["points"] - week["event_transfers_cost"],
            "realized_points_if_recommendation_followed": round(score_lineup(row["lineup"], current, gw)),
        }
        path.write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
        scored += 1
    return scored


def _tally(rows: list[dict]) -> dict:
    deltas = [r["realized_points_if_recommendation_followed"] - r["realized_points_actual"] for r in rows]
    return {
        "n_realized": len(rows), "ready": len(rows) >= 8, "min_gameweeks": 8,
        "mean_point_delta_if_followed": round(float(np.mean(deltas)), 2) if deltas else None,
        "total_point_delta_if_followed": int(sum(deltas)), "n_recommendation_would_have_scored_more": sum(d > 0 for d in deltas),
        "n_actual_scored_more": sum(d < 0 for d in deltas), "n_tied": sum(d == 0 for d in deltas),
        "by_gameweek": [{
            "gameweek": r["target_gameweek"], "entry_id": r["entry_id"], "recommended_action": r["recommended_action"],
            "actual": r["realized_points_actual"], "if_followed": r["realized_points_if_recommendation_followed"], "delta": d,
        } for r, d in zip(rows, deltas)],
    }


def track_record(folder: Path, writer: Writer) -> dict:
    """app_track_record.json: the backtest against real managers, and how the logged advice has done."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")]
    rows = sorted((r for r in rows if r.get("realized_points_actual") is not None and r.get("realized_points_if_recommendation_followed") is not None),
                  key=lambda r: (r["target_gameweek"], r["entry_id"]))
    backtest = history.DATA_DIR / "backtest.json"
    return {
        "engine": ENGINE, "generated_at": timestamp(), "model": writer.week.trained | {"names": None},
        "backtest": json.loads(backtest.read_text(encoding="utf-8")) if backtest.exists() else None,
        "outcome": writer.outcome_table(),
        "planner_decision_accuracy": _tally([r for r in rows if r.get("engine") == ENGINE]),
        "original_model_decision_accuracy": {k: v for k, v in _tally([r for r in rows if r.get("engine") != ENGINE]).items() if k != "by_gameweek"},
    }
