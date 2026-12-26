"""The model's own team: every decision committed before its deadline, scored by FPL's rules.

`data/model_team/state.json` is a public ledger with one row per gameweek. The coming gameweek's
row is rewritten on each run and freezes once its deadline passes. The engine took the team over
mid-season from the original model, squad and score included, so the summary reports the two
stretches separately.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import history, manager, planner, rules
from .feeds import ENGINE, Writer, player_uid, timestamp
from .live import Week
from .manager import Squad

LABEL = "FPL Quant Model Team"
FIRST_MODEL = "engine-v1"
_UID = re.compile(r"player_[a-z0-9_]+")
SCORING_VERSION = 2         # the original model's rows carry this; the scoring rules are the same


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _rows(state: dict) -> list[dict]:
    return sorted(state["ledger"], key=lambda r: r["gameweek"])


def squad_after(state: dict, week: Week) -> Squad:
    """The squad the ledger carries into the next deadline."""
    last = _rows(state)[-1]
    if "state" in last:
        s = last["state"]
        return Squad({int(e): p for e, p in s["paid"].items()}, s["bank"], s["ft"], {c: list(g) for c, g in s["chips_played"].items()})
    return adopt(state, week)


def adopt(state: dict, week: Week) -> Squad:
    """Rebuild prices paid, bank and free transfers from the original model's rows, which kept
    only who was in the squad. Same rules as FPL: bought at that week's price, sold at half the profit."""
    ids = {player_uid(n): int(e) for e, n in week.info.full_name.items()}
    price = week.current.players.set_index(["element", "gw"]).price
    price = price[~price.index.duplicated()].to_dict()

    def at(element: int, gw: int) -> float:
        for g in [*range(gw, 0, -1), *range(gw + 1, rules.LAST_GW + 1)]:
            if (element, g) in price:
                return round(float(price[(element, g)]), 1)
        return float(week.info.price[element])

    season, rows = week.season, _rows(state)
    paid = {ids[u]: at(ids[u], 1) for u in rows[0]["squad_uids"]}
    bank, ft = 100.0 - sum(paid.values()), 1
    played: dict[str, list[int]] = {}
    short = {v: k for k, v in rules.CHIP_NAMES.items()}
    for row in rows[1:]:
        gw, chip = row["gameweek"], short.get(row["action"])
        if chip:
            played.setdefault(chip, []).append(gw)
        # a Free Hit row lists the one-week team, so without a carry-forward list the squad didn't change
        listed = row.get("carryforward_squad_uids") or (None if chip == "fh" else row["squad_uids"])
        carried = set(paid) if listed is None else {ids[u] for u in listed}
        out, new = set(paid) - carried, carried - set(paid)
        for e in out:
            bank += rules.selling_price(at(e, gw), paid.pop(e))
        for e in new:
            paid[e] = at(e, gw)
            bank -= paid[e]
        ft = rules.next_free_transfers(season, ft, len(new), chip=chip if chip in ("wc", "fh") else None)
    # the original model budgeted at buying prices, so it can come out a few tenths over: that debt is written off
    return Squad(paid, round(max(bank, 0.0), 1), ft, played)


def decide_next(state: dict, writer: Writer) -> tuple[dict, manager.Decision]:
    """Write (or rewrite) the coming gameweek's row."""
    week, gw = writer.week, writer.week.gw
    standing = next((_advice(r) for r in state["ledger"] if r["gameweek"] == gw and r.get("engine") == ENGINE), None)
    state["ledger"] = [r for r in state["ledger"] if r["gameweek"] < gw]
    last = _rows(state)[-1]
    for missed in range(last["gameweek"] + 1, gw):
        state["ledger"].append(_stood_still(state, writer, missed))
    squad = squad_after(state, week)
    board = writer.board.with_missing({e: (p, 3, "?") for e, p in squad.paid.items()})
    d = manager.decide(board, squad, writer.cfg, standing=standing)
    pairs = writer.pairs(d)
    uid = writer.uid
    row = {
        "gameweek": gw, "entry_label": LABEL, "engine": ENGINE, "simulated": False, "decided_at": timestamp(),
        "deadline": week.deadline.isoformat(), "action": rules.CHIP_NAMES[d.chip] if d.chip else ("transfer" if d.buy else "hold"),
        "action_detail": writer.label(d)[1], "projected_points": round(d.expected, 2), "band_low": writer.band(d)[0],
        "band_high": writer.band(d)[1], "hit_cost": rules.HIT * d.hits,
        "transfers": [{"out_uid": uid[o], "in_uid": uid[i], "out_id": o, "in_id": i} for o, i in pairs],
        "squad_uids": [uid[e] for e in d.fielded], "squad_ids": d.fielded, "xi_uids": [uid[e] for e in d.xi], "xi_ids": d.xi,
        "bench_ids": d.bench, "bench_order": {uid[e]: n for n, e in enumerate((x for x in d.bench if week.info.posn[x] != 0), 1)},
        "captain_uid": uid[d.captain], "captain_id": d.captain, "vice_captain_uid": uid[d.vice], "vice_id": d.vice,
        "chips_used": sorted(rules.CHIP_NAMES[c] for c in d.after.chips_played), "chip_plan": {str(g): rules.CHIP_NAMES[c] for g, c in d.chip_plan.items()},
        "carryforward_squad_uids": [uid[e] for e in d.after.paid], "realized_points": None, "realized_final": False,
        "scoring_version": SCORING_VERSION, "state": _dump(d.after),
    }
    state["ledger"].append(row)
    state["current_gameweek"] = gw
    for c, gws in d.after.chips_played.items():
        for g in gws:
            key = "chips_used_set1" if g <= rules.HALF else "chips_used_set2"
            state[key] = sorted({*state.get(key, []), rules.CHIP_NAMES[c]})
    return row, d


def _advice(row: dict) -> manager.Advice:
    short = {name: c for c, name in rules.CHIP_NAMES.items()}
    return manager.Advice(tuple(t["out_id"] for t in row["transfers"]), tuple(t["in_id"] for t in row["transfers"]),
                          {int(g): short[c] for g, c in row["chip_plan"].items()})


def _stood_still(state: dict, writer: Writer, gw: int) -> dict:
    """The row for a deadline no run reached: last week's team again, as FPL itself would play it."""
    last, squad, uid = _rows(state)[-1], squad_after(state, writer.week), writer.uid
    ids = {u: e for e, u in uid.items()}
    # what the last row carried forward, which after a one-week chip isn't what it fielded
    xi = [ids[u] for u in last.get("carryforward_xi_uids") or last["xi_uids"] if ids.get(u) in squad.paid]
    captain = ids.get(last.get("carryforward_captain_uid") or last["captain_uid"])
    vice = ids.get(last.get("carryforward_vice_captain_uid") or last.get("vice_captain_uid") or "")
    if len(xi) == 11 and captain in xi:
        if vice not in xi or vice == captain:       # the original model's first rows had none
            vice = max((e for e in xi if e != captain), key=writer.points)
    else:
        board = writer.board.with_missing({e: (p, 3, "?") for e, p in squad.paid.items()})
        rows, first, second, _ = planner.lineup(board.ep[:, 0], board.posn, board.rows(list(squad.paid)))
        xi, captain, vice = [int(board.ids[r]) for r in rows], int(board.ids[first]), int(board.ids[second])
    bench = sorted((e for e in squad.paid if e not in xi), key=lambda e: (writer.info.posn[e] != 0, -writer.points(e)))
    squad.ft = rules.next_free_transfers(writer.week.season, squad.ft, 0)
    return {
        "gameweek": gw, "entry_label": LABEL, "engine": ENGINE, "simulated": True, "action": "hold",
        "action_detail": "no run before this deadline, so the team stood still", "projected_points": None, "hit_cost": 0.0, "transfers": [],
        "squad_uids": [uid[e] for e in squad.paid], "squad_ids": list(squad.paid), "xi_uids": [uid[e] for e in xi], "xi_ids": xi, "bench_ids": bench,
        "captain_uid": uid[captain], "captain_id": captain, "vice_captain_uid": uid[vice], "vice_id": vice,
        "carryforward_squad_uids": [uid[e] for e in squad.paid], "realized_points": None, "realized_final": False,
        "scoring_version": SCORING_VERSION, "state": _dump(squad),
    }


def _dump(s: Squad) -> dict:
    return {"paid": {str(e): p for e, p in s.paid.items()}, "bank": s.bank, "ft": s.ft, "chips_played": s.chips_played}


def settle(state: dict, current: history.Current) -> int:
    """Score rows from real results. A row locks once FPL has finished the gameweek."""
    changed = 0
    posn = {e["id"]: e["element_type"] - 1 for e in current.bootstrap["elements"]}
    by_uid = {player_uid(f"{e['first_name']} {e['second_name']}"): e["id"] for e in current.bootstrap["elements"]}
    for row in state["ledger"]:
        if row.get("realized_final"):
            continue
        if "xi_ids" not in row and not _add_ids(row, by_uid):
            continue
        gw = row["gameweek"]
        got = current.players[current.players.gw == gw].groupby("element")[["total_points", "minutes"]].sum()
        if got.empty:
            continue
        ids = np.array([*row["xi_ids"], *row["bench_ids"]])
        points, minutes = (got[c].reindex(ids).fillna(0).to_numpy(float) for c in ("total_points", "minutes"))
        spot = {int(e): i for i, e in enumerate(ids)}
        chip = {v: k for k, v in rules.CHIP_NAMES.items()}.get(row["action"])
        total, _, _ = planner.score(list(range(11)), spot[row["captain_id"]], spot[row["vice_id"]], list(range(11, len(ids))),
                                    np.array([posn[int(e)] for e in ids]), points, minutes, chip)
        row["realized_points"], row["realized_final"] = round(total, 1), bool(current.events[gw]["finished"])
        changed += 1
    return changed


def _add_ids(row: dict, by_uid: dict[str, int]) -> bool:
    """Give a row the original model wrote, which only has name-based ids, the FPL ids scoring needs."""
    order = row.get("bench_order") or {}
    bench = sorted((u for u in row["squad_uids"] if u not in row["xi_uids"]), key=lambda u: order.get(u, 0))
    captain, vice = row["captain_uid"], row.get("vice_captain_uid") or row["captain_uid"]
    if not {*row["xi_uids"], *bench, captain, vice} <= set(by_uid):
        return False
    row |= {"xi_ids": [by_uid[u] for u in row["xi_uids"]], "bench_ids": [by_uid[u] for u in bench],
            "captain_id": by_uid[captain], "vice_id": by_uid[vice]}
    return True


def summary(state: dict, writer: Writer) -> dict:
    """app_model_team.json."""
    week = writer.week
    events, rows = week.current.events, _rows(state)
    average = {g: e["average_entry_score"] for g, e in events.items() if e["finished"]}
    named = {u: writer.name[e] for e, u in writer.uid.items()}      # the original model logged internal ids
    weeks: list[dict] = []
    by_engine: dict[str, dict] = {}
    total = field = 0.0
    for r in rows:
        gw, points, hit = r["gameweek"], r.get("realized_points"), float(r.get("hit_cost") or 0)
        net = 0.0 if points is None else points - hit
        final = points is not None and gw in average
        if final:
            total, field = total + net, field + average[gw]
            part = by_engine.setdefault(r.get("engine", FIRST_MODEL), {"gameweeks": 0, "points": 0.0, "field_average": 0.0})
            part["gameweeks"] += 1
            part["points"] += net
            part["field_average"] += average[gw]
        weeks.append({
            "gameweek": gw, "simulated": bool(r.get("simulated")), "engine": r.get("engine", FIRST_MODEL), "action": r["action"],
            "action_detail": _UID.sub(lambda m: named.get(m[0], m[0]), r.get("action_detail", "")), "projected_points": r.get("projected_points"), "realized_points": points,
            "hit_cost": hit, "provisional": points is not None and not final, "field_average": average.get(gw),
            "delta_vs_field": round(net - average[gw], 1) if final else None, "cumulative_points": round(total, 1) if final else None,
            "cumulative_vs_field": round(total - field, 1) if final else None,
        })
    for part in by_engine.values():
        part["vs_field"] = round(part["points"] - part["field_average"], 1)
        part["vs_field_per_gw"] = round(part["vs_field"] / part["gameweeks"], 1)
    last = rows[-1]
    known = {player_uid(n): int(e) for e, n in week.info.full_name.items()}
    squad = [known[u] for u in last["squad_uids"] if u in known]
    return {
        "ready": True, "season": state["season"], "engine": ENGINE, "current_gameweek": max(average, default=0),
        "n_gameweeks_scored": sum(1 for w in weeks if w["cumulative_points"] is not None),
        "n_gameweeks_simulated": sum(1 for r in rows if r.get("simulated")), "total_realized_points": round(total, 1),
        "total_vs_field": round(total - field, 1), "by_engine": by_engine,
        "chips_used": sorted({*state.get("chips_used_set1", []), *state.get("chips_used_set2", [])}), "weeks": weeks,
        "current_squad": [{"name": writer.name[e], "player_id": e, "in_xi": writer.uid[e] in last["xi_uids"],
                           "is_captain": writer.uid[e] == last["captain_uid"]} for e in squad],
        "next_decision": {"gameweek": last["gameweek"], "action": last["action"], "detail": last.get("action_detail", "")},
        "disclaimer": (
            "Every decision is committed to the repo before its deadline, with no human in the loop, and scored by FPL's own rules "
            "against the overall average. The current engine took this squad over, score included, in December 2026, so the two are "
            "also reported separately."
        ),
        "generated_at": timestamp(),
    }
