"""The JSON the app reads, built from engine decisions.

File names and field names are the app's existing contract (index.html, planner/). Player names are
FPL's own `web_name`, and moves also carry element ids, so the app can match them to its player list.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import manager, model, planner, rules
from .live import Entry, Week
from .manager import Advice, Board, Decision, Desk, Squad
from .planner import Settings

ENGINE = "engine-v2"
QUICK = Settings(gap=3e-3, time_limit=4.0)      # what-ifs: a rounding error of accuracy for a lot of speed


def outcome(ep: float, q: float) -> float:
    """Percentile `q` (0.05, 0.25, 0.75, 0.95) of what players projected at `ep` went on to score."""
    seen = manager.calibration()["outcome"]
    return round(float(np.interp(ep, seen["ep"], seen[f"p{round(q * 100):02d}"])), 2)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def app_season(season: str) -> str:
    """'2026-27' -> the app's '2026-2027'."""
    return f"{season[:4]}-{season[:2]}{season[5:]}"


def player_uid(full_name: str) -> str:
    """The app's stable name-based id, spelled exactly as the original model spelled it."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", full_name.casefold()) if not unicodedata.combining(c))
    return "player_" + re.sub(r"[^a-z0-9]+", "_", plain).strip("_")


def published_advice(feed: dict | None, gw: int) -> Advice | None:
    """What a real_squad_<id>.json already told its manager to do, if it is about this deadline."""
    if not feed or feed.get("engine") != ENGINE or feed.get("plan_for_gameweek") != gw:
        return None
    short = {name: c for c, name in rules.CHIP_NAMES.items()}
    chips = {c["gameweek"]: short[c["chip"]] for c in feed["chip_plan"]}
    moves = [r for r in feed["transfer_recommendations"] if r["in_plan"]]
    return Advice(tuple(r["player_out_id"] for r in moves), tuple(r["player_in_id"] for r in moves), chips)


class Writer:
    """Turns decisions into feeds for one gameweek's projections."""

    def __init__(self, week: Week, cfg: Settings = Settings()) -> None:
        self.week, self.cfg = week, cfg
        self.board = week.board(cfg.horizon)
        self.info = week.info
        self.name = week.info.name.to_dict()
        self.uid = {e: player_uid(n) for e, n in week.info.full_name.items()}
        self.gws = list(range(week.gw, week.gw + self.board.ep.shape[1]))
        self.ep = pd.DataFrame(self.board.ep, index=self.board.ids, columns=self.gws)
        parts = week.projections.groupby(["element", "gw"])[[*model.COMPONENTS, "ep"]].sum()
        self.parts = parts
        self.p_play = week.projections.groupby(["element", "gw"]).p_play.max()
        self.news: dict[int, list[dict]] = {}
        for n in sorted(week.news, key=lambda n: n["gw"]):
            self.news.setdefault(n["element"], []).append({k: v for k, v in n.items() if k != "element"})
        self.asof = datetime.now(timezone.utc).date().isoformat()
        self.version = f"{ENGINE} (trained to GW{week.trained.get('trained_to_gw', '?')})"

    # ------------------------------------------------------------ small pieces

    def points(self, element: int, gw: int | None = None) -> float:
        return float(self.ep.at[element, gw or self.week.gw])

    def provenance(self) -> dict:
        return {"data_asof": self.asof, "model_version": self.version}

    def squad_rows(self, d: Decision) -> list[dict]:
        order = [*d.xi, *d.bench]
        return [{"player_name": self.name[e], "player_id": e, "club": self.info.team[e], "in_xi": e in d.xi,
                 "is_captain": e == d.captain, "is_vice": e == d.vice} for e in order]

    def breakdown(self, element: int, gw: int) -> dict:
        ep = self.points(element, gw)
        parts = self.parts.loc[(element, gw)] if (element, gw) in self.parts.index else None
        cats = {} if parts is None else {c: round(float(parts[c]), 3) for c in model.COMPONENTS}
        return {
            "player_uid": self.uid[element], "player_id": element, "name": self.name[element],
            "ep": {"categories": cats, "total": round(ep, 2)},
            "risk": {"floor": outcome(ep, 0.05), "q25": outcome(ep, 0.25), "q75": outcome(ep, 0.75), "ceiling": outcome(ep, 0.95)},
        }

    def band(self, d: Decision) -> list[float]:
        """5th-95th percentile of a line-up's points, treating players as independent."""
        var, weights = 0.0, {e: 1.0 for e in (d.fielded if d.chip == "bb" else d.xi)}
        weights[d.captain] = 3.0 if d.chip == "tc" else 2.0
        for e, w in weights.items():
            ep = self.points(e, d.gw)
            var += (w * (outcome(ep, 0.95) - outcome(ep, 0.05)) / 3.29) ** 2
        half = 1.645 * math.sqrt(var)
        return [round(d.expected - half, 1), round(d.expected + half, 1)]

    # ------------------------------------------------------------ projections_latest.json

    def projections(self) -> dict:
        players = []
        for e, row in self.ep.iterrows():
            if e not in self.info.index or not self.info.selectable[e]:
                continue
            players.append({
                "player_uid": self.uid[e], "fpl_element_id": int(e), "name": self.info.full_name[e], "team": self.info.team[e],
                "pos": self.info.pos[e], "now_cost": self.info.price[e],
                "ep_per_gw": [{"gw": gw, "ep": round(float(v), 3), "ci_low": outcome(v, 0.05), "ci_high": outcome(v, 0.95),
                               "p_play": round(float(self.p_play.get((e, gw), 0.0)), 3)} for gw, v in row.items()],
                "provenance": {**self.provenance(), "calibrated_params_fraction": 1.0},
            } | ({"news": self.news[e]} if e in self.news else {}))
        ranked = sorted(players, key=lambda p: -p["ep_per_gw"][0]["ep"])
        ranking = [{
            "rank": i, "player_uid": p["player_uid"], "name": p["name"], "team": p["team"], "ep": p["ep_per_gw"][0]["ep"],
            "ci_low": p["ep_per_gw"][0]["ci_low"], "ci_high": p["ep_per_gw"][0]["ci_high"],
            "vice_captain_reason": "second-highest projected points this gameweek" if i == 2 else None,
        } for i, p in enumerate(ranked, 1)]
        return {"data_asof": self.asof, "model_version": self.version, "generated_at": timestamp(), "gameweeks": self.gws,
                "captain_ranking": ranking, "players": sorted(players, key=lambda p: p["fpl_element_id"])}

    # ------------------------------------------------------------ one manager's plan

    def pairs(self, d: Decision) -> list[tuple[int, int]]:
        """This week's moves as like-for-like swaps (squad quotas make them match by position)."""
        out = []
        for pos in range(4):
            sells = sorted((e for e in d.sell if self.info.posn[e] == pos), key=lambda e: self.ep.loc[e].sum())
            buys = sorted((e for e in d.buy if self.info.posn[e] == pos), key=lambda e: -self.ep.loc[e].sum())
            out += list(zip(sells, buys))
        return out

    def plan(self, entry: Entry, label: str, *, posture: str = "balanced", standing: Advice | None = None) -> dict:
        """real_squad_<id>.json, plus the pieces the other per-manager feeds reuse (under `_`)."""
        board = self.board if posture == "balanced" else upside_board(self.board)
        cfg, squad = self.cfg, entry.squad
        desk = Desk(board, squad, cfg)
        d = manager.decide(board, squad, cfg, standing=standing, desk=desk)
        rebuild = d.chip in ("wc", "fh")
        singles = manager.transfer_options(desk, 5 if posture == "balanced" else 1)
        # judge this week's transfers without the chip, so the two are separate decisions in the app
        no_chip = d if d.chip is None else manager.decide(board, squad, cfg, use_chips=False, desk=desk)
        moves = no_chip if rebuild else d
        chips = {} if rebuild else {g - d.gw: c for g, c in d.chip_plan.items() if c != "wc"}
        hold = desk.solve(chips, transfers_now=0)
        total = moves.value - hold.value if hold else 0.0
        recs = self._recommendations(moves, singles, total, squad)
        gain_now = max(total, 0.0) if moves.buy else (singles[0]["gain"] if singles else 0.0)
        windows = rules.chip_windows(self.week.season)
        first_half = self.week.gw <= rules.HALF
        used = [{"chip": rules.CHIP_NAMES[c], "gameweek": g} for c, gws in squad.chips_played.items() for g in gws]
        unused = [rules.CHIP_NAMES[c] for c, v in d.chip_values.items() if v["expires"] == rules.HALF] if first_half else []
        verdicts = [self._chip(c, d, board, squad, windows) for c in rules.CHIPS]
        current = entry.captain if entry.captain in self.ep.index else None
        deadline = {"unused_set1_chips": unused, "gameweeks_until_gw19": max(rules.HALF - self.week.gw, 0),
                    "urgent": bool(unused) and rules.HALF - self.week.gw <= 3, "forfeited_now": False}
        return {
            "entry_id": entry.entry_id, "label": label, "engine": ENGINE, "target_season": app_season(self.week.season),
            "current_gameweek": entry.current_gw, "plan_for_gameweek": self.week.gw, "generated_at": timestamp(),
            "risk_posture": POSTURES[posture],
            "manager_state": {
                "free_transfers_available": squad.ft, "bank": squad.bank, "chips_played": sorted(used, key=lambda u: u["gameweek"]),
                "chips_used_set1": [rules.CHIP_NAMES[c] for c, gws in squad.chips_played.items() for g in gws if g <= rules.HALF],
                "chips_used_set2": [rules.CHIP_NAMES[c] for c, gws in squad.chips_played.items() for g in gws if g > rules.HALF],
            },
            "transfer_recommendations": recs,
            "hold_vs_transfer_now": {"recommended_action": "transfer_now" if moves.buy else "hold",
                                     "transfer_now_value": round(gain_now, 2), "hold_value": 0.0},
            "chip_evaluations": verdicts,
            "chip_plan": [{"gameweek": g, "chip": rules.CHIP_NAMES[c]} for g, c in d.chip_plan.items()],
            "captain_recommendation": self._captain(d, current),
            "lineup": {"squad": self.squad_rows(d), "expected_points": round(d.expected, 1), "band": self.band(d)},
            **self.team_news(d, squad, posture),
            "explain": {
                "target_season": app_season(self.week.season), "target_gameweek": self.week.gw,
                "chips": {c["chip_type"]: {"recommended": c["recommended"], "score_or_gain": c["score"],
                                           "gw19_urgent": c["chip_type"] in unused and deadline["urgent"], "detail": c.pop("_detail")} for c in verdicts},
                "gw19_deadline": deadline,
                "transfer_breakdowns": [{"rank": r["rank"], "gameweek": self.week.gw,
                                         "player_in": self.breakdown(r["player_in_id"], self.week.gw),
                                         "player_out": self.breakdown(r["player_out_id"], self.week.gw)} for r in recs],
                "captain_breakdown": {"gameweek": self.week.gw, "recommended": self.breakdown(d.captain, self.week.gw),
                                      "current": self.breakdown(current, self.week.gw) if current else None},
            },
            "_": {"decision": d, "recs": recs, "gain": gain_now, "singles": singles},
        }

    def team_news(self, d: Decision, squad: Squad, posture: str = "balanced") -> dict:
        """The news on anyone this call involves, and the call as it would be without it. Nothing when there is none."""
        if not self.week.news:
            return {}
        board = self.week.board(self.cfg.horizon, without_news=True)
        other = manager.decide(board if posture == "balanced" else upside_board(board), squad, self.cfg)

        def role(call: Decision, e: int) -> int:
            return (e in call.after.paid or e in call.fielded) + (e in call.xi) + (e == call.captain)

        # plans worth almost the same trade places for no reason, so the news only gets the credit when
        # someone it marked down is used less, or someone it marked up is used more
        turned = {n["element"] for n in self.week.news
                  if (n["ep"] - n["ep_before"]) * (role(d, n["element"]) - role(other, n["element"])) > 0}
        changed = bool(turned)
        without = []
        if changed:
            mine = set(self.pairs(d))
            if other.chip != d.chip:
                without.append(self.label(other)[1])
            else:
                without += [f"{self.name[o]} → {self.name[i]}" for o, i in self.pairs(other) if (o, i) not in mine]
            if other.captain != d.captain:
                without.append(f"captain {self.name[other.captain]}")
            if not without:
                without = [f"start {self.name[e]}" for e in other.xi if e not in d.xi] or [self.label(other)[1]]
        involved = {*squad.paid, *d.fielded, *d.buy, *((*other.fielded, *other.buy) if changed else ())}
        players = [{"player_id": e, "player_name": self.name[e], "club": self.info.team[e], "changed_call": e in turned, **n}
                   for e, rows in self.news.items() if e in involved for n in rows]
        players.sort(key=lambda n: (n["gw"], -abs(n["ep"] - n["ep_before"])))
        return {"team_news": {"changed_call": changed, "without": ", ".join(without) or None, "players": players}} if players else {}

    def _recommendations(self, moves: Decision, singles: list[dict], total: float, squad: Squad) -> list[dict]:
        """The plan's own moves first (they are made together), then the best alternatives."""
        fade = self.cfg.decay ** np.arange(len(self.gws))
        pairs = self.pairs(moves)
        raw = [max(float((self.ep.loc[i] - self.ep.loc[o]) @ fade), 0.05) for o, i in pairs]
        paid = max(0, len(pairs) - squad.ft)                       # the last `paid` moves cost a hit each
        gross = max(total, 0.0) + rules.HIT * paid
        rows = sorted(((o, i, gross * r / sum(raw)) for (o, i), r in zip(pairs, raw)), key=lambda x: -x[2])
        out = [{"out": o, "in": i, "gain": g, "cost": rules.HIT if n >= len(rows) - paid else 0.0, "in_plan": True}
               for n, (o, i, g) in enumerate(rows)]
        bought = {i for _, i in pairs}
        out += [{"out": s["out"], "in": s["in"], "gain": s["gain"], "cost": rules.HIT * s["hits"], "in_plan": False}
                for s in singles if s["in"] not in bought and s["gain"] > 0]
        return [{
            "rank": n, "player_out": self.name[r["out"]], "player_in": self.name[r["in"]], "player_out_id": r["out"],
            "player_in_id": r["in"], "player_out_club": self.info.team[r["out"]], "player_in_club": self.info.team[r["in"]],
            "gain": round(r["gain"], 2), "cost": r["cost"], "net": round(r["gain"] - r["cost"] * r["in_plan"], 2), "in_plan": r["in_plan"],
        } for n, r in enumerate(out[:max(5, len(pairs))], 1)]

    def _captain(self, d: Decision, current: int | None) -> dict:
        best, now = self.points(d.captain), self.points(current) if current else None
        return {
            "recommended_uid": self.uid[d.captain], "recommended_id": d.captain, "recommended_name": self.name[d.captain],
            "recommended_expected_points": round(best, 2), "vice_name": self.name[d.vice], "vice_id": d.vice,
            "current_uid": self.uid[current] if current else None, "current_name": self.name[current] if current else None,
            "current_expected_points": None if now is None else round(now, 2), "matches_current": d.captain == current,
            "potential_gain": 0.0 if now is None else round(max(best - now, 0.0), 2),
        }

    def _chip(self, chip: str, d: Decision, board: Board, squad: Squad, windows: dict) -> dict:
        name, v = rules.CHIP_NAMES[chip], d.chip_values.get(chip)
        out = {"chip_type": name, "recommended": d.chip == chip, "score": None, "preview_squad": None}
        if v is None:
            used = max(squad.chips_played.get(chip, [0]))
            later = [w for w in windows[chip] if w[0] > self.week.gw]
            when = f"Played in GW{used}" if used else "Not available this week"
            note = f"{when}{f', back from GW{later[0][0]}' if later else ''}."
            return out | {"timing": {"available": False}, "played_gameweek": used or None, "detail_timing": note, "_detail": {"note": note}}
        by_week = {self.week.gw + t: round(x, 2) for t, x in enumerate(v["by_week"])}
        planned = next((g for g, c in d.chip_plan.items() if c == chip), None)
        best = planned or max(by_week, key=lambda g: by_week[g])
        if d.chip == chip:
            note = f"Best played now: worth about {v['now']:.1f} points this week."
        elif planned:
            note = f"Planned for GW{planned}. It has to be used by GW{v['expires']}."
        elif v["expires"] <= self.week.gw:      # nothing to hold it for, but it can still cost more than it brings
            why = ("another chip is worth more, and only one can be played" if d.chip else
                   "putting off your transfers to play it costs about as much" if chip == "fh" else "that isn't enough to play it")
            note = f"Worth about {v['now']:.1f} points this week, but {why}. It can't be used after GW{v['expires']}."
        else:
            note = f"Worth about {v['now']:.1f} points now. Holding it is worth more ({v['later']:.1f}), and it lasts until GW{v['expires']}."
        if chip in ("wc", "fh"):
            preview = d if d.chip == chip else manager.decide(board, squad, QUICK, force_chip=chip)
            out["preview_squad"] = self.squad_rows(preview)
        return out | {
            "score": round(v["now"], 2), "timing": {
                "available": True, "best_gameweek": best, "best_projected_points": by_week.get(best), "is_best_week_now": d.chip == chip,
                "delta_vs_now": round(by_week.get(best, v["now"]) - v["now"], 2), "stable_across_bundles": True},
            "played_gameweek": None, "detail_timing": note,
            "_detail": {"value_now": round(v["now"], 2), "value_of_waiting": round(v["later"], 2),
                        "expires_after_gameweek": v["expires"], "value_by_gameweek": by_week},
        }

    # ------------------------------------------------------------ decision_<id>_latest.json

    def decision(self, plan: dict, entry: Entry) -> dict:
        d: Decision = plan["_"]["decision"]
        planned = [r for r in plan["transfer_recommendations"] if r["in_plan"]]
        swaps = [{"out_player_uid": self.uid[r["player_out_id"]], "in_player_uid": self.uid[r["player_in_id"]],
                  "out_name": r["player_out"], "in_name": r["player_in"], "delta_ep": r["net"],
                  "reason": self._why(r, self._pays_for(r, planned, entry.squad))} for r in planned]
        action, display = self.label(d)
        lift = d.chip_values[d.chip]["now"] if d.chip else sum(s["delta_ep"] for s in swaps)
        alternatives = [r for r in plan["transfer_recommendations"] if not r["in_plan"]]
        close = alternatives[0] if alternatives and swaps and len(swaps) == 1 and alternatives[0]["net"] > 0.8 * swaps[0]["delta_ep"] else None
        return {
            "entry_id": entry.entry_id, "gw": self.week.gw, "data_asof": self.asof, "action": action, "action_display": display,
            "ep_lift": round(lift, 2), "swaps": swaps, "downside_ci": self.band(d),
            "sensitivity": self._sensitivity(d, entry), "price_hint": self._price_hint(d),
            "runner_up": None if close is None else {"action": f"transfer_in:{close['player_out']}->{close['player_in']}",
                                                     "action_display": f"{close['player_out']} → {close['player_in']}", "ep_lift": close["net"]},
            "track_record": {"optimal_in_n_of_71": None, "pattern": action.split(":")[0], "sample_size": 0},
            "provenance": self.provenance(),
        }

    def label(self, d: Decision) -> tuple[str, str]:
        moves = ", ".join(f"{self.name[o]} → {self.name[i]}" for o, i in self.pairs(d))
        if d.chip:
            title = rules.CHIP_NAMES[d.chip].replace("_", " ").title()
            return rules.CHIP_NAMES[d.chip], title if d.chip in ("wc", "fh") or not moves else f"{title} + {moves}"
        if not d.buy:
            return "hold", "Hold: save the free transfer"
        first = self.pairs(d)[0]
        return f"transfer_in:{self.uid[first[0]]}->{self.uid[first[1]]}", moves

    def _pays_for(self, rec: dict, planned: list[dict], squad: Squad) -> list[str]:
        """The players this week's other moves couldn't afford without the money this one frees."""
        spare = [rules.selling_price(self.info.price[r["player_out_id"]], squad.paid[r["player_out_id"]]) - self.info.price[r["player_in_id"]]
                 for r in planned]
        freed = spare[planned.index(rec)]
        if freed <= 0 or squad.bank + sum(spare) - freed > -0.01:
            return []
        return [r["player_in"] for s, r in sorted(zip(spare, planned), key=lambda x: x[0]) if s < 0]

    def _why(self, rec: dict, pays_for: list[str] | None = None) -> str:
        """What drives a move, in a plain sentence or two."""
        out, new = rec["player_out_id"], rec["player_in_id"]
        news, weeks = self.info.news[out], min(5, len(self.gws))
        a, b = float(self.ep.loc[new].iloc[:weeks].sum()), float(self.ep.loc[out].iloc[:weeks].sum())
        lead = f"{self.name[out]} is flagged ({news[0].lower() + news[1:]}). " if self.info.flag[out] < 0 and news else ""
        heard = next((n for n in self.news.get(out, []) if n["gw"] == self.week.gw), None)
        if heard and heard["start_chance"] < 50 and not lead:
            lead = f"Team news has {self.name[out]} at {heard['start_chance']:g}% to start. "
        freed = self.info.price[out] - self.info.price[new]
        if pays_for:
            lead += f"Frees £{freed:.1f}m to pay for {' and '.join(pays_for)}. "
        elif not lead and freed >= 0.5 and a - b < 2:
            lead = f"Frees £{freed:.1f}m for the rest of the plan. "
        return f"{lead}Projected {a:.1f} points over the next {weeks} gameweeks against {b:.1f}"

    def _sensitivity(self, d: Decision, entry: Entry) -> list[dict]:
        """If a key player were ruled out before the deadline, what would change?"""
        out = []
        for e in dict.fromkeys([d.captain, *d.buy[:1]]):
            ep = self.board.ep.copy()
            ep[self.board.rows([e])[0], 0] = 0.0
            other = manager.decide(replace(self.board, ep=ep), entry.squad, QUICK, standing=d.advice)
            was, now = self.label(d)[1], self.label(other)[1]
            if other.captain != d.captain and e == d.captain:
                now = f"captain {self.name[other.captain]}" + ("" if now == was else f"; {now}")
            if now != was:
                out.append({"if_condition": f"{self.uid[e]} ruled out", "if_condition_display": f"{self.name[e]} ruled out",
                            "then_action": now, "then_action_display": now, "delta_ep": round(other.expected - d.expected, 1)})
        return out

    def _price_hint(self, d: Decision) -> dict | None:
        """FPL's own projection of tonight's price changes, for the players being bought."""
        for e in d.buy:
            tonight = [m for m in self.info.price_moves[e] if m.get("offset") == 0]
            if tonight and float(tonight[0].get("projected_percent") or 0) >= 100:
                return {"player_uid": self.uid[e], "player_name": self.name[e], "direction": "rise", "delta_pence": 1,
                        "confidence": 0.8, "estimated_date": self.asof}
        return None

    # ------------------------------------------------------------ squad_grade_ / scenarios_ / forward plan

    def grade(self, entry: Entry, plan: dict, weeks: int = 5) -> dict:
        """The squad as it is, against the best squad the same money could buy, over the next `weeks`."""
        ep, posn = self.board.ep, self.board.posn
        weeks = min(weeks, ep.shape[1])

        def scored(rows: np.ndarray) -> float:
            total = 0.0
            for t in range(weeks):
                xi, captain, _, _ = planner.lineup(ep[:, t], posn, rows)
                total += float(ep[xi, t].sum() + ep[captain, t])
            return total

        mine = self.board.rows(list(entry.squad.paid))
        desk = Desk(self.board, entry.squad, self.cfg)
        fresh = planner.Problem(ep[:, :weeks], self.board.price, posn, self.board.team, budget=desk.budget)
        k = planner.shortlist(fresh, ep[:, :weeks].sum(axis=1))
        ideal = planner.solve(fresh.subset(k), replace(QUICK, decay=1.0, ft_value=0.0, bench=(0.02, 0.05, 0.02, 0.01)))
        own = scored(mine)
        optimal = own if ideal is None else max(scored(k[ideal.squad]), own)
        gap = (optimal - own) / weeks
        letter = "A" if gap <= 4 else "B" if gap <= 7 else "C" if gap <= 11 else "D"
        return {
            "entry_id": entry.entry_id, "gw": self.week.gw, "data_asof": self.asof, "grade": letter, "weeks": weeks,
            "points_gap": round(optimal - own, 1), "user_squad_ep": round(own, 1), "optimal_ep": round(optimal, 1),
            "top_swaps": [{"out_name": r["player_out"], "in_name": r["player_in"], "out_player_uid": self.uid[r["player_out_id"]],
                           "in_player_uid": self.uid[r["player_in_id"]], "delta_ep": r["gain"], "reason": self._why(r)}
                          for r in plan["transfer_recommendations"][:3]],
            "provenance": self.provenance(),
        }

    def scenarios(self, entry: Entry, plan: dict) -> dict:
        """What each bench player would add if started, and what losing an armband would cost."""
        d: Decision = plan["_"]["decision"]
        base = self._xi_points(d.xi, d.captain)
        bench = []
        for e in d.bench:
            options = [x for x in d.xi if x != d.captain and self._legal([y for y in d.xi if y != x] + [e])]
            drop = min(options, key=self.points, default=None)
            if drop is not None:
                bench.append({"player_uid": self.uid[e], "player_name": self.name[e], "flipped": False,
                              "delta_ep": round(self.points(e) - self.points(drop), 2), "perturbed_action": f"bench {self.name[drop]}"})
        armband = []
        for role, e in (("captain", d.captain), ("vice_captain", d.vice)):
            left = [x for x in d.fielded if x != e]
            xi, captain, _, _ = planner.lineup(self.board.ep[:, 0], self.board.posn, self.board.rows(left)) if len(left) == 14 else ([], 0, 0, [])
            after = self._xi_points([int(self.board.ids[j]) for j in xi], int(self.board.ids[captain]))
            armband.append({"player_uid": self.uid[e], "player_name": self.name[e], "role": role, "flipped": False,
                            "delta_ep": round(after - base, 2), "perturbed_action": f"captain {self.name[int(self.board.ids[captain])]}"})
        return {"entry_id": entry.entry_id, "gw": self.week.gw, "data_asof": self.asof, "bench_what_ifs": bench, "armband_what_ifs": armband}

    def fixture_swing(self, entry: Entry, label: str, plan: dict) -> dict:
        """One account of chip_timing_roadmap.json: how kind each coming gameweek is to the squad's
        clubs. Negative = easier."""
        p = self.week.projections.drop_duplicates(["team", "gw", "fixture"])
        club = p.assign(hard=np.log(p.lg / p.lf) / 2).groupby(["team", "gw"]).agg(hard=("hard", "mean"), games=("fixture", "nunique"))
        clubs = sorted({self.info.team[e] for e in entry.squad.paid})
        weekly = []
        for gw in self.gws:
            # a second match is worth about what an easy one is; a blank is worse than any fixture
            hard = [club.hard[(c, gw)] - 0.5 * (club.games[(c, gw)] - 1) if (c, gw) in club.index else 1.0 for c in clubs]
            weekly.append({"gameweek": gw, "avg_squad_swing": round(float(np.mean(hard)), 3), "n_teams_with_data": len(clubs)})
        chips = {c["chip_type"]: c for c in plan["chip_evaluations"]}

        def check(name: str) -> dict | None:
            return None if chips[name]["score"] is None else {"gain": chips[name]["score"], "recommended": chips[name]["recommended"]}

        hardest = max(weekly, key=lambda w: w["avg_squad_swing"])
        return {
            "entry_id": entry.entry_id, "label": label, "squad_clubs": clubs, "weekly_swing": weekly,
            "best_bench_boost_triple_captain_window": min(weekly, key=lambda w: w["avg_squad_swing"]),
            "toughest_window_wildcard_candidate": hardest | {"real_wildcard_check": check("wildcard")},
            "free_hit_candidate_window": hardest | {"gameweek": chips["free_hit"]["timing"].get("best_gameweek") or hardest["gameweek"],
                                                    "real_free_hit_check": check("free_hit")},
        }

    def roadmap(self, accounts: list[dict]) -> dict:
        """chip_timing_roadmap.json."""
        return {"target_season": app_season(self.week.season), "first_half_gameweeks": [self.gws[0], self.gws[-1]],
                "n_matches_played_this_season": int(self.week.current.fixtures.finished.sum()), "reliability_note": "",
                "accounts": accounts, "generated_at": timestamp()}

    def outcome_table(self) -> list[dict]:
        """What players projected at each level actually scored, for the track record page."""
        return manager.calibration()["reliability"]

    def _xi_points(self, xi: list[int], captain: int) -> float:
        return sum(self.points(e) for e in xi) + self.points(captain)

    def _legal(self, xi: list[int]) -> bool:
        shape = [sum(self.info.posn[e] == p for e in xi) for p in range(4)]
        return len(xi) == 11 and all(lo <= n <= hi for lo, n, hi in zip(rules.XI_MIN, shape, rules.XI_MAX))

    def forward(self, key: str, label: str, first: Decision, entry_id: int | None, current_gw: int, weeks: int = 6) -> dict:
        """This week's decision, then the plan rolled forward week by week on today's projections."""
        steps = manager.walk(self.board, first, weeks, QUICK)
        rows = []
        for d in steps:
            pairs = self.pairs(d)
            moves = [{"out": self.name[o], "in": self.name[i], "net": round(float((self.ep.loc[i] - self.ep.loc[o]).loc[d.gw:].sum()), 1)}
                     for o, i in pairs]
            text = ", ".join(f"{m['out']} → {m['in']}" for m in moves)
            chip = rules.CHIP_NAMES[d.chip] if d.chip else None
            title = {"wildcard": "Rebuild the squad", "free_hit": "One-week team"}.get(chip or "", text or "Hold: save the transfer")
            rows.append({
                "gameweek": d.gw, "action": chip or ("transfer" if moves else "hold"), "summary": title, "transfers": moves, "chip": chip,
                "hit_cost": rules.HIT * d.hits, "captain": self.name[d.captain], "projected_points": round(d.expected, 1), "band": self.band(d),
                "wildcard_gain": None if "wc" not in d.chip_values else round(d.chip_values["wc"]["now"], 1),
                "wildcard_recommended": d.chip == "wc", "squad": self.squad_rows(d),
            })
        wild = next((r for r in rows if r["chip"] == "wildcard"), None)
        free = next((r for r in rows if r["chip"] == "free_hit"), None)
        return {
            "entity_key": key, "entry_id": entry_id, "label": label, "target_season": app_season(self.week.season),
            "base_gameweek": current_gw, "start_gameweek": rows[0]["gameweek"], "end_gameweek": rows[-1]["gameweek"],
            "total_projected_points": round(sum(r["projected_points"] for r in rows), 1),
            "band": [round(sum(r["band"][0] for r in rows), 1), round(sum(r["band"][1] for r in rows), 1)],
            "chips_planned": [{"chip": r["chip"], "gameweek": r["gameweek"]} for r in rows if r["chip"]],
            "wildcard": wild and {"gameweek": wild["gameweek"], "projected_gain": wild["wildcard_gain"], "captain": wild["captain"], "squad": wild["squad"]},
            "wildcard_held_until": None, "free_hit": free and {"gameweek": free["gameweek"], "captain": free["captain"], "squad": free["squad"]},
            "weeks": rows, "generated_at": timestamp(), "current_event": current_gw,
        }


POSTURES = {
    "balanced": {"posture": "balanced", "label": "Balanced", "blurb": "Plays for the most expected points."},
    "attack": {"posture": "attack", "label": "Attack rank",
               "blurb": "Leans towards players with a bigger ceiling, for climbing a mini-league. Costs a little on average."},
}
UPSIDE = 0.08


def upside_board(board: Board) -> Board:
    """Expected points plus a share of each player's upside, for a manager who needs to catch up."""
    seen = manager.calibration()["outcome"]
    ceiling = np.interp(board.ep, seen["ep"], seen["p95"])
    # defenders' scores are capped by the clean sheet; attackers' aren't
    reach = np.where(board.posn >= 2, 1.0, 0.6)[:, None]
    return replace(board, ep=board.ep + UPSIDE * reach * np.maximum(ceiling - board.ep, 0) * (board.ep > 1.5))


def public(feed: dict) -> dict:
    """A feed without its private `_` working values."""
    return {k: v for k, v in feed.items() if k != "_"}
