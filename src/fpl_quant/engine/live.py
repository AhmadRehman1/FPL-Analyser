"""This week's run: today's projections, and a real manager's squad read from the FPL API."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import features, history, model, news, ratings, rules
from .manager import Board, Squad

MAX_MODEL_AGE_GWS = 2
_RETURN = re.compile(r"(?:Expected back|Suspended until) (\d{1,2} [A-Z][a-z]{2})")


def minutes_to_next_run(now: pd.Timestamp, deadlines: list[pd.Timestamp]) -> int:
    """How long a scheduled run should wait before planning again; 0 = don't wait.

    Nothing starts reliably on time on GitHub, so a run that finds itself close to a deadline stays
    on: hourly, the last one 40 minutes before it. A job can only live for six hours in all.
    """
    left = min((int((d - now).total_seconds() // 60) for d in deadlines if d > now), default=0) - 40
    if not 0 < left <= 330:
        return 0
    first = left % 60
    return left if left < 80 else first + 60 if first < 20 else first


@dataclass
class Week:
    """Everything a decision for the coming deadline needs."""
    season: str
    gw: int
    deadline: pd.Timestamp
    current: history.Current
    projections: pd.DataFrame     # model.predict() rows: one per player and fixture
    info: pd.DataFrame            # element -> name, full_name, pos, posn, team, price, own, status, news, code
    trained: dict
    news: list[dict] = field(default_factory=list)     # what team news did to each player: news.apply()
    without_news: pd.DataFrame | None = None           # the projections before it, when there is any

    def board(self, horizon: int = features.HORIZON, *, without_news: bool = False) -> Board:
        proj = self.without_news if without_news and self.without_news is not None else self.projections
        return Board.from_projections(proj, self.season, self.gw, horizon, self.info)


def player_info(current: history.Current) -> pd.DataFrame:
    teams = {t["id"]: history.TEAM_ALIASES.get(t["name"], t["name"]) for t in current.bootstrap["teams"]}
    rows = [{
        "element": e["id"], "code": e["code"], "name": e["web_name"], "full_name": f"{e['first_name']} {e['second_name']}",
        "posn": e["element_type"] - 1, "pos": rules.POSITIONS[e["element_type"] - 1], "team": teams[e["team"]],
        "price": e["now_cost"] / 10, "own": float(e["selected_by_percent"] or 0) / 100, "status": e["status"],
        "news": e["news"] or "", "flag": history.flag_value(e["status"], e["chance_of_playing_next_round"]),
        "pen": e.get("penalties_order"), "in_event": e["transfers_in_event"], "out_event": e["transfers_out_event"],
        "price_moves": e.get("price_change_projections") or [], "selectable": e.get("can_select", True),
    } for e in current.bootstrap["elements"] if e["element_type"] <= 4]
    return pd.DataFrame(rows).set_index("element")


def live_roster(current: history.Current, info: pd.DataFrame) -> pd.DataFrame:
    """The roster as it stands now, shaped like features.roster_from_history().

    The model learned from transfer counts taken at the deadline. Days earlier only part of the
    week's transfers have happened, so scale them up to a usual week's total.
    """
    r = info.reset_index().set_index("code")[["element", "pos", "team", "price", "own", "in_event", "out_event"]].copy()
    managers = max(current.bootstrap["total_players"], 1)
    r["tin"], r["tout"] = r.pop("in_event") / managers, r.pop("out_event") / managers
    recent = current.players[current.players.gw > current.players.gw.max() - 5] if len(current.players) else current.players
    if len(recent) and r.tin.sum() > 0:
        usual = recent.drop_duplicates(["gw", "element"]).groupby("gw").tin.sum().median()
        r[["tin", "tout"]] *= float(np.clip(usual / r.tin.sum(), 1.0, 4.0))
    return r


def return_date(news: str, today: pd.Timestamp) -> pd.Timestamp | None:
    """The date in 'Expected back 30 Dec' / 'Suspended until 2 Jan', in the season being played."""
    found = _RETURN.search(news or "")
    if not found:
        return None
    for year in (today.year, today.year + 1):
        day = pd.to_datetime(f"{found[1]} {year}", format="%d %b %Y", errors="coerce")
        if pd.notna(day) and day >= today - pd.Timedelta(days=45):
            return day
    return None


def rule_out_until_return(proj: pd.DataFrame, info: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    """Zero every fixture before a player's published return date. The model knows he is out; it
    can't read for how long."""
    proj = proj.copy()
    numbers = ["ep", "p_play", "p_60", *model.COMPONENTS]
    for element, row in info[info.flag <= -100].iterrows():
        mine = proj.element == element
        if row.status in ("u", "n"):                     # left the club, or can't be picked
            proj.loc[mine, numbers] = 0.0
            continue
        back = return_date(row.news, today)
        if back is not None:
            proj.loc[mine & (proj.kick < back), numbers] = 0.0
    return proj


def project(current: history.Current, hist: history.History, fitted: model.Model, *, gw: int | None = None,
            team_news: list[news.Item] | None = None) -> Week:
    """Projections for the next deadline and the seven gameweeks after it."""
    gw = gw or current.next_gw
    if gw is None:
        raise RuntimeError("the season is over: no deadline ahead")
    season = current.season
    players, fixtures, matches = model.with_current(hist, current)
    info = player_info(current)
    roster = live_roster(current, info)
    state = features.player_state(players[players.code.isin(info.code)], fixtures)
    goals = ratings.project(fixtures, matches, season, [gw], features.HORIZON)
    flags = info.reset_index()[["element", "flag", "pen"]].assign(season=season, g0=gw)
    snap = features.snapshot(state, roster, season, gw)
    season_fixtures = fixtures[fixtures.season == season]
    rows = features.assemble(snap, features.fixture_targets(season_fixtures, roster), goals, flags)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    proj = rule_out_until_return(model.predict(fitted, rows), info, now)
    deadline = pd.Timestamp(current.events[gw]["deadline_time"])
    told, applied = news.apply(proj, team_news or [], info)
    return Week(season, gw, deadline, current, told, info, fitted.meta, applied, proj if applied else None)


def fitted_model(current: history.Current, hist: history.History, path: Path, *, seeds: int = model.SEEDS,
                 retrain: bool = False) -> model.Model:
    """The saved model, or a new fit when there is none or it has missed MAX_MODEL_AGE_GWS gameweeks."""
    latest = max(current.finished_gws, default=0)
    if path.exists() and not retrain:
        saved = model.Model.load(path)
        same = saved.meta.get("season") == current.season
        if same and latest - saved.meta.get("trained_to_gw", -99) < MAX_MODEL_AGE_GWS:
            return saved
    fitted, *_ = model.train_from_history(hist, current, seeds=seeds)
    fitted.meta |= {"season": current.season, "trained_to_gw": latest,
                    "trained_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    fitted.save(path)
    return fitted


# ---------------------------------------------------------------- a real manager's squad

def free_transfers(season: str, history_rows: list[dict], chips_played: dict[str, list[int]]) -> int:
    """Free transfers for the next deadline, replayed from the entry's own transfer history."""
    ft = 1
    for i, row in enumerate(sorted(history_rows, key=lambda r: r["event"])):
        if i == 0:              # the first squad is picked, not transferred in
            continue
        gw = row["event"]
        chip = next((c for c in ("wc", "fh") if gw in chips_played.get(c, [])), None)
        ft = rules.next_free_transfers(season, ft, row["event_transfers"], chip=chip)
    return ft


@dataclass
class Entry:
    entry_id: int
    name: str
    squad: Squad
    captain: int | None
    vice: int | None
    current_gw: int


def fetch_entry(entry_id: int, week: Week) -> Entry:
    """The squad a manager takes into the next deadline, with what he paid for each player.

    A Free Hit squad is thrown away at the end of its week, so read the one before it.
    """
    api = f"{history.API}/entry/{entry_id}"
    about, past, moves = (history.get(f"{api}{tail}").json() for tail in ("/", "/history/", "/transfers/"))
    played: dict[str, list[int]] = {}
    for c in past["chips"]:
        if c["name"] in rules.API_CHIPS:
            played.setdefault(rules.API_CHIPS[c["name"]], []).append(c["event"])
    gw = max(r["event"] for r in past["current"])
    source = gw - 1 if gw in played.get("fh", []) and gw > 1 else gw
    picks = history.get(f"{api}/event/{source}/picks/").json()
    owned = [p["element"] for p in picks["picks"]]
    bank = picks["entry_history"]["bank"] / 10
    since_joining = week.current.players[week.current.players.gw >= (about.get("started_event") or 1)]
    opening = since_joining.sort_values("gw").drop_duplicates("element").set_index("element").price
    paid = {}
    for e in owned:
        # transfers made while a Free Hit was active were undone, so they set no price
        buys = [m for m in moves if m["element_in"] == e and m["event"] not in played.get("fh", []) and m["event"] <= gw]
        paid[e] = max(buys, key=lambda m: m["time"])["element_in_cost"] / 10 if buys else float(opening.get(e, week.info.price[e]))
    squad = Squad(paid, bank, free_transfers(week.season, past["current"], played), played)
    captain = next((p["element"] for p in picks["picks"] if p["is_captain"]), None)
    vice = next((p["element"] for p in picks["picks"] if p["is_vice_captain"]), None)
    return Entry(entry_id, about["name"], squad, captain, vice, gw)
