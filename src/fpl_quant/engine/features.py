"""What was knowable about each player at a gameweek's deadline.

Three steps, shared by training, the backtest and the live run:
    player_state()  a running summary of every player after each match he was registered for
    snapshot()      that summary as it stood at one deadline, plus price, ownership and transfers
    assemble()      the snapshot joined to each upcoming fixture

A row is (deadline g0, player, fixture in gameweek g0 + h).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import rules

HALF_LIVES = (2.5, 8.0, 25.0)                        # matches: current form, the season so far, who he is
PRIOR_MINUTES = {2.5: 120.0, 8.0: 250.0, 25.0: 400.0}  # shrinks per-90 rates built on few minutes
HORIZON = 8

# Expected goals/assists per point of FPL's threat/creativity, for seasons before the xG feed
XG_PER_THREAT = {"GKP": 0.00654, "DEF": 0.00764, "MID": 0.00928, "FWD": 0.01207}
XA_PER_CREATIVITY = {"GKP": 0.00453, "DEF": 0.00567, "MID": 0.00579, "FWD": 0.00508}

_SUMS = ["one", "app", "m60", "minutes", "xg", "xa", "goals_scored", "assists", "bps", "bonus", "y", "influence",
         "creativity", "threat", "saves", "yellow_cards", "goals_conceded", "dcm", "dcv", "dch", "lam", "lamc", "xgr"]
_RATES = ["xg", "xa", "goals_scored", "assists", "bps", "bonus", "y", "influence", "creativity", "threat", "saves",
          "yellow_cards", "xgr"]
_CARRIED = ["last_kick", "last_team", "last_season", "last_price"]
OUTCOMES = ["minutes", "total_points", "y", "dc_hit", "goals_scored", "assists", "clean_sheets", "bonus"]
KEYS = ["season", "g0", "gw", "h", "code", "element", "pos", "posn", "team", "opp", "home", "fixture", "kick",
        "price", "own", "lf", "lg"]


def suffix(half_life: float) -> str:
    return f"_{half_life:g}"


def add_targets(players: pd.DataFrame) -> pd.DataFrame:
    """xG/xA for every season, defensive contributions, and `y`: points without the DefCon part,
    so one points model can learn from seasons before that rule existed."""
    p = players.copy()
    live = p.groupby(["season", "gw"]).expected_goals.transform("sum") > 0
    p["xg"] = p.expected_goals.where(live).fillna(p.threat * p.pos.map(XG_PER_THREAT))
    p["xa"] = p.expected_assists.where(live).fillna(p.creativity * p.pos.map(XA_PER_CREATIVITY))
    actions = p.clearances_blocks_interceptions + p.tackles
    p["dc"] = np.where(p.pos == "DEF", actions, actions + p.recoveries)
    p.loc[p.pos == "GKP", "dc"] = np.nan
    p["dc_hit"] = np.where(p.dc.isna(), np.nan, (p.dc >= np.where(p.pos == "DEF", 10, 12)).astype(float))
    scored = p.season.map(rules.has_defcon).to_numpy(bool)
    p["y"] = p.total_points - np.where(scored, 2 * p.dc_hit.fillna(0), 0.0)
    return p


def player_state(players: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """One row per player-match: exponentially weighted form, up to and including that match."""
    p = add_targets(players)
    price = fixtures.set_index(["season", "fixture"])[["lh", "la"]].reindex(pd.MultiIndex.from_frame(p[["season", "fixture"]]))
    p["lam"] = np.where(p.was_home, price.lh, price.la)      # goals his side was expected to score
    p["lamc"] = np.where(p.was_home, price.la, price.lh)     # ... and to concede
    p = p.sort_values(["code", "kickoff", "fixture"], kind="stable").reset_index(drop=True)
    on = (p.minutes > 0).to_numpy(float)
    p["one"], p["app"], p["m60"] = 1.0, on, (p.minutes >= 60).astype(float)
    p["dcm"], p["dcv"], p["dch"] = np.where(p.dc.isna(), 0, p.minutes), p.dc.fillna(0), p.dc_hit.fillna(0)
    p["xgr"] = np.where(on > 0, p.xg / np.maximum(p.lam.fillna(1.4), 0.2), 0)
    x = p[_SUMS].astype(float).fillna(0.0).to_numpy(copy=True)
    for c in ("lam", "lamc"):
        x[:, _SUMS.index(c)] *= on
    code = p.code.to_numpy()
    starts = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    ends = np.r_[starts[1:], len(p)]
    out: dict[str, np.ndarray | pd.Series] = {}
    for hl in HALF_LIVES:
        decay, summed = 0.5 ** (1 / hl), np.empty_like(x)
        for a, b in zip(starts, ends):
            summed[a:b] = lfilter([1.0], [1.0, -decay], x[a:b], axis=0)
        s = {c: summed[:, i] for i, c in enumerate(_SUMS)}
        t, minutes, prior, apps = suffix(hl), s["minutes"], PRIOR_MINUTES[hl], np.maximum(s["app"], 1e-6)
        out |= {"ew_app" + t: s["app"] / s["one"], "ew_m60" + t: s["m60"] / s["one"], "ew_min" + t: minutes / s["one"],
                "ew_n" + t: s["one"], "minapp" + t: minutes / apps, "w" + t: minutes,
                "lamavg" + t: s["lam"] / apps, "lamcavg" + t: s["lamc"] / apps}
        out |= {c + "90" + t: s[c] / (minutes + prior) * 90 for c in _RATES}
        for c in ("dcv", "dch"):
            out[c.replace("dcv", "dc") + "90" + t] = np.where(s["dcm"] > 30, s[c] / (s["dcm"] + prior) * 90, np.nan)
    by_player, by_season = p.groupby("code", sort=False), p.groupby(["code", "season"], sort=False)
    for i in range(1, 6):
        out[f"m_l{i}"] = by_player.minutes.shift(i - 1)
    for name, hit in (("zero_run", p.minutes == 0), ("start_run", p.minutes >= 60)):   # current streaks
        block = (~hit).groupby(p.code).cumsum()
        out[name] = hit.astype(int).groupby([p.code, block]).cumsum()
    out |= {"s_min": by_season.minutes.cumsum(), "s_n": by_season.cumcount() + 1, "s_y": by_season.y.cumsum(),
            "s_yc": by_season.yellow_cards.cumsum(), "s_app": by_season.app.cumsum(),
            "s_xgi": (p.xg + p.xa).groupby([p.code, p.season], sort=False).cumsum()}
    out |= {"red_l": p.red_cards, "yc_l": p.yellow_cards}
    booked = p.yellow_cards > 0
    out["susp"] = (booked & (((out["s_yc"] == 5) & (p.gw <= 19)) | ((out["s_yc"] == 10) & (p.gw <= 32)))).astype(float)
    out |= {"last_kick": p.kickoff, "last_team": p.team, "last_season": p.season, "last_price": p.price,
            "total_app": by_player.app.cumsum()}
    return pd.concat([p[["code", "season", "gw"]], pd.DataFrame(out, index=p.index)], axis=1)


def _state_columns(state: pd.DataFrame) -> list[str]:
    return [c for c in state.columns if c not in ("code", "season", "gw")]


def roster_from_history(season_players: pd.DataFrame, g: int) -> pd.DataFrame:
    """Who was in the game at gameweek `g`'s deadline, with his price, ownership and transfers."""
    known = season_players[season_players.gw <= g].sort_values("gw", kind="stable")
    latest = known.drop_duplicates("code", keep="last").set_index("code")
    now = season_players[season_players.gw == g].drop_duplicates("code").set_index("code")
    r = latest[["element", "pos", "team"]].copy()
    r["price"] = now.price.reindex(r.index).fillna(latest.price)
    r["own"] = now.own.reindex(r.index).fillna(latest.own)
    r["tin"], r["tout"] = now.tin.reindex(r.index), now.tout.reindex(r.index)
    return r


def snapshot(state: pd.DataFrame, roster: pd.DataFrame, season: str, g: int) -> pd.DataFrame:
    """Each player's state after his last match before the deadline of (season, g)."""
    before = state[(state.season < season) | ((state.season == season) & (state.gw < g))]
    last = before.drop_duplicates("code", keep="last").set_index("code")[_state_columns(state)]
    out = roster.join(last)
    out["season"], out["g0"] = season, g
    return out.rename_axis("code").reset_index()


def fixture_targets(fixtures: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    """Every fixture each player's club has, for gameweeks with no player rows yet."""
    f = fixtures[["gw", "fixture", "home", "away", "kickoff"]]
    side = pd.concat([
        f.rename(columns={"home": "team", "away": "opp"}).assign(was_home=True),
        f.rename(columns={"away": "team", "home": "opp"}).assign(was_home=False),
    ], ignore_index=True).rename(columns={"kickoff": "kick"})
    return roster.reset_index()[["code", "team", "pos"]].merge(side, on="team")


def played_targets(players_with_targets: pd.DataFrame, season: str) -> pd.DataFrame:
    """The fixtures a season's players really had, with what happened in them."""
    p = players_with_targets[players_with_targets.season == season]
    return p[["code", "gw", "fixture", "team", "opp", "was_home", "kickoff", "pos", *OUTCOMES]].rename(columns={"kickoff": "kick"})


def assemble(snap: pd.DataFrame, targets: pd.DataFrame, goals: pd.DataFrame, flags: pd.DataFrame,
             horizon: int = HORIZON, future_sample: float | None = None, seed: int = 0) -> pd.DataFrame:
    """One season's snapshots x upcoming fixtures. `goals` is ratings.project(); this week's own odds win for h=0.

    `future_sample` keeps that share of the h > 0 fixtures, which is plenty to train on. Whole
    fixtures are drawn, so the rankings among team-mates below stay intact.
    """
    m = snap.drop(columns=["team", "pos"]).merge(targets, on="code")
    m = m[(m.gw >= m.g0) & (m.gw < m.g0 + horizon)]
    m["h"] = (m.gw - m.g0).astype("int8")
    m["n_gw"] = m.groupby(["g0", "code", "gw"]).fixture.transform("size").astype("int8")
    if future_sample is not None:
        draw = m[["g0", "fixture"]].drop_duplicates()
        draw = draw[np.random.default_rng(seed).random(len(draw)) < future_sample]
        kept = pd.MultiIndex.from_frame(m[["g0", "fixture"]]).isin(pd.MultiIndex.from_frame(draw))
        m = m[(m.h > 0).to_numpy() & kept]
    m = m.merge(goals, on=["season", "g0", "fixture"], how="left")
    m = m.merge(flags, on=["season", "g0", "element"], how="left")
    if len(flags):
        logged = pd.MultiIndex.from_frame(flags[["season", "g0"]].drop_duplicates())
        covered = pd.MultiIndex.from_frame(m[["season", "g0"]]).isin(logged)
        m["flag"] = m.flag.where(m.flag.notna() | ~covered, 0.0)
    priced = (m.h == 0) & m.oh.notna()
    own_side, other = np.where(m.was_home, m.rh, m.ra), np.where(m.was_home, m.ra, m.rh)
    m["lf"] = np.where(priced, np.where(m.was_home, m.oh, m.oa), own_side)
    m["lg"] = np.where(priced, np.where(m.was_home, m.oa, m.oh), other)
    m["cs"], m["home"] = np.exp(-m.lg), m.was_home.astype("int8")
    m["posn"] = m.pos.map(rules.POS_INDEX).astype("int8")
    new_season = m.last_season != m.season
    m["rest"] = ((m.kick - m.last_kick).dt.total_seconds() / 86400).clip(0, 200)
    m["moved"], m["new_season"] = (m.last_team != m.team).astype("int8"), new_season.astype("int8")
    m["dprice"] = m.price - m.last_price.where(~new_season)
    m["net"] = (m.tin - m.tout) / (m.own + 0.002)
    m["tin_r"], m["tout_r"] = m.tin / (m.own + 0.002), m.tout / (m.own + 0.002)
    # where he stands among his club's players in the same position
    rivals = m.groupby(["season", "g0", "fixture", "team", "posn"])
    for c in ("price", "own", "ew_min_2.5", "ew_min_8"):
        m["rk_" + c] = rivals[c].rank(ascending=False, method="min")
    # his rates, scaled from the goals his side was expected to score then to what is expected now
    for hl in HALF_LIVES:
        t = suffix(hl)
        scale = (m.lf / m["lamavg" + t].where(m["lamavg" + t] > 0.2)).fillna(1)
        m["fx_xg" + t], m["fx_xa" + t] = m["xg90" + t] * scale, m["xa90" + t] * scale
        m["fx_xgr" + t] = m["xgr90" + t] * m.lf
    goal = m.posn.map(dict(enumerate(rules.GOAL_POINTS)))
    clean = m.posn.map({0: 4, 1: 4, 2: 1, 3: 0})
    m["struct"] = (2 + goal * m["fx_xg_25"] + 4 * m["fx_xa_25"] + clean * m.cs
                   - np.where(m.posn <= 1, 0.35 * np.maximum(m.lg - 0.6, 0), 0) + m["bonus90_25"])
    m["s_mpg"], m["s_ppg"] = m.s_min / m.s_n.where(~new_season), m.s_y / m.s_n.where(~new_season)
    m.loc[new_season, ["s_min", "s_n", "s_y", "s_yc", "s_app", "s_xgi", "susp"]] = 0
    return m.reset_index(drop=True)


_NOT_FEATURES = {"season", "g0", "gw", "code", "element", "pos", "team", "opp", "was_home", "fixture", "kick",
                 "rh", "ra", "oh", "oa", *_CARRIED, *OUTCOMES}


def feature_names(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in _NOT_FEATURES]


def matrix(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    return frame[names].to_numpy(dtype="float32", na_value=np.nan)
