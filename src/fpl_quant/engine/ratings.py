"""Team attack and defence ratings, fitted on market-implied goals.

Odds only exist a few days ahead, but a transfer plan looks 8 gameweeks out. Ratings carry the
market's view forward. Fitting them on implied goals rather than results gives a far cleaner
signal: they predict later odds to within about 10%, and goals nearly as well as the odds do.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HALF_LIFE_DAYS = 30.0
RIDGE = 0.2
RESULT_WEIGHT = 0.08            # how far a match's goals pull its implied goals
PROMOTED_PRIOR = (-0.30, -0.25)  # (attack, defence), log goals, for clubs new to the league
WINDOW_DAYS = 500


def deadlines(fixtures: pd.DataFrame) -> pd.Series:
    """(season, gw) -> 90 minutes before the first kick-off."""
    return fixtures.groupby(["season", "gw"]).kickoff.min() - pd.Timedelta(minutes=90)


def fit(matches: pd.DataFrame, asof: pd.Timestamp, teams: list[str], known: set[str]):
    """Time-decayed ridge regression: log goals = base + home + attack(for) - defence(against)."""
    age = (asof - matches.date).dt.days.to_numpy().clip(0)
    weight = 0.5 ** (age / HALF_LIFE_DAYS)
    keep = weight > 1e-3
    matches, weight = matches[keep], weight[keep]
    n, m, index = len(teams), len(matches), {t: i for i, t in enumerate(teams)}
    home, away = matches.home.map(index).to_numpy(float), matches.away.map(index).to_numpy(float)
    lam = np.r_[matches.lh.to_numpy(float), matches.la.to_numpy(float)]
    goals = np.r_[matches.hg.to_numpy(float), matches.ag.to_numpy(float)]
    y = np.log(np.where(np.isfinite(goals), lam + RESULT_WEIGHT * (np.nan_to_num(goals) - lam), lam))
    x = np.zeros((2 * m, 2 + 2 * n))
    rows = np.arange(m)
    x[:, 0], x[rows, 1] = 1, 1
    for side, attack_row, defence_row in ((home, rows, m + rows), (away, m + rows, rows)):
        ok = ~np.isnan(side)       # a club since relegated has no column: it counts as average
        club = side[ok].astype(int)
        x[attack_row[ok], 2 + club] = 1
        x[defence_row[ok], 2 + n + club] = -1
    w = np.r_[weight, weight]
    penalty, prior = np.zeros(2 + 2 * n), np.zeros(2 + 2 * n)
    penalty[2:] = RIDGE
    for t in teams:
        if t not in known:
            prior[2 + index[t]], prior[2 + n + index[t]] = PROMOTED_PRIOR
    a = x.T @ (x * w[:, None]) + np.diag(penalty) + 1e-6 * np.eye(2 + 2 * n)
    theta = np.linalg.solve(a, x.T @ (w * y) + penalty * prior)
    return theta[0], theta[1], dict(zip(teams, theta[2:2 + n])), dict(zip(teams, theta[2 + n:]))


def project(fixtures: pd.DataFrame, matches: pd.DataFrame, season: str, gws: list[int], horizon: int) -> pd.DataFrame:
    """Expected goals for every fixture up to `horizon` gameweeks ahead, as of each deadline.

    `fixtures` needs season, gw, fixture, home, away, kickoff and, where priced, lh / la.
    The deadline gameweek uses its own odds (`oh`, `oa`), which are public by then.
    """
    f = fixtures[fixtures.season == season]
    teams = sorted(set(f.home) | set(f.away))
    earlier = sorted(s for s in matches.season.unique() if s < season)
    known = set(matches[matches.season == earlier[-1]].home) if earlier else set(teams)
    due = deadlines(f)
    out = []
    for g in gws:
        day = due[(season, g)].normalize()
        past = matches[(matches.date < day) & (matches.date > day - pd.Timedelta(days=WINDOW_DAYS))]
        now = f[(f.gw == g) & f.lh.notna()]
        priced = pd.DataFrame({"home": now.home, "away": now.away, "date": day, "lh": now.lh, "la": now.la,
                               "hg": np.nan, "ag": np.nan})
        cols = ["home", "away", "date", "lh", "la", "hg", "ag"]
        pool = pd.concat([d for d in (past[cols].dropna(subset=["lh"]), priced[cols]) if len(d)], ignore_index=True)
        base, edge, attack, defence = fit(pool, day, teams, known)
        ahead = f[(f.gw >= g) & (f.gw < g + horizon)]
        out.append(pd.DataFrame({
            "season": season, "g0": g, "fixture": ahead.fixture.to_numpy(),
            "rh": np.exp(base + edge + ahead.home.map(attack).to_numpy() - ahead.away.map(defence).to_numpy()),
            "ra": np.exp(base + ahead.away.map(attack).to_numpy() - ahead.home.map(defence).to_numpy()),
            "oh": ahead.lh.to_numpy(float), "oa": ahead.la.to_numpy(float),
        }))
    return pd.concat(out, ignore_index=True)
