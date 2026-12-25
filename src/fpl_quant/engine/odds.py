"""Bookmaker odds -> expected goals for each side.

Pre-match average prices only. Closing odds are deliberately never read: they are set at
kick-off, after the FPL deadline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln

FD_NAMES = {"Tottenham": "Spurs", "Man United": "Man Utd", "Sheffield United": "Sheffield Utd"}
MATCH_COLUMNS = ["season", "date", "home", "away", "hg", "ag", "lh", "la"]
_GOALS = np.arange(11)
_LOG_FACT = gammaln(_GOALS + 1)
_RHO = -0.06  # Dixon-Coles low-score correction


def _pmf(lam: np.ndarray) -> np.ndarray:
    return np.exp(-lam[:, None] + _GOALS[None, :] * np.log(lam)[:, None] - _LOG_FACT[None, :])


def outcome_probabilities(lh: np.ndarray, la: np.ndarray) -> np.ndarray:
    """(n, 3): P(home win), P(away win), P(over 2.5 goals)."""
    p = _pmf(lh)[:, :, None] * _pmf(la)[:, None, :]
    p[:, 0, 0] *= 1 - lh * la * _RHO
    p[:, 0, 1] *= 1 + lh * _RHO
    p[:, 1, 0] *= 1 + la * _RHO
    p[:, 1, 1] *= 1 - _RHO
    p /= p.sum((1, 2), keepdims=True)
    i, j = np.meshgrid(_GOALS, _GOALS, indexing="ij")
    return np.stack([(p * (i > j)).sum((1, 2)), (p * (i < j)).sum((1, 2)), (p * (i + j > 2.5)).sum((1, 2))], 1)


def devig(odds: np.ndarray) -> np.ndarray:
    """Remove the bookmaker's margin with the power method, which (unlike plain scaling)
    also corrects the favourite-longshot bias."""
    q = 1 / odds
    k = np.ones(len(odds))
    for _ in range(40):
        s = (q ** k[:, None]).sum(1)
        k -= (s - 1) / (q ** k[:, None] * np.log(q)).sum(1)
    return q ** k[:, None]


def implied_goals(home, draw, away, over, under) -> np.ndarray:
    """(n, 2) expected goals that best reproduce the win and over/under 2.5 prices."""
    p3 = devig(np.stack([home, draw, away], 1).astype(float))
    p2 = devig(np.stack([over, under], 1).astype(float))
    target = np.stack([p3[:, 0], p3[:, 2], p2[:, 0]], 1)
    edge = 1.2 * (p3[:, 0] - p3[:, 2])
    x = np.log(np.stack([np.clip(1.35 + edge, 0.3, 3.5), np.clip(1.35 - edge, 0.3, 3.5)], 1))
    eps = 1e-4
    for _ in range(25):  # damped Gauss-Newton on log goals
        f = outcome_probabilities(np.exp(x[:, 0]), np.exp(x[:, 1])) - target
        jac = np.stack([
            (outcome_probabilities(np.exp(x[:, 0] + eps), np.exp(x[:, 1])) - target - f) / eps,
            (outcome_probabilities(np.exp(x[:, 0]), np.exp(x[:, 1] + eps)) - target - f) / eps,
        ], 2)
        a = np.einsum("nki,nkj->nij", jac, jac) + 1e-9 * np.eye(2)
        g = np.einsum("nki,nk->ni", jac, f)
        x = np.clip(x - np.linalg.solve(a, g[:, :, None])[:, :, 0], np.log(0.1), np.log(6))
    return np.exp(x)


def matches_from_csv(df: pd.DataFrame, season: str) -> pd.DataFrame:
    """A football-data.co.uk league file (results or upcoming fixtures) -> MATCH_COLUMNS."""
    df = df.copy()
    df.columns = [c.replace("ï»¿", "").replace("\ufeff", "") for c in df.columns]
    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
    if df.empty:
        return pd.DataFrame(columns=MATCH_COLUMNS)
    avg = ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5")
    if "AvgH" not in df:  # the file's column names before 2019-20
        avg = ("BbAvH", "BbAvD", "BbAvA", "BbAv>2.5", "BbAv<2.5")
    price = pd.DataFrame({k: pd.to_numeric(df.get(c), errors="coerce") if c in df else np.nan
                          for k, c in zip(("h", "d", "a", "over", "under"), avg)}, index=df.index)
    for k, c in (("h", "B365H"), ("d", "B365D"), ("a", "B365A")):
        if c in df:
            price[k] = price[k].fillna(pd.to_numeric(df[c], errors="coerce"))
    price[["over", "under"]] = price[["over", "under"]].fillna(1.9)
    goals = np.full((len(df), 2), np.nan)
    ok = (price[["h", "d", "a"]] > 1).all(axis=1).to_numpy()
    if ok.any():
        p = price[ok]
        goals[ok] = implied_goals(p.h.to_numpy(), p.d.to_numpy(), p.a.to_numpy(), p.over.to_numpy(), p.under.to_numpy())
    return pd.DataFrame({
        "season": season,
        "date": pd.to_datetime(df["Date"], dayfirst=True, format="mixed").to_numpy(),
        "home": df["HomeTeam"].map(lambda t: FD_NAMES.get(t, t)).to_numpy(),
        "away": df["AwayTeam"].map(lambda t: FD_NAMES.get(t, t)).to_numpy(),
        "hg": pd.to_numeric(df["FTHG"], errors="coerce").to_numpy() if "FTHG" in df else np.nan,
        "ag": pd.to_numeric(df["FTAG"], errors="coerce").to_numpy() if "FTAG" in df else np.nan,
        "lh": goals[:, 0], "la": goals[:, 1],
    })[MATCH_COLUMNS]
