"""Expected points from gradient-boosted scoring components.

`points` is learned twice and averaged: once directly, once as the sum of its parts (goals,
assists, clean sheet, bonus, the rest). Both are conditional on playing and multiplied by the
chance of playing. The parts are what the app shows as the breakdown.

Gameweeks beyond the next one blend in a second pair of models trained only on looking ahead,
which know how quickly line-ups and form stop being predictable.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features, history, ratings, rules

SEEDS = 5
FIRST_SEASON = "2017-18"     # 2016-17 only feeds the running player state
FUTURE_SEASONS = 6
FUTURE_SAMPLE = 0.14
PARAMS = {
    "learning_rate": 0.06, "max_bin": 127, "num_leaves": 31, "min_data_in_leaf": 250, "feature_fraction": 0.45,
    "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 20.0, "verbosity": -1, "deterministic": True,
    "force_row_wise": True,
}
_COUNT = {"objective": "poisson", "poisson_max_delta_step": 0.7}
# name -> (rows it learns from, boosting rounds, objective)
RECIPE = {
    "play": ("all", 150, {"objective": "binary"}),
    "sixty": ("all", 150, {"objective": "binary"}),
    "points": ("played", 150, {"objective": "l2"}),
    "goals": ("played", 120, _COUNT),
    "assists": ("played", 110, _COUNT),
    "clean_sheet": ("played", 95, {"objective": "binary"}),
    "bonus": ("played", 110, _COUNT),
    "rest": ("played", 110, {"objective": "l2"}),
    "defcon": ("defcon", 130, {"objective": "binary", "min_data_in_leaf": 150}),
    "play_later": ("later", 150, {"objective": "binary"}),
    "points_later": ("later_played", 140, {"objective": "l2"}),
}
COMPONENTS = ["appearance", "goals", "assists", "clean_sheet", "bonus", "defcon", "other"]


@dataclass
class Model:
    names: list[str]
    boosters: dict[str, list[lgb.Booster]]
    meta: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = {"names": self.names, "meta": self.meta,
                "boosters": {k: [b.model_to_string() for b in v] for k, v in self.boosters.items()}}
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
            json.dump(blob, f)

    @classmethod
    def load(cls, path: Path) -> Model:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            blob = json.load(f)
        boosters = {k: [lgb.Booster(model_str=s) for s in v] for k, v in blob["boosters"].items()}
        return cls(blob["names"], boosters, blob["meta"])


def training_rows(players: pd.DataFrame, fixtures: pd.DataFrame, matches: pd.DataFrame, flags: pd.DataFrame,
                  state: pd.DataFrame, seasons: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(this-gameweek rows, looking-ahead rows) for every deadline of `seasons`."""
    scored = features.add_targets(players)
    now, later = [], []
    for s in seasons:
        cur = players[players.season == s]
        gws = sorted(int(g) for g in cur.gw.unique())
        goals = ratings.project(fixtures, matches, s, gws, features.HORIZON)
        snap = pd.concat([features.snapshot(state, features.roster_from_history(cur, g), s, g) for g in gws], ignore_index=True)
        targets = features.played_targets(scored, s)
        now.append(features.assemble(snap, targets, goals, flags, horizon=1))
        if s in seasons[-FUTURE_SEASONS:]:
            later.append(features.assemble(snap, targets, goals, flags, future_sample=FUTURE_SAMPLE, seed=int(s[:4])))
    return pd.concat(now, ignore_index=True), pd.concat(later, ignore_index=True)


def _labels(d: pd.DataFrame) -> dict[str, np.ndarray]:
    goal, clean = d.posn.map(dict(enumerate(rules.GOAL_POINTS))), d.posn.map(dict(enumerate(rules.CLEAN_SHEET_POINTS)))
    rest = d.y - goal * d.goals_scored - 3 * d.assists - clean * d.clean_sheets - d.bonus
    return {
        "play": (d.minutes > 0).to_numpy(float), "sixty": (d.minutes >= 60).to_numpy(float), "points": d.y.to_numpy(float),
        "goals": d.goals_scored.to_numpy(float), "assists": d.assists.to_numpy(float),
        "clean_sheet": d.clean_sheets.to_numpy(float), "bonus": d.bonus.to_numpy(float), "rest": rest.to_numpy(float),
        "defcon": d.dc_hit.to_numpy(float), "play_later": (d.minutes > 0).to_numpy(float), "points_later": d.y.to_numpy(float),
    }


def train(now: pd.DataFrame, later: pd.DataFrame, *, seeds: int = SEEDS, threads: int | None = None,
          only: list[str] | None = None) -> Model:
    names = features.feature_names(now)
    threads = threads or os.cpu_count() or 1
    started = time.time()
    groups = {
        "all": now, "played": now[now.minutes > 0], "later": later, "later_played": later[later.minutes > 0],
        "defcon": now[(now.minutes > 0) & now.dc_hit.notna() & (now.posn > 0)],
    }
    boosters: dict[str, list[lgb.Booster]] = {}
    for group, rows in groups.items():
        targets = [k for k, (g, _, _) in RECIPE.items() if g == group and (only is None or k in only)]
        if not targets or rows.empty:
            continue
        labels = _labels(rows)
        data = lgb.Dataset(features.matrix(rows, names), feature_name=names, free_raw_data=False,
                           params={"max_bin": PARAMS["max_bin"], "verbosity": -1, "min_data_in_leaf": 150})
        for k in targets:
            _, rounds, objective = RECIPE[k]
            data.set_label(labels[k])
            boosters[k] = [lgb.train({**PARAMS, **objective, "seed": 11 + i, "num_threads": threads}, data, rounds)
                           for i in range(seeds)]
    meta = {"rows": len(now), "rows_later": len(later), "seasons": sorted(now.season.unique()), "seeds": seeds,
            "last_gw": int(now[now.season == now.season.max()].gw.max()), "seconds": round(time.time() - started)}
    return Model(names, boosters, meta)


def predict(model: Model, frame: pd.DataFrame) -> pd.DataFrame:
    """Expected points per player and fixture, with the breakdown and the chance of playing."""
    x_later = features.matrix(frame, model.names)
    x = x_later.copy()
    x[:, model.names.index("h")] = 0     # the this-week models read every fixture as if it were this week's

    def run(name: str, data: np.ndarray) -> np.ndarray:
        return np.mean([b.predict(data) for b in model.boosters[name]], axis=0)

    out = frame[features.KEYS + [c for c in ("minutes", "total_points") if c in frame]].copy()
    posn = frame.posn.to_numpy()
    goal, clean = np.array(rules.GOAL_POINTS)[posn], np.array(rules.CLEAN_SHEET_POINTS)[posn]
    play = run("play", x)
    sixty = np.minimum(run("sixty", x), play)
    part = {"goals": goal * run("goals", x), "assists": 3 * run("assists", x), "clean_sheet": clean * run("clean_sheet", x),
            "bonus": run("bonus", x)}
    this_week = play * (0.5 * (sum(part.values()) + run("rest", x)) + 0.5 * run("points", x))
    later = frame.h.to_numpy() > 0
    ep = this_week.copy()
    p_play = play.copy()
    if later.any():
        ahead = run("play_later", x_later[later])
        ep[later] = 0.5 * this_week[later] + 0.5 * ahead * run("points_later", x_later[later])
        p_play[later] = 0.5 * play[later] + 0.5 * ahead
    defcon = np.zeros(len(frame))
    if "defcon" in model.boosters:
        defcon = 2 * p_play * run("defcon", x) * (posn > 0) * frame.season.map(rules.has_defcon).to_numpy(float)
    out["ep"] = np.maximum(ep + defcon, 0)
    out["p_play"], out["p_60"] = p_play, np.minimum(sixty, p_play)
    out["appearance"] = p_play + out.p_60
    for k, v in part.items():
        out[k] = p_play * v
    out["defcon"] = defcon
    out["other"] = out.ep - out[[c for c in COMPONENTS if c != "other"]].sum(axis=1)   # saves, goals conceded, cards
    return out


def train_from_history(hist: history.History, current: history.Current | None = None, *, seeds: int = SEEDS,
                       threads: int | None = None) -> tuple[Model, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The production fit: every completed season plus this season's finished gameweeks.
    Also returns (players, fixtures, state) so the caller can project without rebuilding them."""
    players, fixtures, matches = hist.players, hist.fixtures, hist.matches
    seasons = [s for s in sorted(players.season.unique()) if s >= FIRST_SEASON]
    if current is not None:
        players, fixtures, matches = with_current(hist, current)
        if len(current.players):
            seasons = [*seasons, current.season]
    state = features.player_state(players, fixtures)
    now, later = training_rows(players, fixtures, matches, hist.flags, state, seasons)
    return train(now, later, seeds=seeds, threads=threads), players, fixtures, state


def with_current(hist: history.History, current: history.Current) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """History with this season's finished gameweeks appended."""
    done = current.players[current.players.gw.isin(current.finished_gws)]
    players = pd.concat([hist.players, done], ignore_index=True)
    matches = pd.concat([m for m in (hist.matches, current.matches) if len(m)], ignore_index=True)
    fx = current.fixtures.drop(columns=["finished"])
    return players, pd.concat([hist.fixtures, fx], ignore_index=True), matches
