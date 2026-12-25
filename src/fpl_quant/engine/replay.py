"""A whole season, one deadline at a time, with the production decision code.

One continuous squad from a £100m start: real prices, the selling-price tax, free transfers, hits,
chips under that season's rules, auto-subs and the vice-captain. Each season is projected by a
model trained only on the seasons before it.

Known limits, both small: the fixture list is the final one, so a few late postponements are seen
early (mostly 2020-22), and injury flags only exist from 2024-25, so older seasons are played
without them.
"""

from __future__ import annotations

import pandas as pd

from . import features, history, manager, model, planner, ratings, rules
from .planner import Settings


def walk_forward(hist: history.History, season: str, *, seeds: int = 2, threads: int | None = None,
                 state: pd.DataFrame | None = None) -> pd.DataFrame:
    """Projections for every deadline of `season`, from a model that has never seen it."""
    players, fixtures = hist.players, hist.fixtures
    state = features.player_state(players, fixtures) if state is None else state
    earlier = [s for s in sorted(players.season.unique()) if s < season][-8:]
    fitted = model.train(*model.training_rows(players, fixtures, hist.matches, hist.flags, state, earlier), seeds=seeds, threads=threads)
    return project_season(fitted, hist, season, state)


def project_season(fitted: model.Model, hist: history.History, season: str, state: pd.DataFrame) -> pd.DataFrame:
    current = hist.players[hist.players.season == season]
    gws = sorted(int(g) for g in current.gw.unique())
    goals = ratings.project(hist.fixtures, hist.matches, season, gws, features.HORIZON)
    snap = pd.concat([features.snapshot(state, features.roster_from_history(current, g), season, g) for g in gws], ignore_index=True)
    rows = features.assemble(snap, features.played_targets(features.add_targets(hist.players), season), goals, hist.flags)
    return model.predict(fitted, rows)


def run(proj: pd.DataFrame, season: str, cfg: Settings = Settings(), *, chips: bool = True) -> pd.DataFrame:
    """The season's log, one row per gameweek. `proj` also carries what happened (minutes, points)."""
    actual = proj[proj.h == 0].groupby(["gw", "element"], as_index=False)[["total_points", "minutes"]].sum()
    squad, seen, log = None, {}, []
    for gw, rows in proj.groupby("g0"):
        gw = int(gw)
        board = manager.Board.from_projections(rows, season, gw, cfg.horizon)
        if squad is None:
            d = manager.first_squad(board, cfg)
        else:
            if season == "2025-26" and gw == 16:    # everyone was topped up to five for the Africa Cup of Nations
                squad.ft = 5
            board = board.with_missing({e: seen[e] for e in squad.paid})
            d = manager.decide(board, squad, cfg, use_chips=chips, free_rebuild=season == "2022-23" and gw == 17)
        squad = d.after
        where = board.rows(list(squad.paid))
        seen.update({int(board.ids[i]): (float(board.price[i]), int(board.posn[i]), board.team[i]) for i in where})
        points, armband = score(d, board, actual[actual.gw == gw])
        plain = score(d, board, actual[actual.gw == gw], ignore_chip=True)[0]
        log.append({"gw": gw, "points": points - rules.HIT * d.hits, "expected": d.expected, "hits": d.hits, "transfers": len(d.buy),
                    "chip": d.chip, "chip_gain": points - plain if d.chip in ("bb", "tc") else 0.0, "captain_points": armband,
                    "ft": squad.ft})
    return pd.DataFrame(log)


def score(d: manager.Decision, board: manager.Board, actual: pd.DataFrame, *, ignore_chip: bool = False) -> tuple[float, float]:
    """(official points before hits, the armband wearer's points) for a decision, once the gameweek is played."""
    got = actual.set_index("element")[["total_points", "minutes"]].reindex(board.ids).fillna(0)
    points, minutes = got.total_points.to_numpy(float), got.minutes.to_numpy(float)
    xi, bench = list(board.rows(d.xi)), list(board.rows(d.bench))
    captain, vice = board.rows([d.captain, d.vice])
    total, _, armband = planner.score(xi, captain, vice, bench, board.posn, points, minutes, None if ignore_chip else d.chip)
    return total, 0.0 if armband is None else float(points[armband])
