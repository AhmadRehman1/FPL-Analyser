"""Features see only the past; the model trains, saves and predicts."""

import numpy as np
import pandas as pd
import pytest

from fpl_quant.engine import features, history, model, ratings, replay

SEASON = "2025-26"


def rows_at(league: history.History, g: int, *, horizon: int = features.HORIZON, **kw) -> pd.DataFrame:
    fx = league.fixtures
    state = features.player_state(league.players, fx)
    current = league.players[league.players.season == SEASON]
    snap = features.snapshot(state, features.roster_from_history(current, g), SEASON, g)
    targets = features.played_targets(features.add_targets(league.players), SEASON)
    return features.assemble(snap, targets, ratings.project(fx, league.matches, SEASON, [g], horizon), league.flags, horizon, **kw)


def test_nothing_after_the_deadline_reaches_a_feature(league):
    """Rewrite every result from the deadline on: not one feature may move."""
    g, before = 5, rows_at(league, 5)
    players = league.players.copy()
    later = (players.season == SEASON) & (players.gw >= g)
    for c in ("minutes", "total_points", "goals_scored", "bps", "threat", "creativity", "expected_goals", "tackles"):
        players.loc[later, c] = 77
    matches = league.matches.copy()
    kick = league.fixtures[(league.fixtures.season == SEASON) & (league.fixtures.gw == g)].kickoff.min()
    matches.loc[matches.date >= kick.normalize(), ["hg", "ag"]] = 7
    after = rows_at(history.History(players, matches, league.flags), g)
    names = features.feature_names(before)
    pd.testing.assert_frame_equal(before[names], after[names])
    assert not before.minutes.equals(after.minutes), "the outcome columns did change, so the test bites"


def test_outcomes_are_never_features(league):
    names = features.feature_names(rows_at(league, 5))
    assert not set(names) & {*features.OUTCOMES, "season", "gw", "g0", "element", "code"}
    assert {"lf", "lg", "price", "own", "tin", "flag", "h", "m_l1"} <= set(names)


def test_this_week_uses_its_own_odds_and_later_weeks_the_ratings(league):
    m = rows_at(league, 4)
    now, later = m[m.h == 0], m[m.h > 0]
    assert np.allclose(now.lf, np.where(now.was_home, now.oh, now.oa))
    assert np.allclose(later.lf, np.where(later.was_home, later.rh, later.ra))


def test_flags_are_zero_when_fit_and_unknown_when_not_logged(league):
    g5, g4 = rows_at(league, 5, horizon=1), rows_at(league, 4, horizon=1)
    assert g5.set_index("element").flag[3] == -100 and (g5[g5.element != 3].flag == 0).all()
    assert g4.flag.isna().all()


def test_sampling_the_future_keeps_whole_fixtures(league):
    full, part = rows_at(league, 3), rows_at(league, 3, future_sample=0.3, seed=1)
    assert (part.h > 0).all() and 0 < len(part) < len(full)
    size = full.groupby(["g0", "fixture"]).size()
    assert (part.groupby(["g0", "fixture"]).size() == size.loc[part.groupby(["g0", "fixture"]).size().index]).all()


def test_defcon_points_are_split_out_only_where_the_rule_exists():
    base = {"pos": "DEF", "clearances_blocks_interceptions": 8, "tackles": 3, "recoveries": 0, "total_points": 4, "expected_goals": 0.1,
            "expected_assists": 0.1, "threat": 0, "creativity": 0, "gw": 1}
    t = features.add_targets(pd.DataFrame([{**base, "season": "2025-26"}, {**base, "season": "2017-18"}, {**base, "season": "2025-26", "pos": "MID"}]))
    assert t.dc_hit.tolist() == [1, 1, 0]          # 11 actions clear a defender's 10, not a midfielder's 12
    assert t.y.tolist() == [2, 4, 4]


def test_model_round_trip_and_a_breakdown_that_adds_up(league, quick_recipe, tmp_path):
    fitted, _, _, state = model.train_from_history(league, seeds=1, threads=2)
    proj = replay.project_season(fitted, league, SEASON, state)
    assert (proj.ep >= 0).all() and proj.p_60.le(proj.p_play + 1e-9).all() and proj.p_play.between(0, 1).all()
    assert np.allclose(proj[model.COMPONENTS].sum(axis=1), proj.ep)
    regulars = proj[(proj.h == 0) & (proj.gw >= 4)].groupby("element").agg(ep=("ep", "mean"), minutes=("minutes", "mean"))
    assert regulars[regulars.minutes > 60].ep.mean() > 1.3 * regulars[regulars.minutes < 20].ep.mean()

    fitted.save(tmp_path / "m.json.gz")
    again = model.Model.load(tmp_path / "m.json.gz")
    pd.testing.assert_frame_equal(proj, replay.project_season(again, league, SEASON, state))
    assert again.meta["seasons"] == ["2024-25", "2025-26"]


def test_walk_forward_never_trains_on_the_season_it_projects(league, quick_recipe, monkeypatch):
    seen = {}
    real = model.train

    def spy(now, later, **kw):
        seen["seasons"] = set(now.season) | set(later.season)
        return real(now, later, **kw)

    monkeypatch.setattr(model, "train", spy)
    replay.walk_forward(league, SEASON, seeds=1, threads=2)
    assert seen["seasons"] == {"2024-25"}


@pytest.fixture(scope="module")
def shipped() -> history.History:
    return history.load()


def test_committed_history_is_complete(shipped):
    p = shipped.players
    assert sorted(p.season.unique())[0] == "2016-17"
    done = p[p.season < "2026-27"].groupby("season")
    assert (done.fixture.nunique() == 380).all() and (done.team.nunique() == 20).all()
    assert p[["team", "opp", "pos", "price", "code"]].notna().all().all()
    assert p.own.max() < 1.1
    assert shipped.fixtures.lh.notna().mean() == 1.0, "every past fixture has a market price"
    assert shipped.flags.flag.dropna().isin([-100, -75, -50, -25, 0]).all()
