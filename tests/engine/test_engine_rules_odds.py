"""FPL's rules, bookmaker odds and team ratings."""

import numpy as np
import pandas as pd
import pytest

from fpl_quant.engine import odds, ratings, rules


@pytest.mark.parametrize("now, bought, fetch", [(5.0, 5.0, 5.0), (4.8, 5.0, 4.8), (5.1, 5.0, 5.0), (5.2, 5.0, 5.1), (5.3, 5.0, 5.1), (7.6, 7.0, 7.3)])
def test_selling_price_keeps_half_the_rise_rounded_down(now, bought, fetch):
    assert rules.selling_price(now, bought) == fetch


def test_free_transfers_bank_to_five_and_survive_a_chip_only_since_2024():
    assert rules.next_free_transfers("2026-27", 1, 0) == 2
    assert rules.next_free_transfers("2026-27", 5, 0) == 5
    assert rules.next_free_transfers("2026-27", 2, 4) == 1            # two free, two hits
    assert rules.next_free_transfers("2026-27", 3, 9, chip="wc") == 3
    assert rules.next_free_transfers("2023-24", 2, 9, chip="wc") == 1
    assert rules.next_free_transfers("2023-24", 2, 0) == 2


def test_two_sets_of_chips_split_at_gw19():
    assert rules.chips_available("2026-27", 17, {"wc": [4], "tc": [3]}) == {"fh": 19, "bb": 19}
    assert rules.chips_available("2026-27", 20, {"wc": [4], "tc": [3]}) == {"wc": 38, "fh": 38, "bb": 38, "tc": 38}
    assert "wc" not in rules.chips_available("2026-27", 1, {})
    assert "fh" not in rules.chips_available("2025-26", 20, {"fh": [19]}), "no Free Hit two weeks running"


def test_one_set_of_chips_before_2025():
    assert rules.chips_available("2023-24", 30, {"bb": [10]}) == {"wc": 38, "fh": 38, "tc": 38}


def test_implied_goals_recover_the_prices_they_came_from():
    lh, la = np.array([2.3, 1.1, 1.4]), np.array([0.7, 1.9, 1.4])
    p = odds.outcome_probabilities(lh, la)
    margin = 1.05
    got = odds.implied_goals(1 / (p[:, 0] * margin), 1 / ((1 - p[:, 0] - p[:, 1]) * margin), 1 / (p[:, 1] * margin),
                             1 / (p[:, 2] * margin), 1 / ((1 - p[:, 2]) * margin))
    assert np.allclose(got, np.stack([lh, la], 1), atol=0.12)


def test_devig_returns_probabilities():
    q = odds.devig(np.array([[1.5, 4.2, 6.5], [2.6, 3.2, 2.8]]))
    assert np.allclose(q.sum(1), 1) and (q > 0).all()


@pytest.mark.parametrize("columns", [("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"), ("BbAvH", "BbAvD", "BbAvA", "BbAv>2.5", "BbAv<2.5")])
def test_both_generations_of_odds_file_parse_and_names_match_fpl(columns):
    raw = pd.DataFrame({"Date": ["26/12/2026"], "HomeTeam": ["Tottenham"], "AwayTeam": ["Man United"], **{c: [v] for c, v in zip(columns, (2.2, 3.4, 3.2, 1.8, 2.0))}})
    m = odds.matches_from_csv(raw, "2026-27").iloc[0]
    assert (m.home, m.away, m.date) == ("Spurs", "Man Utd", pd.Timestamp("2026-12-26"))
    assert 1.2 < m.la < m.lh < 2.0 and np.isnan(m.hg)


def test_a_match_without_a_price_is_kept_without_goals():
    raw = pd.DataFrame({"Date": ["26/12/2026"], "HomeTeam": ["A"], "AwayTeam": ["B"], "AvgH": [np.nan], "AvgD": [np.nan], "AvgA": [np.nan]})
    assert np.isnan(odds.matches_from_csv(raw, "2026-27").lh.iloc[0])


def test_ratings_order_the_clubs_and_this_weeks_fixture_carries_its_own_price(league):
    goals = ratings.project(league.fixtures, league.matches, "2025-26", [4], 4)
    fx = league.fixtures[league.fixtures.season == "2025-26"].set_index("fixture")
    now = goals[goals.fixture.map(fx.gw) == 4]
    assert np.allclose(now.oh, now.fixture.map(fx.lh))
    ahead = goals[goals.fixture.map(fx.gw) > 4]
    assert len(ahead) == 30
    assert np.corrcoef(np.log(ahead.rh), np.log(ahead.fixture.map(fx.lh)))[0, 1] > 0.95


def test_ratings_ignore_later_results(league):
    before = ratings.project(league.fixtures, league.matches, "2025-26", [4], 4)
    altered = league.matches.copy()
    late = (altered.season == "2025-26") & (altered.date >= league.fixtures[(league.fixtures.season == "2025-26") & (league.fixtures.gw == 4)].kickoff.min().normalize())
    altered.loc[late, ["hg", "ag"]] = 9
    pd.testing.assert_frame_equal(before, ratings.project(league.fixtures, altered, "2025-26", [4], 4))
