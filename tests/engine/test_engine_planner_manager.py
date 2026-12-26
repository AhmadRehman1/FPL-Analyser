"""The planner is legal, optimal and values points actually scored; the manager times chips."""

import itertools

import numpy as np
import pytest

from fpl_quant.engine import manager, planner, rules
from fpl_quant.engine.manager import Board, Squad
from fpl_quant.engine.planner import Problem, Settings

CFG = Settings(horizon=4, gap=3e-3, time_limit=5)


def make_board(seed: int = 0, weeks: int = 4, gw: int = 10, season: str = "2026-27", per_club=(1, 3, 3, 2)) -> Board:
    rng = np.random.default_rng(seed)
    posn = np.repeat([0, 1, 2, 3], per_club)
    n = len(posn)
    quality = rng.gamma(3, 1, 20 * n)
    ep = np.clip(quality[:, None] * rng.uniform(0.7, 1.3, (20 * n, weeks)), 0, 12)
    return Board(season, gw, np.arange(1, 20 * n + 1), ep, np.round(3.9 + quality * 0.7, 1), np.tile(posn, 20), np.repeat(np.arange(20), n))


def cheap_squad(board: Board) -> Squad:
    """A legal but poor 15: the cheapest at each position, at most three a club."""
    picked, clubs = [], {}
    for pos, quota in enumerate(rules.QUOTA):
        for i in [i for i in np.argsort(board.price, kind="stable") if board.posn[i] == pos]:
            if clubs.get(board.team[i], 0) < 3 and sum(board.posn[j] == pos for j in picked) < quota:
                picked.append(i)
                clubs[board.team[i]] = clubs.get(board.team[i], 0) + 1
    paid = {int(board.ids[i]): float(board.price[i]) for i in picked}
    return Squad(paid, round(100 - sum(paid.values()), 1), 1)


def assert_legal(board: Board, ids, bank: float) -> None:
    rows = board.rows(ids)
    assert len(set(ids)) == 15 and bank >= -1e-6
    assert [int((board.posn[rows] == p).sum()) for p in range(4)] == list(rules.QUOTA)
    assert max(np.bincount(board.team[rows])) <= 3


@pytest.mark.parametrize("seed", range(4))
def test_every_decision_is_legal_and_the_money_adds_up(seed):
    board = make_board(seed)
    squad = cheap_squad(board)
    squad.ft = 1 + seed
    d = manager.decide(board, squad, CFG)
    assert_legal(board, list(d.after.paid), d.after.bank)
    assert_legal(board, d.fielded, 0)
    assert len(d.xi) == 11 and len(d.bench) == 4 and d.captain in d.xi and d.vice in d.xi and d.captain != d.vice
    if d.chip != "fh":
        spent = sum(board.price[board.rows([e])[0]] for e in d.buy)
        fetched = sum(rules.selling_price(board.price[board.rows([e])[0]], squad.paid[e]) for e in d.sell)
        assert d.after.bank == pytest.approx(squad.bank + fetched - spent, abs=0.051)
    if d.chip is None:
        assert d.hits == max(0, len(d.buy) - squad.ft)


def test_opening_squad_is_legal_and_spends_no_more_than_100m():
    board = make_board(1, gw=1)
    d = manager.first_squad(board, CFG)
    assert_legal(board, d.fielded, d.after.bank)
    assert sum(d.after.paid.values()) <= 100.0 + 1e-6


def test_planner_matches_brute_force_on_single_transfers():
    """Every legal swap, scored by hand, against the solver's choice."""
    board = make_board(5, weeks=1, per_club=(1, 2, 2, 1))
    squad = cheap_squad(board)
    cfg = Settings(horizon=1, ft_value=0.0, max_hits=0, gap=1e-9, time_limit=30, bench=(0.0, 0.0, 0.0, 0.0))
    problem, _ = manager.problem(board, squad)
    ep = board.ep[:, 0]

    def xi_points(rows):
        xi, captain, _, _ = planner.lineup(ep, board.posn, np.array(rows))
        return ep[xi].sum() + ep[captain]

    held = list(board.rows(list(squad.paid)))
    best = xi_points(held)
    for out, new in itertools.product(held, range(len(ep))):
        if new in held or board.posn[new] != board.posn[out] or board.price[new] > problem.sell[out] + squad.bank + 1e-9:
            continue
        rows = [r for r in held if r != out] + [new]
        if max(np.bincount(board.team[rows])) <= 3:
            best = max(best, xi_points(rows))
    plan = planner.solve(problem, cfg)
    assert plan.value == pytest.approx(best, abs=1e-6)


def two_choice_board() -> tuple[Board, Squad, int, int]:
    """A squad whose third-choice keeper-level bench player is useless, and whose starter can be improved a little."""
    board = make_board(7, weeks=4)
    squad = cheap_squad(board)
    rows = board.rows(list(squad.paid))
    ep = np.full_like(board.ep, 0.2)
    ep[rows] = 4.0
    bench_keeper = [r for r in rows if board.posn[r] == 0][1]
    ep[bench_keeper] = 0.0
    keepers = [i for i in range(len(ep)) if board.posn[i] == 0 and i not in rows]
    mids = [i for i in range(len(ep)) if board.posn[i] == 2 and i not in rows and board.team[i] not in board.team[rows]]
    ep[keepers[0]], ep[mids[0]] = 3.9, 5.0       # +3.9 a week on paper for the bench; +1.0 a week in the XI
    squad.bank = 50.0
    return Board(board.season, board.gw, board.ids, ep, board.price, board.posn, board.team), squad, keepers[0], mids[0]


def test_a_transfer_is_worth_the_points_it_scores_not_the_players_total():
    """The original model valued a swap as the difference in the two players' totals, so it spent
    free transfers fixing the bench. The starter must win here."""
    board, squad, keeper, midfielder = two_choice_board()
    d = manager.decide(board, squad, CFG, use_chips=False)
    assert d.buy == [int(board.ids[midfielder])]


def test_a_wildcard_is_never_worth_less_than_standing_still():
    """The original model compared all 15 players' totals and priced every Wildcard as a loss."""
    for seed in range(4):
        board = make_board(seed)
        desk = manager.Desk(board, cheap_squad(board), CFG)
        wild = desk.solve({0: "wc"})
        assert wild.value >= desk.solve().value * (1 - CFG.gap)
        assert not set(wild.buy) & set(wild.sell)               # nobody is sold and bought back


def test_an_awful_squad_wildcards_and_a_free_hit_leaves_it_untouched():
    board = make_board(2)
    squad = cheap_squad(board)
    assert manager.decide(board, squad, CFG).chip == "wc"
    d = manager.decide(board, squad, CFG, force_chip="fh")
    assert d.after.paid == squad.paid and d.after.bank == squad.bank and d.after.ft == squad.ft
    assert set(d.fielded) != set(squad.paid) and d.after.chips_played == {"fh": [10]}


def test_saved_transfers_are_used_before_a_hit_is_paid():
    board = make_board(3)
    squad = cheap_squad(board)
    squad.ft = 4
    d = manager.decide(board, squad, CFG, use_chips=False)
    assert 1 <= len(d.buy) <= 4 + CFG.max_hits and d.after.ft == max(4 - len(d.buy), 0) + 1


def test_two_expiring_chips_get_different_weeks():
    board = make_board(4, gw=18)
    squad = cheap_squad(board)
    squad.chips_played = {"wc": [5], "tc": [6]}
    d = manager.decide(board, squad, CFG)
    assert sorted(d.chip_plan) == [18, 19] and sorted(d.chip_plan.values()) == ["bb", "fh"]


def test_a_chip_waits_for_a_clearly_better_week_in_view():
    values = {"tc": {"now": 6.0, "by_week": [6.0, 6.2, 12.0], "expires": 19}}
    (plan, _), *_ = manager.chip_schedules(values, 10, 3)
    assert plan == {2: "tc"}


def test_a_chip_with_no_time_left_is_played():
    (plan, held), *_ = manager.chip_schedules({"bb": {"now": 3.0, "by_week": [3.0], "expires": 19}}, 19, 4)
    assert plan == {0: "bb"} and held == 0


def test_waiting_is_worth_more_with_more_weeks_left():
    worth = [manager.stopping_value("tc", n, False) for n in range(6)]
    assert worth[0] == 0 and all(a < b for a, b in zip(worth, worth[1:]))


def test_advice_already_given_stands_until_something_is_clearly_better():
    board, squad, _, _ = two_choice_board()
    first = manager.decide(board, squad, CFG)
    assert first.buy
    row = board.rows([first.buy[0]])[0]
    rival = next(int(board.ids[r]) for r in np.argsort(-board.ep[:, 0]) if board.posn[r] == board.posn[row] and board.price[r] <= board.price[row]
                 and int(board.ids[r]) not in squad.paid and r != row and board.team[r] not in board.team[board.rows(list(squad.paid))])
    for edge, stays in ((0.05, True), (2.0, False)):
        ep = board.ep.copy()
        ep[board.rows([rival])[0]] = ep[row] + edge             # someone else is now a touch, or a lot, better each week
        later = Board(board.season, board.gw, board.ids, ep, board.price, board.posn, board.team)
        assert rival in manager.decide(later, squad, CFG).buy, "without the earlier advice he'd be the pick"
        d = manager.decide(later, squad, CFG, standing=first.advice)
        assert (d.buy == first.buy) is stays and (rival in d.buy) is not stays


def test_advice_that_can_no_longer_be_followed_is_dropped():
    board, squad, _, _ = two_choice_board()
    first = manager.decide(board, squad, CFG)
    price = board.price.copy()
    price[board.rows(first.buy)] += 100                         # priced out since
    later = Board(board.season, board.gw, board.ids, board.ep, price, board.posn, board.team)
    d = manager.decide(later, squad, CFG, standing=first.advice)
    assert not set(first.buy) & set(d.buy)
    gone = manager.Advice(sell=(10**6,), buy=(first.buy[0],))   # advice about a player he doesn't own
    assert manager.decide(board, squad, CFG, standing=gone).buy == first.buy


def test_a_chip_already_advised_for_this_week_is_not_moved_for_next_to_nothing():
    board = make_board(3, weeks=3, gw=17)
    board.ep = board.ep.mean(1, keepdims=True).repeat(3, 1)     # identical weeks: when it's played hardly matters
    squad = manager.first_squad(board, CFG).after
    squad.chips_played = {"wc": [4], "tc": [3], "fh": [5]}
    for gw in (17, 18):
        assert manager.decide(board, squad, CFG, standing=manager.Advice(chips={gw: "bb"})).chip_plan == {gw: "bb"}


def test_a_transfer_left_over_after_the_last_gameweek_is_worth_nothing():
    board = make_board(3, weeks=1, gw=38)
    squad = cheap_squad(board)
    rows = board.rows(list(squad.paid))
    ep = np.full_like(board.ep, 0.1)
    ep[rows] = 4.0
    new = next(i for i in range(len(ep)) if board.posn[i] == 2 and i not in rows and board.team[i] not in board.team[rows])
    ep[new], squad.bank = 4.6, 50.0                       # +0.6 in the XI and +0.6 with the armband, in the last gameweek there is
    d = manager.decide(Board(board.season, 38, board.ids, ep, board.price, board.posn, board.team), squad, CFG, use_chips=False)
    assert d.buy == [int(board.ids[new])]


def test_a_free_hit_keeps_your_own_players_at_their_selling_price():
    board = make_board(2)
    squad = cheap_squad(board)
    squad.paid = {e: p - 1.0 for e, p in squad.paid.items()}       # each has risen £1.0m: he sells for £0.5m less than he costs
    squad.bank = 0.0
    desk = manager.Desk(board, squad, CFG)
    ep = np.where(desk.full.owned, 5.0, 0.0)              # the best Free Hit team is the one he already has
    fielded, _ = planner.one_week(ep, desk.full, desk.budget, CFG)
    assert set(fielded) == set(np.flatnonzero(desk.full.owned))


def test_four_from_one_club_can_stay_until_the_next_transfer():
    board = make_board(6)
    squad = cheap_squad(board)
    rows, team = board.rows(list(squad.paid)), board.team.copy()
    team[rows] = 100 + np.arange(15) // 3                 # three from each of five clubs, then one of them moves in January
    team[rows[0]] = team[rows[14]]
    moved = Board(board.season, 24, board.ids, board.ep, board.price, board.posn, team)
    desk = manager.Desk(moved, squad, CFG)
    hold = desk.solve(transfers_now=0)
    assert hold is not None and not len(hold.buy)         # FPL: "the squad can remain as it is"
    assert desk.solve({0: "fh"}) is not None
    after = moved.team[moved.rows(list(manager.decide(moved, squad, CFG, use_chips=False).after.paid))]
    assert np.unique(after, return_counts=True)[1].max() <= 3     # "back under the limit when making their next transfer"


def test_walk_follows_from_the_first_decision():
    board = make_board(6)
    first = manager.decide(board, cheap_squad(board), CFG)
    steps = manager.walk(board, first, 3, CFG)
    assert steps[0] is first and [d.gw for d in steps] == [10, 11, 12]
    for before, after in zip(steps, steps[1:]):
        if after.chip != "fh":
            assert set(after.after.paid) == (set(before.after.paid) - set(after.sell)) | set(after.buy)


def test_transfer_options_are_distinct_and_ranked():
    board = make_board(8)
    options = manager.transfer_options(manager.Desk(board, cheap_squad(board), CFG), 4)
    gains = [o["gain"] for o in options]
    assert len({o["in"] for o in options}) == len(options) == 4
    assert all(a >= b - 0.1 for a, b in zip(gains, gains[1:])) and gains[0] > 0


def test_players_without_projections_still_fill_a_squad_place():
    board = make_board(9)
    squad = cheap_squad(board)
    gone = next(e for e in squad.paid if board.posn[board.rows([e])[0]] == 1)
    row = board.rows([gone])[0]
    info = {gone: (float(board.price[row]), 1, board.team[row])}
    keep = board.ids != gone
    fewer = Board(board.season, board.gw, board.ids[keep], board.ep[keep], board.price[keep], board.posn[keep], board.team[keep])
    d = manager.decide(fewer.with_missing(info), squad, CFG)
    assert_legal(fewer.with_missing(info), list(d.after.paid), d.after.bank)


def squad_for_scoring():
    posn = np.array([0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 0, 1, 2, 3])       # 4-4-2, bench GKP DEF MID FWD
    return posn, list(range(11)), [11, 12, 13, 14], np.arange(1.0, 16.0)


def test_scoring_auto_subs_keep_the_formation_legal():
    posn, xi, bench, points = squad_for_scoring()
    minutes = np.full(15, 90.0)
    minutes[[1, 2]] = 0                                                   # two of four defenders missing
    total, final, armband = planner.score(xi, 9, 10, bench, posn, points, minutes)
    assert 12 in final and 13 in final and armband == 9                   # a defender must come on first, then any outfielder
    assert total == sum(points[j] for j in final) + points[9]


def test_scoring_vice_captain_and_chips():
    posn, xi, bench, points = squad_for_scoring()
    minutes = np.full(15, 90.0)
    plain = planner.score(xi, 9, 10, bench, posn, points, minutes)[0]
    assert planner.score(xi, 9, 10, bench, posn, points, minutes, "tc")[0] == plain + points[9]
    assert planner.score(xi, 9, 10, bench, posn, points, minutes, "bb")[0] == plain + points[bench].sum()
    minutes[9] = 0
    assert planner.score(xi, 9, 10, bench, posn, points, minutes)[2] == 10
    minutes[10] = 0
    assert planner.score(xi, 9, 10, bench, posn, points, minutes)[2] is None


def test_a_missing_keeper_is_only_replaced_by_the_other_keeper():
    posn, xi, bench, points = squad_for_scoring()
    minutes = np.full(15, 90.0)
    minutes[[0, 11]] = 0
    _, final, _ = planner.score(xi, 9, 10, bench, posn, points, minutes)
    assert 0 in final and not set(final) & {12, 13, 14}


def test_a_problem_with_no_legal_answer_returns_none():
    board = make_board(0)
    p = Problem(board.ep, board.price + 50, board.posn, board.team)
    assert planner.solve(p, CFG) is None
