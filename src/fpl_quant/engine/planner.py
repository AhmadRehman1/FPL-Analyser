"""Transfers and line-ups over the coming gameweeks, as one exact optimisation (HiGHS).

The objective is points actually scored: the XI, the captain twice, the bench at the rate it gets
used, minus hits, with later weeks discounted. So an upgrade only counts for the weeks he would
play, and a dead bench spot is worth what it costs you and no more.

Only the first week's moves are ever acted on, so only that week is solved in whole players.
Relaxing the later weeks makes a solve about 80x faster and rarely changes this week's move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .rules import HIT, QUOTA, XI_MAX, XI_MIN


@dataclass(frozen=True)
class Settings:
    """Chosen on 2020-25 seasons; every nearby setting scores within noise (docs/ENGINE.md)."""
    horizon: int = 8
    decay: float = 0.86                 # what a projected point is worth per extra week of waiting
    ft_value: float = 1.5               # points a saved free transfer is worth at the end of the plan
    max_hits: int = 1
    bench: tuple[float, float, float, float] = (0.05, 0.22, 0.08, 0.03)   # keeper, then 1st-3rd sub
    exact_weeks: int = 1
    gap: float = 2e-3                   # of the plan's value: about half a point over the whole horizon
    time_limit: float = 6.0


@dataclass
class Problem:
    """One manager at one deadline. Arrays are aligned: row i is the same player throughout."""
    ep: np.ndarray            # (players, weeks) expected points
    price: np.ndarray
    posn: np.ndarray          # 0 GKP, 1 DEF, 2 MID, 3 FWD
    team: np.ndarray
    owned: np.ndarray | None = None      # bool; None builds a squad from scratch
    sell: np.ndarray | None = None       # what each owned player would fetch
    bank: float = 0.0
    ft: int = 1
    max_ft: int = 5
    budget: float = 100.0
    chip_keeps_ft: bool = True

    def subset(self, k: np.ndarray, weeks: int | None = None) -> Problem:
        pick = lambda a: None if a is None else a[k]  # noqa: E731
        return Problem(self.ep[k][:, :weeks], self.price[k], self.posn[k], self.team[k], pick(self.owned), pick(self.sell),
                       self.bank, self.ft, self.max_ft, self.budget, self.chip_keeps_ft)


@dataclass
class Plan:
    value: float
    squad: np.ndarray         # bool, after this week's moves
    buy: np.ndarray           # row indices
    sell: np.ndarray
    hits: int
    # by week, fractional after the exact weeks
    squads: list[np.ndarray]
    xis: list[np.ndarray]
    captains: list[np.ndarray]


def shortlist(p: Problem, value: np.ndarray, sizes=(8, 26, 32, 16)) -> np.ndarray:
    """The players a good plan could involve: owned, the best by position over the horizon and
    this week, and the best available at each price (which is how money gets freed up)."""
    keep = set() if p.owned is None else set(np.flatnonzero(p.owned).tolist())
    for pos in range(4):
        i = np.flatnonzero(p.posn == pos)
        keep |= set(i[np.argsort(-value[i], kind="stable")][:sizes[pos]].tolist())
        keep |= set(i[np.argsort(-p.ep[i, 0], kind="stable")][:sizes[pos] // 3].tolist())
        by_price, best = i[np.lexsort((-value[i], p.price[i]))], -np.inf
        for j in by_price:
            if value[j] > best + 1e-9:
                keep.add(int(j))
                best = value[j]
        keep |= set(by_price[:3].tolist())
    return np.array(sorted(keep))


def horizon_value(ep: np.ndarray, decay: float) -> np.ndarray:
    return (ep * decay ** np.arange(ep.shape[1])).sum(axis=1)


class _Rows:
    """Sparse constraint rows, added in blocks."""

    def __init__(self) -> None:
        self.r: list[np.ndarray] = []
        self.c: list[np.ndarray] = []
        self.v: list[np.ndarray] = []
        self.lo: list[np.ndarray] = []
        self.hi: list[np.ndarray] = []
        self.n = 0

    def add(self, count: int, terms, low, high) -> None:
        for row, col, val in terms:
            self.r.append(self.n + row)
            self.c.append(col)
            self.v.append(np.broadcast_to(np.asarray(val, float), col.shape))
        self.lo.append(np.broadcast_to(np.asarray(low, float), count))
        self.hi.append(np.broadcast_to(np.asarray(high, float), count))
        self.n += count

    def build(self, width: int) -> LinearConstraint:
        a = sp.csr_matrix((np.concatenate(self.v), (np.concatenate(self.r), np.concatenate(self.c))), shape=(self.n, width))
        return LinearConstraint(a, np.concatenate(self.lo), np.concatenate(self.hi))


def solve(p: Problem, cfg: Settings = Settings(), *, chips: dict[int, str] | None = None, transfers_now: int | None = None,
          ban_buys: np.ndarray | None = None, exactly: tuple[np.ndarray, np.ndarray] | None = None,
          exact_weeks: int | None = None) -> Plan | None:
    """The best plan, or None if the constraints can't be met.

    `chips` maps a week (0 = this one) to wc / fh / bb / tc. A Free Hit week is left out of the
    objective: its one-off squad is a separate problem (see one_week()).
    `transfers_now` caps this week's transfers; `ban_buys` rules out buying players this week;
    `exactly` fixes this week's transfers to (players sold, players bought).
    """
    chips = chips or {}
    n, weeks = p.ep.shape
    i, zero = np.arange(n), np.zeros(n, int)
    fresh = p.owned is None
    owned = np.zeros(n) if p.owned is None else p.owned.astype(float)
    fetch = p.price if p.sell is None else np.where(owned > 0, p.sell, p.price)
    club, club_row = np.unique(p.team, return_inverse=True)
    exact = cfg.exact_weeks if exact_weeks is None else exact_weeks
    bench = np.where(p.posn == 0, cfg.bench[0], np.mean(cfg.bench[1:]))

    # per week: squad, xi, captain, buy, sell (n each). Then free transfers, hits, bank.
    width = 5 * n * weeks + (weeks + 1) + 2 * weeks
    squad, xi, cap, buy, sell = (lambda t, k=k: (5 * t + k) * n + i for k in range(5))
    ft, hits = 5 * n * weeks, 5 * n * weeks + weeks + 1
    bank = hits + weeks
    any_move = width                # one more, at the end: 1 if there is any transfer this week
    cost, low, high, integer = np.zeros(width + 1), np.zeros(width + 1), np.ones(width + 1), np.r_[np.zeros(width), 1]
    rows = _Rows()

    for t in range(weeks):
        chip, w = chips.get(t), cfg.decay ** t
        ep = p.ep[:, t] * w * (chip != "fh")
        bench_rate = np.ones(n) if chip == "bb" else bench
        cost[squad(t)], cost[xi(t)] = -bench_rate * ep, -(1 - bench_rate) * ep
        cost[cap(t)] = -ep * (2 if chip == "tc" else 1)
        integer[squad(t)] = t < exact
        rows.add(4, [(p.posn, squad(t), 1)], QUOTA, QUOTA)
        rows.add(4, [(p.posn, xi(t), 1)], XI_MIN, XI_MAX)
        rows.add(1, [(zero, xi(t), 1)], 11, 11)
        rows.add(1, [(zero, cap(t), 1)], 1, 1)
        over = np.maximum(np.bincount(club_row, owned) - 3, 0)
        if t == 0 and over.any():   # a real-life move left four from one club, which is allowed until the next transfer
            rows.add(len(club), [(club_row, squad(0), 1), (np.arange(len(club)), np.full(len(club), any_move), over)], 0, 3 + over)
            rows.add(1, [(zero, buy(0), 1), (np.zeros(1, int), np.array([any_move]), -15)], -np.inf, 0)
        else:
            rows.add(len(club), [(club_row, squad(t), 1)], 0, 3)
        rows.add(n, [(i, xi(t), 1), (i, squad(t), -1)], -np.inf, 0)
        rows.add(n, [(i, cap(t), 1), (i, xi(t), -1)], -np.inf, 0)
        high[bank + t] = 400
        high[ft + t + 1], high[hits + t] = p.max_ft, cfg.max_hits
        if t == 0:
            low[ft] = high[ft] = p.ft
            high[buy(0)[owned > 0]] = 0     # with free transfers, selling a player and buying him back would cost nothing
        one = np.zeros(1, int)
        if fresh and t == 0:
            rows.add(n, [(i, squad(0), 1), (i, buy(0), -1)], 0, 0)
            rows.add(1, [(zero, squad(0), p.price), (one, np.array([bank]), 1)], p.budget, p.budget)
            high[sell(0)], high[hits], low[ft + 1], high[ft + 1] = 0, 0, 1, 1
            continue
        moves = [(i, squad(t), 1), (i, buy(t), -1), (i, sell(t), 1)]
        money = [(one, np.array([bank + t]), 1), (zero, sell(t), -fetch), (zero, buy(t), p.price)]
        if t:
            moves.append((i, squad(t - 1), -1))
            money.append((one, np.array([bank + t - 1]), -1))
        rows.add(n, moves, 0 if t else owned, 0 if t else owned)
        rows.add(1, money, 0 if t else p.bank, 0 if t else p.bank)
        two, three = np.zeros(2, int), np.zeros(3, int)
        if chip in ("wc", "fh"):
            high[hits + t] = 0
            if chip == "fh":
                high[buy(t)] = high[sell(t)] = 0
            if p.chip_keeps_ft:
                rows.add(1, [(two, np.array([ft + t + 1, ft + t]), [1, -1])], -np.inf, 0)
            else:
                high[ft + t + 1] = 1
        else:   # hits >= buys - free transfers;  next week's = this week's - buys + hits + 1, at most max_ft
            rows.add(1, [(two, np.array([hits + t, ft + t]), 1), (zero, buy(t), -1)], 0, np.inf)
            rows.add(1, [(three, np.array([ft + t + 1, ft + t, hits + t]), [1, -1, -1]), (zero, buy(t), 1)], -np.inf, 1)
            low[ft + t + 1], cost[hits + t] = 1, HIT * w

    if transfers_now is not None and not fresh:
        rows.add(1, [(zero, buy(0), 1)], 0, transfers_now)
    if ban_buys is not None and len(ban_buys):
        high[buy(0)[ban_buys]] = 0
    if exactly is not None:
        for move, chosen in zip((sell(0), buy(0)), exactly):
            high[move] = 0
            low[move[chosen]] = high[move[chosen]] = 1
    cost[ft + weeks] -= cfg.ft_value * cfg.decay ** (weeks - 1)
    res = milp(cost, constraints=rows.build(width + 1), integrality=integer, bounds=Bounds(low, high),
               options={"time_limit": cfg.time_limit, "mip_rel_gap": cfg.gap})
    if res.x is None:
        return None
    x = res.x
    none = np.array([], int)
    return Plan(
        value=float(-res.fun), squad=x[squad(0)] > 0.5, hits=int(round(x[hits])),
        buy=none if fresh else np.flatnonzero(x[buy(0)] > 0.5), sell=none if fresh else np.flatnonzero(x[sell(0)] > 0.5),
        squads=[x[squad(t)] for t in range(weeks)], xis=[x[xi(t)] for t in range(weeks)], captains=[x[cap(t)] for t in range(weeks)],
    )


def one_week(ep: np.ndarray, p: Problem, budget: float, cfg: Settings = Settings()) -> tuple[np.ndarray, float]:
    """The best squad for a single week (a Free Hit): its row indices and its XI + captain points."""
    price = p.price if p.owned is None or p.sell is None else np.where(p.owned, p.sell, p.price)    # keeping your own player costs what he'd fetch
    single = Problem(ep[:, None], price, p.posn, p.team, budget=budget)
    k = shortlist(single, ep, sizes=(6, 20, 24, 14))
    plan = solve(single.subset(k), Settings(1, 1.0, 0.0, 0, cfg.bench, 1, cfg.gap, cfg.time_limit))
    if plan is None:
        return np.array([], int), 0.0
    xi, captain, _, _ = lineup(ep, p.posn, k[plan.squad])
    return k[plan.squad], float(ep[xi].sum() + ep[captain])


def lineup(ep: np.ndarray, posn: np.ndarray, squad: np.ndarray) -> tuple[list[int], int, int, list[int]]:
    """Best legal XI, captain, vice, and the bench in substitution order (keeper first)."""
    order = sorted((int(j) for j in squad), key=lambda j: (-ep[j], j))
    xi: list[int] = []
    for pos in range(4):
        xi += [j for j in order if posn[j] == pos][:XI_MIN[pos]]
    count = [sum(posn[j] == pos for j in xi) for pos in range(4)]
    for j in order:
        if len(xi) == 11:
            break
        if j not in xi and count[posn[j]] < XI_MAX[posn[j]]:
            xi.append(j)
            count[posn[j]] += 1
    bench = [j for j in order if j not in xi]
    ranked = sorted(xi, key=lambda j: (-ep[j], j))
    return xi, ranked[0], ranked[1], [j for j in bench if posn[j] == 0] + [j for j in bench if posn[j] != 0]


def score(xi: list[int], captain: int, vice: int, bench: list[int], posn: np.ndarray, points: np.ndarray,
          minutes: np.ndarray, chip: str | None = None) -> tuple[float, list[int], int | None]:
    """Official scoring: (points, who counted, who wore the armband)."""
    final = list(xi)
    if chip == "bb":
        final += bench
    else:
        for sub in bench:
            if minutes[sub] <= 0:
                continue
            for out in [j for j in final if minutes[j] <= 0]:
                if (posn[out] == 0) != (posn[sub] == 0):
                    continue
                shape = [sum(posn[j] == pos for j in final) - (posn[out] == pos) + (posn[sub] == pos) for pos in range(4)]
                if all(shape[pos] >= XI_MIN[pos] for pos in range(4)):
                    final[final.index(out)] = sub
                    break
    armband = captain if minutes[captain] > 0 else vice if minutes[vice] > 0 else None
    extra = 0.0 if armband is None else (2 if chip == "tc" else 1) * points[armband]
    return float(sum(points[j] for j in final) + extra), final, armband
