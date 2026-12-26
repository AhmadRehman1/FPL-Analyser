"""One manager's decision at one deadline: transfers, line-up, captain and chip.

decide() is what the live run calls and what the backtest replays. Nothing in here knows which.

Chips are an option problem: playing one now gives up a possibly better week later. Weeks inside
the horizon are valued from the plan itself. Weeks beyond it are worth the optimal-stopping value
of the chip's own history (data/engine/calibration.json). All chips are then assigned to weeks
together, one per week, so two that are about to expire don't fight over the same gameweek. The
best few schedules are solved in full, with transfers that build towards each chip, and compared.
"""

from __future__ import annotations

import functools
import itertools
import json
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from . import planner, rules
from .history import DATA_DIR
from .planner import Problem, Settings

WILDCARD_BAR = (12.0, 1.2)   # points a Wildcard must add: with 8+ gameweeks left to use it, and in the last
PATIENCE = 0.97              # a later week's chip value counts this much per week of waiting
SCHEDULES = 4                # chip schedules worth re-planning the transfers around
SWITCH = 1.0                 # points a new plan must add to replace the advice already given for a deadline


@dataclass
class Board:
    """The projections as they stand at one deadline. Row i is the same player in every array."""
    season: str
    gw: int
    ids: np.ndarray       # FPL element ids
    ep: np.ndarray        # (players, weeks), week 0 = `gw`
    price: np.ndarray
    posn: np.ndarray
    team: np.ndarray

    @classmethod
    def from_projections(cls, proj: pd.DataFrame, season: str, gw: int, horizon: int, info: pd.DataFrame | None = None) -> Board:
        """`proj` is model.predict() output for one deadline. `info` (element -> price, posn, team)
        adds players with no fixture in the horizon, who still take up a place in a squad."""
        weeks = list(range(gw, min(gw + horizon, rules.LAST_GW + 1)))
        ep = proj.pivot_table(index="element", columns="gw", values="ep", aggfunc="sum").reindex(columns=weeks)
        first = proj.sort_values("h", kind="stable").drop_duplicates("element").set_index("element")[["price", "posn", "team"]]
        if info is not None:
            first = pd.concat([first, info.loc[info.index.difference(first.index), ["price", "posn", "team"]]])
        ep = ep.reindex(first.index).fillna(0.0)
        return cls(season, gw, first.index.to_numpy(), ep.to_numpy(), first.price.to_numpy(float).round(1),
                   first.posn.to_numpy(int), first.team.to_numpy())

    def rows(self, ids) -> np.ndarray:
        index = {e: i for i, e in enumerate(self.ids)}
        return np.array([index[e] for e in ids], dtype=int)

    def with_missing(self, extra: dict[int, tuple[float, int, str]]) -> Board:
        """Add players (id -> price, position, club) the projections don't cover, at zero points."""
        have = set(self.ids.tolist())
        new = [(e, *v) for e, v in extra.items() if e not in have]
        if not new:
            return self
        ids, price, posn, team = zip(*new)
        return replace(self, ids=np.r_[self.ids, ids], price=np.r_[self.price, price], posn=np.r_[self.posn, posn],
                       team=np.r_[self.team, team], ep=np.vstack([self.ep, np.zeros((len(new), self.ep.shape[1]))]))

    def ahead(self, weeks: int) -> Board:
        """The same projections, looked at from `weeks` gameweeks later."""
        return replace(self, gw=self.gw + weeks, ep=self.ep[:, weeks:])


@dataclass
class Squad:
    """A manager's state between deadlines."""
    paid: dict[int, float]                                       # element id -> price paid
    bank: float = 0.0
    ft: int = 1
    chips_played: dict[str, list[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Advice:
    """What a manager has already been told to do for a deadline."""
    sell: tuple[int, ...] = ()
    buy: tuple[int, ...] = ()
    chips: dict[int, str] = field(default_factory=dict)          # gameweek -> chip


@dataclass
class Decision:
    gw: int
    chip: str | None
    buy: list[int]
    sell: list[int]
    hits: int
    after: Squad                 # the squad that carries on (a Free Hit's one-off team doesn't)
    fielded: list[int]           # the 15 who play this week
    xi: list[int]
    captain: int
    vice: int
    bench: list[int]             # substitution order, keeper first
    expected: float              # projected points this week, hits taken off
    value: float                 # plan value over the horizon
    chip_plan: dict[int, str] = field(default_factory=dict)          # gameweek -> chip
    chip_values: dict[str, dict] = field(default_factory=dict)       # chip -> now, later, by_week, expires

    @property
    def advice(self) -> Advice:
        return Advice(tuple(self.sell), tuple(self.buy), self.chip_plan)


@functools.lru_cache(maxsize=1)
def calibration() -> dict:
    """Measured once from out-of-sample projections (scripts/engine_calibration.py)."""
    return json.loads((DATA_DIR / "calibration.json").read_text())


@functools.lru_cache(maxsize=None)
def stopping_value(chip: str, weeks_left: int, late: bool) -> float:
    """Expected value of still holding a chip with `weeks_left` unseen gameweeks to choose from."""
    if weeks_left <= 0:
        return 0.0
    draws, value = np.array(calibration()["chip_values"][f"{chip}_{'late' if late else 'early'}"]), 0.0
    for _ in range(weeks_left):
        value = float(np.maximum(draws, value).mean())
    return value


def problem(board: Board, squad: Squad) -> tuple[Problem, np.ndarray]:
    """The squad as a planner problem, and what each row would sell for."""
    owned = np.isin(board.ids, list(squad.paid))
    sell = board.price.copy()
    for row in np.flatnonzero(owned):
        sell[row] = rules.selling_price(board.price[row], squad.paid[int(board.ids[row])])
    return Problem(board.ep, board.price, board.posn, board.team, owned, sell, squad.bank, squad.ft,
                   rules.max_free_transfers(board.season), chip_keeps_ft=rules.chip_keeps_transfers(board.season)), sell


class Desk:
    """A squad's planning problem, cut down to the players that matter. Each question is solved once."""

    def __init__(self, board: Board, squad: Squad, cfg: Settings) -> None:
        self.weeks = min(cfg.horizon, board.ep.shape[1], rules.LAST_GW - board.gw + 1)
        if board.gw + self.weeks > rules.LAST_GW:       # the plan ends with the season: a transfer saved past it is worth nothing
            cfg = replace(cfg, ft_value=0.0)
        self.board, self.squad, self.cfg = board, squad, cfg
        self._solved: dict[tuple, planner.Plan | None] = {}
        self.full, self.sell_prices = problem(board, squad)
        value = planner.horizon_value(board.ep[:, :self.weeks], cfg.decay)
        self.k = planner.shortlist(self.full, value)
        self.small = self.full.subset(self.k, self.weeks)
        self.budget = round(float(self.sell_prices[self.full.owned].sum()) + squad.bank, 1)

    def solve(self, chips: dict[int, str] | None = None, *, transfers_now: int | None = None,
              ban_buys: tuple[int, ...] = ()) -> planner.Plan | None:
        key = (tuple(sorted((chips or {}).items())), transfers_now, tuple(sorted(ban_buys)))
        if key not in self._solved:
            self._solved[key] = planner.solve(self.small, self.cfg, chips=chips, transfers_now=transfers_now,
                                              ban_buys=np.array(key[2], int))
        return self._solved[key]

    def follow(self, advice: Advice, chips: dict[int, str]) -> planner.Plan | None:
        """The best plan that starts with the transfers already advised, or None if they can't be made any more."""
        row = {int(e): n for n, e in enumerate(self.board.ids[self.k])}
        if not set(advice.sell) <= set(self.squad.paid) or set(advice.buy) & set(self.squad.paid) or not set(advice.buy) <= set(row):
            return None
        sell, buy = (np.array([row[e] for e in side], int) for side in (advice.sell, advice.buy))
        return planner.solve(self.small, self.cfg, chips=chips, exactly=(sell, buy))

    def ids(self, rows: np.ndarray) -> list[int]:
        return [int(e) for e in self.board.ids[self.k[rows]]]


def value_chips(desk: Desk, base: planner.Plan, available: dict[str, int]) -> dict[str, dict]:
    """What each chip is worth in every gameweek it could be played and that we can see."""
    ep, gw, weeks, out = desk.small.ep, desk.board.gw, desk.weeks, {}
    for chip, last in available.items():
        seen = range(min(weeks, last - gw + 1))
        captain = [float(base.captains[t] @ ep[:, t]) for t in seen]
        if chip == "tc":
            by_week = captain
        elif chip == "bb":
            by_week = [float((base.squads[t] - base.xis[t]).clip(0) @ ep[:, t]) for t in seen]
        elif chip == "fh":
            by_week = [planner.one_week(desk.full.ep[:, t], desk.full, desk.budget, desk.cfg)[1]
                       - float(base.xis[t] @ ep[:, t]) - captain[t] for t in seen]
        else:
            plan = desk.solve({0: "wc"})
            by_week = [plan.value - base.value if plan else -99.0]
        out[chip] = {"now": by_week[0], "by_week": by_week, "expires": last}
    return out


def chip_schedules(values: dict[str, dict], gw: int, weeks: int) -> list[tuple[dict[int, str], float]]:
    """Every way to give each chip its own week (0 = now), best first, with what the chips it holds
    back for a week beyond the horizon are worth."""
    options = {}
    for chip, v in values.items():
        left = v["expires"] - gw            # gameweeks after this one it could still be played
        late = v["expires"] > rules.HALF
        choice: list[tuple[int | None, float]] = [(None, 0.0)]
        if chip == "wc":                    # its value depends on the squad, not the fixture: compare with a falling bar
            bar = WILDCARD_BAR[1] + (WILDCARD_BAR[0] - WILDCARD_BAR[1]) * min(1.0, left / 8) if left else 0.0
            choice += [(0, v["now"])] + [(t, bar) for t in range(1, min(left, weeks - 1) + 1)]
            choice += [(None, bar)] if left >= weeks else []
            v["later"] = bar
        else:
            choice += [(t, x * PATIENCE ** t) for t, x in enumerate(v["by_week"])]
            unseen = left - weeks + 1
            if unseen > 0:
                choice.append((None, PATIENCE * stopping_value(chip, unseen, late)))
            v["later"] = max(x for t, x in choice if t != 0)
        options[chip] = sorted(choice, key=lambda c: -c[1])[:9]
    ranked: dict[tuple, tuple[float, dict[int, str], float]] = {}
    for combo in itertools.product(*options.values()):
        taken = [t for t, _ in combo if t is not None]
        if len(set(taken)) < len(taken):
            continue
        plan = {t: c for c, (t, _) in zip(options, combo) if t is not None}
        if plan.get(0) == "wc" and values["wc"]["now"] <= 0:
            continue
        held = sum(x for t, x in combo if t is None)
        key, total = tuple(sorted(plan.items())), sum(x for _, x in combo)
        if key not in ranked or total > ranked[key][0]:
            ranked[key] = (total, plan, held)
    return [(plan, held) for _, plan, held in sorted(ranked.values(), key=lambda r: -r[0])]


def _worth(desk: Desk, plan: planner.Plan, chips: dict[int, str], values: dict[str, dict], held: float) -> float:
    """A schedule's full value: the re-solved plan, the Free Hit week it leaves out, and the chips held back.

    The plan discounts a later week hard, because projections fade. Waiting for a better chip week
    deserves the milder PATIENCE, so each chip's own value is put back on that footing."""
    total = plan.value + held
    for t, chip in chips.items():
        fade = desk.cfg.decay ** t
        if chip == "wc":
            total += 0.0 if t == 0 else values["wc"]["later"]       # pencilled in, not solved
            continue
        if chip == "fh":
            total += fade * planner.one_week(desk.full.ep[:, t], desk.full, desk.budget, desk.cfg)[1]
        total += values[chip]["by_week"][t] * (PATIENCE ** t - fade)
    return total


def decide(board: Board, squad: Squad, cfg: Settings = Settings(), *, use_chips: bool = True, free_rebuild: bool = False,
           force_chip: str | None = None, standing: Advice | None = None, desk: Desk | None = None) -> Decision:
    """This deadline's move. `free_rebuild` is a gameweek of unlimited transfers (the 2022 World Cup break).

    `standing` is the advice already given for this deadline. Many plans are worth almost the same,
    so without it the smallest update would swap one for another; it stays until something is
    clearly better. Pass a `desk` to reuse what it has already solved."""
    desk = desk or Desk(board, squad, cfg)
    base = desk.solve()
    if base is None:
        raise RuntimeError(f"no legal plan for GW{board.gw}")
    if free_rebuild:
        return _carry_out(desk, desk.solve({0: "wc"}) or base, None, True, {}, {})
    values = value_chips(desk, base, rules.chips_available(board.season, board.gw, squad.chips_played)) if use_chips else {}
    schedules = chip_schedules(values, board.gw, desk.weeks)
    if force_chip:
        schedules = [({t: c for t, c in schedules[0][0].items() if t and c != force_chip} | {0: force_chip}, 0.0)]

    def option(chips: dict[int, str], held: float, follow: Advice | None = None) -> tuple[float, dict[int, str], planner.Plan | None]:
        solved = {t: c for t, c in chips.items() if t == 0 or c != "wc"}    # a Wildcard is decided week by week, not pencilled in
        plan = desk.follow(follow, solved) if follow else desk.solve(solved)
        return (-np.inf if plan is None else _worth(desk, plan, chips, values, held)), chips, plan

    worth, chips, plan = max((option(*s) for s in schedules[:SCHEDULES]), key=lambda o: o[0])
    if standing:
        given = {g - board.gw: c for g, c in standing.chips.items()}
        held = next((h for c, h in schedules if c == given), None)
        if held is not None:
            rebuild = given.get(0) in ("wc", "fh")          # then the squad is picked afresh: only the chip stands
            kept = option(given, held, None if rebuild else standing)
            if kept[0] > worth - SWITCH:
                worth, chips, plan = kept
    return _carry_out(desk, plan or base, chips.get(0), False, chips, values)


def _carry_out(desk: Desk, plan: planner.Plan, chip: str | None, free_rebuild: bool, chips: dict[int, str],
               values: dict[str, dict]) -> Decision:
    board, squad = desk.board, desk.squad
    ep = board.ep[:, 0]
    if chip == "fh":
        fielded, _ = planner.one_week(ep, desk.full, desk.budget, desk.cfg)
        buy, sell, hits = [], [], 0
        after = replace(squad, paid=dict(squad.paid), ft=rules.next_free_transfers(board.season, squad.ft, 0, chip="fh"))
    else:
        buy, sell = desk.ids(plan.buy), desk.ids(plan.sell)
        no_cost = free_rebuild or chip == "wc"
        hits = 0 if no_cost else max(0, len(buy) - squad.ft)
        paid = {e: p for e, p in squad.paid.items() if e not in sell}
        bank = squad.bank + float(desk.sell_prices[board.rows(sell)].sum()) if sell else squad.bank
        for e, row in zip(buy, board.rows(buy) if buy else []):
            paid[e] = float(board.price[row])
            bank -= paid[e]
        ft = rules.next_free_transfers(board.season, squad.ft, len(buy), chip="wc" if no_cost else None)
        after = Squad(paid, round(bank, 1), ft, squad.chips_played)
        if len(paid) != 15 or after.bank < -1e-6:
            raise RuntimeError(f"illegal squad after GW{board.gw}: {len(paid)} players, bank {after.bank}")
        fielded = board.rows(sorted(paid))
    if chip:
        after = replace(after, chips_played={**squad.chips_played, chip: [*squad.chips_played.get(chip, []), board.gw]})
    xi, captain, vice, bench = planner.lineup(ep, board.posn, fielded)
    to_ids = lambda rows: [int(e) for e in board.ids[np.array(rows, int)]]  # noqa: E731
    return Decision(
        gw=board.gw, chip=chip, buy=buy, sell=sell, hits=hits, after=after, fielded=to_ids(fielded), xi=to_ids(xi),
        captain=int(board.ids[captain]), vice=int(board.ids[vice]), bench=to_ids(bench),
        expected=expected_points(ep, xi, captain, bench, chip, desk.cfg) - rules.HIT * hits, value=plan.value,
        chip_plan={board.gw + t: c for t, c in sorted(chips.items())}, chip_values=values,
    )


def expected_points(ep: np.ndarray, xi: list[int], captain: int, bench: list[int], chip: str | None, cfg: Settings) -> float:
    """Projected points for a line-up, counting the bench at the rate it comes on."""
    subs = ep[bench].sum() if chip == "bb" else sum(rate * ep[j] for rate, j in zip(cfg.bench, bench))
    return float(ep[xi].sum() + (2 if chip == "tc" else 1) * ep[captain] + subs)


def first_squad(board: Board, cfg: Settings = Settings()) -> Decision:
    """The opening squad, from scratch."""
    weeks = min(cfg.horizon, board.ep.shape[1])
    p = Problem(board.ep, board.price, board.posn, board.team, max_ft=rules.max_free_transfers(board.season))
    k = planner.shortlist(p, planner.horizon_value(board.ep[:, :weeks], cfg.decay))
    plan = planner.solve(p.subset(k, weeks), cfg)
    if plan is None:
        raise RuntimeError("no legal opening squad")
    rows = k[plan.squad]
    paid = {int(board.ids[r]): float(board.price[r]) for r in rows}
    xi, captain, vice, bench = planner.lineup(board.ep[:, 0], board.posn, rows)
    to_ids = lambda r: [int(e) for e in board.ids[np.array(r, int)]]  # noqa: E731
    return Decision(board.gw, None, [], [], 0, Squad(paid, round(p.budget - sum(paid.values()), 1), 1), to_ids(rows), to_ids(xi),
                    int(board.ids[captain]), int(board.ids[vice]), to_ids(bench),
                    expected_points(board.ep[:, 0], xi, captain, bench, None, cfg), plan.value)


def walk(board: Board, first: Decision, weeks: int, cfg: Settings = Settings()) -> list[Decision]:
    """The plan week by week on today's projections: each decision starts from the squad the last one left."""
    out = [first]
    for t in range(1, min(weeks, board.ep.shape[1])):
        out.append(decide(board.ahead(t), out[-1].after, cfg))
    return out


def transfer_options(desk: Desk, count: int = 5) -> list[dict]:
    """The best single transfers this week, each valued against making none now, with the rest of the plan free to
    adjust. Each option brings in a different player."""
    hold = desk.solve(transfers_now=0)
    banned: tuple[int, ...] = ()
    out: list[dict] = []
    while hold is not None and len(out) < count:
        plan = desk.solve(transfers_now=1, ban_buys=banned)
        if plan is None or len(plan.buy) != 1:
            break
        out.append({"out": desk.ids(plan.sell)[0], "in": desk.ids(plan.buy)[0], "gain": plan.value - hold.value,
                    "hits": max(0, 1 - desk.squad.ft)})
        banned = (*banned, int(plan.buy[0]))
    return out
