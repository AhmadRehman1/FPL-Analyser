"""Team news the FPL API doesn't carry: how likely a player is to start, typed in by hand or imported.

One row of `data/engine/news.csv` is one player in one gameweek. A row that can't be read with
certainty is skipped and says why in the run's log; it never stops a run and is never guessed at.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import history, model, rules

PATH = history.DATA_DIR / "news.csv"
FIELDS = ("gw", "element", "player", "start_chance", "reason", "source", "added")
_NAME_AND_CLUB = re.compile(r"(.+?)\s*\(([^()]+)\)")
_CLUBS = {"Manchester City": "Man City", "Manchester United": "Man Utd", "Tottenham Hotspur": "Spurs"}

# What a start is worth, by position (GKP, DEF, MID, FWD). See docs/ENGINE.md, "Team news".
SIXTY = np.array([0.99, 0.95, 0.93, 0.93])          # a starter lasts an hour
COMES_ON = np.array([0.03, 0.70, 0.90, 0.92])       # not starting, he still appears: this times his chance of playing before the news...
COMES_ON_MOST = np.array([0.03, 0.48, 0.72, 0.80])  # ... and never more often than this
SURPRISE = 0.775, 0.3                               # a start nobody expected brings this much of a usual one, rising to all of it at 30%
# what an appearance off the bench brings, as a share of a start by the same player in the same season
OFF_BENCH = {
    "p_play": np.ones(4), "p_60": np.zeros(4), "clean_sheet": np.zeros(4), "defcon": np.array([0.0, 0.01, 0.01, 0.01]),
    "goals": np.array([0.3, 0.27, 0.38, 0.36]), "assists": np.array([0.3, 0.35, 0.38, 0.37]),
    "bonus": np.array([0.0, 0.01, 0.12, 0.27]), "other": np.array([0.3, 0.21, 0.25, 0.25]),
}


@dataclass(frozen=True)
class Item:
    gw: int
    element: int
    start_chance: float     # 0 to 100
    reason: str
    source: str
    added: str              # ISO: a day, or a time in UTC


def warn(message: str) -> None:
    """A yellow note on the workflow run's page."""
    print(f"::warning file=data/engine/news.csv::{message.replace('%', '%25')}", flush=True)


def _fold(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w]+", " ", plain.translate(str.maketrans("øđłı", "odli")).replace("ß", "ss").replace("æ", "ae")).split())


def _number(text: str, what: str, low: int, high: int, *, whole: bool = True) -> float:
    try:
        value = float(text.strip().removesuffix("%"))
    except ValueError:
        raise ValueError(f"{what} is '{text}', not a number") from None
    if not low <= value <= high or whole and value != int(value):        # also turns away nan and inf
        raise ValueError(f"{what} is '{text}'; it has to be {'a whole number ' if whole else ''}from {low} to {high}")
    return value


class _Players:
    """Finds the one player a row means."""

    def __init__(self, bootstrap: dict) -> None:
        clubs = {t["id"]: t for t in bootstrap["teams"]}
        self.club = {}
        for i, t in clubs.items():
            for name in (t["name"], t.get("short_name"), history.TEAM_ALIASES.get(t["name"])):
                if name:
                    self.club[_fold(name)] = i
        for other, name in {**history.TEAM_ALIASES, **_CLUBS}.items():
            if _fold(name) in self.club:
                self.club.setdefault(_fold(other), self.club[_fold(name)])
        self.all = {e["id"]: e for e in bootstrap["elements"] if e["element_type"] <= 4}

    @staticmethod
    def _is(e: dict, name: str) -> bool:
        """Every word given is one of his names."""
        return bool(name) and set(name.split()) <= set(_fold(f"{e['web_name']} {e['first_name']} {e['second_name']}").split())

    def find(self, element: str, player: str) -> int:
        named = _NAME_AND_CLUB.fullmatch(player)
        name = _fold(named[1] if named else player)
        club = self.club.get(_fold(named[2])) if named else None
        if named and club is None:
            raise ValueError(f"no club called '{named[2]}'; use FPL's name for it, like Man City or MCI")
        if element:
            i = int(_number(element, "element", 1, 10**6))
            e = self.all.get(i)
            if e is None:
                raise ValueError(f"no player has the id {i}")
            if player and not (self._is(e, name) and club in (None, e["team"])):
                raise ValueError(f"id {i} is {e['web_name']}, not '{player}'")
            return i
        if not player:
            raise ValueError("it names no player")
        if club is None:
            raise ValueError(f"'{player}' needs an id, or a club after the name, like 'Haaland (Man City)'")
        squad = [e for e in self.all.values() if e["team"] == club and e["status"] != "u"]        # u = has left
        found = [e for e in squad if name in (_fold(e["web_name"]), _fold(f"{e['first_name']} {e['second_name']}"))]
        found = found or [e for e in squad if self._is(e, name)]
        if len(found) != 1:
            many = ", ".join(f"{e['first_name']} {e['second_name']} ({e['id']})" for e in found[:5])
            raise ValueError(f"'{player}' could be {many}: add the id" if found else f"no player matches '{player}'")
        return found[0]["id"]


def _added(text: str, opened: pd.Timestamp, now: pd.Timestamp) -> tuple[pd.Timestamp, str]:
    """When it was heard. Gameweek numbers come round again every season, so this also says which season."""
    if not re.match(r"\d{4}-\d\d-\d\d", text):
        raise ValueError(f"added is '{text}'; write the date like {now:%Y-%m-%d}")
    when = pd.to_datetime(text, utc=True, errors="coerce")
    if pd.isna(when):
        raise ValueError(f"added is '{text}', which is not a date")
    if when > now + pd.Timedelta(days=1):
        raise ValueError(f"added is '{text}', which is in the future")
    if when < opened - pd.Timedelta(days=60):
        raise ValueError(f"it was added on {text}, before this season")
    return when, f"{when:%Y-%m-%d}" if len(text) == 10 else when.isoformat(timespec="seconds")


def parse(text: str, bootstrap: dict, gw: int, *, say: Callable[[str], None] = warn) -> list[Item]:
    """The usable rows for `gw` and later. Every other row is reported through `say`."""
    lines = [(n, line) for n, line in enumerate(text.removeprefix("\ufeff").splitlines(), 1) if line.strip(" ,;\t")]
    if not lines:
        return []
    header = [h.strip().casefold() for h in next(csv.reader([lines[0][1]]))]
    if missing := [f for f in FIELDS if f not in header]:
        say(f"news.csv ignored: its first line must be {','.join(FIELDS)} (missing {', '.join(missing)})")
        return []
    players, now = _Players(bootstrap), pd.Timestamp.now(tz="UTC")
    opened = pd.Timestamp(bootstrap["events"][0]["deadline_time"])
    kept: dict[tuple[int, int], tuple[pd.Timestamp, int, Item]] = {}
    for n, line in lines[1:]:
        try:        # a line at a time, so an unclosed quote can't swallow the rows below it
            cells = next(csv.reader([line], strict=True))
            if len(cells) != len(header):
                raise ValueError(f"it has {len(cells)} columns, not {len(header)}; put quotes around text that has a comma in it")
            row = {k: v.strip() for k, v in zip(header, cells)}
            week = int(_number(row["gw"], "gw", 1, rules.LAST_GW))
            if week < gw:
                raise ValueError(f"GW{week} is over; the next deadline is GW{gw}")
            chance = _number(row["start_chance"], "start_chance", 0, 100, whole=False)
            element = players.find(row["element"], row["player"])
            when, added = _added(row["added"], opened, now)
        except (ValueError, csv.Error) as e:
            say(f"news.csv line {n} skipped: {e}")
            continue
        item, old = Item(week, element, chance, row["reason"], row["source"], added), kept.get((week, element))
        if old:         # the newest word counts; written at the same time, the lower line does
            say(f"news.csv line {n if when < old[0] else old[1]} skipped: line {old[1] if when < old[0] else n} has newer news of the same player")
            if when < old[0]:
                continue
        kept[week, element] = (when, n, item)
    return [item for _, _, item in kept.values()]


def load(bootstrap: dict, gw: int, path: Path = PATH) -> list[Item]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse(text, bootstrap, gw)


def multipliers(posn: np.ndarray | int, p_play: np.ndarray, p_60: np.ndarray, start: np.ndarray | float) -> dict[str, np.ndarray]:
    """What to multiply each part of a projection by when the chance of starting is really `start` (0 to 1).

    The model's own chance that he starts is read back from his chance of lasting an hour. That
    gives what a start is worth to him, and so what he is worth at any other chance of starting.
    """
    expected = np.minimum(p_60 / SIXTY[posn], p_play)
    comes_on = np.minimum(COMES_ON[posn] * p_play, COMES_ON_MOST[posn])
    low, usual = SURPRISE
    full = low + (1 - low) * np.minimum(expected / usual, 1)
    out = {}
    for part, share in OFF_BENCH.items():
        before = expected + (p_play - expected) * share[posn]
        after = start * (1.0 if part == "p_play" else full) + (1 - start) * comes_on * share[posn]
        out[part] = np.divide(after, before, out=np.zeros_like(before), where=before > 0)
    return out


def apply(proj: pd.DataFrame, items: list[Item], info: pd.DataFrame, *, say: Callable[[str], None] = warn) -> tuple[pd.DataFrame, list[dict]]:
    """Projections with the news in them, and what it did to each player."""
    out, done = proj.copy() if items else proj, []
    for item in items:
        who = info.name[item.element] if item.element in info.index else str(item.element)
        rows = proj.index[(proj.element == item.element) & (proj.gw == item.gw)]
        if item.element in info.index and info.flag[item.element] <= -100:
            say(f"news on {who} not used: FPL lists him as out")
            continue
        if rows.empty:
            say(f"news on {who} not used: he has no match in GW{item.gw}, or it is too far ahead to project")
            continue
        old = proj.loc[rows]
        for part, times in multipliers(int(info.posn[item.element]), old.p_play.to_numpy(), old.p_60.to_numpy(), item.start_chance / 100).items():
            out.loc[rows, part] = old[part].to_numpy() * times
        out.loc[rows, "p_60"] = np.minimum(out.p_60[rows], out.p_play[rows])
        out.loc[rows, "appearance"] = out.p_play[rows] + out.p_60[rows]
        others = [c for c in model.COMPONENTS if c != "other"]
        out.loc[rows, "ep"] = np.maximum(out.loc[rows, list(model.COMPONENTS)].sum(axis=1), 0)
        out.loc[rows, "other"] = out.ep[rows] - out.loc[rows, others].sum(axis=1)
        done.append(asdict(item) | {"ep_before": round(float(old.ep.sum()), 2), "ep": round(float(out.ep[rows].sum()), 2)})
    return out, done
