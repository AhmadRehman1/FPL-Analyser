"""FPL rules by season: squad shape, free transfers, chip windows, selling price."""

from __future__ import annotations

import math

POSITIONS = ("GKP", "DEF", "MID", "FWD")
POS_INDEX = {p: i for i, p in enumerate(POSITIONS)}
QUOTA = (2, 5, 5, 3)
XI_MIN = (1, 3, 2, 1)
XI_MAX = (1, 5, 5, 3)
GOAL_POINTS = (6, 6, 5, 4)      # a keeper's goal pays 10 since 2025-26, but none is ever projected
CLEAN_SHEET_POINTS = (4, 4, 1, 0)
DEFCON_THRESHOLD = (None, 10, 12, 12)
CHIPS = ("wc", "fh", "bb", "tc")
CHIP_NAMES = {"wc": "wildcard", "fh": "free_hit", "bb": "bench_boost", "tc": "triple_captain"}
API_CHIPS = {"wildcard": "wc", "freehit": "fh", "bboost": "bb", "3xc": "tc"}
LAST_GW = 38
HALF = 19
HIT = 4.0


def has_defcon(season: str) -> bool:
    """Defensive-contribution points started in 2025-26."""
    return season >= "2025-26"


def max_free_transfers(season: str) -> int:
    return 5 if season >= "2024-25" else 2


def chip_keeps_transfers(season: str) -> bool:
    """Since 2024-25 a Wildcard or Free Hit leaves saved free transfers untouched."""
    return season >= "2024-25"


def chip_windows(season: str) -> dict[str, list[tuple[int, int]]]:
    """Each chip's allowances as (first gameweek, last gameweek)."""
    if season >= "2025-26":
        return {c: [(2 if c in ("wc", "fh") else 1, HALF), (HALF + 1, LAST_GW)] for c in CHIPS}
    # 2022-23's first Wildcard expired at the World Cup break
    first_half_end = 16 if season == "2022-23" else HALF
    windows = {
        "wc": [(2, first_half_end), (18 if season == "2022-23" else first_half_end + 1, LAST_GW)],
        "fh": [(2, LAST_GW)], "bb": [(1, LAST_GW)], "tc": [(1, LAST_GW)],
    }
    if season == "2021-22":  # a second Free Hit was added mid-season
        windows["fh"] = [(2, LAST_GW), (2, LAST_GW)]
    return windows


def chips_available(season: str, gw: int, played: dict[str, list[int]]) -> dict[str, int]:
    """chip -> last gameweek it can still be played, for chips open at `gw`.

    `played` maps a chip to the gameweeks it was used in. A use spends the earliest window that
    was open that week.
    """
    out = {}
    for chip, windows in chip_windows(season).items():
        left = list(windows)
        for used in sorted(played.get(chip, [])):
            for w in left:
                if w[0] <= used <= w[1]:
                    left.remove(w)
                    break
        open_now = [w for w in left if w[0] <= gw <= w[1]]
        # Free Hits can't be played in consecutive gameweeks
        if open_now and not (chip == "fh" and (gw - 1) in played.get("fh", [])):
            out[chip] = open_now[0][1]
    return out


def selling_price(now: float, bought: float) -> float:
    """You keep half of any rise, rounded down to 0.1; a fall is taken in full."""
    if now <= bought:
        return round(now, 1)
    return round(bought + math.floor(round((now - bought) * 10) / 2) / 10, 1)


def next_free_transfers(season: str, ft: int, used: int, *, chip: str | None = None) -> int:
    if chip in ("wc", "fh"):
        return ft if chip_keeps_transfers(season) else 1
    return min(max_free_transfers(season), max(ft - used, 0) + 1)
