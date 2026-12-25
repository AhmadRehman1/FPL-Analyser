"""Rebuild or extend the engine's committed history (data/engine/*.parquet).

    PYTHONPATH=src python scripts/engine_build_history.py add-season
        Once a season has finished: append it, straight from the FPL API and football-data.co.uk.
        Run it before FPL resets for the new season in July. This is the only yearly chore.

    PYTHONPATH=src python scripts/engine_build_history.py rebuild
        Recreate the completed seasons from their public archives: vaastav/Fantasy-Premier-League for
        FPL, football-data.co.uk for odds, olbauday/FPL-Core-Insights for injury flags.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fpl_quant.engine import history, odds  # noqa: E402

FPL_ARCHIVE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
FLAG_ARCHIVE = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data"
SEASONS = [f"{y}-{str(y + 1)[2:]}" for y in range(2016, 2026)]
FIRST_ODDS = 2014
FLAG_FILES = {"2024-25": "2024-2025/playerstats/playerstats.csv", "2025-26": "2025-2026/playerstats.csv"}


def csv(url: str) -> pd.DataFrame:
    body = history.get(url, timeout=90).content
    for encoding in ("utf-8", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(body), encoding=encoding, on_bad_lines="skip", low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"unreadable: {url}")


def season_players(season: str, team_names: dict[tuple[str, int], str]) -> pd.DataFrame:
    """One archived season in the engine's shape."""
    df = csv(f"{FPL_ARCHIVE}/{season}/gws/merged_gw.csv")
    who = csv(f"{FPL_ARCHIVE}/{season}/players_raw.csv").rename(columns={"id": "element"})
    df = df.merge(who[["element", "code", "element_type"]], on="element", how="left").dropna(subset=["fixture", "round", "code"])
    df = df[df.element_type.isin([1, 2, 3, 4])].reset_index(drop=True)       # 2024-25 also had assistant managers
    df["season"], df["gw"] = season, df["round"].astype(int)
    if season == "2019-20":
        df["gw"] = np.where(df.gw >= 39, df.gw - 9, df.gw)      # the season resumed as gameweeks 39-47: the original 30-38
    df["was_home"] = df.was_home.astype(str).str.lower().eq("true")
    # each side's opponent is the other side's club, which survives mid-season moves
    home = df[~df.was_home].groupby("fixture").opponent_team.agg(lambda s: s.mode().iloc[0])
    away = df[df.was_home].groupby("fixture").opponent_team.agg(lambda s: s.mode().iloc[0])
    club = np.where(df.was_home, df.fixture.map(home), df.fixture.map(away))
    df["team"] = [team_names[(season, int(t))] for t in club]
    df["opp"] = [team_names[(season, int(t))] for t in df.opponent_team]
    df["pos"] = df.element_type.map({1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"})
    df["kickoff"], df["price"] = df.kickoff_time, df.value / 10
    return history.tidy(history.add_crowd(df, df.selected, df.transfers_in, df.transfers_out))


def all_team_names() -> dict[tuple[str, int], str]:
    names = {(r.season, int(r.team)): r.team_name for r in csv(f"{FPL_ARCHIVE}/master_team_list.csv").itertuples()}
    for season in SEASONS[3:]:
        names |= {(season, int(r.id)): r.name for r in csv(f"{FPL_ARCHIVE}/{season}/teams.csv").itertuples(index=False)}
    return {k: history.TEAM_ALIASES.get(v, v) for k, v in names.items()}


def season_flags(season: str) -> pd.DataFrame:
    """The archive's row for a gameweek is the last one taken before the next deadline."""
    df = csv(f"{FLAG_ARCHIVE}/{FLAG_FILES[season]}")
    flag = [history.flag_value(s, c) for s, c in zip(df.status, pd.to_numeric(df.chance_of_playing_next_round, errors="coerce"))]
    out = pd.DataFrame({"season": season, "g0": df.gw + 1, "element": df.id, "flag": flag, "pen": df.penalties_order})
    return out[(out.flag != 0) | out.pen.notna()].drop_duplicates(["g0", "element"])


def tidy_matches(frames: list[pd.DataFrame]) -> pd.DataFrame:
    m = pd.concat(frames, ignore_index=True).dropna(subset=["lh", "hg"])
    for c in ("hg", "ag", "lh", "la"):
        m[c] = m[c].astype("float32").round(4)
    m["date"] = pd.to_datetime(m.date).astype("datetime64[us]")
    return m.sort_values(["date", "home"]).reset_index(drop=True)


def tidy_flags(f: pd.DataFrame) -> pd.DataFrame:
    f = f.astype({"flag": "int16", "g0": "int16", "element": "int32", "pen": "float32"})
    return f.sort_values(["season", "g0", "element"]).reset_index(drop=True)


def rebuild(folder: Path) -> None:
    names = all_team_names()
    players = pd.concat([season_players(s, names) for s in SEASONS], ignore_index=True)
    codes = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(FIRST_ODDS, 2026)]
    matches = tidy_matches([odds.matches_from_csv(csv(f"{history.ODDS_URL}/mmz4281/{c}/E0.csv"), f"20{c[:2]}-{c[2:]}") for c in codes])
    write(folder, players, matches, tidy_flags(pd.concat([season_flags(s) for s in FLAG_FILES], ignore_index=True)))


def add_season(folder: Path) -> None:
    now = history.fetch_current()
    unfinished = [e for e, v in now.events.items() if not v["finished"]]
    if unfinished:
        raise SystemExit(f"{now.season} still has {len(unfinished)} gameweeks to play")
    old = history.load(folder)
    if now.season in set(history.read_parquet(folder / "history.parquet").season):
        raise SystemExit(f"{now.season} is already in the history")
    write(folder, pd.concat([old.players, now.players], ignore_index=True), tidy_matches([old.matches, now.matches]), tidy_flags(old.flags))
    (folder / f"flags_{now.season}.csv").unlink(missing_ok=True)      # now part of flags.parquet


def write(folder: Path, players: pd.DataFrame, matches: pd.DataFrame, flags: pd.DataFrame) -> None:
    players = history.tidy(players)
    check = players.groupby("season").agg(fixtures=("fixture", "nunique"), clubs=("team", "nunique"), players=("code", "nunique"))
    print(check.to_string())
    if not ((check.fixtures == 380).all() and (check.clubs == 20).all()):
        raise SystemExit("a season is incomplete: nothing written")
    history.write_parquet(players, folder / "history.parquet")
    history.write_parquet(matches, folder / "matches.parquet")
    history.write_parquet(flags, folder / "flags.parquet")


if __name__ == "__main__":
    commands = {"rebuild": rebuild, "add-season": add_season}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]](Path(sys.argv[2]) if len(sys.argv) > 2 else history.DATA_DIR)
