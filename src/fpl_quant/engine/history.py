"""Player-match history: one row per player per fixture, the same shape for every season.

Completed seasons live in committed parquet files (`data/engine/`), so a run never depends on a
third-party archive being up. The season in progress comes from the official FPL API.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests

from . import odds

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "engine"
API = "https://fantasy.premierleague.com/api"
ODDS_URL = "https://www.football-data.co.uk"
HEADERS = {"User-Agent": "Mozilla/5.0 (fpl-quant engine)"}

COLUMNS = [
    "season", "gw", "fixture", "element", "code", "pos", "team", "opp", "was_home", "kickoff",
    "minutes", "total_points", "goals_scored", "assists", "clean_sheets", "goals_conceded", "own_goals",
    "penalties_missed", "penalties_saved", "yellow_cards", "red_cards", "saves", "bonus", "bps",
    "influence", "creativity", "threat", "expected_goals", "expected_assists",
    "clearances_blocks_interceptions", "recoveries", "tackles", "price", "own", "tin", "tout",
]
NUMERIC = COLUMNS[COLUMNS.index("minutes"):]
TEAM_ALIASES = {
    "Hull City": "Hull", "Ipswich Town": "Ipswich", "Coventry City": "Coventry", "Tottenham": "Spurs",
    "Man United": "Man Utd", "Sheffield United": "Sheffield Utd", "Nottingham Forest": "Nott'm Forest",
}


# ---------------------------------------------------------------- committed history

def read_parquet(path: Path) -> pd.DataFrame:
    return duckdb.sql(f"SELECT * FROM read_parquet('{path}')").df()


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("frame", df)
    con.execute(f"COPY frame TO '{path}' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 19, ROW_GROUP_SIZE 60000)")
    con.close()


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Column order, dtypes and row order every reader can rely on."""
    df = df.copy()
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ("gw", "fixture", "element", "code"):
        df[c] = df[c].astype("int32")
    df["was_home"] = df.was_home.astype(bool)
    df["kickoff"] = pd.to_datetime(df.kickoff, utc=True).dt.tz_localize(None).astype("datetime64[us]")
    df = df[COLUMNS].drop_duplicates(["season", "element", "fixture"])
    return df.sort_values(["season", "gw", "kickoff", "code"], kind="stable").reset_index(drop=True)


def add_crowd(df: pd.DataFrame, selected: pd.Series, transfers_in: pd.Series, transfers_out: pd.Series) -> pd.DataFrame:
    """Ownership and transfers as a share of all managers.

    Total ownership / 15 counts the managers, but in a blank gameweek the clubs without a match
    have no rows. Only full gameweeks give the count; it only grows, so carry it across the rest.
    """
    df = df.assign(_s=selected.astype(float), _i=transfers_in.astype(float), _o=transfers_out.astype(float))
    once = df.drop_duplicates(["season", "gw", "element"]).groupby(["season", "gw"])
    managers = (once["_s"].sum() / 15).where(once.team.nunique() >= 20)
    managers = managers.groupby(level=0).cummax().groupby(level=0).ffill().groupby(level=0).bfill()
    n = managers.reindex(pd.MultiIndex.from_frame(df[["season", "gw"]])).to_numpy()
    df["own"], df["tin"], df["tout"] = df._s / n, df._i / n, df._o / n
    return df.drop(columns=["_s", "_i", "_o"])


@dataclass
class History:
    players: pd.DataFrame   # COLUMNS
    matches: pd.DataFrame   # odds.MATCH_COLUMNS
    flags: pd.DataFrame     # season, g0, element, flag, pen: injury flags as they stood before each deadline

    @property
    def fixtures(self) -> pd.DataFrame:
        return fixtures_from_players(self.players, self.matches)


def load(data_dir: Path = DATA_DIR) -> History:
    flags = [read_parquet(data_dir / "flags.parquet")]
    for path in sorted(data_dir.glob("flags_*.csv")):
        flags.append(read_flag_log(path))
    return History(
        players=tidy(read_parquet(data_dir / "history.parquet")),
        matches=read_parquet(data_dir / "matches.parquet"),
        flags=pd.concat(flags, ignore_index=True),
    )


def fixtures_from_players(players: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """season, gw, fixture, home, away, kickoff + the market's expected goals."""
    home = players[players.was_home].groupby(["season", "fixture"], as_index=False).agg(
        gw=("gw", "first"), home=("team", "first"), away=("opp", "first"), kickoff=("kickoff", "first"))
    return add_odds(home, matches)


def add_odds(fixtures: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    price = matches.drop_duplicates(["season", "home", "away"], keep="last")[["season", "home", "away", "lh", "la"]]
    return fixtures.drop(columns=[c for c in ("lh", "la") if c in fixtures]).merge(price, on=["season", "home", "away"], how="left")


# ---------------------------------------------------------------- injury flags
# FPL overwrites a player's status, so the value that stood before a deadline has to be kept.
# Every live run logs the current one; the last write before the deadline is the one that stays.

def flag_value(status: str | None, chance: float | None) -> float:
    """0 = fit, -25/-50/-75 = doubtful, -100 = out."""
    if status in ("i", "s", "u", "n"):
        return -100.0
    if status in (None, "a"):
        return 0.0
    return float(50 if chance is None or np.isnan(chance) else chance) - 100.0


def read_flag_log(path: Path) -> pd.DataFrame:
    """The log stores only flagged players and penalty takers; anyone else in a logged week was fit."""
    df = pd.read_csv(path)
    df["season"] = path.stem.removeprefix("flags_")
    return df[["season", "g0", "element", "flag", "pen"]]


def log_flags(bootstrap: dict, season: str, g0: int, data_dir: Path = DATA_DIR) -> None:
    path = data_dir / f"flags_{season}.csv"
    rows = []
    for e in bootstrap["elements"]:
        flag, pen = flag_value(e["status"], e["chance_of_playing_next_round"]), e.get("penalties_order")
        if flag or pen:
            rows.append({"g0": g0, "element": e["id"], "flag": int(flag), "pen": pen})
    new = pd.DataFrame(rows, columns=["g0", "element", "flag", "pen"])
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old.g0 != g0], new], ignore_index=True)
    new.astype({"pen": "Int64"}).sort_values(["g0", "element"]).to_csv(path, index=False)


# ---------------------------------------------------------------- the season in progress

def get(url: str, *, retries: int = 4, timeout: int = 30) -> requests.Response:
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")


@dataclass
class Current:
    season: str
    bootstrap: dict
    players: pd.DataFrame    # every match played so far, COLUMNS
    fixtures: pd.DataFrame   # the whole season's fixture list, with odds where published
    matches: pd.DataFrame

    @property
    def events(self) -> dict[int, dict]:
        return {e["id"]: e for e in self.bootstrap["events"]}

    @property
    def next_gw(self) -> int | None:
        """The first gameweek whose deadline is still ahead."""
        now = pd.Timestamp.now(tz="UTC")
        ahead = [e["id"] for e in self.bootstrap["events"] if pd.Timestamp(e["deadline_time"]) > now]
        return min(ahead) if ahead else None

    @property
    def finished_gws(self) -> list[int]:
        return [e["id"] for e in self.bootstrap["events"] if e["finished"]]


def season_of(bootstrap: dict) -> str:
    year = int(bootstrap["events"][0]["deadline_time"][:4])
    return f"{year}-{str(year + 1)[2:]}"


def fetch_current(workers: int = 6) -> Current:
    bootstrap = get(f"{API}/bootstrap-static/").json()
    ids = [e["id"] for e in bootstrap["elements"] if e["element_type"] <= 4]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        rows = [row for h in pool.map(lambda i: get(f"{API}/element-summary/{i}/").json()["history"], ids) for row in h]
    season = season_of(bootstrap)
    return build_current(bootstrap, get(f"{API}/fixtures/").json(), rows, fetch_matches(season))


def fetch_matches(season: str) -> pd.DataFrame:
    """This season's results and the coming round's prices. Odds sharpen the projections but are
    not required: without them the ratings simply carry on from the last ones seen."""
    code = season[2:4] + season[5:7]
    frames = []
    for url, only_league in ((f"{ODDS_URL}/mmz4281/{code}/E0.csv", False), (f"{ODDS_URL}/fixtures.csv", True)):
        try:
            raw = pd.read_csv(io.BytesIO(get(url, retries=3).content), encoding="latin1", on_bad_lines="skip")
            if only_league:
                raw = raw[raw.iloc[:, 0].astype(str) == "E0"]
            frames.append(odds.matches_from_csv(raw, season))
        except (requests.RequestException, KeyError, ValueError, pd.errors.ParserError) as e:
            print(f"::warning::engine: no odds from {url} ({type(e).__name__}: {e})")
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=odds.MATCH_COLUMNS)


def build_current(bootstrap: dict, fixtures: list[dict], rows: list[dict], matches: pd.DataFrame) -> Current:
    season = season_of(bootstrap)
    teams = {t["id"]: TEAM_ALIASES.get(t["name"], t["name"]) for t in bootstrap["teams"]}
    fx = pd.DataFrame([{
        "season": season, "gw": f["event"], "fixture": f["id"], "home": teams[f["team_h"]], "away": teams[f["team_a"]],
        "kickoff": f["kickoff_time"], "finished": bool(f["finished"] or f["finished_provisional"]),
    } for f in fixtures if f["event"] is not None])
    fx["kickoff"] = pd.to_datetime(fx.kickoff, utc=True).dt.tz_localize(None)
    who = {e["id"]: e for e in bootstrap["elements"]}
    df = pd.DataFrame(rows)
    if df.empty:
        players = tidy(pd.DataFrame(columns=COLUMNS))
    else:
        side = fx.set_index("fixture")
        df["season"], df["gw"] = season, df["round"]
        df["code"] = df.element.map(lambda i: who[i]["code"])
        df["pos"] = df.element.map(lambda i: ("GKP", "DEF", "MID", "FWD")[who[i]["element_type"] - 1])
        # his club in THIS match, which a January move doesn't rewrite
        df["team"] = np.where(df.was_home, df.fixture.map(side.home), df.fixture.map(side.away))
        df["opp"] = np.where(df.was_home, df.fixture.map(side.away), df.fixture.map(side.home))
        df["kickoff"], df["price"] = df.kickoff_time, df.value / 10
        df = add_crowd(df, df.selected, df.transfers_in, df.transfers_out)
        # a gameweek can still be going when the next deadline arrives: keep the matches that are over
        players = tidy(df[df.fixture.isin(fx[fx.finished].fixture)])
    unpriced = set(fx.home) - set(matches.home) - set(matches.away)
    if len(matches) and unpriced:
        print(f"::warning::engine: no odds found for {sorted(unpriced)}; if they have played, add their name to odds.FD_NAMES")
    return Current(season, bootstrap, players, add_odds(fx, matches), matches)


def dump_current(cur: Current) -> str:
    """JSON summary for logs."""
    return json.dumps({"season": cur.season, "next_gw": cur.next_gw, "rows": len(cur.players),
                       "priced_fixtures": int(cur.fixtures.lh.notna().sum())})
