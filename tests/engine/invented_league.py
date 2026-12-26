"""A small invented league: 20 clubs, every number derived from a seed."""

import numpy as np
import pandas as pd

from fpl_quant.engine import history, rules

CLUBS = [f"Club {c}" for c in "ABCDEFGHIJKLMNOPQRST"]
SHAPE = ["GKP"] * 2 + ["DEF"] * 6 + ["MID"] * 6 + ["FWD"] * 3
GAMEWEEKS = 8


def round_robin(gw: int) -> list[tuple[int, int]]:
    ring = [0, *np.roll(range(1, 20), gw).tolist()]
    pairs = [(ring[i], ring[19 - i]) for i in range(10)]
    return pairs if gw % 2 else [(a, h) for h, a in pairs]


def season_rows(season: str, start: str, rng: np.random.Generator, gws: int = GAMEWEEKS) -> tuple[list[dict], list[dict]]:
    players, matches = [], []
    strength = np.linspace(0.5, -0.5, 20)
    for gw in range(1, gws + 1):
        for n, (h, a) in enumerate(round_robin(gw)):
            kickoff = pd.Timestamp(start) + pd.Timedelta(days=7 * (gw - 1), hours=n)
            lh, la = np.exp(0.35 + strength[h] - strength[a] / 2), np.exp(0.15 + strength[a] - strength[h] / 2)
            goals = rng.poisson([lh, la])
            matches.append({"season": season, "date": kickoff.normalize(), "home": CLUBS[h], "away": CLUBS[a], "hg": goals[0], "ag": goals[1],
                            "lh": lh, "la": la})
            for club, opp, home, scored, conceded in ((h, a, True, *goals), (a, h, False, goals[1], goals[0])):
                for slot, pos in enumerate(SHAPE):
                    starts = slot in (0, 2, 3, 4, 5, 8, 9, 10, 11, 14, 15)
                    minutes = int(rng.choice([90, 0], p=[0.9, 0.1])) if starts else int(rng.choice([0, 20], p=[0.8, 0.2]))
                    g = int(minutes > 0 and pos in ("MID", "FWD") and rng.random() < 0.25)
                    assist = int(minutes > 0 and pos != "GKP" and rng.random() < 0.1)
                    clean, bonus = int(conceded == 0 and minutes >= 60), 3 * g
                    points = 2 * (minutes >= 60) + (0 < minutes < 60) + g * 5 + 3 * assist + bonus + clean * (4 if pos in ("GKP", "DEF") else 1)
                    players.append({
                        "season": season, "gw": gw, "fixture": (gw - 1) * 10 + n + 1, "element": club * 20 + slot + 1, "code": 1000 + club * 20 + slot,
                        "pos": pos, "team": CLUBS[club], "opp": CLUBS[opp], "was_home": home, "kickoff": kickoff, "minutes": minutes,
                        "total_points": points, "goals_scored": g, "assists": assist, "clean_sheets": clean, "goals_conceded": conceded,
                        "own_goals": 0, "penalties_missed": 0, "penalties_saved": 0, "yellow_cards": 0, "red_cards": 0, "saves": 0, "bonus": bonus,
                        "bps": points * 3, "influence": 10.0 * g, "creativity": 5.0, "threat": 30.0 * g, "expected_goals": 0.3 * g + 0.05,
                        "expected_assists": 0.05, "clearances_blocks_interceptions": 6, "recoveries": 4, "tackles": 2,
                        "price": 4.0 + (slot % 5) * 0.8 + strength[club], "own": 0.02 + 0.2 * starts * rng.random(), "tin": 0.01, "tout": 0.01,
                    })
    return players, matches


def bootstrap_for(league: history.History, season: str, next_gw: int, *, last_gw: int = rules.LAST_GW) -> dict:
    """An FPL bootstrap-static payload for the invented league, as if `next_gw` were the next deadline."""
    now = pd.Timestamp.now(tz="UTC")
    latest = league.players[league.players.season == season].drop_duplicates("element", keep="last")
    return {
        "events": [{"id": g, "deadline_time": (now + pd.Timedelta(days=7 * (g - next_gw) + 1)).isoformat() if g > 1 else
                    f"{season[:4]}-08-15T17:30:00Z", "finished": g < next_gw, "average_entry_score": 50 if g < next_gw else 0,
                    "is_current": g == next_gw - 1} for g in range(1, last_gw + 1)],
        "teams": [{"id": i + 1, "name": c} for i, c in enumerate(CLUBS)],
        "total_players": 1000,
        "elements": [{
            "id": int(r.element), "code": int(r.code), "web_name": f"P{r.element}", "first_name": "Player", "second_name": f"Number {r.element}",
            "element_type": rules.POS_INDEX[r.pos] + 1, "team": CLUBS.index(r.team) + 1, "now_cost": round(r.price * 10),
            "selected_by_percent": str(round(100 * r.own, 1)), "status": "a", "news": "", "chance_of_playing_next_round": None,
            "transfers_in_event": 5, "transfers_out_event": 4, "penalties_order": None, "price_change_projections": [], "can_select": True,
        } for r in latest.itertuples()],
    }
