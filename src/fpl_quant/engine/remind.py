"""A reminder before each deadline, as one GitHub issue per gameweek.

It needs no keys or setup: GitHub notifies whoever an issue is assigned to. FPL doesn't show a
manager's transfers until the deadline has passed, so it can't tell whether the moves were made.
Closing the issue is how a manager says they're done.
"""

from __future__ import annotations

import re

import pandas as pd

LABEL = "deadline-reminder"
HOURS_BEFORE = 24
_CHIPS = {"wildcard": "Wildcard", "free_hit": "Free Hit", "bench_boost": "Bench Boost", "triple_captain": "Triple Captain"}
_SQUAD = ("Starting XI: ", "Bench: ")      # near-equal players swap in and out of these: not worth a notification
_MOVES = re.compile(r"<!-- moves\n(.*?)\n-->", re.S)


def advice(feed: dict) -> list[str]:
    """What one manager should do this week, line by line, from their real_squad_<id>.json."""
    gw, cap = feed["plan_for_gameweek"], feed["captain_recommendation"]
    chip = next((c["chip"] for c in feed["chip_plan"] if c["gameweek"] == gw), None)
    lines = [f"Play **{_CHIPS[chip]}**"] if chip else []
    if chip in ("wildcard", "free_hit"):                # the squad is picked afresh, so swaps would mislead
        squad = feed["lineup"]["squad"]
        lines += ["Starting XI: " + ", ".join(p["player_name"] for p in squad if p["in_xi"]),
                  "Bench: " + ", ".join(p["player_name"] for p in squad if not p["in_xi"])]
    else:
        lines += [f"{r['player_out']} → {r['player_in']}" for r in feed["transfer_recommendations"] if r["in_plan"]] or ["No transfers"]
    return [*lines, f"Captain {cap['recommended_name']}, vice {cap['vice_name']}"]


def _moves(body: str) -> list[str]:
    found = _MOVES.search(body.replace("\r\n", "\n"))
    return found[1].splitlines() if found else []


def compose(feeds: list[dict], gw: int, deadline: pd.Timestamp, app: str) -> tuple[str, str]:
    teams = {f["label"]: advice(f) for f in feeds}
    moves = "\n".join(f"{t}: {'; '.join(x for x in lines if not x.startswith(_SQUAD))}" for t, lines in teams.items())
    parts = [f"**{t}**\n" + "\n".join(f"- {line}" for line in lines) for t, lines in teams.items()]
    title = f"GW{gw} deadline: {deadline:%a} {deadline.day} {deadline:%b, %H:%M} UTC"
    return title, "\n\n".join([*parts, f"Check [the app]({app}) for late changes. Close this once you've made your moves.",
                               f"<!-- moves\n{moves}\n-->"])


def steps(issues: list[dict], feeds: list[dict], gw: int, deadline: pd.Timestamp, now: pd.Timestamp, app: str) -> list[dict]:
    """What to do on GitHub, given every reminder issue so far: open, update, comment or close."""
    gameweek = lambda i: int(m[1]) if (m := re.match(r"GW(\d+) deadline", i["title"])) else None  # noqa: E731
    todo = [{"do": "close", "number": i["number"]} for i in issues if i["state"] == "open" and gameweek(i) not in (None, gw)]
    feeds = [f for f in feeds if f["plan_for_gameweek"] == gw]
    if not feeds or not pd.Timedelta(0) < deadline - now <= pd.Timedelta(hours=HOURS_BEFORE):
        return todo
    title, body = compose(feeds, gw, deadline, app)
    # last season's GW18 has the same number: only a recent issue is this one
    mine = next((i for i in issues if gameweek(i) == gw and now - pd.Timestamp(i["created_at"]) < pd.Timedelta(days=30)), None)
    if mine is None:
        return [*todo, {"do": "open", "title": title, "body": body}]
    if mine["state"] == "open" and (mine["title"], (mine["body"] or "").replace("\r\n", "\n")) != (title, body):
        todo.append({"do": "update", "number": mine["number"], "title": title, "body": body})
        said, says = (_moves(b) for b in (mine["body"] or "", body))
        if changed := [f"- {line}" for line in says if line not in said]:
            todo.append({"do": "comment", "number": mine["number"], "body": "The advice has changed:\n\n" + "\n".join(changed)})
    return todo
