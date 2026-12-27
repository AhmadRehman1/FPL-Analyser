"""One reminder per deadline: opened in time, updated when the advice changes, never reopened."""

import pandas as pd

from fpl_quant.engine import remind

DEADLINE = pd.Timestamp("2026-12-29T18:00Z")
NOW = DEADLINE - pd.Timedelta(hours=5)


def feed(label="Main", chip=None, moves=(("Saka", "Barnes"),), who="P"):
    squad = [{"player_name": f"{who}{i}", "in_xi": i < 11} for i in range(15)]
    recs = [{"player_out": o, "player_in": i, "in_plan": True} for o, i in moves] + [{"player_out": "X", "player_in": "Y", "in_plan": False}]
    return {"label": label, "plan_for_gameweek": 18, "transfer_recommendations": recs, "lineup": {"squad": squad},
            "chip_plan": [{"gameweek": 18, "chip": chip}] if chip else [{"gameweek": 19, "chip": "free_hit"}],
            "captain_recommendation": {"recommended_name": "Haaland", "vice_name": "Rogers"}}


def run(issues=(), feeds=None, now=NOW):
    return remind.steps(list(issues), feeds or [feed()], 18, DEADLINE, now, "https://app")


def issue(step, state="open", number=7, when=NOW):
    return {"number": number, "state": state, "title": step["title"], "body": step["body"], "created_at": when.isoformat()}


def test_a_reminder_opens_once_in_the_last_day():
    assert run(now=DEADLINE - pd.Timedelta(hours=30)) == []
    first, = run()
    assert first["do"] == "open" and first["title"] == "GW18 deadline: Tue 29 Dec, 18:00 UTC"
    assert "- Saka → Barnes\n- Captain Haaland, vice Rogers" in first["body"] and "X → Y" not in first["body"]
    assert run([issue(first)]) == []


def test_changed_advice_updates_the_issue_and_says_what_changed():
    first, = run(feeds=[feed("A"), feed("B")])
    steps = run([issue(first)], [feed("A"), feed("B", moves=[("Saka", "Gomez")])])
    assert [s["do"] for s in steps] == ["update", "comment"]
    assert "B: Saka → Gomez" in steps[1]["body"] and "A:" not in steps[1]["body"]


def test_closing_it_means_done():
    first, = run()
    assert run([issue(first, "closed")], [feed(moves=[("Saka", "Gomez")])]) == []


def test_an_old_reminder_is_closed_and_last_seasons_does_not_count():
    first, = run()
    old = issue({**first, "title": "GW17 deadline: Sat 26 Dec, 11:00 UTC"}, number=3)
    assert [s["do"] for s in run([old])] == ["close", "open"]
    assert [s["do"] for s in run([issue(first, "closed", when=NOW - pd.Timedelta(days=365))])] == ["open"]


def test_a_free_hit_lists_the_squad_instead_of_swaps():
    lines = remind.advice(feed(chip="free_hit"))
    assert lines[0] == "Play **Free Hit**" and lines[1].count("P") == 11 and not any("→" in x for x in lines)
    first, = run(feeds=[feed(chip="free_hit")])                 # a near-equal player swapped in: no notification
    assert [s["do"] for s in run([issue(first)], [feed(chip="free_hit", who="Q")])] == ["update"]
    assert "No transfers" in remind.advice(feed(moves=()))


def test_a_plan_for_another_gameweek_is_never_sent():
    assert run(feeds=[feed() | {"plan_for_gameweek": 17}]) == []
