"""The weekly run: reading real managers, writing the app's feeds, and the model team's ledger. No network."""

import copy
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from invented_league import GAMEWEEKS, bootstrap_for

from fpl_quant.engine import feeds, history, ledger, live, manager, model, news, record, rules
from fpl_quant.engine.live import Entry
from fpl_quant.engine.manager import Squad
from fpl_quant.engine.planner import Settings

SEASON, NEXT = "2025-26", 6
QUICK = Settings(horizon=3, gap=5e-3, time_limit=3)


@pytest.fixture(scope="module")
def current(league) -> history.Current:
    """The invented 2025-26 season with GW1-5 played and GW6 next."""
    boot = bootstrap_for(league, SEASON, NEXT, last_gw=GAMEWEEKS)
    players = league.players[(league.players.season == SEASON) & (league.players.gw < NEXT)]
    fx = league.fixtures[league.fixtures.season == SEASON].drop(columns=["lh", "la"])
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    fx = fx.assign(finished=fx.gw < NEXT, kickoff=now + pd.to_timedelta(7 * (fx.gw - NEXT) + 1.1, unit="D") + pd.to_timedelta(fx.fixture % 10, unit="h"))
    priced = league.matches[league.matches.season == SEASON].merge(fx[fx.gw <= NEXT][["home", "away"]], on=["home", "away"])
    return history.Current(SEASON, boot, players, history.add_odds(fx, priced), priced)


@pytest.fixture(scope="module")
def past(league) -> history.History:
    keep = league.players.season < SEASON
    return history.History(league.players[keep], league.matches[league.matches.season < SEASON], league.flags.iloc[:0])


@pytest.fixture(scope="module")
def week(current, past, quick_recipe) -> live.Week:
    fitted, *_ = model.train_from_history(past, current, seeds=1, threads=2)
    fitted.meta |= {"season": SEASON, "trained_to_gw": NEXT - 1, "trained_at": "now"}
    return live.project(current, past, fitted)


@pytest.fixture(scope="module")
def writer(week) -> feeds.Writer:
    return feeds.Writer(week, QUICK)


@pytest.fixture(scope="module")
def entry(writer) -> Entry:
    squad = manager.first_squad(writer.board, QUICK).after
    worst = sorted(squad.paid, key=lambda e: writer.points(e))
    return Entry(42, "Test XI", Squad(squad.paid, squad.bank, 2, {"tc": [2]}), worst[-1], worst[-2], NEXT - 1)


# ---------------------------------------------------------------- projections

def test_the_week_covers_every_remaining_fixture(week, writer):
    assert week.gw == NEXT and sorted(week.projections.gw.unique()) == [6, 7, 8]
    assert len(writer.board.ids) == 340 and writer.board.ep.shape == (340, 3)
    assert (week.projections.ep >= 0).all() and week.projections.ep.notna().all()


@pytest.mark.parametrize("news, day", [("Thigh injury - Expected back 30 Dec", "2026-12-30"), ("Suspended until 2 Jan", "2027-01-02"),
                                       ("Knock - 75% chance of playing", None), ("", None), ("Expected back 31 Feb", None)])
def test_return_dates_are_read_from_the_news(news, day):
    got = live.return_date(news, pd.Timestamp("2026-12-25"))
    assert got == (pd.Timestamp(day) if day else None)


def test_a_player_is_worth_nothing_until_his_return_date(week):
    info = week.info.copy()
    kicks = week.projections[week.projections.element == 1].sort_values("kick").kick.tolist()
    back = kicks[1] - pd.Timedelta(days=1)
    info.loc[1, ["flag", "status", "news"]] = [-100.0, "i", f"Expected back {back:%d %b}"]
    info.loc[2, ["flag", "status", "news"]] = [-100.0, "u", "Left the club"]
    out = live.rule_out_until_return(week.projections, info, pd.Timestamp.now())
    mine = out[out.element == 1].sort_values("kick").ep.tolist()
    assert mine[0] == 0 and mine[1] > 0
    assert (out[out.element == 2].ep == 0).all()


def test_player_ids_are_spelled_as_the_original_model_spelled_them():
    names = {"Pascal Groß": "player_pascal_gross", "Đorđe Petrović": "player_or_e_petrovic", "Jørgen Strand Larsen": "player_j_rgen_strand_larsen",
             "Bruno Borges Fernandes": "player_bruno_borges_fernandes", "Dara O'Shea": "player_dara_o_shea"}
    assert {n: feeds.player_uid(n) for n in names} == names


def test_matches_already_over_count_before_the_gameweek_is():
    """With three days between gameweeks, waiting for FPL to close one would plan the next without it."""
    boot = {"events": [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z", "finished": False}], "teams": [{"id": 1, "name": "Arsenal"}, {"id": 2, "name": "Hull City"}],
            "elements": [{"id": 7, "code": 70, "element_type": 3}, {"id": 8, "code": 80, "element_type": 4}]}
    fixture = lambda i, done: {"event": 1, "id": i, "team_h": 1, "team_a": 2, "kickoff_time": "2026-08-22T14:00:00Z", "finished": False, "finished_provisional": done}  # noqa: E731
    row = lambda e, f: {"element": e, "fixture": f, "round": 1, "was_home": e == 7, "kickoff_time": "2026-08-22T14:00:00Z", "minutes": 90, "total_points": 5,  # noqa: E731
                        "value": 65, "selected": 10, "transfers_in": 0, "transfers_out": 0}
    cur = history.build_current(boot, [fixture(1, True), fixture(2, False)], [row(7, 1), row(8, 2)], pd.DataFrame(columns=["season", "home", "away", "lh", "la"]))
    assert cur.season == "2026-27" and cur.players.element.tolist() == [7]
    assert (cur.players.team.iloc[0], cur.players.opp.iloc[0], cur.players.price.iloc[0]) == ("Arsenal", "Hull", 6.5)


@pytest.mark.parametrize("hours, waits", [
    (30, []), (6.5, []),                    # too far off: a later run will see to it
    (6, [20, 60, 60, 60, 60, 60]),          # hourly, the last one 40 minutes before
    (2, [20, 60]), (1.75, [65]), (1, [20]), (0.5, []),
])
def test_a_run_close_to_a_deadline_stays_until_40_minutes_before_it(hours, waits):
    now = pd.Timestamp("2026-12-26T11:00Z") - pd.Timedelta(hours=hours)
    deadlines, seen = [pd.Timestamp("2026-12-19T11:00Z"), pd.Timestamp("2026-12-26T11:00Z"), pd.Timestamp("2026-12-30T18:00Z")], []
    while wait := live.minutes_to_next_run(now, deadlines):
        seen.append(wait)
        now += pd.Timedelta(minutes=wait)
    assert seen == waits
    assert sum(seen) <= 330                 # GitHub ends a job after six hours


def test_a_published_plan_is_read_back_for_the_same_deadline_only(writer, entry):
    plan = writer.plan(entry, "Main")
    d = plan["_"]["decision"]
    feed = json.loads(json.dumps(feeds.public(plan)))
    advice = feeds.published_advice(feed, writer.week.gw)
    assert advice.chips == d.chip_plan
    if d.chip not in ("wc", "fh"):
        assert (set(advice.sell), set(advice.buy)) == (set(d.sell), set(d.buy))
    assert writer.plan(entry, "Main", standing=advice)["_"]["decision"].buy == d.buy
    assert feeds.published_advice(feed, writer.week.gw + 1) is None
    assert feeds.published_advice(feed | {"engine": "original"}, writer.week.gw) is None and feeds.published_advice(None, 1) is None


def test_flags():
    assert [history.flag_value(*x) for x in (("a", None), ("i", 0), ("s", None), ("d", 75), ("d", None))] == [0, -100, -100, -25, -50]


def test_flag_log_keeps_the_last_word_for_each_deadline(tmp_path, current):
    boot = json.loads(json.dumps(current.bootstrap))
    boot["elements"][0] |= {"status": "d", "chance_of_playing_next_round": 75}
    history.log_flags(boot, SEASON, 6, tmp_path)
    boot["elements"][0] |= {"status": "i", "chance_of_playing_next_round": 0}
    boot["elements"][1] |= {"penalties_order": 1}
    history.log_flags(boot, SEASON, 6, tmp_path)
    log = history.read_flag_log(tmp_path / f"flags_{SEASON}.csv").set_index("element")
    first, second = (boot["elements"][i]["id"] for i in (0, 1))
    assert log.flag[first] == -100 and log.pen[second] == 1 and len(log) == 2 and (log.season == SEASON).all()


# ---------------------------------------------------------------- real managers

def test_free_transfers_replayed_from_history():
    def after(moves, chips=None):
        rows = [{"event": i + 1, "event_transfers": n} for i, n in enumerate(moves)]
        return live.free_transfers("2026-27", rows, chips or {})

    assert after([0]) == 1
    assert after([0, 0, 0]) == 3
    assert after([0, 0, 0, 0, 0, 0, 0]) == 5
    assert after([0, 1, 1]) == 1
    assert after([0, 0, 3]) == 1                          # one paid for
    assert after([0, 0, 11, 0], {"wc": [3]}) == 3         # the Wildcard's transfers don't count


def fake_api(monkeypatch, responses):
    class Reply:
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    monkeypatch.setattr(history, "get", lambda url, **kw: Reply(responses[url.split("/api")[1]]))


def test_entry_after_a_free_hit_is_the_squad_that_carries_on(monkeypatch, week):
    owned, one_week = list(range(1, 16)), list(range(101, 116))
    picks = lambda ids: {"picks": [{"element": e, "is_captain": e == ids[0], "is_vice_captain": e == ids[1]} for e in ids],  # noqa: E731
                         "entry_history": {"bank": 7}}
    fake_api(monkeypatch, {
        "/entry/9/": {"name": "Mine"},
        "/entry/9/history/": {"chips": [{"name": "freehit", "event": 5}], "current": [{"event": g, "event_transfers": int(g == 3)} for g in range(1, 6)]},
        "/entry/9/transfers/": [{"element_in": 4, "element_out": 200, "element_in_cost": 61, "event": 3, "time": "2025-09-01"},
                                {"element_in": 5, "element_out": 201, "element_in_cost": 99, "event": 5, "time": "2025-09-20"}],
        "/entry/9/event/4/picks/": picks(owned), "/entry/9/event/5/picks/": picks(one_week),
    })
    e = live.fetch_entry(9, week)
    assert list(e.squad.paid) == owned and e.captain == 1 and e.squad.bank == 0.7
    assert e.squad.paid[4] == 6.1
    first_price = week.current.players[(week.current.players.element == 5)].sort_values("gw").price.iloc[0]
    assert e.squad.paid[5] == pytest.approx(first_price), "a Free Hit purchase was undone, so it sets no price"
    assert e.squad.ft == 3 and e.squad.chips_played == {"fh": [5]}


# ---------------------------------------------------------------- feeds

def no_nans(payload) -> str:
    return json.dumps(payload, allow_nan=False)


def test_projections_feed(writer):
    p = writer.projections()
    no_nans(p)
    assert p["gameweeks"] == [6, 7, 8] and len(p["players"]) == 340
    assert [r["rank"] for r in p["captain_ranking"][:3]] == [1, 2, 3]
    eps = [r["ep"] for r in p["captain_ranking"]]
    assert eps == sorted(eps, reverse=True)
    assert {"player_uid", "fpl_element_id", "name", "team", "pos", "now_cost", "ep_per_gw"} <= set(p["players"][0])


def test_plan_feed_matches_the_decision_and_the_apps_contract(writer, entry):
    plan = writer.plan(entry, "Mine")
    d = plan["_"]["decision"]
    body = feeds.public(plan)
    no_nans(body)
    assert "_" not in body and body["plan_for_gameweek"] == NEXT and body["target_season"] == "2025-2026"
    planned = [r for r in body["transfer_recommendations"] if r["in_plan"]]
    if d.chip not in ("wc", "fh"):
        assert {r["player_in_id"] for r in planned} == set(d.buy) and {r["player_out_id"] for r in planned} == set(d.sell)
    for r in body["transfer_recommendations"]:
        assert writer.info.pos[r["player_in_id"]] == writer.info.pos[r["player_out_id"]], "swaps are like for like"
    assert [c["chip_type"] for c in body["chip_evaluations"]] == ["wildcard", "free_hit", "bench_boost", "triple_captain"]
    assert sum(c["recommended"] for c in body["chip_evaluations"]) == (d.chip is not None)
    tc = body["chip_evaluations"][3]
    assert tc["score"] is None and tc["played_gameweek"] == 2 and "GW20" in tc["detail_timing"]
    assert body["captain_recommendation"]["recommended_id"] == d.captain
    assert len(body["lineup"]["squad"]) == 15 and sum(p["is_captain"] for p in body["lineup"]["squad"]) == 1
    risk = body["explain"]["captain_breakdown"]["recommended"]["risk"]
    assert risk["floor"] <= risk["q25"] <= risk["q75"] <= risk["ceiling"]


def test_an_unused_chip_in_its_last_week_is_not_said_to_be_worth_holding(writer, entry, monkeypatch):
    d = writer.plan(entry, "Mine")["_"]["decision"]
    windows = {c: [] for c in ("fh", "bb")}
    monkeypatch.setattr(feeds.manager, "decide", lambda *a, **k: d)         # only the preview squad needs it
    note = lambda chip, played, last: writer._chip(  # noqa: E731
        chip, replace(d, chip=played, chip_plan={}, chip_values={chip: {"now": 1.77, "by_week": [1.77], "expires": last, "later": 0.0}}),
        writer.board, entry.squad, windows)["detail_timing"]
    gw = writer.week.gw
    for chip, played, why in (("fh", None, "putting off your transfers"), ("fh", "bb", "another chip"), ("bb", None, "isn't enough")):
        text = note(chip, played, gw)
        assert why in text and f"after GW{gw}" in text and "olding" not in text
    assert "Holding it is worth more" in note("fh", None, gw + 1)


def test_other_manager_feeds(writer, entry):
    plan = writer.plan(entry, "Mine")
    decision, grade, scenarios = writer.decision(plan, entry), writer.grade(entry, plan), writer.scenarios(entry, plan)
    for feed in (decision, grade, scenarios, writer.fixture_swing(entry, "Mine", plan)):
        no_nans(feed)
    assert decision["downside_ci"][0] < decision["downside_ci"][1]
    assert grade["points_gap"] >= 0 and grade["optimal_ep"] >= grade["user_squad_ep"], "nothing beats the best squad"
    assert grade["grade"] in "ABCD"
    assert len(scenarios["bench_what_ifs"]) == 4 and all(b["delta_ep"] <= 1e-6 for b in scenarios["bench_what_ifs"])
    assert scenarios["armband_what_ifs"][0]["delta_ep"] < 0


def test_a_move_that_funds_another_says_so(writer, entry):
    w, mids = copy.copy(writer), [int(e) for e in writer.info.index if writer.info.posn[e] == 2]
    sell, buy = [e for e in mids if e in entry.squad.paid][:2], [e for e in mids if e not in entry.squad.paid][:2]
    w.info = writer.info.copy()
    w.info.loc[[*sell, *buy], "price"] = [9.5, 4.0, 6.8, 5.8]           # the first swap is what buys the second player
    planned = [{"player_out_id": o, "player_in_id": i, "player_in": w.name[i]} for o, i in zip(sell, buy)]
    squad = Squad({sell[0]: 9.5, sell[1]: 4.0}, bank=0.4)
    assert w._pays_for(planned[0], planned, squad) == [w.name[buy[1]]] and w._pays_for(planned[1], planned, squad) == []
    assert f"to pay for {w.name[buy[1]]}" in w._why(planned[0], [w.name[buy[1]]])
    squad.bank = 2.0                                                    # now it's affordable either way
    assert w._pays_for(planned[0], planned, squad) == []


def test_forward_plan_starts_with_this_weeks_decision(writer, entry):
    d = manager.decide(writer.board, entry.squad, QUICK)
    f = writer.forward("42", "Mine", d, 42, 5, weeks=3)
    no_nans(f)
    assert [w["gameweek"] for w in f["weeks"]] == [6, 7, 8] and f["weeks"][0]["captain"] == writer.name[d.captain]
    assert f["total_projected_points"] == pytest.approx(sum(w["projected_points"] for w in f["weeks"]), abs=0.05)
    ids = {n: e for e, n in writer.name.items()}
    for w in f["weeks"]:                        # a move is worth the difference from its own week on
        for m in w["transfers"]:
            assert m["net"] == pytest.approx(sum(writer.points(ids[m["in"]], g) - writer.points(ids[m["out"]], g) for g in writer.gws if g >= w["gameweek"]), abs=0.06)


def test_attack_posture_still_returns_a_legal_plan(writer, entry):
    plan = writer.plan(entry, "Mine", posture="attack")
    assert plan["risk_posture"]["posture"] == "attack" and len(plan["_"]["decision"].fielded) == 15
    lifted = feeds.upside_board(writer.board)
    assert (lifted.ep >= writer.board.ep - 1e-9).all() and lifted.ep.max() > writer.board.ep.max()


# ---------------------------------------------------------------- team news

def test_news_reaches_every_feed_and_says_when_it_changed_the_call(week, writer, entry):
    before = writer.plan(entry, "Mine")
    star = before["captain_recommendation"]["recommended_id"]
    assert "team_news" not in before and not any("news" in p for p in writer.projections()["players"])

    def heard(chance, gw=NEXT):
        item = news.Item(gw, star, chance, "Benched <b>", "https://example.com", "2025-09-20")
        told, done = news.apply(week.projections, [item], week.info)
        return feeds.Writer(replace(week, projections=told, news=done, without_news=week.projections), QUICK)

    w = heard(0)
    body = w.plan(entry, "Mine")
    no_nans(feeds.public(body))
    said = body["team_news"]
    assert body["captain_recommendation"]["recommended_id"] != star
    assert said["changed_call"] and f"captain {w.name[star]}" in said["without"]
    assert said["players"][0]["player_id"] == star and said["players"][0]["changed_call"] and said["players"][0]["ep"] < said["players"][0]["ep_before"]
    row = next(p for p in w.projections()["players"] if p["fpl_element_id"] == star)
    assert row["news"][0]["reason"] == "Benched <b>" and row["news"][0]["ep"] == pytest.approx(row["ep_per_gw"][0]["ep"], abs=0.006)
    assert sum("news" in p for p in w.projections()["players"]) == 1
    assert w.points(star, NEXT + 1) == writer.points(star, NEXT + 1)

    same = heard(100).plan(entry, "Mine")["team_news"]                 # he was starting anyway
    assert same["changed_call"] is False and same["without"] is None


def test_project_takes_the_news(current, past, week, quick_recipe):
    star = int(week.projections.sort_values("ep").element.iloc[-1])
    fitted = model.train_from_history(past, current, seeds=1, threads=2)[0]
    plain, told = (live.project(current, past, fitted, team_news=n) for n in (None, [news.Item(NEXT, star, 0, "", "", "2025-09-20")]))
    pd.testing.assert_frame_equal(live.project(current, past, fitted, team_news=[]).projections, plain.projections)
    assert plain.news == [] and plain.without_news is None
    pd.testing.assert_frame_equal(told.without_news, plain.projections)
    assert told.news[0]["element"] == star and told.board(3).ep.sum() < told.board(3, without_news=True).ep.sum()


# ---------------------------------------------------------------- the model team's ledger

def original_state(writer) -> dict:
    """Three rows as the first model wrote them: squads by uid, no prices, no bank, a Free Hit in GW3."""
    first = manager.first_squad(writer.board, QUICK)
    squad = sorted(first.after.paid)
    out = squad[0]
    new = next(int(e) for e in writer.board.ids if writer.info.pos[e] == writer.info.pos[out] and e not in squad
               and writer.info.team[e] not in {writer.info.team[x] for x in squad} and writer.info.price[e] <= writer.info.price[out])
    moved = [new if e == out else e for e in squad]
    uids = lambda ids: [writer.uid[e] for e in ids]  # noqa: E731
    row = lambda gw, ids, action, pts: {"gameweek": gw, "action": action, "action_detail": f"{writer.uid[out]} -> {writer.uid[new]}",  # noqa: E731
                                        "squad_uids": uids(ids), "xi_uids": uids(ids[:11]), "captain_uid": writer.uid[ids[1]],
                                        "realized_points": pts, "realized_final": True, "hit_cost": 0.0, "simulated": gw == 1}
    return {"season": "2025-2026", "current_gameweek": 5, "chips_used_set1": ["free_hit"], "chips_used_set2": [], "ledger": [
        row(1, squad, "seed", 50.0), row(2, moved, "transfer", 60.0),
        row(3, list(range(101, 116)), "free_hit", 70.0) | {"carryforward_squad_uids": uids(moved)},
        row(4, moved, "hold", 40.0), row(5, moved, "hold", 45.0)]}


def test_adopting_the_original_team_rebuilds_its_money_and_transfers(writer, week):
    state = original_state(writer)
    squad = ledger.adopt(state, week)
    assert {writer.uid[e] for e in squad.paid} == set(state["ledger"][-1]["squad_uids"])
    assert squad.chips_played == {"fh": [3]} and squad.bank >= 0
    assert squad.ft == 3        # one used in GW2, the Free Hit kept it at one, then two holds


def test_the_coming_row_is_rewritten_until_its_deadline_and_older_rows_are_not(writer):
    state = original_state(writer)
    before = json.dumps(state["ledger"])
    row, d = ledger.decide_next(state, writer)
    again, _ = ledger.decide_next(state, writer)
    assert len(state["ledger"]) == 6 and again["gameweek"] == NEXT and json.dumps(state["ledger"][:5]) == before
    assert row["engine"] == feeds.ENGINE and len(row["squad_ids"]) == 15 and len(row["xi_ids"]) == 11
    assert set(row["state"]["paid"]) == {str(e) for e in d.after.paid}
    no_nans(row)


def test_a_missed_deadline_is_recorded_as_the_same_team_again_and_scored(writer, current):
    state = original_state(writer)
    state["ledger"].pop()
    ledger.decide_next(state, writer)
    assert [r["gameweek"] for r in state["ledger"]] == [1, 2, 3, 4, 5, 6]
    before, missed = state["ledger"][3], state["ledger"][4]
    assert missed["action"] == "hold" and missed["simulated"] and missed["state"]["ft"] == 3
    assert missed["xi_uids"] == before["xi_uids"] and len(missed["xi_ids"]) == 11 and len(missed["bench_ids"]) == 4
    assert ledger.settle(state, current) == 1 and missed["realized_points"] > 0 and missed["realized_final"]


def test_a_row_the_original_model_left_unscored_is_scored_too(writer, current):
    state = original_state(writer)
    row = state["ledger"][-1]
    row |= {"realized_points": None, "realized_final": False}
    assert ledger.settle(state, current) == 1
    assert row["realized_points"] > 0 and row["realized_final"] and row["captain_id"] in row["xi_ids"] and len(row["bench_ids"]) == 4
    stranger = original_state(writer)
    stranger["ledger"][-1] |= {"realized_final": False, "captain_uid": "player_who_left_the_game"}
    assert ledger.settle(stranger, current) == 0


def test_settling_scores_by_the_official_rules_and_the_summary_splits_the_engines(writer, league, current):
    state = original_state(writer)
    row, d = ledger.decide_next(state, writer)
    assert ledger.settle(state, current) == 0, "not played yet"
    played = history.Current(SEASON, json.loads(json.dumps(current.bootstrap)), league.players[(league.players.season == SEASON) & (league.players.gw <= NEXT)],
                             current.fixtures, current.matches)
    played.bootstrap["events"][NEXT - 1] |= {"finished": True, "average_entry_score": 48}
    assert ledger.settle(state, played) == 1
    assert state["ledger"][-1]["realized_final"] and state["ledger"][-1]["realized_points"] > 0
    lineup = {"xi": d.xi, "bench": d.bench, "captain": d.captain, "vice": d.vice, "chip": d.chip, "hits": d.hits}
    assert state["ledger"][-1]["realized_points"] - rules.HIT * d.hits == record.score_lineup(lineup, played, NEXT)

    s = ledger.summary(state, writer)
    no_nans(s)
    assert s["total_realized_points"] == 265.0 and s["total_vs_field"] == 15.0      # GW6's average isn't in this writer's week
    assert s["by_engine"] == {"engine-v1": {"gameweeks": 5, "points": 265.0, "field_average": 250.0, "vs_field": 15.0, "vs_field_per_gw": 3.0}}
    assert "player_" not in s["weeks"][1]["action_detail"], "old internal ids are shown as names"


# ---------------------------------------------------------------- advice, logged then scored

def test_advice_is_logged_before_and_scored_after(tmp_path, monkeypatch, writer, entry, league, current):
    d = manager.decide(writer.board, entry.squad, QUICK)
    row = record.advice(writer, entry, d)
    (tmp_path / "42_2025-2026_gw6.json").write_text(json.dumps(row))
    (tmp_path / "42_2025-2026_gw5.json").write_text(json.dumps({"entry_id": 42, "target_gameweek": 5, "recommended_action": "hold",
                                                               "realized_points_actual": 50, "realized_points_if_recommendation_followed": 47}))
    assert record.settle(tmp_path, current) == 0
    boot = json.loads(json.dumps(current.bootstrap))
    boot["events"][NEXT - 1]["finished"] = True
    played = history.Current(SEASON, boot, league.players[(league.players.season == SEASON) & (league.players.gw <= NEXT)], current.fixtures, current.matches)
    fake_api(monkeypatch, {"/entry/42/history/": {"chips": [], "current": [{"event": 6, "points": 40, "event_transfers": 2, "event_transfers_cost": 4}]}})
    assert record.settle(tmp_path, played) == 1
    done = json.loads((tmp_path / "42_2025-2026_gw6.json").read_text())
    assert done["realized_points_actual"] == 36 and done["actual_action_taken"] == "transfer"
    tr = record.track_record(tmp_path, writer)
    no_nans(tr)
    now, before = tr["planner_decision_accuracy"], tr["original_model_decision_accuracy"]
    assert now["n_realized"] == 1 and now["total_point_delta_if_followed"] == done["realized_points_if_recommendation_followed"] - 36
    assert before["total_point_delta_if_followed"] == -3


def test_reliability_table_says_what_it_projects():
    """The committed calibration: at every level, players scored what they were projected to."""
    for row in manager.calibration()["reliability"]:
        noise = 5 / row["players"] ** 0.5            # a player's score varies by about 5 points around his projection
        assert row["scored"] == pytest.approx(row["projected"], abs=0.1 + 2 * noise), row
    seen = manager.calibration()["outcome"]
    for q in ("p05", "p25", "p75", "p95"):
        assert (np.diff(seen[q]) >= 0).all()
