"""Team news: reading data/engine/news.csv, and what a start chance does to a projection. No network."""

import numpy as np
import pandas as pd
import pytest

from fpl_quant.engine import model, news

HEAD = "gw,element,player,start_chance,reason,source,added\n"
NOW = pd.Timestamp.now(tz="UTC")
TODAY, YESTERDAY = f"{NOW:%Y-%m-%d}", f"{NOW - pd.Timedelta(days=1):%Y-%m-%d}"


def player(i, web, first, second, team, status="a"):
    return {"id": i, "web_name": web, "first_name": first, "second_name": second, "team": team, "status": status, "element_type": 3}


BOOT = {
    "events": [{"id": 1, "deadline_time": (NOW - pd.Timedelta(days=100)).isoformat()}],
    "teams": [{"id": 1, "name": "Arsenal", "short_name": "ARS"}, {"id": 2, "name": "Man City", "short_name": "MCI"}, {"id": 3, "name": "Spurs", "short_name": "TOT"}],
    "elements": [
        player(1, "Ødegaard", "Martin", "Ødegaard", 1), player(2, "Gabriel", "Gabriel", "dos Santos Magalhães", 1),
        player(3, "Martinelli", "Gabriel", "Martinelli Silva", 1), player(4, "J.Smith", "John", "Smith", 2), player(5, "A.Smith", "Adam", "Smith", 2),
        player(6, "Haaland", "Erling", "Haaland", 2), player(7, "Smith", "Gone", "Smith", 3, status="u"), player(8, "Son", "Heung-min", "Son", 3),
    ],
}


def read(*rows, head=HEAD):
    said = []
    return news.parse(head + "\n".join(rows), BOOT, 18, say=said.append), said


@pytest.mark.parametrize("cell, element", [
    ("6,", 6), ("6,Haaland", 6), (",Haaland (Man City)", 6), (",haaland (mci)", 6), (",Erling Haaland (Manchester City)", 6),
    (",Odegaard (Arsenal)", 1), (",Martinelli (ARS)", 3), (",Gabriel (Arsenal)", 2), (",John Smith (Man City)", 4), (",Son (Tottenham)", 8), (",Heung-min Son (Spurs)", 8),
])
def test_a_player_can_be_named_by_id_or_by_name_and_club(cell, element):
    items, said = read(f"18,{cell},25%,Benched,BBC,{TODAY}")
    assert said == [] and items == [news.Item(18, element, 25.0, "Benched", "BBC", TODAY)]


@pytest.mark.parametrize("row, why", [
    (f"18,,Smith (Man City),0,,,{TODAY}", "could be John Smith (4), Adam Smith (5)"), (f"18,,Smith (Spurs),0,,,{TODAY}", "no player matches"),
    (f"18,,Haaland,0,,,{TODAY}", "needs an id, or a club"), (f"18,,Haaland (Real Madrid),0,,,{TODAY}", "no club called"),
    (f"18,,,0,,,{TODAY}", "names no player"), (f"18,99,,0,,,{TODAY}", "no player has the id 99"),
    (f"18,6,Ødegaard,0,,,{TODAY}", "id 6 is Haaland"), (f"18,6,Haaland (Arsenal),0,,,{TODAY}", "id 6 is Haaland"),
    (f"17,6,,0,,,{TODAY}", "GW17 is over"), (f"39,6,,0,,,{TODAY}", "gw is '39'"), (f"x,6,,0,,,{TODAY}", "gw is 'x'"), (f"18.5,6,,0,,,{TODAY}", "gw is"),
    (f"18,6,,,,,{TODAY}", "start_chance is ''"), (f"18,6,,101,,,{TODAY}", "start_chance"), (f"18,6,,-1,,,{TODAY}", "start_chance"),
    (f"18,6,,nan,,,{TODAY}", "start_chance"), (f"18,6,,inf,,,{TODAY}", "start_chance"),
    ("18,6,,0,,,", "added is ''"), ("18,6,,0,,,27 Dec", "added is"), ("18,6,,0,,,2026-13-45", "not a date"),
    ("18,6,,0,,,2099-01-01", "in the future"), ("18,6,,0,,,2020-01-01", "before this season"),
    (f"18,6,,0,knock, doubtful,BBC,{TODAY}", "8 columns, not 7"), ("18,6", "2 columns"), (f"18,6,,0,\"open,,{TODAY}", "line 2 skipped"),
])
def test_a_row_that_cant_be_trusted_is_skipped_with_its_reason_and_the_next_one_still_counts(row, why):
    items, said = read(row, f"18,1,,50,,,{TODAY}")
    assert [i.element for i in items] == [1]
    assert len(said) == 1 and "line 2 skipped" in said[0] and why in said[0]


def test_the_newest_word_on_a_player_counts():
    older, newer = f"18,6,,80,,,{YESTERDAY}", f"18,6,,10,,,{TODAY}"
    for rows, dropped in (((older, newer), 2), ((newer, older), 3)):
        items, said = read(*rows)
        assert [i.start_chance for i in items] == [10] and len(said) == 1 and f"line {dropped} skipped" in said[0]
    items, _ = read(newer, f"18,6,,30,,,{TODAY}")
    assert [i.start_chance for i in items] == [30], "added on the same day, the lower line wins"
    items, said = read(newer, f"19,6,,30,,,{TODAY}")
    assert len(items) == 2 and not said, "another gameweek is other news"


def test_files_that_are_missing_empty_or_not_news(tmp_path, capsys):
    assert news.load(BOOT, 18, tmp_path / "none.csv") == []
    for body in ("", "\n\n", HEAD, "\ufeff" + HEAD.replace("\n", "\r\n") + ",,,,,,\r\n"):
        assert read(head=body) == ([], []), repr(body)
    assert read(head="name,out\nSaka,yes")[0] == [] and "first line must be" in read(head="name,out\nSaka,yes")[1][0]
    (tmp_path / "news.csv").write_bytes((HEAD + f"18,6,Caf\xe9,0,,,{TODAY}\n18,1,,150%,,,{TODAY}\n").encode("latin1"))
    assert news.load(BOOT, 18, tmp_path / "news.csv") == []
    printed = capsys.readouterr().out
    assert printed.count("::warning file=data/engine/news.csv::") == 2 and "150%25" in printed
    (tmp_path / "news.csv").write_text(HEAD + f"\ufeff18,Zoë\n18,6,,0,\"Rested, says Pep\",BBC,{TODAY}T09:30:00Z\r\n")
    assert news.load(BOOT, 18, tmp_path / "news.csv")[0] == news.Item(18, 6, 0.0, "Rested, says Pep", "BBC", f"{TODAY}T09:30:00+00:00")


def test_the_shipped_file_can_be_read():
    text = news.PATH.read_text(encoding="utf-8")
    assert text.splitlines()[0] == HEAD.strip()


# ---------------------------------------------------------------- the effect

def projections(p_play=0.9, p_60=0.76, weeks=(18, 19)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One player a position (ids 0-3), with the same made-up projection each week."""
    rows = [{"element": e, "gw": gw, "p_play": p_play, "p_60": p_60, "appearance": p_play + p_60, "goals": 1.2, "assists": 0.6,
             "clean_sheet": 0.3, "bonus": 0.4, "defcon": 0.2, "other": -0.2} for e in range(4) for gw in weeks]
    proj = pd.DataFrame(rows)
    proj["ep"] = proj[model.COMPONENTS].sum(axis=1)
    return proj, pd.DataFrame({"name": list("abcd"), "posn": range(4), "flag": 0.0}, index=range(4))


def told(chance, element=2, gw=18, **kw):
    proj, info = projections(**kw)
    out, done = news.apply(proj, [news.Item(gw, element, chance, "", "", TODAY)], info)
    return proj, out, done


def test_without_news_projections_are_the_very_same():
    proj, info = projections()
    out, done = news.apply(proj, [], info)
    assert out is proj and done == []


@pytest.mark.parametrize("chance", [0, 30, 100])
def test_only_that_player_in_that_gameweek_moves_and_the_parts_still_add_up(chance):
    proj, out, done = told(chance)
    mine = (out.element == 2) & (out.gw == 18)
    pd.testing.assert_frame_equal(out[~mine], proj[~mine])
    now, before = out[mine].iloc[0], proj[mine].iloc[0]
    assert now.ep == pytest.approx(now[model.COMPONENTS].sum()) and now.appearance == pytest.approx(now.p_play + now.p_60)
    assert 0 <= now.p_60 <= now.p_play <= 1
    assert done[0]["ep"] == pytest.approx(now.ep, abs=0.01) and done[0]["ep_before"] == pytest.approx(before.ep, abs=0.01)
    for c in ("p_play", "p_60", "goals", "assists", "clean_sheet", "bonus", "defcon", "ep"):
        assert (now[c] < before[c]) == (chance < 82), c


@pytest.mark.parametrize("element", range(4))
def test_more_chance_of_starting_is_always_worth_more(element):
    seen = [told(c, element)[2][0]["ep"] for c in range(0, 101, 10)]
    assert seen == sorted(seen) and seen[0] < seen[-1]


def test_benched_is_not_ruled_out_except_for_goalkeepers():
    keeper, *others = (told(0, e)[1].query("gw == 18 and element == @e").iloc[0] for e in range(4))
    assert keeper.p_play < 0.05 and keeper.ep < 0.1
    for p in others:
        assert 0.4 < p.p_play < 0.9 and p.p_60 == 0 and p.clean_sheet == 0 and p.ep > 0.4


def test_the_models_own_view_back_again_changes_little():
    proj, out, _ = told(100 * 0.76 / news.SIXTY[2])
    assert abs(out.ep - proj.ep).max() < 0.1 and abs(out.p_play - proj.p_play).max() < 0.05


def test_fringe_players_stay_sensible():
    _, out, _ = told(0, p_play=0.05, p_60=0.01)
    assert out.p_play.max() <= 0.05
    _, out, done = told(100, p_play=0.0, p_60=0.0)
    assert np.isfinite(out[[*model.COMPONENTS, "ep"]].to_numpy()).all() and len(done) == 1


def test_an_official_out_flag_and_a_missing_match_win_over_the_news():
    proj, info = projections()
    info.loc[1, "flag"], info.loc[2, "flag"] = -100.0, -75.0
    items = [news.Item(gw, e, 100, "", "", TODAY) for gw, e in ((18, 1), (30, 0), (18, 77), (18, 2))]
    said = []
    out, done = news.apply(proj, items, info, say=said.append)
    assert [d["element"] for d in done] == [2] and len(said) == 3 and "lists him as out" in said[0]
    pd.testing.assert_frame_equal(out[out.element != 2], proj[proj.element != 2])


def test_both_matches_of_a_double_gameweek_are_counted_together():
    proj, info = projections(weeks=(18, 18))
    out, done = news.apply(proj, [news.Item(18, 3, 0, "", "", TODAY)], info)
    assert done[0]["ep_before"] == pytest.approx(2 * proj.ep[0], abs=0.01) and (out[out.element == 3].p_60 == 0).all()
