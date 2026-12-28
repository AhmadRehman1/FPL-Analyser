"""This week's run: project every player, then plan for the model's team and each tracked manager.

    PYTHONPATH=src python scripts/engine_run.py [ENTRY_ID:Label ...] [--retrain] [--out DIR]

Needs only the internet: the FPL API, plus football-data.co.uk for odds (optional). The fitted
model is kept in .engine/ and refitted every couple of gameweeks, which takes about two minutes;
everything else takes about one. Safe to run as often as you like before a deadline.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fpl_quant.engine import feeds, history, ledger, live, news, record  # noqa: E402

TRACKED = ["7139944:ChatGPT template team", "1305242:Main account"]
MODEL_PATH = REPO_ROOT / ".engine" / "model.json.gz"
LEDGER = REPO_ROOT / "data" / "model_team" / "state.json"


def write(root: Path, files: dict[str, dict]) -> None:
    for name, payload in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        indent = None if "projections" in name else 1        # the one big feed
        target.write_text(json.dumps(feeds.public(payload), indent=indent, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def plan_manager(week: live.Week, entry_id: int, label: str, out: Path) -> dict:
    """Everything for one manager: their feeds, their fixture swing for the shared roadmap, and a log line."""
    writer = feeds.Writer(week)
    entry = live.fetch_entry(entry_id, week)
    standing = {p: feeds.published_advice(read(out / f"dashboard/real_squad_{entry_id}{p}.json"), week.gw) for p in ("", "_attack")}
    plan = writer.plan(entry, label, standing=standing[""])
    d = plan["_"]["decision"]
    files = {
        f"dashboard/real_squad_{entry_id}.json": plan,
        f"dashboard/real_squad_{entry_id}_attack.json": writer.plan(entry, label, posture="attack", standing=standing["_attack"]),
        f"forward_plan/{entry_id}.json": writer.forward(str(entry_id), entry.name, d, entry_id, entry.current_gw),
        f"decision_log/{entry_id}_{feeds.app_season(week.season)}_gw{week.gw}.json": record.advice(writer, entry, d),
    }
    for name, payload in (("decision", writer.decision(plan, entry)), ("squad_grade", writer.grade(entry, plan)),
                          ("scenarios", writer.scenarios(entry, plan))):
        files[f"dashboard/{name}_{entry_id}_latest.json"] = payload
        files[f"dashboard/{name}_{entry_id}_{week.gw}_{writer.asof}.json"] = payload      # the dated copy is the record
    return {
        "files": files, "swing": writer.fixture_swing(entry, label, plan),
        "line": f"[{entry.name}] GW{week.gw}: {writer.label(d)[1]} | captain {writer.name[d.captain]} | "
                f"{d.expected:.1f} projected | chips {plan['chip_plan']}",
    }


def plan_model_team(writer: feeds.Writer, out: Path) -> str:
    """Score the model's own team, commit its next decision, and write its feeds."""
    state = ledger.load(LEDGER)
    ledger.settle(state, writer.week.current)
    row, decision = ledger.decide_next(state, writer)
    ledger.save(out / "model_team" / "state.json", state)
    forward = writer.forward("model_team", ledger.LABEL, decision, None, max(writer.week.current.finished_gws, default=0))
    write(out, {"dashboard/app_model_team.json": ledger.summary(state, writer), "forward_plan/model_team.json": forward})
    return f"[model team] GW{row['gameweek']}: {row['action']}: {row['action_detail']} | {row['projected_points']} projected"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entries", nargs="*", help="ENTRY_ID or ENTRY_ID:Label (default: the tracked accounts)")
    ap.add_argument("--retrain", action="store_true", help="refit the model even if the saved one is recent")
    ap.add_argument("--only-entries", action="store_true", help="leave the shared feeds and the model team alone")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--minutes-to-next", action="store_true", help="only print how long a scheduled run should wait before another (0 = stop)")
    a = ap.parse_args()
    if a.minutes_to_next:
        events = history.get(f"{history.API}/bootstrap-static/").json()["events"]
        print(live.minutes_to_next_run(pd.Timestamp.now(tz="UTC"), [pd.Timestamp(e["deadline_time"]) for e in events]))
        return
    started = time.time()
    current = history.fetch_current()
    print(history.dump_current(current), flush=True)
    if current.next_gw is None:
        print("No deadline ahead: the season is over.")
        return
    history.log_flags(current.bootstrap, current.season, current.next_gw)
    hist = history.load()
    fitted = live.fitted_model(current, hist, MODEL_PATH, retrain=a.retrain)
    week = live.project(current, hist, fitted, team_news=news.load(current.bootstrap, current.next_gw))
    writer = feeds.Writer(week)
    for n in week.news:
        print(f"[news] GW{n['gw']}: {writer.name[n['element']]} {n['start_chance']:g}% to start, {n['ep_before']:.1f} to {n['ep']:.1f} points", flush=True)
    print(f"[engine] GW{week.gw}, deadline {week.deadline:%a %d %b %H:%M} UTC, model {fitted.meta.get('trained_at')} "
          f"({time.time() - started:.0f}s)", flush=True)

    entries = [e.partition(":") for e in a.entries or TRACKED]
    failed, swings = [], []
    with concurrent.futures.ProcessPoolExecutor(min(len(entries) + 1, os.cpu_count() or 1)) as pool:
        jobs = {pool.submit(plan_manager, week, int(i), label or f"Manager {i}", a.out): i for i, _, label in entries}
        if not a.only_entries:
            print(plan_model_team(writer, a.out), flush=True)
            projections = writer.projections()
            write(a.out, {"dashboard/projections_latest.json": projections, f"dashboard/projections_{writer.asof}.json": projections})
        for job in concurrent.futures.as_completed(jobs):
            entry_id = jobs[job]
            try:
                done = job.result()
            except Exception as e:  # noqa: BLE001 -- one manager's API hiccup must not cost everyone else their plan
                failed.append(entry_id)
                print(f"::error::engine: entry {entry_id} failed: {type(e).__name__}: {e}", flush=True)
                continue
            write(a.out, done["files"])
            swings.append(done["swing"])
            print(done["line"], flush=True)
    if not a.only_entries:
        scored = record.settle(a.out / "decision_log", current)
        print(f"[record] scored {scored} logged decisions", flush=True)
        write(a.out, {"dashboard/app_track_record.json": record.track_record(a.out / "decision_log", writer),
                      "dashboard/chip_timing_roadmap.json": writer.roadmap(sorted(swings, key=lambda x: x["entry_id"]))})
    each = sorted(p for p in (a.out / "forward_plan").glob("*.json") if p.stem != "forward_plan_latest")
    write(a.out, {"forward_plan/forward_plan_latest.json": {
        "generated_at": feeds.timestamp(), "target_season": feeds.app_season(week.season), "engine": feeds.ENGINE,
        "entities": {p.stem: plan for p in each if (plan := read(p))}}})
    print(f"[engine] done in {time.time() - started:.0f}s", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
