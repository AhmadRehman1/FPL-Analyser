"""Remind the owner of the coming deadline with a GitHub issue (see src/fpl_quant/engine/remind.py).

    PYTHONPATH=src python scripts/engine_remind.py [--dry-run]

engine.yml runs this after each plan. It reads GITHUB_TOKEN and GITHUB_REPOSITORY; --dry-run only
prints what it would do.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from engine_run import TRACKED  # noqa: E402

from fpl_quant.engine import history, remind  # noqa: E402

APP = "https://ahmadrehman1.github.io/FPL-Analyser/"


def main() -> None:
    dry = "--dry-run" in sys.argv
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    url = f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{repo}/issues"
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {os.environ.get('GITHUB_TOKEN', '')}", "Accept": "application/vnd.github+json"})

    def call(method: str, where: str, payload: dict | None = None):
        r = session.request(method, where, json=payload, timeout=30)
        r.raise_for_status()
        return r.json()

    now = pd.Timestamp.now(tz="UTC")
    events = history.get(f"{history.API}/bootstrap-static/").json()["events"]
    ahead = [(pd.Timestamp(e["deadline_time"]), e["id"]) for e in events if pd.Timestamp(e["deadline_time"]) > now]
    if not ahead:
        return
    deadline, gw = min(ahead)
    paths = [REPO_ROOT / "data" / "dashboard" / f"real_squad_{t.partition(':')[0]}.json" for t in TRACKED]
    feeds = [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.exists()]
    issues = [] if dry else call("GET", f"{url}?state=all&labels={remind.LABEL}&per_page=50")
    for step in remind.steps(issues, feeds, gw, deadline, now, APP):
        print(f"[remind] {step}")
        if dry:
            continue
        do, number = step.pop("do"), step.pop("number", None)
        if do == "open":
            call("POST", url, {**step, "labels": [remind.LABEL], "assignees": [repo.partition("/")[0]]})
        elif do == "comment":
            call("POST", f"{url}/{number}/comments", step)
        else:
            call("PATCH", f"{url}/{number}", step if do == "update" else {"state": "closed"})


if __name__ == "__main__":
    main()
