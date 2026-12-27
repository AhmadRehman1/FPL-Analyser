"""Two scheduled runs finishing together must leave one run's files on master, never a mix of both."""

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout


def commit_feeds(clone: Path) -> None:
    subprocess.run(["bash", str(ROOT / "scripts" / "ci_commit_generated.sh"), "engine run", "data/dashboard", "data/model_team"],
                   cwd=clone, check=True, capture_output=True)


def write_plan(clone: Path, captain: str, chip: str | None, points: float) -> dict:
    plan = {"captain": captain, "note": "unchanged", "chip": chip, "lineup": [{"name": n, "captain": n == captain} for n in ("Haaland", "Saka", "Rogers")],
            "points": points}
    for name in ("dashboard/real_squad_1.json", "model_team/state.json"):
        (clone / "data" / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / "data" / name).write_text(json.dumps(plan, indent=1))
    return plan


def test_a_race_keeps_one_runs_whole_files(tmp_path):
    remote, first, second = (tmp_path / n for n in ("remote.git", "first", "second"))
    git(tmp_path, "init", "-q", "--bare", "-b", "master", str(remote))
    git(tmp_path, "clone", "-q", str(remote), str(first))
    shutil.copy(ROOT / ".gitattributes", first)
    write_plan(first, "Haaland", None, 60.0)
    git(first, "add", "-A")
    git(first, "commit", "-q", "-m", "base")
    git(first, "push", "-q", "origin", "HEAD:master")
    git(tmp_path, "clone", "-q", str(remote), str(second))

    write_plan(first, "Saka", "bench_boost", 66.0)              # Haaland is ruled out...
    commit_feeds(first)
    (second / "data/dashboard/other.json").write_text("{}")
    final = write_plan(second, "Haaland", "free_hit", 61.0)     # ...and fit again in the run that ends last
    commit_feeds(second)

    git(first, "pull", "-q", "origin", "master")
    for name in ("dashboard/real_squad_1.json", "model_team/state.json"):
        assert json.loads((first / "data" / name).read_text()) == final


def test_news_typed_in_during_a_run_survives_the_runs_commit(tmp_path):
    remote, run, phone, importer = (tmp_path / n for n in ("remote.git", "run", "phone", "importer"))
    git(tmp_path, "init", "-q", "--bare", "-b", "master", str(remote))
    git(tmp_path, "clone", "-q", str(remote), str(run))
    shutil.copy(ROOT / ".gitattributes", run)
    write_plan(run, "Haaland", None, 60.0)
    news = "data/engine/news.csv"
    (run / "data/engine").mkdir()
    (run / news).write_text("header\n")
    git(run, "add", "-A")
    git(run, "commit", "-q", "-m", "base")
    git(run, "push", "-q", "origin", "HEAD:master")
    for clone, row in ((phone, "Saka"), (importer, "Rice")):
        git(tmp_path, "clone", "-q", str(remote), str(clone))
        (clone / news).write_text(f"header\n{row}\n")
        git(clone, "commit", "-qam", row)
    git(phone, "push", "-q", "origin", "HEAD:master")
    write_plan(run, "Saka", "bench_boost", 66.0)
    commit_feeds(run)
    assert (run / news).read_text() == "header\nSaka\n"
    git(importer, "pull", "-q", "--no-rebase", "--no-edit", "origin", "master")
    assert sorted((importer / news).read_text().split()) == ["Rice", "Saka", "header"], "two edits at once keep both rows"


def test_the_workflow_runs_on_news_and_never_commits_it():
    text = (ROOT / ".github/workflows/engine.yml").read_text()
    paths, steps = text.split("workflow_dispatch:")[0], text.split("jobs:")[1]
    assert '"data/engine/news.csv"' in paths.split("push:")[1] and "news.csv" not in steps
