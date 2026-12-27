# The engine

`src/fpl_quant/engine/` decides what the app recommends: who to transfer, who to captain, and when to play each chip. It replaced the original model in December 2026.

## Why the original was replaced

After 16 gameweeks of 2026-27 the original model's own team had 882 points. The average manager had 858. There were two causes.

**Its decisions ignored who would actually play.**

- A transfer was valued as the difference between two players' projected totals, even if neither would start. Replacing a dead bench player looked like the best move on the board, so that is where the free transfers went.
- A Wildcard was valued by comparing all 15 players' totals. A good Wildcard squad has a cheap bench, so every Wildcard priced as a loss (−31 points in GW16). The team never played one.
- "Rate my team" had the same flaw. It told the main tracked account its squad was 39 points *better* than the best possible one.

**Its projections were weak where it mattered.** They were fitted on two past seasons and used no betting odds. For players owned by more than 10% of managers, they barely tracked what happened:

| 2026-27 GW2-16, same player-gameweeks | Players | Original | Engine |
|---|---|---|---|
| Correlation with points, all | 9,981 | 0.53 | **0.59** |
| over 2% owned | 1,907 | 0.34 | **0.42** |
| over 10% owned | 574 | 0.19 | **0.30** |

The original's numbers are the projections it published before each deadline. The engine's come from a model that had not seen the season. The gap is well clear of noise on every row (95% interval for the last: +0.05 to +0.19). Over 2024-26 the engine also beats FPL's own expected points among those players, 0.38 to 0.26.

## How it works

1. **Team goals** (`odds.py`, `ratings.py`). Bookmaker prices become expected goals for each side. Odds only exist a few days ahead, so attack and defence ratings fitted on them cover later fixtures.
2. **What was known** (`features.py`). For every player at every deadline: recent and long-run minutes, xG, xA, bonus and defensive actions, price, ownership, transfers, injury flag, rivals for his place, and the fixture. Transfers matter because managers react to press conferences, so they carry team news.
3. **Expected points** (`model.py`). Gradient-boosted trees predict the chance of playing, then goals, assists, clean sheets, bonus and the rest. Training uses ten seasons, including this season's finished gameweeks.
4. **Transfers and line-up** (`planner.py`). One exact optimisation over the next eight gameweeks. It counts points actually scored: the XI, the captain twice, the bench at the rate it gets used, minus hits. Budget, selling prices, club limits and banked transfers are all inside it.
5. **Chips** (`manager.py`). Each chip is valued in every gameweek in view, against the chance of a better week later, which falls to nothing as it nears expiry. Chips are scheduled together, one per week, and the transfers build towards them.

A published return date ("Expected back 30 Dec") rules a player out until then.

Many plans are worth almost the same, so a tiny change in the inputs can swap one for another, chip included. Once the app has given its advice for a deadline, that advice stands until a new plan is worth at least a full point more, or the old one can't be followed any more.

## Does it work?

`scripts/engine_backtest.py` plays whole seasons with the same `manager.decide()` the live run uses. One squad starts at £100m and carries on through real prices, transfer limits, hits, chips and auto-subs. Each season is projected by a model trained only on earlier seasons.

| Season | Engine | Median manager | Top 1m | Top 100k | Finish |
|---|---|---|---|---|---|
| 2020-21 | 2395 | 1843 | 2187 | 2392 | top 100k |
| 2021-22 | 2429 | 1821 | 2233 | 2505 | top 500k |
| 2022-23 | 2455 | 1961 | 2355 | 2527 | top 500k |
| 2023-24 | 2310 | 1945 | 2304 | 2486 | top 1m |
| 2024-25 | 2339 | 1976 | 2348 | 2512 | just outside the top 1m |
| 2025-26 | 2323 | 1867 | 2191 | 2326 | top 500k |
| **Average** | **2375** | **1902** | | | |

Replaying 2026-27 the same way gives 1051 points after GW16, against 858 for the average manager.

The projections are also honest about size. The 1,146 times a player was projected 5 to 6 points, the average projection was 5.4 and the average score 5.4. `data/engine/calibration.json` has the full table.

### What to keep in mind

- **Luck is large.** The same engine with tiny changes can score 100 points more or less in a season. By its own projections it expected 2333 a season, so about 42 of the 2375 was good fortune. Judge it on the average, not on one season.
- **It is a backtest, and a slightly flattering one.** No model saw the season it was projecting, but the planner's settings and chip rules were chosen with these seasons in view. Nearby settings all scored about the same.
- **The fixture list is the final one.** Rearranged matches are therefore seen early. Replaying all six seasons with only the fixtures FPL had published by each deadline costs 7 to 18 expected points a season on average, and at most 76 (2020-21, when Covid moved many matches). Those replays scored 2315 to 2334 a season, and beat the median by at least 290 in every one.
- **Nothing else leaks backwards.** Scrambling every result, price, odds line and injury flag recorded after a deadline changed no projection or decision at the eight deadlines tested.
- **Injury flags only exist from 2024-25.** Older seasons are played without them, which works against the engine.
- **The rank columns are estimates**, interpolated from a random sample of 900 real managers' histories.
- **The median is a low bar.** It counts teams abandoned during the season. Among sampled managers who still play today, the median past season was about 2086, and the engine's replays beat about 90% of them.

The real test is live. The model's own team commits every decision before its deadline, and the [track record page](../track-record.html) reports it separately from the original model's.

### What was tried and left out

| Idea | Result |
|---|---|
| Leaving out ownership and transfers | Worse: correlation 0.42 to 0.40 among owned players |
| Weighting recent seasons, or owned players, more | No gain |
| Correcting for superstars being under-projected | Fixed the bias, but the picks scored no more |
| Solving the later weeks in whole players too | 80 times slower. In 3 of 4 test cases this week's move was the same, and in the fourth nearly so |
| Playing chips without planning transfers around them | About 11 expected points a season worse |

## Running it

```bash
pip install -r requirements.lock
PYTHONPATH=src python scripts/engine_run.py                  # this week, for the tracked accounts
PYTHONPATH=src python scripts/engine_run.py 1234567:My team  # or any FPL entry
PYTHONPATH=src python scripts/engine_backtest.py --seasons all --live
```

The first run fits the model (about two minutes) and keeps it in `.engine/`. It is refitted once it has missed two finished gameweeks.

`.github/workflows/engine.yml` runs it several times a day and commits the app's feeds. GitHub starts scheduled runs hours late, so a run that lands in the last six hours before a deadline stays on and plans again every hour, the last time 40 minutes before it. In the last 24 hours before a deadline it also opens a GitHub issue, assigned to the repository owner, with each tracked team's moves. It comments if the advice changes; closing it means "done". `engine_backtest.yml` replays the current season every Sunday and after any change to the engine.

| File | What it is |
|---|---|
| `data/engine/history.parquet` | Every player's every match, 2016-17 to 2025-26 |
| `data/engine/matches.parquet` | Results and market goals, 2014-15 to 2025-26 |
| `data/engine/flags.parquet`, `flags_<season>.csv` | Injury flags as they stood before each deadline. FPL overwrites them, so each run logs its own |
| `data/engine/calibration.json` | Outcome ranges and chip values, from `scripts/engine_calibration.py` |
| `data/engine/backtest.json` | The table above, for the track record page |

**Once a year**, after GW38 and before FPL resets in July: `python scripts/engine_build_history.py add-season`. It appends the finished season to the history.

If football-data.co.uk is down, the run carries on with the ratings alone. If one manager's data can't be read, everyone else's plan is still written and the workflow fails visibly.

## The original model

Its code (the rest of `src/fpl_quant/`), tests and research are still here for reference. Its workflows are off their schedules but can be run by hand; most of them write the same files as the engine, so a manual run overwrites live feeds until the engine's next one.
