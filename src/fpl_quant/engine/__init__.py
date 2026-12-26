"""The decision engine: projections, planner and chips, built to be tested end to end.

    history  completed seasons (committed parquet) + this season from the FPL API
    odds     bookmaker prices -> expected goals per side
    ratings  team attack/defence fitted on those goals, for fixtures nobody has priced yet
    features what was knowable about every player at each deadline
    model    gradient-boosted scoring components -> expected points
    planner  exact transfer / line-up optimiser over the coming gameweeks
    manager  one deadline's decision: transfers, captain, chip
    replay   that same decision, run through whole past seasons
    live     this week's run, and feeds.py writes what the app reads

Every number a decision uses is dated before the deadline it is used for. `replay` runs the
production `manager.decide()`, not a copy of it, so the backtest measures what actually ships.
See docs/ENGINE.md for the method and the results.
"""
