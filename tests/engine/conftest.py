"""Fixtures for the engine's tests. No network: the league is invented (invented_league.py)."""

import numpy as np
import pandas as pd
import pytest
from invented_league import season_rows

from fpl_quant.engine import history, model, odds


@pytest.fixture(scope="session")
def league() -> history.History:
    rng = np.random.default_rng(3)
    p1, m1 = season_rows("2024-25", "2024-08-17 14:00", rng)
    p2, m2 = season_rows("2025-26", "2025-08-16 14:00", rng)
    flags = pd.DataFrame({"season": ["2025-26"], "g0": [5], "element": [3], "flag": [-100.0], "pen": [np.nan]})
    return history.History(history.tidy(pd.DataFrame(p1 + p2)), pd.DataFrame(m1 + m2)[odds.MATCH_COLUMNS], flags)


@pytest.fixture(scope="session")
def quick_recipe():
    """A few shallow trees: enough to exercise the code, not to forecast."""
    old_recipe, old_params, old_first = dict(model.RECIPE), dict(model.PARAMS), model.FIRST_SEASON
    model.RECIPE.update({k: (g, 8, {**o, "min_data_in_leaf": 20}) for k, (g, _, o) in old_recipe.items()})
    model.PARAMS.update({"min_data_in_leaf": 20, "num_leaves": 7})
    model.FIRST_SEASON = "2024-25"
    yield
    model.RECIPE.update(old_recipe)
    model.PARAMS.clear()
    model.PARAMS.update(old_params)
    model.FIRST_SEASON = old_first
