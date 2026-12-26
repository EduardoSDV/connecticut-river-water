"""The forecast model: how risky is this place, given the rain so far?

It is a logistic regression on the place and three rain totals. Eduardo chose
it over adding river flow or using boosted trees, because all three scored
about the same and this one is the easiest to explain (see notebook 02).
"""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

LIMIT = 235  # E. coli per 100 mL: the Conservancy's swimming limit
WET_INCHES = 0.1  # more rain than this in 48 hours counts as wet weather
WARN_FROM = 0.15  # warn people when the risk is at least this high
RAIN = ["rain_24h", "rain_48h", "rain_7d"]


def is_unsafe(tests: pd.DataFrame) -> pd.Series:
    return tests["ecoli"] >= LIMIT


def make_model() -> Pipeline:
    """An untrained model that takes a table with the site and rain columns."""
    # The logarithm makes the first half inch count more than the fifth inch.
    rain = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
    place = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return make_pipeline(
        make_column_transformer((rain, RAIN), (place, ["site"])),
        LogisticRegression(max_iter=1000),
    )


def model_risk(past: pd.DataFrame, new: pd.DataFrame) -> np.ndarray:
    """Learn from past tests, then give the risk (0 to 1) for each new one."""
    return make_model().fit(past, is_unsafe(past)).predict_proba(new)[:, 1]


def place_history_risk(past: pd.DataFrame, new: pd.DataFrame) -> np.ndarray:
    """The rival: how often this place was unsafe before, in the same weather."""
    past_wet = past["rain_48h"] > WET_INCHES
    share = is_unsafe(past).groupby([past["site"], past_wet]).mean()
    keys = pd.MultiIndex.from_arrays([new["site"], new["rain_48h"] > WET_INCHES])
    # A place we know nothing about gets the average of all places.
    return share.reindex(keys).fillna(is_unsafe(past).mean()).to_numpy()
