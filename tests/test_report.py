import json

import numpy as np
import pandas as pd
import pytest

from model import RAIN, is_unsafe, model_risk
from report import ENGLISH, HERE, SPANISH, measure, page, risk

RESULTS = json.loads((HERE / "results.json").read_text(encoding="utf-8"))


def made_up_tests():
    """Six years at three places, where rain and the place both raise the risk."""
    rng = np.random.default_rng(0)
    rows = 600
    day, before, week = rng.exponential(0.2, (3, rows))
    place = rng.integers(0, 3, rows)
    dirty = rng.random(rows) < 1 / (1 + np.exp(2 - place - 2 * day))
    return pd.DataFrame(
        {
            "site": np.array(["a", "b", "c"])[place],
            "name": np.array(["A", "B", "C"])[place],
            "lat": 42 + place / 10,
            "date": pd.Timestamp("2020-06-01"),
            "year": 2020 + np.arange(rows) % 6,
            "ecoli": np.where(dirty, 500.0, 20.0),
            "rain_24h": day,
            "rain_48h": day + before,
            "rain_7d": day + before + week,
        }
    )


def test_the_sum_on_the_page_is_the_models_own():
    table = made_up_tests()
    past, new = table[table["year"] < 2025], table[table["year"] == 2025]
    saved = measure(table)["model"]
    by_hand = [risk(saved, row.site, [getattr(row, r) for r in RAIN]) for row in new.itertuples()]
    assert by_hand == pytest.approx(model_risk(past, new), abs=1e-4)


def test_scores_count_every_test_once():
    table = made_up_tests()
    result = measure(table)
    assert result["earlier"]["unsafe"] + result["final"]["unsafe"] == is_unsafe(table).sum()
    assert result["earlier"]["safe"] + result["final"]["safe"] == (~is_unsafe(table)).sum()


def test_both_languages_have_the_same_texts():
    assert ENGLISH.keys() == SPANISH.keys()
    for key in ("methods", "learned_items", "limit_items", "head"):
        assert len(ENGLISH[key]) == len(SPANISH[key])


@pytest.mark.parametrize("path, words", [("docs/index.html", ENGLISH), ("docs/es/index.html", SPANISH)])
def test_saved_pages_match_the_results(path, words):
    assert (HERE / path).read_text(encoding="utf-8") == page(RESULTS, words)


def test_written_conclusions_still_hold():
    earlier, final = RESULTS["earlier"], RESULTS["final"]
    assert (final["model"]["caught"], final["history"]["caught"], final["unsafe"]) == (15, 13, 18)
    assert earlier["model"]["caught"] > earlier["history"]["caught"] > earlier["rule"]["caught"]
