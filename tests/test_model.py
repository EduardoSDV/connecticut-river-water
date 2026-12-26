import numpy as np
import pandas as pd
import pytest

from model import is_unsafe, model_risk, place_history_risk


def water_tests(site, rain, ecoli):
    return pd.DataFrame(
        {"site": site, "rain_24h": rain, "rain_48h": rain, "rain_7d": rain, "ecoli": ecoli}
    )


@pytest.fixture
def past():
    """A dirty place and a clean one. Both get worse when it rains."""
    return pd.concat(
        [
            water_tests("dirty", [0.0] * 10, [50] * 7 + [900] * 3),
            water_tests("dirty", [2.0] * 10, [50] * 2 + [900] * 8),
            water_tests("clean", [0.0] * 10, [50] * 10),
            water_tests("clean", [2.0] * 10, [50] * 7 + [900] * 3),
        ],
        ignore_index=True,
    )


def test_the_limit_itself_counts_as_unsafe():
    assert is_unsafe(water_tests("dirty", [0, 0], [234.9, 235])).tolist() == [False, True]


def test_more_rain_means_more_risk(past):
    dry, damp, soaked = model_risk(past, water_tests("dirty", [0.0, 0.5, 2.0], None))
    assert dry < damp < soaked


def test_a_dirtier_place_has_more_risk_in_the_same_rain(past):
    new = pd.concat([water_tests("clean", [1.0], None), water_tests("dirty", [1.0], None)])
    clean, dirty = model_risk(past, new)
    assert clean < dirty


def test_place_history_is_the_past_share_in_the_same_weather(past):
    risk = place_history_risk(past, water_tests("dirty", [0.0, 2.0], None))
    assert risk == pytest.approx([0.3, 0.8])


def test_an_unknown_place_still_gets_a_risk(past):
    new = water_tests("somewhere new", [0.0], None)
    assert place_history_risk(past, new) == pytest.approx([14 / 40])
    assert 0 < model_risk(past, new)[0] < 1


def test_the_answer_is_never_used_for_the_forecast(past):
    clean_day = water_tests("dirty", [1.0], [1])
    dirty_day = water_tests("dirty", [1.0], [2419.6])
    assert np.array_equal(model_risk(past, clean_day), model_risk(past, dirty_day))
