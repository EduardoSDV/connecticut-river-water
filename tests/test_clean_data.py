import pandas as pd
import pytest

from clean_data import clean_bacteria, clean_flow, clean_rain

SITES = pd.DataFrame({"site": ["dock", "beach"], "old_id": ["OLD1", None], "new_id": ["NEW1", "NEW2"]})


def bacteria_row(**changes):
    row = {
        "ActivityTypeCode": "Sample-Routine",
        "MonitoringLocationIdentifier": "CONNRIVERCONSERVANCY-NEW1",
        "ActivityStartDate": "2024-06-06",
        "ResultMeasureValue": "50",
        "ResultDetectionConditionText": None,
        "DetectionQuantitationLimitMeasure/MeasureValue": None,
    }
    return row | changes


def clean(*rows):
    return clean_bacteria(pd.DataFrame(rows), SITES)


def test_old_and_new_codes_become_one_site():
    result = clean(
        bacteria_row(),
        bacteria_row(
            MonitoringLocationIdentifier="CONNRIVERCONSERVANCY-OLD1", ActivityStartDate="2020-07-02"
        ),
    )
    assert result["site"].tolist() == ["dock", "dock"]


def test_lab_checks_and_other_places_are_dropped():
    result = clean(
        bacteria_row(),
        bacteria_row(ActivityTypeCode="Quality Control Sample-Field Blank"),
        bacteria_row(MonitoringLocationIdentifier="CONNRIVERCONSERVANCY-ELSEWHERE"),
    )
    assert len(result) == 1


def test_too_many_to_count_uses_the_lab_limit():
    result = clean(
        bacteria_row(
            ResultMeasureValue=None,
            ResultDetectionConditionText="Present Above Quantification Limit",
            **{"DetectionQuantitationLimitMeasure/MeasureValue": 2419.6},
        )
    )
    assert result["ecoli"].item() == 2419.6


def test_empty_result_without_a_reason_is_dropped():
    assert clean(bacteria_row(), bacteria_row(ResultMeasureValue=None, ActivityStartDate="2024-06-13")).shape[0] == 1


def test_two_tests_on_one_morning_keep_the_higher():
    result = clean(bacteria_row(ResultMeasureValue="8.5"), bacteria_row(ResultMeasureValue="119.8"))
    assert result["ecoli"].tolist() == [119.8]


def rain_rows(values, obs_time):
    days = pd.date_range("2024-06-01", periods=len(values)).strftime("%Y%m%d").astype(int)
    return pd.DataFrame(
        {"DATE": days, "ELEMENT": "PRCP", "DATA_VALUE": values, "Q_FLAG": None, "OBS_TIME": obs_time}
    )


def test_morning_gauge_counts_todays_reading():
    rain = clean_rain(rain_rows([0, 0, 254], obs_time=700)).set_index("date")
    assert rain.loc["2024-06-03", "rain_24h"] == pytest.approx(1.0)


def test_midnight_gauge_never_uses_rain_from_later_today():
    rain = clean_rain(rain_rows([0, 0, 254], obs_time=2400)).set_index("date")
    assert rain.loc["2024-06-03", "rain_24h"] == 0
    assert rain.loc["2024-06-04", "rain_24h"] == pytest.approx(1.0)


def test_a_missing_day_leaves_the_48_hour_total_empty():
    rows = rain_rows([254, 254, 254], obs_time=700).drop(index=1)
    rain = clean_rain(rows).set_index("date")
    assert pd.isna(rain.loc["2024-06-03", "rain_48h"])


def test_flow_only_looks_at_earlier_days():
    raw = pd.DataFrame({"time": ["2024-06-03", "2024-06-01", "2024-06-02"], "value": [999.0, 100.0, 150.0]})
    today = clean_flow(raw).set_index("date").loc["2024-06-03"]
    assert today["flow_yesterday"] == 150
    assert today["flow_change"] == 1.5
