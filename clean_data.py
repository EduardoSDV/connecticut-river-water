"""Turn the raw downloads into one table: one row per water test.

Run this after get_data.py:  python clean_data.py

Each row says where and when the water was tested, how much E. coli was found,
and only what could have been known BEFORE the sample was taken: rain that had
already fallen and river flow up to the day before.
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"
CLEAN = HERE / "data" / "clean"

MM_PER_INCH = 25.4


def clean_bacteria(raw: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Keep real river samples at our sites and make every result a number."""
    # The file also holds lab checks: blanks, repeats and spiked samples.
    tests = raw[raw["ActivityTypeCode"] == "Sample-Routine"].copy()

    # The Conservancy renamed its sites in 2022, so each place has two codes.
    code_to_site = {
        code: row.site
        for row in sites.itertuples()
        for code in (row.old_id, row.new_id)
        if isinstance(code, str)
    }
    code = tests["MonitoringLocationIdentifier"].str.removeprefix("CONNRIVERCONSERVANCY-")
    tests["site"] = code.map(code_to_site)
    tests = tests.dropna(subset="site")

    # The lab can't count above or below certain limits. Then the result is
    # empty and the limit is in another column. We use the limit itself, so
    # 2419.6 means "2419.6 or more".
    result = pd.to_numeric(tests["ResultMeasureValue"], errors="coerce")
    limit = pd.to_numeric(
        tests["DetectionQuantitationLimitMeasure/MeasureValue"], errors="coerce"
    )
    outside_limits = tests["ResultDetectionConditionText"].notna()
    tests["ecoli"] = result.where(~(result.isna() & outside_limits), limit)
    tests["date"] = pd.to_datetime(tests["ActivityStartDate"])
    tests = tests.dropna(subset="ecoli")

    # Twice, two people tested the same place on the same morning. Keep the
    # higher number, because missing dirty water is the worse mistake.
    return tests.groupby(["site", "date"], as_index=False)["ecoli"].max()


def clean_rain(raw: pd.DataFrame) -> pd.DataFrame:
    """Rain that had finished falling by the morning of each date, in inches.

    Volunteer stations read their gauge around 7 am, so today's reading is
    already past rain. Airport stations count midnight to midnight, so today's
    total includes rain that falls after the sample. For those we move every
    total one day later, and "today" then means yesterday's rain.
    """
    rain = raw[(raw["ELEMENT"] == "PRCP") & raw["Q_FLAG"].isna()].copy()
    date = pd.to_datetime(rain["DATE"].astype(str), format="%Y%m%d")
    ends_at_midnight = rain["OBS_TIME"] == 2400
    rain["date"] = date.where(~ends_at_midnight, date + pd.Timedelta(days=1))
    rain["inches"] = rain["DATA_VALUE"] / 10 / MM_PER_INCH  # stored in 0.1 mm

    # One row per calendar day, so a missing day stays missing instead of
    # quietly shrinking the 48-hour and 7-day windows.
    daily = rain.groupby("date")["inches"].max().asfreq("D")
    return pd.DataFrame(
        {
            "rain_24h": daily,
            "rain_48h": daily.rolling(2).sum(),
            "rain_7d": daily.rolling(7).sum(),
        }
    ).reset_index()


def clean_flow(raw: pd.DataFrame) -> pd.DataFrame:
    """River flow the day before each date, and how much it had just changed."""
    raw = raw.assign(date=pd.to_datetime(raw["time"]))
    daily = raw.groupby("date")["value"].mean().asfreq("D")
    yesterday = daily.shift(1)
    return pd.DataFrame(
        {
            "flow_yesterday": yesterday,
            "flow_change": yesterday / daily.shift(2),
        }
    ).reset_index()


def build_table() -> pd.DataFrame:
    sites = pd.read_csv(HERE / "sites.csv", dtype={"flow_gauge": str})
    bacteria = pd.read_csv(RAW / "bacteria.csv", low_memory=False)
    table = clean_bacteria(bacteria, sites).merge(
        sites[["site", "name", "lat", "rain_station", "flow_gauge"]], on="site"
    )

    rain = pd.concat(
        clean_rain(pd.read_csv(RAW / f"rain_{s}.csv", low_memory=False)).assign(rain_station=s)
        for s in sites["rain_station"].unique()
    )
    flow = pd.concat(
        clean_flow(pd.read_csv(RAW / f"flow_{g}.csv")).assign(flow_gauge=g)
        for g in sites["flow_gauge"].unique()
    )
    table = table.merge(rain, on=["rain_station", "date"], how="left")
    table = table.merge(flow, on=["flow_gauge", "date"], how="left")
    table.insert(2, "year", table["date"].dt.year)
    return table.sort_values(["date", "lat"], ascending=[True, False], ignore_index=True)


def main() -> None:
    CLEAN.mkdir(parents=True, exist_ok=True)
    table = build_table()
    table.to_csv(CLEAN / "water_tests.csv", index=False)
    print(f"{len(table)} tests at {table['site'].nunique()} places, ", end="")
    print(f"{table['year'].min()} to {table['year'].max()}")
    print("Missing values per column:")
    print(table.isna().sum()[lambda n: n > 0].to_string() or "none")


if __name__ == "__main__":
    main()
