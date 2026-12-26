"""Download the three public data sets into data/raw/.

Run this once:  python get_data.py

Nothing here needs an account or a key. Files already on disk are kept, so
delete one if you want a fresh copy.
"""

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).parent
RAW = HERE / "data" / "raw"

# E. coli tests by the Connecticut River Conservancy, from the federal
# Water Quality Portal (run by EPA and USGS).
BACTERIA_URL = "https://www.waterqualitydata.us/data/Result/search?" + urlencode(
    {
        "organization": "CONNRIVERCONSERVANCY",
        "characteristicName": "Escherichia coli",
        "dataProfile": "resultPhysChem",
        "mimeType": "csv",
        "zip": "no",
    }
)

# Daily rainfall from NOAA's GHCN-Daily, one file per weather station.
RAIN_URL = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{station}.csv"

# Average river flow for each day, from USGS.
FLOW_URL = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items?" + urlencode(
    {
        "f": "csv",
        "parameter_code": "00060",  # flow, in cubic feet per second
        "statistic_id": "00003",  # the daily average
        "time": "2012-01-01/..",
        "limit": 50000,
        "skipGeometry": "true",
        "properties": "time,value,approval_status",
    }
)


def download(url: str, path: Path) -> None:
    if path.exists():
        print(f"already have {path.name}")
        return
    with urlopen(url, timeout=180) as response:
        content = response.read()
    path.write_bytes(content)
    print(f"downloaded {path.name} ({len(content) / 1e6:.1f} MB)")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(HERE / "sites.csv", dtype=str)

    download(BACTERIA_URL, RAW / "bacteria.csv")
    for station in sites["rain_station"].unique():
        download(RAIN_URL.format(station=station), RAW / f"rain_{station}.csv")
    for gauge in sites["flow_gauge"].unique():
        url = f"{FLOW_URL}&monitoring_location_id=USGS-{gauge}"
        download(url, RAW / f"flow_{gauge}.csv")


if __name__ == "__main__":
    main()
