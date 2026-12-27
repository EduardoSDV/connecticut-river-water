# Is the Connecticut River clean enough today?

[![Tests](https://github.com/EduardoSDV/connecticut-river-water/actions/workflows/tests.yml/badge.svg)](https://github.com/EduardoSDV/connecticut-river-water/actions/workflows/tests.yml)

**[Read the report and try the model](https://eduardosdv.github.io/connecticut-river-water/)** · [En español](https://eduardosdv.github.io/connecticut-river-water/es/)

![The page where you choose a place and the rain and see the risk](docs/model.png)

Can recent rain and river flow predict when the Connecticut River is too dirty to swim or row in? This project uses 1,935 water tests from 16 places between Putney, Vermont, and the Connecticut state line, taken from 2012 to 2025.

**Status:** finished and tested on 2025. The web page explains the study and lets you try the model. It isn’t a live forecast, and nothing here is safety advice.

**Result:** the model warns when the risk of unsafe water is 15% or more. We tested it once on 2025, a year it had never seen, which had 18 unsafe tests.

| Warning based on | Unsafe tests caught in 2025 | False alarms (share of safe tests) |
| --- | --- | --- |
| This model: place and rain | 83% (15 of 18) | 43% |
| Each place's own wet and dry history, as shown on the Conservancy's website | 72% (13 of 18) | 41% |
| Rain of more than 0.1 inch in 48 hours | 56% (10 of 18) | 34% |

Eighteen tests are too few to prove a lead of two. On 2012 to 2024, with 373 unsafe tests and each year predicted from the others, the model caught 87% and place history 82% at the same number of false alarms. River flow and a more complex model did not improve on that.

## Run it

```
python -m venv .venv
.venv\Scripts\activate            (on Mac or Linux: source .venv/bin/activate)
pip install -r requirements.txt
python get_data.py                (downloads about 23 MB)
python clean_data.py              (writes data/clean/water_tests.csv)
pytest
python report.py                  (measures everything again and writes the web pages)
jupyter notebook notebooks
```

## What is in here

| File | What it does |
| --- | --- |
| `sites.csv` | The 16 test places, with the weather station and river gauge used for each |
| `get_data.py` | Downloads the three data sets |
| `clean_data.py` | Joins them into one table, one row per water test |
| `model.py` | The chosen model, the unsafe limit and the warning level |
| `report.py` | Repeats the final test, saves `results.json` and writes the web pages in `docs/` |
| `tests/` | Checks the cleaning rules, the model and the report on small made-up examples |
| `notebooks/` | The analysis, one step per notebook |

## The steps

1. **Look at the data**, choose what counts as unsafe, and measure the simple wet-or-dry rule.
2. **Build a small model** with rain, flow and place, and compare it with that rule and with each place's own history. Test it on whole years it has not seen, because places tested on the same morning share the same rain.
3. **Open 2025 once**, after every choice is made, and report the result even if it is bad.
4. **Put it online** in English and Spanish, with the model in the page.

## Where the data comes from

| Data | Source | Reuse |
| --- | --- | --- |
| E. coli tests | Connecticut River Conservancy volunteers and lab, from the federal [Water Quality Portal](https://www.waterqualitydata.us/) | Public download with no account and no stated limits on reuse. The portal asks to be cited |
| Daily rain | NOAA [GHCN-Daily](https://registry.opendata.aws/noaa-ghcn/) | US government data. NOAA asks to be cited |
| Daily river flow | [USGS Water Data](https://api.waterdata.usgs.gov/) | US government data |

This repository does not hold copies of the data. `get_data.py` downloads it from the source.

Citations:

- National Water Quality Monitoring Council, 2026, Water Quality Portal, accessed December 22, 2026, https://doi.org/10.5066/P9QRKUVJ. The exact query is in `get_data.py`.
- Menne, M.J., et al., 2012, Global Historical Climatology Network - Daily (GHCN-Daily), Version 3, NOAA National Climatic Data Center, https://doi.org/10.7289/V5D21VHZ.
- U.S. Geological Survey, gauges 01170500, 01172010 and 01184000.

## Known problems

- **One place has two positions.** The 2012 to 2021 tests called "Brunelles Marina" are recorded 7.6 km south of today's Brunelle's Marina. They are kept as two places until someone confirms which is right.
- **Tests are mostly on Thursday mornings from late May to early October.** The model can't say much about other seasons, or about how quickly the river clears.
- **The lab can't count above 2,419.6.** 45 tests are at that ceiling, stored as 2,419.6.
- **Rain comes from the nearest long-running weather station**, not from the test place itself.
- **2025 is used up.** It was opened once, on December 24, 2026. Its number of unsafe tests had been seen while checking the data, before any model was built. A changed model needs a new hidden year.
- **The model misses dirt that comes without rain.** All three misses in 2025 followed two nearly dry days.
- **2026 is not in the federal portal yet.** The Conservancy shows it on its own website.

## Choices made before the final test

- What counts as unsafe: 235 or more, the Conservancy's swimming limit (chosen December 24, 2026).
- Which model to trust: place and rain, over adding river flow or using boosted trees (December 24, 2026, before 2025 was opened).
- How cautious the warning is: warn from 15% risk (same day, before 2025 was opened).
