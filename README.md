# ID5035 — Investigation of Effects of Climate Change on Clear Air Turbulence for Flight Above FL250

**A Statistical Analysis of ERA5-Matched Incident Data Across Regional Clusters (1979–2026)**

Indian Institute of Technology Madras · Course ID5035: Climate Change and Society

| | |
|---|---|
| **Project members** | Dhyan G (AE22B030), Kushagra Kapoor (AE22B037), Saiprasad Khairnar (AE22B055) |
| **Instructor** | Prof. Sachin Gunthe |
| **Full report** | [`docs/ID5035_Final_Report.pdf`](docs/ID5035_Final_Report.pdf) |

## What this project does

This study builds a database of 611 Clear Air Turbulence (CAT) incidents above
FL250 (1979–2026), matches each one to ERA5 reanalysis atmospheric fields
(wind shear, deformation, jet speed, meridional temperature gradient, etc.),
spatially clusters incidents into three regional corridors (North America,
Western Europe, East Asia) using DBSCAN, and runs OLS regressions to test
whether a climate-driven strengthening of the temperature gradient
(and, through the thermal wind relation, wind shear) is a statistically
significant predictor of turbulence intensity.

The codebase is the full pipeline behind that report: download ERA5 data →
extract atmospheric parameters at incident locations → run trend/attribution
statistics → generate every figure in the report.

<img src="docs/figures/fig1_annual_trend.png" alt="Annual CAT incident count, 1979-2026, showing a statistically significant upward trend" width="700">

## Repository structure

```
CAT-Climate-Study/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── ID5035_Final_Report.pdf          # the write-up these scripts produce
│   └── figures/                          # a couple of report figures, for this README
├── src/
│   ├── 00_setup/
│   │   └── install_dependencies.py      # pip-installs everything needed
│   ├── 01_data_acquisition/
│   │   ├── test_cds_connection.py       # sanity-checks your CDS API key
│   │   ├── download_era5_pressure_levels.py     # bulk ERA5 grib/nc download
│   │   └── download_era5_temperature_points.py  # point-extracted T download (threaded)
│   ├── 02_processing/
│   │   ├── compute_cat_metrics.py           # core: ERA5 → per-incident CAT metrics
│   │   ├── aggregate_daily_temperature.py   # era5_temp_points/*.nc → daily_temperature.csv
│   │   └── aggregate_cluster_temperature.py # era5_temp_points/*.nc → monthly mean per cluster
│   ├── 03_analysis/
│   │   ├── trend_analysis.py            # Mann-Kendall, STL, attribution, decadal composites
│   │   ├── advanced_climate_analysis.py # z-score trends, partial correlation/mediation, rolling r
│   │   └── exposure_normalisation.py    # normalises event counts by departures/RPK/flight-hours
│   └── 04_visualization/
│       └── generate_supplementary_figures.py  # figs 8–13
├── data/
│   ├── raw/          # ERA5 downloads (gitignored)
│   ├── interim/       # intermediate .nc / .csv (gitignored)
│   └── processed/     # final analysis-ready tables (gitignored)
├── figures/            # all generated PNGs land here (gitignored)
└── results/            # all generated CSVs land here (gitignored)
```

Data files, downloaded ERA5 NetCDFs, and generated figures/results are
**not** committed to the repo (see `.gitignore`) — they're large and fully
regenerable by re-running the pipeline.

## Pipeline order

Run these in sequence. Each stage's output is the next stage's input.

| # | Script | Input | Output |
|---|--------|-------|--------|
| 0 | `00_setup/install_dependencies.py` | — | installs all packages |
| 1 | `01_data_acquisition/test_cds_connection.py` | CDS API key | connectivity check |
| 2 | `01_data_acquisition/download_era5_pressure_levels.py` | `data/raw/Additional Dates.xlsx` | `data/interim/era5_data/*.nc` |
| 2b| `01_data_acquisition/download_era5_temperature_points.py` | `data/raw/Date,lat,lon.xlsx`, `CAT_climate_metrics.csv` | `data/interim/era5_temp_points/*.nc` |
| 3 | `02_processing/compute_cat_metrics.py` | `era5_data/*.nc`, `Date,lat,lon.xlsx` | `CAT_climate_metrics.csv` (VWS, TI1–3, DEF, DIV, Ri, N2, PV, MTG, T200, …) |
| 3b| `02_processing/aggregate_daily_temperature.py` | `era5_temp_points/*.nc` | `daily_temperature.csv` |
| 3c| `02_processing/aggregate_cluster_temperature.py` | `era5_temp_points/*.nc`, `cat_with_climate_metrics.xlsx` | `cluster_monthly_temperature_mean.csv` |
| 4 | `03_analysis/trend_analysis.py` | `CAT_climate_metrics.csv` | Mann-Kendall + regression results, figures 01–08 |
| 5 | `03_analysis/advanced_climate_analysis.py` | `CAT_climate_metrics.csv` | standardised-anomaly & mediation results, figures 09–11 |
| 6 | `03_analysis/exposure_normalisation.py` | `CAT_climate_metrics.csv` | ICAO-exposure-normalised rates, figures 12–15 |
| 7 | `04_visualization/generate_supplementary_figures.py` | `data/raw/Climate Change - Master Spreadsheet.xlsx` | figures 8–13 (report versions) |

Scripts write outputs to `figures/` and `results/` at the repo root by
default. Stages 2–6 currently read/write filenames relative to the working
directory (as in the original scripts) — the simplest setup is to run them
**from inside `data/raw/`** with the corresponding source files present, or
to symlink/copy the expected filenames there before running.

## Setup

```bash
git clone <your-repo-url>
cd CAT-Climate-Study

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### CDS API access (for stages 1–2)

`ecmwf.datastores.Client()` reads credentials from `~/.cdsapirc`. Create it
with your Copernicus Climate Data Store API key:

```
url: https://cds.climate.copernicus.eu/api
key: <your-uid>:<your-api-key>
```

### Running the visualization stage with custom paths

`generate_supplementary_figures.py` defaults to `figures/` and
`data/raw/Climate Change - Master Spreadsheet.xlsx` under the repo root, but
both are overridable:

```bash
CAT_FIGURES_DIR="/path/to/figures" \
CAT_MASTER_SPREADSHEET="/path/to/Master Spreadsheet.xlsx" \
python src/04_visualization/generate_supplementary_figures.py
```

## What we found

<img src="docs/figures/fig3_dbscan_map.png" alt="DBSCAN cluster map showing three dominant CAT incident clusters in North America, Western Europe, and East Asia" width="700">

Two things stood out more than the headline number (global model R² = 0.722,
MTG significant at p < 0.001).

**The East Asia cluster broke the pattern we expected.** MTG — our proxy for
the climate-change mechanism — was a significant predictor of turbulence
intensity in Western Europe and North America, but not in East Asia
(p = 0.870). Our read is that CAT there is driven more by terrain — the
Tibetan Plateau and mountain waves over Japan — than by the jet-stream/
temperature-gradient pathway we were testing for. That regional split ended
up being more interesting than the global fit.

**T200 warmed, but the shear parameters sampled at incident locations
didn't.** 200 hPa temperature at incident locations rose 4.1 K from the
1970s to the 2020s and was the only variable with a clean, significant
trend — VWS, TI1, and MTG measured at those same locations showed none.
Our best explanation is a sampling artifact rather than an absence of
signal: since we only have data where CAT already occurred, we're sampling
the upper tail of the shear distribution throughout the whole record, so a
rising background rate doesn't have to show up as a rising trend
event-by-event. We tried to separate this from a traffic-growth/reporting
artifact using the exposure-normalisation step
(`03_analysis/exposure_normalisation.py`), but the location-sampling bias is
harder to fully rule out with an incident-only dataset — worth flagging if
you build on this.

If you want to check any of this yourself, `results/mk_test_results.csv`
and `results/attribution_correlations.csv` (generated by stage 4) have
every parameter broken out per cluster.

## License

MIT — see [`LICENSE`](LICENSE).
