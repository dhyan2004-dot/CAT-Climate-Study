# ID5035 — Clear Air Turbulence & Climate Change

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

## Repository structure

```
CAT-Climate-Study/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   └── ID5035_Final_Report.pdf          # the write-up these scripts produce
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
│       └── generate_supplementary_figures.py  # figs 8–13 from the master spreadsheet
├── data/
│   ├── raw/          # put your source .xlsx / ERA5 downloads here (gitignored)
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

## Key findings (see the full report for details)

- Global OLS model (TI1 ~ VWS + jet lateral shear + MTG): R² = 0.722, all
  predictors significant at p < 0.001.
- The meridional temperature gradient (MTG) — the direct proxy for the
  climate-change mechanism — is a significant predictor in the Western
  Europe and North America clusters, but not in East Asia, where
  orographic/mechanical forcing appears to dominate.
- T200 (200 hPa temperature) shows a significant warming trend
  (+4.1 K, 1970s→2020s) even where dynamical parameters (VWS, MTG) sampled
  at incident locations do not — consistent with event-location sampling
  bias rather than absence of a broader climate signal.

## License

Add a license of your choosing (e.g. MIT) if you intend to make this public.
