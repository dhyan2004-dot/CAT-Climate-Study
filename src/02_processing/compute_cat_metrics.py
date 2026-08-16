"""
================================================================================
CAT PARAMETER EXTRACTOR — ERA5 | Climate Change Dependency Study
================================================================================

PURPOSE:
    Extract ALL physically-justified CAT parameters from ERA5 at ASN turbulence
    event locations (date + lat/lon). Output feeds directly into the climate
    trend analysis script (analyse_CAT_climate.py).

STUDY GOAL:
    Determine whether CAT occurrence over the years shows dependency on climate
    change — specifically through the pathway:
        Tropical warming / Polar cooling
            → MTG intensification
                → Jet stream strengthening + poleward shift
                    → VWS / DEF / TI increase
                        → CAT occurrence increase

PARAMETERS EXTRACTED (all physically verified for TREND ANALYSIS):

  KEPT (trend-sensitive, literature-justified):
    VWS          — Vertical wind shear (s⁻¹)          PRIMARY climate signal
    TI1          — Ellrod index 1 = VWS × DEF         Frontogenesis + shear
    TI2          — Ellrod index 2 = VWS × (DEF+DIV)   Adds divergence
    TI3          — Ellrod index 3 = TI2 + DVT          Jet-exit adjustment
    DVT          — Divergence tendency (s⁻²)           Unbalanced flow signal
    DEF          — Total deformation (s⁻¹)             Jet flanks
    DIV          — Horizontal divergence (s⁻¹)         Jet-exit zones
    Ri           — Richardson number (dimensionless)   KH instability
    N2           — Brunt-Väisälä freq² (s⁻²)          Static stability trend
    PV           — Potential vorticity (PVU)           Tropopause structure
    WS200        — Wind speed 200 hPa (m/s)            Jet intensity (continuous)
    WS300        — Wind speed 300 hPa (m/s)            Lower jet level
    MTG          — Meridional temp gradient (K/m)      CLIMATE DRIVER — must have
    T200         — Temp at 200 hPa (K)                 Tropical warming signal
    T300         — Temp at 300 hPa (K)                 Layer reference
    theta200     — Potential temp 200 hPa (K)          Stability reference
    theta300     — Potential temp 300 hPa (K)          Stability reference
    jet_lat_shear— Lateral wind shear near jet (s⁻¹)  FL250+ CAT trigger
    jet_curvature— Relative vorticity at 200 hPa      Anticyclonic risk flag
    anticyclonic — Binary: vorticity < 0 at 200 hPa   Inertial instability

  DROPPED (from previous code, with reason):
    dT/dz        — Redundant with N² (collinear)
    EDR (proxy)  — Derived from VWS; trend = VWS trend (no new info)
    jet_flag     — Binary loses trend signal; use WS200 continuous
    jet_core     — Binary loses trend signal
    NGM          — Non-standard, not comparable to published studies

CAUSAL CHAIN (thermal wind balance):
    ΔT_tropics ↑  →  MTG ↑  →  thermal wind → VWS ↑  →  TI1/TI2/TI3 ↑
    ΔT_polar  ↓  →  MTG ↑  →  jet speed ↑   →  WS200 ↑ →  lateral shear ↑

REFERENCES:
    Prosser et al. (2023) GRL — ERA5 trend 1979–2020: +55% severe CAT
    Lee et al. (2023) JGR  — ERA5 41-year climatology + trends
    Foudad et al. (2024) JGR — Attribution of trends to MTG / VWS
    Ellrod & Knapp (1992)  — TI1, TI2
    Ellrod & Knox (2010)   — TI3 (adds DVT)
    Williams & Joshi (2013)— Climate model CAT projections

ERA5 VARIABLES REQUIRED (download these pressure levels: 200, 250, 300 hPa):
    u, v   — wind components
    z      — geopotential
    t      — temperature
    pv     — potential vorticity  ← download separately if needed
================================================================================
"""

# ══════════════════════════════════════════════════════════════════════════════
# HDF5 / THREAD FIX — must be set BEFORE any xarray/netCDF4/h5py import
# G Drive does not support OS-level file locking (no flock support in FUSE).
# Setting these env vars before the HDF5 C library loads prevents concurrent
# handle corruption that causes "invalid location identifier" crashes.
# ══════════════════════════════════════════════════════════════════════════════
import os
os.environ["HDF5_USE_FILE_LOCKING"]      = "FALSE"
os.environ["HDF5_DISABLE_VERSION_CHECK"] = "2"
os.environ["OMP_NUM_THREADS"]            = "1"
os.environ["MKL_NUM_THREADS"]            = "1"
os.environ["OPENBLAS_NUM_THREADS"]       = "1"

import gc
import threading
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION — edit these paths
# ══════════════════════════════════════════════════════════════════════════════
ERA5_GLOB   = "era5_data/*.nc"          # ERA5 netCDF files
EVENTS_FILE = "Date,lat,lon.xlsx"       # ASN events: date, latitude, longitude
OUTPUT_CSV  = "CAT_climate_metrics.csv" # Output

# ERA5 pressure levels (must exist in your downloaded files)
LEV_200 = 200   # hPa  primary jet level (~FL390)
LEV_250 = 250   # hPa  (~FL300) — needed for DVT finite-difference in time
LEV_300 = 300   # hPa  lower bound (~FL250)

# Chunk size — keep small to avoid loading data into C drive RAM
CHUNK_TIME = 20

# UTC times sampled per event-day
SAMPLE_TIMES = ["00:00", "06:00", "12:00", "18:00"]

# Physical constants
g      = 9.80665   # m/s²  standard gravity (WMO)
Rd     = 287.05    # J/kg/K dry air gas constant
Cp     = 1004.0    # J/kg/K specific heat dry air
KAPPA  = Rd / Cp   # = 0.2857
P0     = 1000.0    # hPa reference pressure

# PVU conversion (1 PVU = 1e-6 K m² kg⁻¹ s⁻¹)
PVU = 1e-6

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS — defined here, before any loop
# ══════════════════════════════════════════════════════════════════════════════

def _isnan(x):
    try:
        return np.isnan(float(x))
    except Exception:
        return False

def _season(month):
    if month in [12, 1, 2]:  return "DJF"
    if month in [3, 4, 5]:   return "MAM"
    if month in [6, 7, 8]:   return "JJA"
    return "SON"

def nearest_idx(array, value):
    return int(np.abs(array - value).argmin())

# ══════════════════════════════════════════════════════════════════════════════
# LOAD ERA5 (lazy — no data in RAM yet)
# threading.Lock() serialises all HDF5 reads → fixes G Drive concurrent access
# ══════════════════════════════════════════════════════════════════════════════
print("Opening ERA5 dataset (lazy dask)...")

ds = xr.open_mfdataset(
    ERA5_GLOB,
    combine      = "by_coords",
    chunks       = {"valid_time": CHUNK_TIME},
    engine       = "netcdf4",
    lock         = threading.Lock(),   # ← FIXED: was lock=False, caused HDF5 crashes on G Drive
    data_vars    = "minimal",
    coords       = "minimal",
    compat       = "override"
)

# Keep only what we need
needed = [v for v in ["u", "v", "z", "t", "pv"] if v in ds]
ds = ds[needed]
ds = ds.sortby("latitude")

has_pv = "pv" in ds.data_vars

print(f"\n── ERA5 Dataset ─────────────────────────────────")
print(f"  Variables  : {list(ds.data_vars)}")
print(f"  PV present : {has_pv}")
print(f"  Time range : {ds.valid_time.min().values} → {ds.valid_time.max().values}")
print(f"  Levels     : {ds.pressure_level.values}")
print(f"  Lat range  : {float(ds.latitude.min()):.1f} → {float(ds.latitude.max()):.1f}")
print(f"  Lon range  : {float(ds.longitude.min()):.1f} → {float(ds.longitude.max()):.1f}")
print(f"─────────────────────────────────────────────────\n")

# Validate levels
plevs = ds.pressure_level.values
for lev in [LEV_200, LEV_300]:
    if lev not in plevs:
        raise ValueError(
            f"Pressure level {lev} hPa missing from ERA5. "
            f"Available: {plevs}. Check your download."
        )

# Precompute coordinate arrays — done ONCE here, never inside loop
lat_vals  = ds.latitude.values.astype(np.float64)
lon_vals  = ds.longitude.values.astype(np.float64)
time_vals = ds.valid_time.values

idx_200 = int(np.where(plevs == LEV_200)[0][0])
idx_300 = int(np.where(plevs == LEV_300)[0][0])
idx_250 = int(np.where(plevs == LEV_250)[0][0]) if LEV_250 in plevs else None

# ══════════════════════════════════════════════════════════════════════════════
# LOAD ASN EVENTS
# ══════════════════════════════════════════════════════════════════════════════
print("Loading ASN turbulence events...")
events = pd.read_excel(EVENTS_FILE)
events.columns = events.columns.str.strip().str.lower()
events["date"] = pd.to_datetime(events["date"], dayfirst=True, errors="coerce")
events = events.dropna(subset=["date"])
events = events[events["date"].dt.year >= 1979]

# ERA5 uses 0–360° longitude
events["longitude"] = events["longitude"].apply(lambda x: x + 360 if x < 0 else x)

print(f"  Events     : {len(events)}")
print(f"  Date range : {events['date'].min().date()} → {events['date'].max().date()}\n")

# ══════════════════════════════════════════════════════════════════════════════
# HELPER: SPATIAL BOX EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════
def get_spatial_box(ds, lat, lon, time_idx, pressure_idx, box_deg=1.5):
    """
    Extract a small spatial box at a given time and pressure level.
    Returns computed numpy arrays (u, v, z, t) and grid spacing in metres.
    Raises ValueError if box is too small.
    """
    t_val = ds.valid_time.values[time_idx]
    box = ds.sel(
        latitude   = slice(lat - box_deg, lat + box_deg),
        longitude  = slice(lon - box_deg, lon + box_deg),
        valid_time = t_val
    ).isel(pressure_level=pressure_idx).compute()

    lats_b = box.latitude.values
    lons_b = box.longitude.values

    if len(lats_b) < 3 or len(lons_b) < 3:
        raise ValueError("Spatial box too small for gradient computation")

    dlat = abs(float(lats_b[1] - lats_b[0]))
    dlon = abs(float(lons_b[1] - lons_b[0]))
    dy = dlat * 111_320.0
    dx = dlon * 111_320.0 * np.cos(np.deg2rad(lat))

    if dx < 1.0 or dy < 1.0:
        raise ValueError("Grid spacing degenerate")

    ub = box["u"].values.astype(np.float64)
    vb = box["v"].values.astype(np.float64)
    tb = box["t"].values.astype(np.float64)

    return ub, vb, tb, dx, dy, box


def compute_gradients(ub, vb, dx, dy):
    """
    Compute horizontal wind gradient components via central differences.
    Returns: du_dx, du_dy, dv_dx, dv_dy (all s⁻¹)
    """
    du_dx = np.gradient(ub, axis=1) / dx
    du_dy = np.gradient(ub, axis=0) / dy
    dv_dx = np.gradient(vb, axis=1) / dx
    dv_dy = np.gradient(vb, axis=0) / dy
    return du_dx, du_dy, dv_dx, dv_dy


# ══════════════════════════════════════════════════════════════════════════════
# MAIN METRICS FUNCTION
# ══════════════════════════════════════════════════════════════════════════════
def compute_metrics(ds, lat_idx, lon_idx, time_idx,
                    lat, lon, has_pv, idx_250):
    """
    Compute all CAT parameters for one spatiotemporal point.
    Returns dict of all metrics, or raises on failure.
    All formulas verified against cited literature.
    """

    # ── 1. Extract point values ──────────────────────────────────────────────
    pt = ds.isel(
        latitude   = lat_idx,
        longitude  = lon_idx,
        valid_time = time_idx
    ).compute()

    u200 = float(pt["u"].isel(pressure_level=idx_200).values)
    u300 = float(pt["u"].isel(pressure_level=idx_300).values)
    v200 = float(pt["v"].isel(pressure_level=idx_200).values)
    v300 = float(pt["v"].isel(pressure_level=idx_300).values)

    z200 = float(pt["z"].isel(pressure_level=idx_200).values) / g
    z300 = float(pt["z"].isel(pressure_level=idx_300).values) / g

    T200 = float(pt["t"].isel(pressure_level=idx_200).values)
    T300 = float(pt["t"].isel(pressure_level=idx_300).values)

    dz = z200 - z300
    dz = dz if abs(dz) > 1.0 else np.sign(dz) * 1.0

    # ── 2. Wind speeds ───────────────────────────────────────────────────────
    WS200 = float(np.sqrt(u200**2 + v200**2))
    WS300 = float(np.sqrt(u300**2 + v300**2))

    # ── 3. Vertical Wind Shear (VWS) ─────────────────────────────────────────
    du = u200 - u300
    dv = v200 - v300
    VWS = float(np.sqrt(du**2 + dv**2) / abs(dz))

    # ── 4. Potential temperature ─────────────────────────────────────────────
    theta200   = T200 * (P0 / LEV_200) ** KAPPA
    theta300   = T300 * (P0 / LEV_300) ** KAPPA
    theta_mean = 0.5 * (theta200 + theta300)

    # ── 5. Brunt-Väisälä frequency² (N²) ────────────────────────────────────
    dtheta_dz = (theta200 - theta300) / dz
    N2 = float((g / theta_mean) * dtheta_dz)

    # ── 6. Richardson Number (Ri) ────────────────────────────────────────────
    Ri = float(N2 / (VWS**2 + 1e-10))
    Ri = float(np.clip(Ri, -500, 500))

    # ── 7. Meridional Temperature Gradient (MTG) ─────────────────────────────
    try:
        _, _, tb200, dx200, dy200, _ = get_spatial_box(
            ds, lat, lon, time_idx, idx_200, box_deg=3.0
        )
        dt_dy = np.gradient(tb200, axis=0) / dy200
        dt_dx = np.gradient(tb200, axis=1) / dx200
        MTG = float(np.nanmean(np.sqrt(dt_dy**2 + dt_dx**2)))
    except Exception:
        MTG = np.nan

    # ── 8. Spatial gradient terms: DEF, DIV, DVT, TI1/TI2/TI3 ───────────────
    try:
        ub, vb, _, dx, dy, box = get_spatial_box(
            ds, lat, lon, time_idx, idx_200, box_deg=1.5
        )

        du_dx, du_dy, dv_dx, dv_dy = compute_gradients(ub, vb, dx, dy)

        DST       = du_dx - dv_dy
        DSH       = dv_dx + du_dy
        DEF_field = np.sqrt(DST**2 + DSH**2)
        DEF       = float(np.nanmean(DEF_field))

        DIV_field = du_dx + dv_dy
        DIV       = float(np.nanmean(np.abs(DIV_field)))

        vort_field    = dv_dx - du_dy
        jet_curvature = float(np.nanmean(vort_field))
        anticyclonic  = int(jet_curvature < 0)

        WS_box        = np.sqrt(ub**2 + vb**2)
        jet_lat_shear = float(np.nanmean(np.abs(np.gradient(WS_box, axis=0) / dy)))

        TI1 = float(VWS * DEF)
        TI2 = float(VWS * (DEF + DIV))

        # DVT via central finite difference in time (±6 hours)
        try:
            if time_idx > 0 and time_idx < len(time_vals) - 1:
                ub_m, vb_m, _, _, _, _ = get_spatial_box(
                    ds, lat, lon, time_idx - 1, idx_200, box_deg=1.5
                )
                du_dx_m, _, dv_dy_m, _ = compute_gradients(ub_m, vb_m, dx, dy)
                div_m = np.nanmean(du_dx_m + dv_dy_m)

                ub_p, vb_p, _, _, _, _ = get_spatial_box(
                    ds, lat, lon, time_idx + 1, idx_200, box_deg=1.5
                )
                du_dx_p, _, dv_dy_p, _ = compute_gradients(ub_p, vb_p, dx, dy)
                div_p = np.nanmean(du_dx_p + dv_dy_p)

                dt_sec = 6 * 3600.0
                DVT = float((div_p - div_m) / (2 * dt_sec))
            else:
                DVT = np.nan
        except Exception:
            DVT = np.nan

        TI3 = float(TI2 + VWS * abs(DVT)) if not np.isnan(DVT) else TI2

    except Exception:
        DEF = DIV = DVT = TI1 = TI2 = TI3 = np.nan
        jet_curvature = jet_lat_shear = np.nan
        anticyclonic  = 0

    # ── 9. Potential Vorticity (PV) ───────────────────────────────────────────
    if has_pv:
        try:
            pv_val = float(
                pt["pv"].isel(pressure_level=idx_200).values
            ) / PVU
        except Exception:
            pv_val = np.nan
    else:
        pv_val = np.nan

    return {
        "VWS"          : round(float(VWS),                                         8),
        "TI1"          : round(float(TI1)          if not _isnan(TI1) else np.nan, 8),
        "TI2"          : round(float(TI2)          if not _isnan(TI2) else np.nan, 8),
        "TI3"          : round(float(TI3)          if not _isnan(TI3) else np.nan, 8),
        "DVT"          : round(float(DVT)          if not _isnan(DVT) else np.nan, 10),
        "DEF"          : round(float(DEF)          if not _isnan(DEF) else np.nan, 8),
        "DIV"          : round(float(DIV)          if not _isnan(DIV) else np.nan, 8),
        "Ri"           : round(float(Ri),                                           4),
        "N2"           : round(float(N2),                                           10),
        "PV"           : round(float(pv_val)       if not _isnan(pv_val) else np.nan, 4),
        "WS200"        : round(float(WS200),                                        4),
        "WS300"        : round(float(WS300),                                        4),
        "jet_lat_shear": round(float(jet_lat_shear) if not _isnan(jet_lat_shear) else np.nan, 8),
        "jet_curvature": round(float(jet_curvature) if not _isnan(jet_curvature) else np.nan, 8),
        "anticyclonic" : int(anticyclonic),
        "MTG"          : round(float(MTG)          if not _isnan(MTG) else np.nan, 8),
        "T200"         : round(float(T200),                                         4),
        "T300"         : round(float(T300),                                         4),
        "theta200"     : round(float(theta200),                                     4),
        "theta300"     : round(float(theta300),                                     4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EXTRACTION LOOP
# ══════════════════════════════════════════════════════════════════════════════
print("Starting extraction...\n")
results = []
skipped = 0

for _, row in tqdm(events.iterrows(), total=len(events), desc="ASN Events"):

    lat  = float(row["latitude"])
    lon  = float(row["longitude"])
    date = row["date"]

    if not (-90 <= lat <= 90 and 0 <= lon <= 360):
        skipped += 1
        continue

    lat_idx = nearest_idx(lat_vals, lat)
    lon_idx = nearest_idx(lon_vals, lon)

    daily_metrics = []

    for t_str in SAMPLE_TIMES:
        target_time = np.datetime64(f"{date.strftime('%Y-%m-%d')}T{t_str}:00")
        time_idx    = nearest_idx(time_vals, target_time)

        try:
            m = compute_metrics(
                ds, lat_idx, lon_idx, time_idx,
                lat, lon, has_pv, idx_250
            )
            daily_metrics.append(m)
        except Exception:
            continue

    if len(daily_metrics) == 0:
        skipped += 1
        continue

    keys_max  = [
        "VWS", "TI1", "TI2", "TI3", "DVT", "DEF",
        "DIV", "WS200", "WS300", "jet_lat_shear", "MTG"
    ]
    keys_mean = [
        "Ri", "N2", "PV", "T200", "T300",
        "theta200", "theta300", "jet_curvature"
    ]
    keys_any  = ["anticyclonic"]

    agg = {
        "date"     : date,
        "year"     : date.year,
        "month"    : date.month,
        "season"   : _season(date.month),
        "latitude" : lat,
        "longitude": lon,
        "n_times"  : len(daily_metrics),
    }

    for k in keys_max:
        vals = [m[k] for m in daily_metrics
                if m.get(k) is not None and not _isnan(m[k])]
        agg[k] = float(np.max(vals))  if vals else np.nan

    for k in keys_mean:
        vals = [m[k] for m in daily_metrics
                if m.get(k) is not None and not _isnan(m[k])]
        agg[k] = float(np.mean(vals)) if vals else np.nan

    for k in keys_any:
        agg[k] = int(any(m[k] == 1 for m in daily_metrics))

    results.append(agg)

    if len(results) % 50 == 0:
        gc.collect()


# ══════════════════════════════════════════════════════════════════════════════
# SAVE OUTPUT
# ══════════════════════════════════════════════════════════════════════════════
df = pd.DataFrame(results)

col_order = [
    "date", "year", "month", "season", "latitude", "longitude", "n_times",
    "VWS", "TI1", "TI2", "TI3", "DVT", "DEF", "DIV",
    "Ri", "N2", "PV",
    "WS200", "WS300", "jet_lat_shear", "jet_curvature", "anticyclonic",
    "MTG", "T200", "T300", "theta200", "theta300"
]
df = df[[c for c in col_order if c in df.columns]]

df.to_csv(OUTPUT_CSV, index=False)

print(f"\n{'═'*55}")
print(f"  EXTRACTION COMPLETE")
print(f"  Events processed : {len(results)}")
print(f"  Events skipped   : {skipped}")
print(f"  Output saved to  : {OUTPUT_CSV}")
print(f"{'═'*55}\n")

if not has_pv:
    print("⚠  WARNING: PV not found in ERA5 files.")
    print("   Download 'pv' variable from CDS and re-run.")
    print("   PV is critical for tropopause-fold trend analysis.\n")

print(df.describe().round(4))