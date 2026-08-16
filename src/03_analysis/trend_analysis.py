"""
================================================================================
CAT CLIMATE DEPENDENCY ANALYSIS — Complete Analysis Pipeline
================================================================================

PURPOSE:
    Given the extracted CAT metrics CSV (from extract_CAT_climate.py),
    perform the full climate dependency analysis to answer:

        "Does climate change drive increasing CAT occurrence over the years?"

ANALYSIS STEPS:
    1.  Data loading and quality control
    2.  Annual aggregation (frequency + intensity)
    3.  Temporal trend analysis (Mann-Kendall + Sen's slope)
    4.  Seasonal decomposition (STL)
    5.  Climate attribution — correlate CAT parameters vs T200 / MTG
    6.  Jet stream trend analysis (intensity + poleward shift)
    7.  Decadal composites (1980s vs 2010s)
    8.  Causal pathway analysis (partial correlations and regression)
    9.  Visualisations — publication-quality figures
    10. Summary statistics table

OUTPUT FILES:
    figures/01_annual_event_frequency.png
    figures/02_annual_parameter_trends.png
    figures/03_mann_kendall_summary.png
    figures/04_seasonal_decomposition.png
    figures/05_climate_attribution.png
    figures/06_jet_trend.png
    figures/07_decadal_composites.png
    figures/08_causal_pathway_correlogram.png
    results/trend_summary.csv
    results/mk_test_results.csv
    results/decadal_composites.csv

REFERENCES:
    Prosser et al. (2023) GRL   — trend methodology
    Lee et al. (2023) JGR       — ERA5 CAT climatology
    Foudad et al. (2024) JGR    — attribution to MTG / VWS
    Mann (1945), Kendall (1975) — Mann-Kendall test
    Sen (1968)                  — Sen's slope estimator
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import scipy.stats as stats
from scipy.stats import pearsonr, spearmanr, linregress
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")

# ── Optional imports (graceful fallback) ──────────────────────────────────────
try:
    import pymannkendall as mk
    HAS_MK = True
except ImportError:
    HAS_MK = False
    print("pymannkendall not installed. Using scipy fallback for Mann-Kendall.")
    print("Install with: pip install pymannkendall --break-system-packages\n")

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
INPUT_CSV   = "CAT_climate_metrics.csv"    # from extract_CAT_climate.py
FIG_DIR     = "figures"
RES_DIR     = "results"

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# Matplotlib style
plt.rcParams.update({
    "figure.dpi"       : 150,
    "font.family"      : "DejaVu Sans",
    "font.size"        : 11,
    "axes.titlesize"   : 13,
    "axes.labelsize"   : 11,
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "lines.linewidth"  : 1.8,
    "grid.alpha"       : 0.3,
})

# Parameters to trend-test (all continuous)
TREND_PARAMS = [
    "VWS", "TI1", "TI2", "TI3", "DEF", "DIV",
    "Ri", "N2", "PV", "WS200", "jet_lat_shear", "MTG", "T200"
]

# Causal pathway order (for correlogram)
CAUSAL_ORDER = ["T200", "MTG", "WS200", "VWS", "DEF", "TI1", "TI2", "TI3"]

# Decades for composite analysis
DECADES = {
    "1980s": (1980, 1989),
    "1990s": (1990, 1999),
    "2000s": (2000, 2009),
    "2010s": (2010, 2019),
    "2020s": (2020, 2029),
}

# ══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def mann_kendall(series):
    """
    Mann-Kendall trend test + Sen's slope.
    Returns: (trend direction, p-value, Sen's slope per year, z-score)
    Uses pymannkendall if available, otherwise scipy fallback.
    """
    s = series.dropna()
    if len(s) < 4:
        return "insufficient data", np.nan, np.nan, np.nan

    if HAS_MK:
        result = mk.original_test(s.values)
        return result.trend, result.p, result.slope, result.z
    else:
        # Scipy Mann-Kendall fallback
        n = len(s)
        s_stat = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                s_stat += np.sign(s.iloc[j] - s.iloc[i])
        var_s = n * (n - 1) * (2 * n + 5) / 18.0
        z = (s_stat - np.sign(s_stat)) / np.sqrt(var_s) if s_stat != 0 else 0
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        # Sen's slope
        slopes = []
        for i in range(n - 1):
            for j in range(i + 1, n):
                slopes.append((s.iloc[j] - s.iloc[i]) / (j - i))
        slope = np.median(slopes)
        trend = "increasing" if z > 0 and p < 0.05 else \
                "decreasing" if z < 0 and p < 0.05 else "no trend"
        return trend, p, slope, z


def add_trend_line(ax, x, y, color="crimson", label=True):
    """Add linear regression trend line to axis."""
    mask = ~np.isnan(y)
    if mask.sum() < 3:
        return
    slope, intercept, r, p, _ = linregress(x[mask], y[mask])
    x_line = np.array([x[mask].min(), x[mask].max()])
    ax.plot(x_line, slope * x_line + intercept,
            color=color, lw=2, ls="--",
            label=f"Trend (p={p:.3f})" if label else None)
    return slope, p


def savefig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD AND QC DATA
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 1: Loading and quality-checking data")
print("=" * 60)

df = pd.read_csv(INPUT_CSV, parse_dates=["date"])
df["year"]  = df["date"].dt.year
df["month"] = df["date"].dt.month

# Season label
def get_season(m):
    if m in [12, 1, 2]:  return "DJF"
    if m in [3, 4, 5]:   return "MAM"
    if m in [6, 7, 8]:   return "JJA"
    return "SON"

df["season"] = df["month"].apply(get_season)

# Basic QC: remove physically impossible values
df = df[df["VWS"] >= 0]           # VWS is always non-negative
df = df[df["WS200"] >= 0]         # Wind speed non-negative
df = df[df["year"] >= 1979]       # ERA5 valid from 1979

print(f"  Total events after QC : {len(df)}")
print(f"  Year range            : {df['year'].min()} – {df['year'].max()}")
print(f"  Seasons               : {df['season'].value_counts().to_dict()}")
print(f"  Missing PV            : {df['PV'].isna().sum()} / {len(df)}\n")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: ANNUAL AGGREGATION
# ══════════════════════════════════════════════════════════════════════════════
print("STEP 2: Annual aggregation")

# Annual event COUNT (frequency proxy for CAT occurrence)
annual_count = df.groupby("year").size().reset_index(name="event_count")

# Annual MEANS of all CAT parameters
annual_mean = df.groupby("year")[TREND_PARAMS].mean().reset_index()

# Annual MEDIANS (more robust to outliers)
annual_med  = df.groupby("year")[TREND_PARAMS].median().reset_index()

# Merge
annual = annual_count.merge(annual_mean, on="year", suffixes=("", "_mean"))

print(f"  Annual records : {len(annual)}")
print(f"  Year range     : {annual['year'].min()} – {annual['year'].max()}\n")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: MANN-KENDALL TREND TESTS
# ══════════════════════════════════════════════════════════════════════════════
print("STEP 3: Mann-Kendall trend tests (annual means)")

mk_results = []

# Test event COUNT
series_count = annual_count.set_index("year")["event_count"]
trend, p, slope, z = mann_kendall(series_count)
mk_results.append({
    "parameter": "event_count",
    "description": "Annual CAT event count",
    "trend": trend,
    "p_value": round(p, 4) if not np.isnan(p) else np.nan,
    "sens_slope_per_year": round(slope, 6) if not np.isnan(slope) else np.nan,
    "z_score": round(z, 3) if not np.isnan(z) else np.nan,
    "significant": "YES" if (not np.isnan(p) and p < 0.05) else "NO"
})
print(f"  event_count : {trend:20s}  p={p:.4f}  slope/yr={slope:.4f}")

# Test all CAT parameters
param_descs = {
    "VWS"          : "Vertical wind shear (s⁻¹)",
    "TI1"          : "Ellrod TI1 — VWS×DEF (s⁻²)",
    "TI2"          : "Ellrod TI2 — VWS×(DEF+DIV) (s⁻²)",
    "TI3"          : "Ellrod TI3 — TI2+DVT (s⁻²)",
    "DEF"          : "Total deformation (s⁻¹)",
    "DIV"          : "Horizontal divergence (s⁻¹)",
    "Ri"           : "Richardson number",
    "N2"           : "Brunt-Väisälä freq² (s⁻²)",
    "PV"           : "Potential vorticity (PVU)",
    "WS200"        : "Jet speed at 200 hPa (m/s)",
    "jet_lat_shear": "Lateral jet shear (s⁻¹)",
    "MTG"          : "Meridional temp gradient (K/m)",
    "T200"         : "Temperature at 200 hPa (K)",
}

for param in TREND_PARAMS:
    if param not in annual.columns:
        continue
    series = annual.set_index("year")[param].dropna()
    if len(series) < 4:
        continue
    trend, p, slope, z = mann_kendall(series)
    mk_results.append({
        "parameter"          : param,
        "description"        : param_descs.get(param, ""),
        "trend"              : trend,
        "p_value"            : round(p, 4) if not np.isnan(p) else np.nan,
        "sens_slope_per_year": round(slope, 8) if not np.isnan(slope) else np.nan,
        "z_score"            : round(z, 3) if not np.isnan(z) else np.nan,
        "significant"        : "YES" if (not np.isnan(p) and p < 0.05) else "NO"
    })
    sig = "★" if (not np.isnan(p) and p < 0.05) else " "
    print(f"  {param:15s}: {trend:20s}  p={p:.4f}  slope/yr={slope:.2e} {sig}")

mk_df = pd.DataFrame(mk_results)
mk_df.to_csv(os.path.join(RES_DIR, "mk_test_results.csv"), index=False)
print(f"\n  MK results saved to results/mk_test_results.csv\n")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: SEASONAL DECOMPOSITION (STL)
# ══════════════════════════════════════════════════════════════════════════════
print("STEP 4: Seasonal decomposition (STL)")

# Build monthly aggregation for STL
monthly = df.groupby(["year", "month"])[TREND_PARAMS[:4]].mean().reset_index()
monthly["date"] = pd.to_datetime(
    monthly[["year", "month"]].assign(day=1)
)
monthly = monthly.sort_values("date")

stl_results = {}
for param in ["VWS", "TI1", "WS200"]:
    if param not in monthly.columns:
        continue
    series_monthly = monthly.set_index("date")[param].dropna()
    if len(series_monthly) < 24:
        continue
    try:
        stl = STL(series_monthly, period=12, robust=True)
        res = stl.fit()
        stl_results[param] = res
        print(f"  STL done for {param}")
    except Exception as e:
        print(f"  STL failed for {param}: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: CLIMATE ATTRIBUTION
# Correlate CAT parameters with climate drivers (T200, MTG)
# ══════════════════════════════════════════════════════════════════════════════
print("\nSTEP 5: Climate attribution — correlations with T200 and MTG")

attrib_results = []
for cat_param in ["VWS", "TI1", "TI2", "TI3", "WS200", "DEF"]:
    for climate_var in ["T200", "MTG", "WS200"]:
        if cat_param == climate_var:
            continue
        if cat_param not in annual.columns or climate_var not in annual.columns:
            continue
        mask = annual[cat_param].notna() & annual[climate_var].notna()
        if mask.sum() < 5:
            continue
        x = annual.loc[mask, climate_var]
        y = annual.loc[mask, cat_param]
        r_pearson, p_pearson   = pearsonr(x, y)
        r_spearman, p_spearman = spearmanr(x, y)
        attrib_results.append({
            "CAT_param"    : cat_param,
            "climate_var"  : climate_var,
            "r_pearson"    : round(r_pearson, 3),
            "p_pearson"    : round(p_pearson, 4),
            "r_spearman"   : round(r_spearman, 3),
            "p_spearman"   : round(p_spearman, 4),
            "significant"  : "YES" if p_pearson < 0.05 else "NO"
        })
        print(f"  {cat_param:15s} vs {climate_var:6s}: "
              f"r={r_pearson:+.3f}  p={p_pearson:.4f}")

attrib_df = pd.DataFrame(attrib_results)
attrib_df.to_csv(os.path.join(RES_DIR, "attribution_correlations.csv"), index=False)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: JET STREAM TREND
# ══════════════════════════════════════════════════════════════════════════════
print("\nSTEP 6: Jet stream trend analysis")

# Jet latitude: latitude of max WS200 per year
jet_lat = (
    df.groupby(["year", "latitude"])["WS200"]
    .mean()
    .reset_index()
    .sort_values("WS200", ascending=False)
    .groupby("year")
    .first()
    .reset_index()[["year", "latitude"]]
    .rename(columns={"latitude": "jet_lat_centroid"})
)
jet_lat_trend, jet_lat_p, jet_lat_slope, _ = mann_kendall(
    jet_lat.set_index("year")["jet_lat_centroid"]
)
print(f"  Jet latitude trend: {jet_lat_trend}, "
      f"slope={jet_lat_slope:.4f} °/yr, p={jet_lat_p:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: DECADAL COMPOSITES
# ══════════════════════════════════════════════════════════════════════════════
print("\nSTEP 7: Decadal composites")

composite_records = []
for decade_name, (yr_start, yr_end) in DECADES.items():
    sub = df[(df["year"] >= yr_start) & (df["year"] <= yr_end)]
    if len(sub) == 0:
        continue
    rec = {"decade": decade_name, "n_events": len(sub)}
    for p in TREND_PARAMS:
        if p in sub.columns:
            rec[f"{p}_mean"] = round(sub[p].mean(), 6)
            rec[f"{p}_std"]  = round(sub[p].std(),  6)
    composite_records.append(rec)

composite_df = pd.DataFrame(composite_records)
composite_df.to_csv(os.path.join(RES_DIR, "decadal_composites.csv"), index=False)
print(composite_df[["decade", "n_events", "VWS_mean", "TI1_mean",
                     "WS200_mean", "T200_mean"]].to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# STEP 8: CAUSAL PATHWAY CORRELOGRAM
# ══════════════════════════════════════════════════════════════════════════════
print("\nSTEP 8: Causal pathway correlogram")

avail_causal = [p for p in CAUSAL_ORDER if p in annual.columns]
corr_matrix  = annual[avail_causal].corr(method="spearman")
pval_matrix  = pd.DataFrame(
    np.ones((len(avail_causal), len(avail_causal))),
    index=avail_causal, columns=avail_causal
)
for i, p1 in enumerate(avail_causal):
    for j, p2 in enumerate(avail_causal):
        if i != j:
            mask = annual[p1].notna() & annual[p2].notna()
            if mask.sum() > 3:
                _, pv = spearmanr(annual.loc[mask, p1], annual.loc[mask, p2])
                pval_matrix.loc[p1, p2] = pv

# ══════════════════════════════════════════════════════════════════════════════
# STEP 9: GENERATE ALL FIGURES
# ══════════════════════════════════════════════════════════════════════════════
print("\nSTEP 9: Generating figures...\n")
COLORS = {
    "VWS": "#1f77b4", "TI1": "#d62728", "TI2": "#ff7f0e",
    "TI3": "#9467bd", "WS200": "#2ca02c", "MTG": "#8c564b",
    "T200": "#e377c2", "N2": "#17becf", "Ri": "#bcbd22"
}

# ── FIG 1: Annual CAT event frequency trend ──────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

ax = axes[0]
years = annual_count["year"].values
counts = annual_count["event_count"].values
ax.bar(years, counts, color="#4a90d9", alpha=0.7, width=0.8)
# 5-year moving average
ma = pd.Series(counts, index=years).rolling(5, center=True).mean()
ax.plot(years, ma.values, color="navy", lw=2.5, label="5-yr moving avg")
add_trend_line(ax, years.astype(float), counts.astype(float))
ax.set_xlabel("Year")
ax.set_ylabel("Number of ASN CAT events")
ax.set_title("Annual CAT event frequency — ASN dataset (FL250+)")
ax.legend()
ax.grid(axis="y")

# Decadal means
ax2 = axes[1]
for rec in composite_records:
    decade = rec["decade"]
    yr_s, yr_e = DECADES.get(decade, (None, None))
    if yr_s and yr_e:
        ax2.bar((yr_s + yr_e) / 2, rec["n_events"] / (yr_e - yr_s + 1),
                width=8, alpha=0.85, color="#4a90d9",
                label=decade)
        ax2.text((yr_s + yr_e) / 2, rec["n_events"] / (yr_e - yr_s + 1) + 0.1,
                 decade, ha="center", va="bottom", fontsize=9)
ax2.set_xlabel("Decade midpoint")
ax2.set_ylabel("Average events per year")
ax2.set_title("Decadal average CAT event rate")
ax2.grid(axis="y")

plt.tight_layout()
savefig(fig, "01_annual_event_frequency.png")

# ── FIG 2: Annual parameter trends (2×3 grid) ────────────────────────────────
plot_params = ["VWS", "TI1", "TI2", "WS200", "MTG", "T200"]
plot_params  = [p for p in plot_params if p in annual.columns]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, param in enumerate(plot_params[:6]):
    ax = axes[i]
    series = annual[["year", param]].dropna()
    color  = COLORS.get(param, "#333333")

    ax.plot(series["year"], series[param],
            "o-", color=color, ms=4, alpha=0.7, label=param)

    # 5-yr rolling mean
    roll = series.set_index("year")[param].rolling(5, center=True).mean()
    ax.plot(series["year"], roll.values, color="black", lw=2, alpha=0.6)

    # Trend line
    add_trend_line(ax, series["year"].values.astype(float),
                   series[param].values, color="crimson")

    # MK result annotation
    mk_row = mk_df[mk_df["parameter"] == param]
    if len(mk_row) > 0:
        r = mk_row.iloc[0]
        sig_str = f"p={r['p_value']:.3f}"
        color_t = "red" if r["significant"] == "YES" else "gray"
        ax.set_title(f"{param} — {r['trend']}\n({sig_str})", color=color_t)
    else:
        ax.set_title(param)

    ax.set_xlabel("Year")
    ax.set_ylabel(param_descs.get(param, param))
    ax.grid()

plt.suptitle("Annual mean CAT parameters — trend analysis (ASN events FL250+)",
             fontsize=14, y=1.01)
plt.tight_layout()
savefig(fig, "02_annual_parameter_trends.png")

# ── FIG 3: Mann-Kendall summary table ────────────────────────────────────────
sig_params = mk_df[mk_df["significant"] == "YES"].copy()
insig_params = mk_df[mk_df["significant"] == "NO"].copy()

fig, ax = plt.subplots(figsize=(12, max(4, len(mk_df) * 0.45 + 1)))
ax.axis("off")

col_labels = ["Parameter", "Trend", "p-value", "Sen's slope/yr", "Significant"]
table_data = []
for _, row in mk_df.iterrows():
    table_data.append([
        row["parameter"],
        row["trend"],
        f"{row['p_value']:.4f}" if not pd.isna(row["p_value"]) else "–",
        f"{row['sens_slope_per_year']:.2e}" if not pd.isna(row["sens_slope_per_year"]) else "–",
        "★ YES" if row["significant"] == "YES" else "no"
    ])

tbl = ax.table(
    cellText    = table_data,
    colLabels   = col_labels,
    cellLoc     = "center",
    loc         = "center",
    bbox        = [0, 0, 1, 1]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)

for (row_idx, col_idx), cell in tbl.get_celld().items():
    if row_idx == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
    else:
        txt = table_data[row_idx - 1][4]
        if "YES" in txt:
            cell.set_facecolor("#fde3e3")
        elif row_idx % 2 == 0:
            cell.set_facecolor("#f7f7f7")

ax.set_title("Mann-Kendall trend test results (annual means, ASN CAT events)",
             fontsize=13, pad=10)
savefig(fig, "03_mann_kendall_summary.png")

# ── FIG 4: STL seasonal decomposition ────────────────────────────────────────
if stl_results:
    fig = plt.figure(figsize=(14, 10))
    param_name = list(stl_results.keys())[0]
    res = stl_results[param_name]

    gs = gridspec.GridSpec(4, 1, hspace=0.45)

    ax1 = fig.add_subplot(gs[0])
    ax1.plot(res.observed, color="#1f77b4", lw=1.2)
    ax1.set_title(f"STL decomposition — {param_name} (monthly)")
    ax1.set_ylabel("Observed")

    ax2 = fig.add_subplot(gs[1])
    ax2.plot(res.trend, color="navy", lw=2)
    ax2.set_ylabel("Trend")

    ax3 = fig.add_subplot(gs[2])
    ax3.plot(res.seasonal, color="green", lw=1)
    ax3.set_ylabel("Seasonal")
    ax3.axhline(0, color="black", lw=0.5)

    ax4 = fig.add_subplot(gs[3])
    ax4.plot(res.resid, color="gray", lw=1)
    ax4.set_ylabel("Residual")
    ax4.axhline(0, color="black", lw=0.5)

    savefig(fig, "04_seasonal_decomposition.png")

# ── FIG 5: Climate attribution scatter plots ──────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

pairs = [
    ("T200", "VWS"),   ("T200", "WS200"), ("T200", "TI1"),
    ("MTG",  "VWS"),   ("MTG",  "TI1"),   ("WS200", "TI1"),
]

for i, (xvar, yvar) in enumerate(pairs):
    if xvar not in annual.columns or yvar not in annual.columns:
        continue
    ax = axes[i]
    mask = annual[xvar].notna() & annual[yvar].notna()
    x = annual.loc[mask, xvar]
    y = annual.loc[mask, yvar]
    years_c = annual.loc[mask, "year"]

    sc = ax.scatter(x, y, c=years_c, cmap="RdYlBu_r",
                    s=50, alpha=0.8, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="Year")

    if mask.sum() > 2:
        slope, intercept, r, p, _ = linregress(x, y)
        x_fit = np.linspace(x.min(), x.max(), 50)
        ax.plot(x_fit, slope * x_fit + intercept,
                color="crimson", lw=2, ls="--")
        ax.set_title(f"{xvar} vs {yvar}\nr={r:.3f}, p={p:.4f}",
                     color="red" if p < 0.05 else "black")
    else:
        ax.set_title(f"{xvar} vs {yvar}")

    ax.set_xlabel(param_descs.get(xvar, xvar))
    ax.set_ylabel(param_descs.get(yvar, yvar))
    ax.grid(alpha=0.3)

plt.suptitle("Climate attribution — CAT parameters vs climate drivers\n"
             "(colour = year, red dashed = regression, p<0.05 = significant)",
             fontsize=13)
plt.tight_layout()
savefig(fig, "05_climate_attribution.png")

# ── FIG 6: Jet stream trend ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Jet intensity
ax = axes[0]
ws_annual = annual[["year", "WS200"]].dropna()
ax.plot(ws_annual["year"], ws_annual["WS200"],
        "o-", color="navy", ms=4, alpha=0.7)
roll = ws_annual.set_index("year")["WS200"].rolling(5, center=True).mean()
ax.plot(ws_annual["year"], roll.values, color="navy", lw=2.5)
add_trend_line(ax, ws_annual["year"].values.astype(float),
               ws_annual["WS200"].values, color="crimson")
ax.set_xlabel("Year")
ax.set_ylabel("WS200 (m/s)")
ax.set_title("Jet stream intensity at 200 hPa")
ax.grid()

# Jet latitude
ax = axes[1]
if len(jet_lat) > 3:
    ax.plot(jet_lat["year"], jet_lat["jet_lat_centroid"],
            "o-", color="darkorange", ms=4, alpha=0.7)
    roll_lat = jet_lat.set_index("year")["jet_lat_centroid"].rolling(
        5, center=True).mean()
    ax.plot(jet_lat["year"], roll_lat.values, color="darkorange", lw=2.5)
    add_trend_line(ax, jet_lat["year"].values.astype(float),
                   jet_lat["jet_lat_centroid"].values, color="crimson")
    ax.set_xlabel("Year")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"Jet latitude centroid (poleward shift?)\n"
                 f"Trend: {jet_lat_trend}, slope={jet_lat_slope:.3f}°/yr, p={jet_lat_p:.4f}")
    ax.grid()

plt.suptitle("Jet stream trends (ASN event locations, FL250+)", fontsize=13)
plt.tight_layout()
savefig(fig, "06_jet_trend.png")

# ── FIG 7: Decadal composites bar chart ──────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
plot_dec_params = ["VWS", "TI1", "WS200"]
labels = [r["decade"] for r in composite_records]

for i, param in enumerate(plot_dec_params):
    ax = axes[i]
    col = f"{param}_mean"
    vals = [r.get(col, np.nan) for r in composite_records]
    errs = [r.get(f"{param}_std", 0) for r in composite_records]
    bars = ax.bar(labels, vals, yerr=errs,
                  color=["#3498db", "#2ecc71", "#e67e22", "#e74c3c", "#9b59b6"][:len(labels)],
                  alpha=0.85, capsize=5, edgecolor="white")
    ax.set_title(f"Decadal mean — {param}")
    ax.set_ylabel(param_descs.get(param, param))
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y")

plt.suptitle("Decadal composite means (error bars = 1σ)", fontsize=13)
plt.tight_layout()
savefig(fig, "07_decadal_composites.png")

# ── FIG 8: Causal pathway correlogram ────────────────────────────────────────
if len(avail_causal) > 2:
    fig, ax = plt.subplots(figsize=(10, 8))

    cmap = plt.cm.RdBu_r
    im = ax.imshow(corr_matrix.values, cmap=cmap, vmin=-1, vmax=1,
                   aspect="auto")
    plt.colorbar(im, ax=ax, label="Spearman r")

    ax.set_xticks(range(len(avail_causal)))
    ax.set_yticks(range(len(avail_causal)))
    ax.set_xticklabels(avail_causal, rotation=45, ha="right")
    ax.set_yticklabels(avail_causal)

    for i in range(len(avail_causal)):
        for j in range(len(avail_causal)):
            r_val = corr_matrix.values[i, j]
            p_val = pval_matrix.values[i, j]
            sig   = "*" if p_val < 0.05 else ""
            ax.text(j, i, f"{r_val:.2f}{sig}",
                    ha="center", va="center",
                    color="white" if abs(r_val) > 0.6 else "black",
                    fontsize=9)

    ax.set_title(
        "Causal pathway correlogram (Spearman r, annual means)\n"
        "T200 → MTG → WS200 → VWS → DEF → TI1 → TI2 → TI3\n"
        "* = p < 0.05",
        fontsize=12
    )
    plt.tight_layout()
    savefig(fig, "08_causal_pathway_correlogram.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 10: SUMMARY STATISTICS TABLE
# ══════════════════════════════════════════════════════════════════════════════
print("\nSTEP 10: Summary statistics")

summary = df[TREND_PARAMS].describe().T.round(4)
summary["MK_trend"]   = [mk_df.set_index("parameter")["trend"].get(p, "–") for p in summary.index]
summary["MK_p"]       = [mk_df.set_index("parameter")["p_value"].get(p, np.nan) for p in summary.index]
summary["Sen_slope"]  = [mk_df.set_index("parameter")["sens_slope_per_year"].get(p, np.nan) for p in summary.index]
summary["significant"]= [mk_df.set_index("parameter")["significant"].get(p, "–") for p in summary.index]

summary.to_csv(os.path.join(RES_DIR, "trend_summary.csv"))
print(summary[["mean", "std", "MK_trend", "MK_p", "significant"]].to_string())

# ══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 60)
print("  ANALYSIS COMPLETE")
print("═" * 60)

sig_increasing = mk_df[
    (mk_df["significant"] == "YES") &
    (mk_df["trend"].str.contains("increasing", na=False))
]["parameter"].tolist()

sig_decreasing = mk_df[
    (mk_df["significant"] == "YES") &
    (mk_df["trend"].str.contains("decreasing", na=False))
]["parameter"].tolist()

print(f"\n  Significantly INCREASING parameters: {sig_increasing}")
print(f"  Significantly DECREASING parameters: {sig_decreasing}")
print(f"\n  Figures saved to : {FIG_DIR}/")
print(f"  Results saved to : {RES_DIR}/")
print(f"\n  Interpretation guide:")
print(f"    ★ If VWS, TI1, TI2 are increasing → jet-driven CAT rising")
print(f"    ★ If T200 ↑ and correlates with VWS → tropical warming causal")
print(f"    ★ If jet_lat shifts poleward → new flight routes exposed")
print(f"    ★ If Ri is decreasing → atmosphere less stable over time")
print(f"    ★ If PV trends → tropopause structure changing")
print("═" * 60)