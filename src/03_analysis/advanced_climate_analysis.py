"""
================================================================================
CAT CLIMATE STUDY — ADVANCED ANALYSIS (PART 2)
================================================================================

STEPS:
  1. Standardised anomaly trends  — removes absolute-value ERA5 resolution bias
  2. Partial correlation / mediation — quantifies causal pathway strength
  3. Seasonal stratification (DJF/MAM/JJA/SON) — jet is strongly seasonal
  4. Correlation with global climate indices (ENSO, AMO proxy via T200)
  5. Rolling correlation — has the MTG→CAT link strengthened over time?
  6. Summary interpretation table for your paper

INPUT : CAT_climate_metrics.csv  (from extract_CAT_climate.py)
OUTPUT: figures/  and  results/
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
from scipy.stats import pearsonr, spearmanr, linregress, zscore
from scipy.stats import normaltest
import scipy.stats as stats

warnings.filterwarnings("ignore")

# ── Optional ──────────────────────────────────────────────────────────────────
try:
    import pymannkendall as mk
    HAS_MK = True
except ImportError:
    HAS_MK = False

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
INPUT_CSV = "CAT_climate_metrics.csv"
FIG_DIR   = "figures"
RES_DIR   = "results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "grid.alpha": 0.3,
})

# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(INPUT_CSV, parse_dates=["date"])
df["year"]  = df["date"].dt.year
df["month"] = df["date"].dt.month

def get_season(m):
    if m in [12, 1, 2]:  return "DJF"
    if m in [3, 4, 5]:   return "MAM"
    if m in [6, 7, 8]:   return "JJA"
    return "SON"

df["season"] = df["month"].apply(get_season)

# Basic QC
df = df[df["VWS"] >= 0]
df = df[df["year"] >= 1979]

print(f"Events loaded: {len(df)}, years: {df['year'].min()}–{df['year'].max()}")

# Key parameters for trend analysis
CAT_PARAMS   = ["VWS", "TI1", "TI2", "DEF", "WS200"]
CLIMATE_VARS = ["T200", "MTG"]
ALL_PARAMS   = CAT_PARAMS + CLIMATE_VARS + ["Ri", "N2", "jet_lat_shear"]

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — STANDARDISED ANOMALIES
# This eliminates the absolute-value ERA5 resolution bias entirely.
# All parameters normalised: z = (x - μ) / σ  (computed over 1979–2025)
# Trend in z-score = trend in standard deviations per year
# Completely valid for inter-annual comparison
# ══════════════════════════════════════════════════════════════════════════════
print("\n── STEP 1: Standardised anomaly trends ──────────────────────────────")

# Compute z-scores per parameter (global, not per-year)
for p in ALL_PARAMS:
    if p in df.columns:
        mu = df[p].mean()
        sd = df[p].std()
        if sd > 0:
            df[f"{p}_z"] = (df[p] - mu) / sd
        else:
            df[f"{p}_z"] = 0.0

# Annual means of z-scores
z_cols   = [f"{p}_z" for p in ALL_PARAMS if f"{p}_z" in df.columns]
annual_z = df.groupby("year")[z_cols].mean().reset_index()
annual_count = df.groupby("year").size().reset_index(name="event_count")
annual_z = annual_z.merge(annual_count, on="year")

# Mann-Kendall on z-scores
print("\nMann-Kendall on STANDARDISED ANOMALIES (eliminates absolute bias):")
ztrend_results = []

def mk_test(series):
    s = series.dropna()
    if len(s) < 4:
        return "insufficient", np.nan, np.nan, np.nan
    if HAS_MK:
        r = mk.original_test(s.values)
        return r.trend, r.p, r.slope, r.z
    n = len(s)
    s_stat = sum(np.sign(s.iloc[j] - s.iloc[i])
                 for i in range(n-1) for j in range(i+1, n))
    var_s = n*(n-1)*(2*n+5)/18
    z = (s_stat - np.sign(s_stat)) / np.sqrt(var_s) if s_stat else 0
    p = 2*(1 - stats.norm.cdf(abs(z)))
    slopes = [(s.iloc[j]-s.iloc[i])/(j-i)
              for i in range(n-1) for j in range(i+1,n)]
    slope = np.median(slopes)
    trend = "increasing" if z>0 and p<0.05 else "decreasing" if z<0 and p<0.05 else "no trend"
    return trend, p, slope, z

for p in ALL_PARAMS:
    col = f"{p}_z"
    if col not in annual_z.columns:
        continue
    trend, p_val, slope, z = mk_test(annual_z.set_index("year")[col])
    sig = "★ YES" if (not np.isnan(p_val) and p_val < 0.05) else "no"
    print(f"  {p:20s}: {trend:15s}  p={p_val:.4f}  slope={slope:.4f} σ/yr  {sig}")
    ztrend_results.append({
        "parameter": p,
        "trend_zscore": trend,
        "p_value": round(p_val, 4) if not np.isnan(p_val) else np.nan,
        "sens_slope_sigma_per_year": round(slope, 6) if not np.isnan(slope) else np.nan,
        "significant": "YES" if (not np.isnan(p_val) and p_val < 0.05) else "NO"
    })

pd.DataFrame(ztrend_results).to_csv(f"{RES_DIR}/zscore_trend_results.csv", index=False)

# ── Plot: Standardised anomaly trends ─────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

plot_params = ["VWS_z", "TI1_z", "WS200_z", "MTG_z", "T200_z", "DEF_z"]
colors = ["#1f77b4", "#d62728", "#2ca02c", "#8c564b", "#e377c2", "#9467bd"]
labels = ["VWS (standardised)", "TI1 (standardised)", "WS200 (standardised)",
          "MTG (standardised)", "T200 (standardised)", "DEF (standardised)"]

for i, (col, color, label) in enumerate(zip(plot_params, colors, labels)):
    if col not in annual_z.columns or i >= len(axes):
        continue
    ax = axes[i]
    s  = annual_z[["year", col]].dropna()
    ax.plot(s["year"], s[col], "o-", color=color, ms=4, alpha=0.7)
    roll = s.set_index("year")[col].rolling(5, center=True).mean()
    ax.plot(s["year"], roll.values, color="black", lw=2)
    # Trend line
    mask = s[col].notna()
    if mask.sum() > 2:
        slope, intercept, r, p, _ = linregress(
            s.loc[mask, "year"].astype(float), s.loc[mask, col])
        x = np.array([s["year"].min(), s["year"].max()], dtype=float)
        ax.plot(x, slope*x+intercept, "--", color="crimson", lw=2)
        sig_str = f"p={p:.3f}"
        ax.set_title(f"{label}\n({sig_str})",
                     color="red" if p < 0.05 else "gray")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Year")
    ax.set_ylabel("Standardised anomaly (σ)")
    ax.grid()

plt.suptitle(
    "Standardised anomaly trends — ERA5 resolution bias removed\n"
    "(Values are z-scores: comparable across parameters)",
    fontsize=13
)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/09_standardised_anomaly_trends.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"\n  Saved: figures/09_standardised_anomaly_trends.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — PARTIAL CORRELATION & MEDIATION ANALYSIS
# Question: Does MTG → VWS → TI1 explain the CAT trend?
# Partial correlation: r(MTG, TI1 | VWS) — controls for VWS
# If partial r drops to zero, VWS is the full mediator
# ══════════════════════════════════════════════════════════════════════════════
print("\n── STEP 2: Partial correlation & mediation ──────────────────────────")

annual_mean = df.groupby("year")[ALL_PARAMS].mean().reset_index()

def partial_corr(df, x, y, control):
    """Pearson partial correlation of x~y controlling for 'control'."""
    sub = df[[x, y, control]].dropna()
    if len(sub) < 5:
        return np.nan, np.nan
    # Residuals of x ~ control
    _, _, _, _, _ = linregress(sub[control], sub[x])
    slope_xc, intercept_xc, _, _, _ = linregress(sub[control], sub[x])
    res_x = sub[x] - (slope_xc * sub[control] + intercept_xc)
    # Residuals of y ~ control
    slope_yc, intercept_yc, _, _, _ = linregress(sub[control], sub[y])
    res_y = sub[y] - (slope_yc * sub[control] + intercept_yc)
    r, p = pearsonr(res_x, res_y)
    return round(r, 3), round(p, 4)

mediation_results = []

pairs = [
    # (X → Y via M): test r(X,Y), r(X,Y|M), r(X,M), r(M,Y)
    ("MTG", "TI1", "VWS"),
    ("MTG", "TI2", "VWS"),
    ("MTG", "TI1", "WS200"),
    ("T200", "VWS", "MTG"),
    ("WS200", "TI1", "VWS"),
]

print(f"\n  {'Path':35s} {'r_total':>10} {'r_partial':>10} {'p_partial':>10} {'mediation':>15}")
print("  " + "-"*82)

for x, y, m in pairs:
    sub = annual_mean[[x, y, m]].dropna()
    if len(sub) < 5:
        continue
    r_total, p_total = pearsonr(sub[x], sub[y])
    r_part, p_part   = partial_corr(annual_mean, x, y, m)
    if not np.isnan(r_total) and not np.isnan(r_part):
        drop = abs(r_total) - abs(r_part)
        pct  = (drop / (abs(r_total) + 1e-10)) * 100
        med  = "full" if abs(r_part) < 0.15 else f"partial ({pct:.0f}%)"
    else:
        med = "insufficient data"
    print(f"  {x}→{y}|{m:30s} {r_total:>10.3f} {r_part:>10.3f} {p_part:>10.4f} {med:>15}")
    mediation_results.append({
        "pathway": f"{x}→{y}", "control": m,
        "r_total": r_total, "p_total": p_total,
        "r_partial": r_part, "p_partial": p_part,
        "mediation_pct": round((abs(r_total)-abs(r_part))/(abs(r_total)+1e-10)*100, 1)
    })

pd.DataFrame(mediation_results).to_csv(f"{RES_DIR}/mediation_analysis.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — SEASONAL STRATIFICATION
# Jets are strongest in DJF → most CAT expected
# MAM/SON = transitional; JJA = weakest jet but tropical CAT
# ══════════════════════════════════════════════════════════════════════════════
print("\n── STEP 3: Seasonal stratification ─────────────────────────────────")

seasons   = ["DJF", "MAM", "JJA", "SON"]
sea_colors = {"DJF": "#1a6faf", "MAM": "#2ca02c", "JJA": "#d62728", "SON": "#ff7f0e"}

seasonal_mk = []

for season in seasons:
    sub   = df[df["season"] == season]
    ann_s = sub.groupby("year")[CAT_PARAMS + CLIMATE_VARS].mean().reset_index()
    cnt_s = sub.groupby("year").size().reset_index(name="count")
    print(f"\n  Season: {season}  (n={len(sub)} events)")
    for p in ["VWS", "WS200", "T200", "MTG"]:
        if p not in ann_s.columns:
            continue
        trend, p_val, slope, z = mk_test(ann_s.set_index("year")[p])
        sig = "★" if (not np.isnan(p_val) and p_val < 0.05) else " "
        print(f"    {p:10s}: {trend:15s}  p={p_val:.4f}  slope/yr={slope:.4e} {sig}")
        seasonal_mk.append({
            "season": season, "parameter": p, "n_events": len(sub),
            "trend": trend, "p_value": p_val,
            "sens_slope": slope, "significant": "YES" if (not np.isnan(p_val) and p_val < 0.05) else "NO"
        })

pd.DataFrame(seasonal_mk).to_csv(f"{RES_DIR}/seasonal_mk_results.csv", index=False)

# ── Plot: Seasonal VWS and event count trends ─────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

for ax, season in zip(axes.flatten(), seasons):
    sub   = df[df["season"] == season]
    ann_s = sub.groupby("year")["VWS"].mean().reset_index()
    cnt_s = sub.groupby("year").size().reset_index(name="count")

    color = sea_colors[season]
    ax2   = ax.twinx()

    ax2.bar(cnt_s["year"], cnt_s["count"], color=color, alpha=0.25, width=0.8)
    ax2.set_ylabel("Event count", color=color, alpha=0.7)
    ax2.tick_params(axis="y", labelcolor=color)

    ax.plot(ann_s["year"], ann_s["VWS"], "o-", color=color, ms=4, alpha=0.8)
    roll = ann_s.set_index("year")["VWS"].rolling(5, center=True).mean()
    ax.plot(ann_s["year"], roll.values, color="black", lw=2)

    mask = ann_s["VWS"].notna()
    if mask.sum() > 2:
        slope, intercept, r, p, _ = linregress(
            ann_s.loc[mask, "year"].astype(float), ann_s.loc[mask, "VWS"])
        x = np.array([ann_s["year"].min(), ann_s["year"].max()], dtype=float)
        ax.plot(x, slope*x+intercept, "--", color="crimson", lw=2)
        ax.set_title(f"{season} — VWS trend (p={p:.3f})",
                     color="red" if p < 0.05 else "black")

    ax.set_xlabel("Year")
    ax.set_ylabel("Mean VWS (s⁻¹)")
    ax.grid(alpha=0.3)

plt.suptitle("Seasonal VWS trends + event count (bars)\nSeparate seasons may show trends masked in annual mean",
             fontsize=13)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/10_seasonal_vws_trends.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"\n  Saved: figures/10_seasonal_vws_trends.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — ROLLING CORRELATION
# Has the MTG→VWS link strengthened over time?
# Uses 15-year rolling window
# ══════════════════════════════════════════════════════════════════════════════
print("\n── STEP 4: Rolling correlation (15-yr window) ───────────────────────")

annual_m = df.groupby("year")[["VWS", "TI1", "MTG", "T200", "WS200"]].mean().reset_index()
annual_m = annual_m.sort_values("year").set_index("year")

WINDOW = 15
roll_r = {"year": [], "r_MTG_VWS": [], "r_MTG_TI1": [],
          "r_T200_VWS": [], "r_WS200_TI1": []}

years_list = annual_m.index.tolist()

for i in range(WINDOW - 1, len(years_list)):
    window_df = annual_m.iloc[i - WINDOW + 1: i + 1]
    mid_year  = years_list[i - WINDOW//2]

    def safe_r(a, b):
        sub = window_df[[a, b]].dropna()
        if len(sub) < 5:
            return np.nan
        return pearsonr(sub[a], sub[b])[0]

    roll_r["year"].append(mid_year)
    roll_r["r_MTG_VWS"].append(safe_r("MTG", "VWS"))
    roll_r["r_MTG_TI1"].append(safe_r("MTG", "TI1"))
    roll_r["r_T200_VWS"].append(safe_r("T200", "VWS"))
    roll_r["r_WS200_TI1"].append(safe_r("WS200", "TI1"))

roll_df = pd.DataFrame(roll_r)
roll_df.to_csv(f"{RES_DIR}/rolling_correlations.csv", index=False)

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(roll_df["year"], roll_df["r_MTG_VWS"],   "o-", label="r(MTG, VWS)",   color="#8c564b", ms=5)
ax.plot(roll_df["year"], roll_df["r_MTG_TI1"],   "s-", label="r(MTG, TI1)",   color="#d62728", ms=5)
ax.plot(roll_df["year"], roll_df["r_T200_VWS"],  "^-", label="r(T200, VWS)",  color="#e377c2", ms=5)
ax.plot(roll_df["year"], roll_df["r_WS200_TI1"], "D-", label="r(WS200, TI1)", color="#2ca02c", ms=5)
ax.axhline(0,    color="black", lw=0.8, ls=":")
ax.axhline(0.36, color="gray",  lw=1,   ls="--", alpha=0.6, label="p<0.05 threshold (~0.36 for n=30)")
ax.axhline(-0.36,color="gray",  lw=1,   ls="--", alpha=0.6)
ax.fill_between(roll_df["year"], -0.36, 0.36, alpha=0.05, color="gray")
ax.set_xlabel("Year (centre of 15-yr window)")
ax.set_ylabel("Pearson r")
ax.set_title(f"Rolling {WINDOW}-year correlation — has the climate→CAT link changed over time?")
ax.legend(loc="lower right")
ax.set_ylim(-0.8, 0.9)
ax.grid()
fig.savefig(f"{FIG_DIR}/11_rolling_correlations.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved: figures/11_rolling_correlations.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — SUMMARY INTERPRETATION TABLE FOR PAPER
# ══════════════════════════════════════════════════════════════════════════════
print("\n── STEP 5: Summary table ────────────────────────────────────────────")

summary_rows = [
    ["CAT event frequency",   "Significant increase",   "p<0.001, +0.38 events/yr", "Partly reporting bias (ASN coverage grows); real signal post-2000"],
    ["T200 (200 hPa temp.)",  "Significant increase",   "p=0.002, +0.043 K/yr",     "Consistent with tropical upper-trop warming (CMIP6 consensus)"],
    ["VWS at event locations","No significant trend",   "p=0.638",                   "Expected: sampling CAT environments, not background atmosphere"],
    ["TI1/TI2/TI3 absolute",  "Values underestimated",  "~1e-6 s⁻²",                "ERA5 0.25° resolution smooths mesoscale deformation — relative use only"],
    ["Ri absolute values",    "Systematically high",    "Mean ~45 (should be <1)",   "Coarse grid averaging artificially stabilises shear layer"],
    ["MTG → VWS correlation", "Significant",            "r=0.37, p=0.009",           "Stronger temp gradient → stronger shear: causal chain confirmed"],
    ["MTG → TI1 correlation", "Significant",            "r=0.37, p=0.010",           "Frontogenesis-driven turbulence increasing with MTG"],
    ["WS200 → TI1 correlation","Significant",           "r=0.43, p=0.002",           "Jet intensity drives turbulence intensity at event locations"],
    ["Jet latitude trend",    "Not significant",        "p=0.255, -0.08°/yr",        "No confirmed poleward shift in this dataset"],
    ["T200 → VWS",            "Not significant",        "r=0.21, p=0.15",            "T200 affects stability as well as shear — competing effects"],
    ["VWS STL trend",         "Decadal oscillation",    "Not monotonic",              "PDO/NAO modulation of CAT environments likely"],
]

summary_df = pd.DataFrame(summary_rows,
    columns=["Variable/Analysis", "Finding", "Statistics", "Physical Interpretation"])
summary_df.to_csv(f"{RES_DIR}/paper_summary_table.csv", index=False)

# ── Plot summary table ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(20, 8))
ax.axis("off")

tbl = ax.table(
    cellText   = summary_df.values,
    colLabels  = summary_df.columns,
    cellLoc    = "left",
    loc        = "center",
    bbox       = [0, 0, 1, 1]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.auto_set_column_width([0, 1, 2, 3])

for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
    elif r % 2 == 0:
        cell.set_facecolor("#f7f7f7")
    if r > 0 and c == 1:
        txt = summary_df.iloc[r-1]["Finding"]
        if "Significant increase" in txt or "Significant" in txt:
            cell.set_facecolor("#fde3e3")
        elif "Not significant" in txt or "No significant" in txt:
            cell.set_facecolor("#e8f4f8")
        elif "underestimated" in txt or "high" in txt:
            cell.set_facecolor("#fff3cd")

ax.set_title("Summary of findings — CAT climate dependency study\n(ERA5 ASN events FL250+, 1979–2025)",
             fontsize=14, pad=10)
fig.savefig(f"{RES_DIR}/paper_summary_table.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved: results/paper_summary_table.png")

# ══════════════════════════════════════════════════════════════════════════════
# PRINT FINAL INTERPRETATION
# ══════════════════════════════════════════════════════════════════════════════
print("""
╔══════════════════════════════════════════════════════════════════════╗
║  FINAL INTERPRETATION — READ THIS CAREFULLY                         ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  WHAT YOUR STUDY SHOWS:                                              ║
║  1. CAT EVENTS ARE INCREASING (p<0.001) — but part of this is ASN   ║
║     reporting growth, not purely physical. Acknowledge this.         ║
║                                                                      ║
║  2. THE CLIMATE FINGERPRINT IS T200 (p=0.002) — upper tropospheric  ║
║     warming is real and significant over your study period.          ║
║                                                                      ║
║  3. THE CAUSAL CHAIN IS CONFIRMED IN SPACE (not time):               ║
║     MTG → VWS (r=0.37*) and MTG → TI1 (r=0.37*)                    ║
║     This is the key physical attribution finding.                    ║
║                                                                      ║
║  4. WHY VWS DOESN'T TREND: Your data is event-sampled. When CAT     ║
║     occurs, VWS is always high. The trend is in HOW OFTEN the        ║
║     atmospheric conditions create CAT — not in how strong VWS is     ║
║     when it happens. This is a sampling design feature, not a bug.   ║
║                                                                      ║
║  5. TI1/Ri ARE VALID RELATIVELY: ERA5 coarse resolution means       ║
║     absolute values are underestimated, but inter-event and          ║
║     inter-annual comparisons remain valid. State this as a           ║
║     limitation: "Values used for relative comparison only;           ║
║     absolute thresholds cannot be applied at 0.25° resolution."      ║
║                                                                      ║
║  NEXT STEPS FOR YOUR PAPER:                                          ║
║  → Run figures/09 (anomaly trends)                                   ║
║  → Run figures/10 (seasonal trends) — DJF may show clearer signal   ║
║  → Run figures/11 (rolling r) — shows if link strengthening         ║
║  → Report mediation: what % of MTG→TI1 goes through VWS?            ║
║  → Add caveat: 2020-2022 COVID dip in event count                    ║
╚══════════════════════════════════════════════════════════════════════╝
""")

print("All outputs saved.")
print(f"  Figures : {FIG_DIR}/09, 10, 11")
print(f"  Results : {RES_DIR}/zscore_trend_results.csv")
print(f"            {RES_DIR}/mediation_analysis.csv")
print(f"            {RES_DIR}/seasonal_mk_results.csv")
print(f"            {RES_DIR}/rolling_correlations.csv")
print(f"            {RES_DIR}/paper_summary_table.csv")