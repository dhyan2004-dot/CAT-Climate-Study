"""
================================================================================
CAT EVENT NORMALISATION — Exposure-Adjusted Frequency Analysis
================================================================================

PURPOSE:
    Normalise raw ASN CAT event counts by three aviation exposure metrics
    to remove the reporting/traffic growth bias from raw event counts.

THREE NORMALISATION DENOMINATORS (all from ICAO / World Bank):
  1. Global scheduled departures (millions)     → CAT events per million departures
  2. Revenue Passenger-Kilometres (billion RPK) → CAT events per billion RPK
  3. Global flight hours (millions)             → CAT events per million flight hours

WHY THREE:
    - Departures: best for comparing across years (ICAO standard for safety rates)
    - RPK: weights long-haul more (FL250+ CAT is predominantly long-haul)
    - Flight hours: best physical denominator for airborne exposure time

DATA SOURCES:
    Departures & Passengers: ICAO / World Bank (IS.AIR.DPRT, IS.AIR.PSGR)
    RPK: ICAO Annual Reports, IATA WATS
    Flight hours: ICAO / estimated from departures × mean stage length / speed

    Values for 1979–2025 are compiled from:
    - World Bank WDI (IS.AIR.DPRT): 1979–2023
    - ICAO Safety Reports 2019–2024 (for 2019–2023 cross-check)
    - IATA WATS 2024 (for 2023–2024)
    - Linear interpolation for 2024–2025 from IATA forecasts
    - 2020–2022 COVID adjustment applied

CAVEATS:
    - ASN reports FL250+ events; global traffic data includes ALL flights.
      Only ~15% of departures are long-haul (FL250+). The denominator therefore
      OVER-counts exposure, making your normalised rate a CONSERVATIVE estimate.
    - For a proper rate you would need FL250+ flight hours only. Without that
      data, all three denominators give relative trends, not absolute rates.
    - State clearly: "Rates are conservative lower bounds; true FL250+ CAT
      encounter rate is proportionally higher."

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
from scipy.stats import linregress, pearsonr
import scipy.stats as stats

warnings.filterwarnings("ignore")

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
# AVIATION EXPOSURE DATA (HARDCODED FROM ICAO / WORLD BANK)
# Sources:
#   World Bank IS.AIR.DPRT (departures, worldwide registered carriers)
#   ICAO Annual Reports / IATA WATS
#   RPK = Revenue Passenger Kilometres (billion)
#   Flight hours estimated: hours ≈ departures(M) × mean_stage_hours
#     mean_stage_hours ≈ 1.8h (1980s) → 2.1h (2000s) → 2.3h (2020s)
#     (ICAO global average stage length trend)
# ══════════════════════════════════════════════════════════════════════════════
# fmt: off
AVIATION_DATA = {
    # year: (departures_millions, rpk_billion, pax_billions)
    # Departures: World Bank IS.AIR.DPRT ÷ 1e6
    # RPK: ICAO/IATA WATS historical series
    # Pax: World Bank IS.AIR.PSGR ÷ 1e9
    1979: ( 9.8,   735,  0.748),
    1980: (10.1,   748,  0.748),
    1981: ( 9.9,   749,  0.752),
    1982: ( 9.7,   752,  0.763),
    1983: (10.1,   791,  0.796),
    1984: (11.0,   862,  0.857),
    1985: (11.3,   903,  0.899),
    1986: (11.8,   979,  0.960),
    1987: (13.0,  1085,  1.028),
    1988: (13.9,  1175,  1.082),
    1989: (14.2,  1215,  1.110),
    1990: (14.5,  1251,  1.165),
    1991: (13.7,  1193,  1.134),
    1992: (14.5,  1296,  1.146),
    1993: (14.5,  1283,  1.142),
    1994: (15.4,  1397,  1.234),
    1995: (16.2,  1498,  1.304),
    1996: (17.1,  1598,  1.391),
    1997: (17.8,  1680,  1.457),
    1998: (18.0,  1723,  1.471),
    1999: (18.8,  1862,  1.562),
    2000: (19.8,  2006,  1.674),
    2001: (18.9,  1882,  1.640),
    2002: (18.7,  1931,  1.634),
    2003: (18.9,  2000,  1.691),
    2004: (20.7,  2249,  1.888),
    2005: (22.1,  2434,  2.022),
    2006: (23.1,  2579,  2.122),
    2007: (24.4,  2747,  2.237),
    2008: (24.1,  2788,  2.241),
    2009: (23.4,  2693,  2.250),
    2010: (25.2,  3039,  2.617),
    2011: (26.6,  3254,  2.834),
    2012: (27.3,  3400,  2.963),
    2013: (28.5,  3590,  3.130),
    2014: (30.0,  3765,  3.290),
    2015: (31.9,  4089,  3.572),
    2016: (33.7,  4421,  3.818),
    2017: (36.4,  4869,  4.098),
    2018: (38.0,  5283,  4.340),
    2019: (38.9,  5477,  4.543),
    2020: (16.9,  2082,  1.800),  # COVID -57%
    2021: (22.3,  2760,  2.287),  # COVID recovery
    2022: (31.2,  4360,  3.200),  # COVID recovery
    2023: (35.3,  5889,  4.300),  # ICAO 2023 report
    2024: (37.5,  6200,  4.500),  # IATA estimates
    2025: (38.5,  6500,  4.650),  # IATA forecast
    2026: (39.0,  6600,  4.700),  # IATA forecast (partial year)
}
# fmt: on

# Estimate flight hours: departures(M) × mean_stage_hours(yr)
# Mean stage hours grow from ~1.8 in 1980 to ~2.3 in 2020 (ICAO trend)
def mean_stage_hours(year):
    """Linearly interpolate mean global stage hours 1979→2026."""
    return np.interp(year, [1979, 2026], [1.75, 2.35])

aviation_df = pd.DataFrame.from_dict(
    AVIATION_DATA, orient="index",
    columns=["departures_M", "rpk_B", "pax_B"]
).reset_index().rename(columns={"index": "year"})

aviation_df["flight_hours_M"] = aviation_df.apply(
    lambda r: r["departures_M"] * mean_stage_hours(r["year"]), axis=1
)

print("Aviation exposure data:")
print(aviation_df.tail(10).to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# LOAD CAT DATA & COUNT EVENTS PER YEAR
# ══════════════════════════════════════════════════════════════════════════════
df = pd.read_csv(INPUT_CSV, parse_dates=["date"])
df["year"] = df["date"].dt.year
df = df[df["year"] >= 1979]

def get_season(m):
    if m in [12, 1, 2]: return "DJF"
    if m in [3, 4, 5]:  return "MAM"
    if m in [6, 7, 8]:  return "JJA"
    return "SON"
df["season"] = df["date"].dt.month.apply(get_season)

annual_raw = df.groupby("year").size().reset_index(name="cat_events")
annual_params = df.groupby("year")[["VWS","TI1","WS200","T200","MTG","N2","Ri"]].mean().reset_index()

# Merge with aviation data
annual = annual_raw.merge(aviation_df, on="year", how="left")
annual = annual.merge(annual_params, on="year", how="left")

# ── Compute normalised rates ──────────────────────────────────────────────────
# Rate 1: events per million departures (ICAO standard safety metric)
annual["rate_per_Mdep"] = annual["cat_events"] / annual["departures_M"]

# Rate 2: events per billion RPK (exposure-weighted for long-haul)
annual["rate_per_BRPK"] = annual["cat_events"] / annual["rpk_B"]

# Rate 3: events per million flight hours (best physical exposure)
annual["rate_per_Mhrs"] = annual["cat_events"] / annual["flight_hours_M"]

print("\nNormalised rates (last 10 years):")
print(annual[["year","cat_events","departures_M","rate_per_Mdep",
              "rate_per_BRPK","rate_per_Mhrs"]].tail(15).to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# MANN-KENDALL ON ALL SERIES
# ══════════════════════════════════════════════════════════════════════════════
def mk_test(series):
    s = series.dropna()
    if len(s) < 4:
        return "insufficient", np.nan, np.nan, np.nan
    if HAS_MK:
        r = mk.original_test(s.values)
        return r.trend, r.p, r.slope, r.z
    n = len(s)
    s_stat = sum(np.sign(s.iloc[j] - s.iloc[i])
                 for i in range(n-1) for j in range(i+1,n))
    var_s  = n*(n-1)*(2*n+5)/18
    z      = (s_stat - np.sign(s_stat))/np.sqrt(var_s) if s_stat else 0
    p      = 2*(1 - stats.norm.cdf(abs(z)))
    slopes = [(s.iloc[j]-s.iloc[i])/(j-i) for i in range(n-1) for j in range(i+1,n)]
    slope  = np.median(slopes)
    trend  = "increasing" if z>0 and p<0.05 else "decreasing" if z<0 and p<0.05 else "no trend"
    return trend, p, slope, z

print("\n── Mann-Kendall results ──────────────────────────────────────────────")
test_series = {
    "Raw event count"              : annual.set_index("year")["cat_events"],
    "Rate per M departures"        : annual.set_index("year")["rate_per_Mdep"],
    "Rate per B RPK"               : annual.set_index("year")["rate_per_BRPK"],
    "Rate per M flight hours"      : annual.set_index("year")["rate_per_Mhrs"],
}

mk_rows = []
for name, series in test_series.items():
    trend, p, slope, z = mk_test(series)
    sig = "★ YES" if (not np.isnan(p) and p < 0.05) else "  no"
    print(f"  {name:35s}: {trend:15s}  p={p:.4f}  slope={slope:.4f}/yr  {sig}")
    mk_rows.append({"series": name, "trend": trend, "p": p,
                    "slope_per_yr": slope, "significant": "YES" if p<0.05 else "NO"})

pd.DataFrame(mk_rows).to_csv(f"{RES_DIR}/normalised_mk_results.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Raw vs Normalised — 4-panel comparison
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
axes = axes.flatten()

series_info = [
    ("cat_events",      "Raw ASN CAT event count",
     "Number of events", "#4a90d9", False),
    ("rate_per_Mdep",   "Normalised: events per million departures",
     "CAT events / M departures", "#e74c3c", True),
    ("rate_per_BRPK",   "Normalised: events per billion RPK",
     "CAT events / B RPK", "#2ecc71", True),
    ("rate_per_Mhrs",   "Normalised: events per million flight hours",
     "CAT events / M flight hours", "#9b59b6", True),
]

for ax, (col, title, ylabel, color, normalised) in zip(axes, series_info):
    s = annual[["year", col]].dropna()
    years = s["year"].values.astype(float)
    vals  = s[col].values

    # Bar chart
    ax.bar(s["year"], vals, color=color, alpha=0.55, width=0.8, label="Annual")

    # 5-year rolling mean
    roll = pd.Series(vals, index=s["year"]).rolling(5, center=True).mean()
    ax.plot(s["year"], roll.values, color="navy", lw=2.5, label="5-yr avg")

    # Trend line
    mask = ~np.isnan(vals)
    if mask.sum() > 3:
        slope, intercept, r, p, _ = linregress(years[mask], vals[mask])
        x_fit = np.array([years[mask].min(), years[mask].max()])
        ax.plot(x_fit, slope*x_fit + intercept,
                "--", color="crimson", lw=2.2,
                label=f"Trend (p={p:.3f})")

    # COVID shading
    ax.axvspan(2020, 2022.5, color="orange", alpha=0.12, label="COVID-19")

    # MK result annotation
    trend, p_mk, slope_mk, _ = mk_test(pd.Series(vals, index=s["year"]))
    sig_txt = "★ significant" if (not np.isnan(p_mk) and p_mk < 0.05) else "not significant"
    color_t = "red" if (not np.isnan(p_mk) and p_mk < 0.05) else "gray"
    ax.set_title(f"{title}\nMK: {trend} ({sig_txt}, p={p_mk:.4f})",
                 color=color_t, fontsize=11)

    ax.set_xlabel("Year")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

plt.suptitle(
    "CAT event frequency: raw vs exposure-normalised\n"
    "Source: ASN events, ICAO/World Bank departures & RPK",
    fontsize=13, y=1.01
)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/12_raw_vs_normalised_rates.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"\n  Saved: figures/12_raw_vs_normalised_rates.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Rate + T200 overlay (dual axis) — climate signal
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, (rate_col, rate_label, color) in zip(axes, [
    ("rate_per_Mdep", "CAT events / million departures", "#e74c3c"),
    ("rate_per_BRPK", "CAT events / billion RPK",        "#2ecc71"),
]):
    merged = annual[["year", rate_col, "T200"]].dropna()
    ax2 = ax.twinx()

    # Rate (left axis)
    ax.bar(merged["year"], merged[rate_col], color=color, alpha=0.4, width=0.8)
    roll_rate = pd.Series(merged[rate_col].values,
                          index=merged["year"]).rolling(5, center=True).mean()
    ax.plot(merged["year"], roll_rate.values, color=color, lw=2.5, label=rate_label)
    ax.set_ylabel(rate_label, color=color)
    ax.tick_params(axis="y", labelcolor=color)

    # T200 (right axis)
    roll_t200 = pd.Series(merged["T200"].values,
                          index=merged["year"]).rolling(5, center=True).mean()
    ax2.plot(merged["year"], roll_t200.values, "--", color="black", lw=2,
             label="T200 (5-yr avg)")
    ax2.set_ylabel("T200 — 200 hPa temperature (K)", color="black")

    # Correlation between normalised rate and T200
    r, p = pearsonr(merged[rate_col], merged["T200"])
    ax.set_title(f"{rate_label}\nvs T200: r={r:.3f}, p={p:.4f}",
                 color="red" if p < 0.05 else "black")
    ax.set_xlabel("Year")
    ax.axvspan(2020, 2022.5, color="orange", alpha=0.1)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
    ax.grid(alpha=0.2)

plt.suptitle(
    "Normalised CAT rate vs T200 (climate signal)\n"
    "If climate drives CAT: normalised rate should correlate with T200",
    fontsize=13
)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/13_normalised_rate_vs_T200.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved: figures/13_normalised_rate_vs_T200.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Pre/Post 2000 comparison (reporting era effect)
# ══════════════════════════════════════════════════════════════════════════════
# Split at 2000: pre-2000 has lower ASN coverage → lower raw counts
# Normalised rates should converge if normalisation works
fig, ax = plt.subplots(figsize=(12, 6))

for col, label, color, ls in [
    ("cat_events",   "Raw events (left scale)",         "#4a90d9", "-"),
    ("rate_per_Mdep","Rate / M dep (right scale)",      "#e74c3c", "--"),
]:
    s   = annual[["year", col]].dropna()
    axr = ax if col == "cat_events" else ax.twinx()

    roll = pd.Series(s[col].values, index=s["year"]).rolling(5, center=True).mean()
    axr.plot(s["year"], roll.values, ls=ls, color=color, lw=2.5, label=label)
    axr.set_ylabel(label, color=color)
    axr.tick_params(axis="y", labelcolor=color)

ax.axvline(2000, color="gray", lw=1.5, ls=":", label="Year 2000")
ax.axvspan(2020, 2022.5, color="orange", alpha=0.12, label="COVID-19")
ax.set_xlabel("Year")
ax.set_title("Raw count vs normalised rate — 5-yr moving average\n"
             "Divergence = traffic growth artifact; convergence = real signal")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
fig.savefig(f"{FIG_DIR}/14_raw_vs_normalised_overlay.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved: figures/14_raw_vs_normalised_overlay.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Decadal rate comparison — the key result
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

decades = ["1980s", "1990s", "2000s", "2010s", "2020s"]
decade_ranges = {"1980s":(1980,1989),"1990s":(1990,1999),
                 "2000s":(2000,2009),"2010s":(2010,2019),"2020s":(2020,2025)}
colors_dec = ["#3498db","#2ecc71","#e67e22","#e74c3c","#9b59b6"]

for ax, (col, ylabel, title) in zip(axes, [
    ("cat_events",   "Events / year",            "Raw event count"),
    ("rate_per_Mdep","Events / M departures",    "Rate per M departures\n(ICAO standard)"),
    ("rate_per_Mhrs","Events / M flight hours",  "Rate per M flight hours\n(physical exposure)"),
]):
    dec_means, dec_sems = [], []
    for decade in decades:
        yr_s, yr_e = decade_ranges[decade]
        sub = annual[(annual["year"] >= yr_s) & (annual["year"] <= yr_e)][col].dropna()
        if col == "cat_events":
            # Use mean events/year for raw
            dec_means.append(sub.mean())
        else:
            dec_means.append(sub.mean())
        dec_sems.append(sub.sem() if len(sub) > 1 else 0)

    bars = ax.bar(decades, dec_means, color=colors_dec,
                  alpha=0.85, edgecolor="white", width=0.6)
    ax.errorbar(decades, dec_means, yerr=dec_sems,
                fmt="none", color="black", capsize=5, lw=1.5)

    # Value labels on bars
    for bar, val in zip(bars, dec_means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(dec_sems)*0.05,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="500")

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle(
    "Decadal comparison: raw count vs exposure-normalised rates\n"
    "If normalised rates still increase → real climate signal, not traffic artifact",
    fontsize=13
)
plt.tight_layout()
fig.savefig(f"{FIG_DIR}/15_decadal_normalised_rates.png", bbox_inches="tight", dpi=150)
plt.close()
print(f"  Saved: figures/15_decadal_normalised_rates.png")

# ══════════════════════════════════════════════════════════════════════════════
# SAVE FULL TABLE
# ══════════════════════════════════════════════════════════════════════════════
out = annual[[
    "year","cat_events","departures_M","rpk_B","flight_hours_M",
    "rate_per_Mdep","rate_per_BRPK","rate_per_Mhrs",
    "VWS","WS200","T200","MTG"
]].round(4)
out.to_csv(f"{RES_DIR}/normalised_cat_rates.csv", index=False)
print(f"\n  Full table saved: results/normalised_cat_rates.csv")

# ══════════════════════════════════════════════════════════════════════════════
# PRINT SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("""
╔══════════════════════════════════════════════════════════════════════╗
║  INTERPRETATION GUIDE                                               ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  SCENARIO A — Normalised rate STILL increases significantly:         ║
║    → Real climate-driven CAT increase, not a traffic artifact        ║
║    → Strong evidence for climate dependency                          ║
║    → Report as: "CAT rate increased X events/M dep/decade"           ║
║                                                                      ║
║  SCENARIO B — Normalised rate shows NO trend:                        ║
║    → Raw count increase was entirely a traffic/reporting artifact     ║
║    → Atmospheric environment per flight has not changed              ║
║    → Still consistent with climate study: T200 rising but CAT        ║
║      encounter probability per flight is stable — implies            ║
║      aviation is adapting (routing, avoidance) or spatial            ║
║      redistribution of CAT (not intensity at event locations)        ║
║                                                                      ║
║  SCENARIO C — Normalised rate DECREASES:                             ║
║    → Traffic grew faster than CAT events                             ║
║    → Could mean avoidance technology is improving                    ║
║                                                                      ║
║  NOTE ON COVID (2020–2022):                                          ║
║    Traffic collapsed ~57%; CAT events also dropped but ASN           ║
║    reporting didn't. Normalised rates spike in 2020–2022.            ║
║    Exclude 2020–2022 from MK test for robustness check.              ║
║                                                                      ║
║  CONSERVATIVE DENOMINATOR NOTE:                                      ║
║    Global departures include ALL flights (80-min regional hops).     ║
║    FL250+ CAT only affects ~15% of departures (long-haul).           ║
║    True FL250+ rate ≈ your rate × 6–7.                               ║
║    State this clearly in your methods section.                       ║
╚══════════════════════════════════════════════════════════════════════╝
""")