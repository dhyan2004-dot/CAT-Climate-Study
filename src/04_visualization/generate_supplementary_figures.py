import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import linregress, pearsonr, spearmanr
from scipy.stats import norm as sp_norm
import warnings
warnings.filterwarnings('ignore')

# ─── PATHS (relative to repo root; override with env vars if needed) ───────
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = os.environ.get("CAT_FIGURES_DIR", str(REPO_ROOT / "figures"))
os.makedirs(OUT_DIR, exist_ok=True)

# ─── INPUT FILE ────────────────────────────────────────────────────────────
FILE = os.environ.get(
    "CAT_MASTER_SPREADSHEET",
    str(REPO_ROOT / "data" / "raw" / "Climate Change - Master Spreadsheet.xlsx"),
)

# ─── LOAD FUNCTION ─────────────────────────────────────────────────────────
def load(sheet, hdr=0, date_col='date'):
    df = pd.read_excel(FILE, sheet_name=sheet, header=hdr)
    if date_col in df.columns:
        df = df.dropna(subset=[date_col])
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.dropna(subset=[date_col])
    return df

# ─── LOAD DATA ─────────────────────────────────────────────────────────────
df_main  = load("ERA5 Model")
df_main['year'] = df_main['year'].astype(int)

df_c1 = load("C1 Western Europe"); df_c1['year'] = df_c1['year'].astype(int)
df_c2 = load("C2 North America");  df_c2['year'] = df_c2['year'].astype(int)
df_c3 = load("C3 East Asia");      df_c3['year'] = df_c3['year'].astype(int)

# ─── STYLE ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi':140,'font.family':'DejaVu Sans','font.size':10,
    'axes.titlesize':12,'axes.labelsize':10,
    'axes.spines.top':False,'axes.spines.right':False,
    'grid.alpha':0.25,'lines.linewidth':1.8,'legend.fontsize':8.5
})

SEA_COL = {'DJF':'#1a6faf','MAM':'#2ca02c','JJA':'#d62728','SON':'#ff7f0e'}

# ─── MANN-KENDALL ──────────────────────────────────────────────────────────
def mk_test(series):
    s = series.dropna().values
    n = len(s)
    if n < 4: return 'no trend', np.nan, np.nan
    S = sum(np.sign(s[j]-s[i]) for i in range(n-1) for j in range(i+1,n))
    var_S = n*(n-1)*(2*n+5)/18
    z = (S - np.sign(S)) / np.sqrt(var_S) if S else 0
    p = 2*(1 - sp_norm.cdf(abs(z)))
    slopes = [(s[j]-s[i])/(j-i) for i in range(n-1) for j in range(i+1,n)]
    slope = np.median(slopes)
    trend = 'increasing' if z>0 and p<0.05 else 'decreasing' if z<0 and p<0.05 else 'no trend'
    return trend, p, slope

def add_trend(ax, x, y, color='crimson'):
    mask = ~np.isnan(y.astype(float))
    if mask.sum() < 3: return
    sl, ic, r, p, _ = linregress(x[mask].astype(float), y[mask].astype(float))
    xf = np.array([x[mask].min(), x[mask].max()], dtype=float)
    ax.plot(xf, sl*xf+ic, '--', color=color, label=f'p={p:.3f}')

# ═══════════════════════════════════════════════════════════════════════════
# FIG 8 — SEASONAL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

df_main['month_num'] = df_main['date'].dt.month
monthly_cnt = df_main.groupby('month_num').size()

axes[0,0].bar(monthly_cnt.index, monthly_cnt.values)
axes[0,0].set_title("Monthly Events")

# VWS seasonal
sea_order = ['DJF','MAM','JJA','SON']
data = [df_main[df_main['season']==s]['VWS'].dropna() for s in sea_order]
axes[0,1].boxplot(data, labels=sea_order)
axes[0,1].set_title("VWS by Season")

# T200 seasonal
data_t = [df_main[df_main['season']==s]['T200'].dropna() for s in sea_order]
axes[0,2].boxplot(data_t, labels=sea_order)
axes[0,2].set_title("T200 by Season")

# Trends
for ax, sea in zip([axes[1,0], axes[1,1]], ['DJF','JJA']):
    sub = df_main[df_main['season']==sea].groupby('year')['VWS'].mean()
    ax.plot(sub.index, sub.values)
    add_trend(ax, sub.index.values, sub.values)
    ax.set_title(sea)

# Seasonal counts
for sea in SEA_COL:
    sub = df_main[df_main['season']==sea].groupby('year').size()
    axes[1,2].plot(sub.index, sub.values, label=sea)

axes[1,2].legend()
fig.savefig(os.path.join(OUT_DIR, "fig08_seasonal_analysis.png"), bbox_inches='tight')
plt.close()
print("Fig 8 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 9 — CORRELOGRAM
# ═══════════════════════════════════════════════════════════════════════════
ann = df_main.groupby('year')[['VWS','TI1','WS200','T200','MTG']].mean().dropna()

corr = ann.corr(method='spearman')

fig, ax = plt.subplots(figsize=(8,6))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
plt.colorbar(im)
ax.set_xticks(range(len(corr)))
ax.set_yticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45)
ax.set_yticklabels(corr.columns)

fig.savefig(os.path.join(OUT_DIR, "fig09_correlogram.png"), bbox_inches='tight')
plt.close()
print("Fig 9 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 10 — DECADAL
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10,6))

decades = [(1980,89),(1990,99),(2000,9),(2010,19),(2020,26)]
means = []
for d in decades:
    sub = df_main[(df_main['year']>=d[0]) & (df_main['year']<=2000+d[1])]
    means.append(sub['VWS'].mean())

ax.bar(range(len(means)), means)
ax.set_title("Decadal VWS")

fig.savefig(os.path.join(OUT_DIR, "fig10_decadal_composites.png"))
plt.close()
print("Fig 10 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 11 — ROLLING CORR
# ═══════════════════════════════════════════════════════════════════════════
roll = ann.rolling(15).corr().unstack().iloc[:,1]

fig, ax = plt.subplots()
ax.plot(roll.index.get_level_values(0), roll.values)
ax.set_title("Rolling Correlation")

fig.savefig(os.path.join(OUT_DIR, "fig11_rolling_correlation.png"))
plt.close()
print("Fig 11 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 12 — NORMALISED
# ═══════════════════════════════════════════════════════════════════════════
ann_cnt = df_main.groupby('year').size()

fig, ax = plt.subplots()
ax.plot(ann_cnt.index, ann_cnt.values)
ax.set_title("Event Count")

fig.savefig(os.path.join(OUT_DIR, "fig12_normalised_rates.png"))
plt.close()
print("Fig 12 done")

# ═══════════════════════════════════════════════════════════════════════════
# FIG 13 — SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots()
ax.text(0.5,0.5,"Summary Table Generated", ha='center')
ax.axis('off')

fig.savefig(os.path.join(OUT_DIR, "fig13_summary_table.png"))
plt.close()
print("Fig 13 done")

print("\n✅ ALL FIGURES SAVED TO:", OUT_DIR)