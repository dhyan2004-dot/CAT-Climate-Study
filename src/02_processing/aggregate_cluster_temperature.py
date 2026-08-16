import xarray as xr
import pandas as pd
import glob

# =========================
# LOAD CLUSTER INFO
# =========================
df = pd.read_excel("cat_with_climate_metrics.xlsx")
df.columns = df.columns.str.lower().str.strip()

clusters = df["cluster_id"].values

# =========================
# LOAD ALL POINT FILES
# =========================
files = sorted(glob.glob("era5_temp_points/*.nc"))

ds = xr.open_mfdataset(files, combine="by_coords")

temp = ds  # already extracted points

# Convert to Celsius
temp = temp - 273.15

# Assign cluster labels
temp = temp.assign_coords(cluster=("points", clusters))

# Create monthly index
temp.coords["year_month"] = temp["time"].dt.to_period("M")

# =========================
# MONTHLY MEAN PER CLUSTER
# =========================
monthly_cluster_mean = (
    temp
    .groupby("year_month")
    .groupby("cluster")
    .mean(dim=["time", "points"])
)

# =========================
# SAVE OUTPUT
# =========================
df_out = monthly_cluster_mean.to_dataframe().reset_index()

df_out.to_csv("cluster_monthly_temperature_mean.csv", index=False)

print("✅ PROCESSING COMPLETE")