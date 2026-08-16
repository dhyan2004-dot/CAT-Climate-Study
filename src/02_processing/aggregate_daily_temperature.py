import xarray as xr
import pandas as pd
import glob
import time

start = time.time()

# =========================
# LOAD ALL FILES (LAZY + PARALLEL)
# =========================
files = sorted(glob.glob("era5_temp_points/*.nc"))

ds = xr.open_mfdataset(
    files,
    combine="by_coords",
    parallel=True,
    chunks={"time": 200}   # tune if needed
)

# =========================
# FIX TIME
# =========================
if "valid_time" in ds:
    ds = ds.rename({"valid_time": "time"})

# =========================
# VARIABLE
# =========================
temp = ds  # already only temperature

# Convert to Celsius
temp = temp - 273.15

# =========================
# DAILY MEAN (VECTORIZED)
# =========================
daily_mean = temp.groupby("time.date").mean()

# =========================
# COMPUTE + SAVE
# =========================
print("⚡ Computing...")

df_out = daily_mean.to_dataframe().reset_index()
df_out.to_csv("daily_temperature.csv", index=False)

print("✅ Done")
print(f"⏱️ Total time: {(time.time()-start)/60:.2f} minutes")