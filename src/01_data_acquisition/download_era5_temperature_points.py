import pandas as pd
from collections import defaultdict
from ecmwf.datastores import Client
import xarray as xr
import numpy as np
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# =========================
# CONFIG
# =========================
MAX_WORKERS = 2   # 4–6 is safe (don't exceed 8)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("CAT_climate_metrics.csv")
df.columns = df.columns.str.lower().str.strip()

lats = df["latitude"].values
lons = (df["longitude"].values + 360) % 360

lat_min, lat_max = lats.min(), lats.max()
lon_min, lon_max = lons.min(), lons.max()

events = pd.read_excel("Date,lat,lon.xlsx")
events.columns = events.columns.str.lower().str.strip()
events["date"] = pd.to_datetime(events["date"], errors="coerce")
events = events[events["date"].dt.year >= 1979]

unique_dates = events["date"].dt.strftime("%Y-%m-%d").dropna().unique()

date_dict = defaultdict(lambda: defaultdict(list))
for d in unique_dates:
    y, m, d = d.split("-")
    date_dict[y][m].append(d)

# Flatten tasks
tasks = []
for year in date_dict:
    for month in date_dict[year]:
        tasks.append((year, month, sorted(set(date_dict[year][month]))))

os.makedirs("era5_temp_points", exist_ok=True)

# =========================
# WORKER FUNCTION
# =========================
def process_month(task):
    year, month, days = task
    start = time.time()

    client = Client()  # separate client per thread

    request = {
        "product_type": "reanalysis",
        "variable": ["temperature"],
        "pressure_level": ["200","250","300","350"],
        "year": year,
        "month": month,
        "day": days,
        "time": ["00:00","06:00","12:00","18:00"],
        "area": [lat_max, lon_min, lat_min, lon_max],
        "data_format": "netcdf"
    }

    try:
        file_path = client.retrieve(
            "reanalysis-era5-pressure-levels",
            request
        )

        # ---- Load safely ----
        with xr.open_dataset(file_path) as ds:
            ds.load()

            if "valid_time" in ds:
                ds = ds.rename({"valid_time": "time"})

            temp = ds["t"].sortby("latitude")

            lat_da = xr.DataArray(lats, dims="points")
            lon_da = xr.DataArray(lons, dims="points")

            temp_points = temp.sel(
                latitude=lat_da,
                longitude=lon_da,
                method="nearest"
            )

            if "number" in temp_points.dims:
                temp_points = temp_points.mean(dim="number")

            if "expver" in temp_points.dims:
                temp_points = temp_points.mean(dim="expver")

            out_file = f"era5_temp_points/temp_{year}_{month}.nc"
            temp_points.to_netcdf(out_file)

        os.remove(file_path)

        return f"✅ {year}-{month} ({time.time()-start:.2f}s)"

    except Exception as e:
        return f"❌ {year}-{month} FAILED: {e}"

# =========================
# PARALLEL EXECUTION
# =========================
start_total = time.time()

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = [executor.submit(process_month, t) for t in tasks]

    for f in as_completed(futures):
        print(f.result())

print("\n==============================")
print(f"⏱️ TOTAL TIME: {(time.time()-start_total)/60:.2f} minutes")
print("==============================")