import pandas as pd
from collections import defaultdict
from ecmwf.datastores import Client
import os

# =========================
# LOAD YOUR EVENTS
# =========================
events = pd.read_excel("Additional Dates.xlsx")

# Clean columns
events.columns = events.columns.str.strip().str.lower()
events['date'] = pd.to_datetime(
    events['date'],
    format='mixed',
    dayfirst=True,
    errors='coerce'
)

# Keep ERA5-valid years
events = events[events['date'].dt.year >= 1979]

# =========================
# EXTRACT UNIQUE DATES
# =========================
unique_dates = events['date'].dt.strftime('%Y-%m-%d').unique()

print("Total unique dates:", len(unique_dates))

# =========================
# GROUP BY YEAR & MONTH
# =========================
date_dict = defaultdict(lambda: defaultdict(list))

for d in unique_dates:
    year, month, day = d.split('-')
    date_dict[year][month].append(day)

# =========================
# SETUP CLIENT
# =========================
client = Client()

output_dir = "era5_data"
os.makedirs(output_dir, exist_ok=True)

# =========================
# DOWNLOAD LOOP
# =========================
for year in date_dict:
    for month in date_dict[year]:

        days = sorted(list(set(date_dict[year][month])))

        print(f"\nDownloading: {year}-{month}")
        print(f"Days: {days}")

        request = {
            "product_type": "reanalysis",
            "variable": [
                "u_component_of_wind",
                "v_component_of_wind",
                "temperature",
                "geopotential"
            ],
            "pressure_level": ["200","250","300"],
            "year": year,
            "month": month,
            "day": days,
            "time": ["00:00","06:00","12:00","18:00"],
            "data_format": "netcdf"
        }

        try:
            file_path = client.retrieve(
                "reanalysis-era5-pressure-levels",
                request
            )

            new_name = f"{output_dir}/era5_{year}_{month}.nc"
            os.rename(file_path, new_name)

            print(f"Saved: {new_name}")

        except Exception as e:
            print(f"Failed for {year}-{month}: {e}")
            continue

print("\nDownload complete.")