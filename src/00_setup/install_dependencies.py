import subprocess
import sys

packages = [
    "pandas",
    "numpy",
    "xarray",
    "netCDF4",
    "openpyxl",
    "matplotlib",
    "scipy",
    "ecmwf-datastores-client"
]

for pkg in packages:
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

print("All packages installed successfully.")