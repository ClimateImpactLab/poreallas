### Apply QDM Bias-Adjustment to Recent ERA5 Daily TAS (June-Present) within context of parsed ERA5 1981-1997

# Average ERA5 Daily TAS is produced from: 00_download_era5_running_total.py 01_parse_era5_running_total.ipynb


import datetime
import os
import uuid

import xarray as xr
from dotenv import load_dotenv
from xsdba.adjustment import QuantileDeltaMapping

load_dotenv()

# Running Total Months
PROJ_MONTH = 11
RT_MONTHS = [(5 + i) % 12 + 1 for i in range((PROJ_MONTH - 6) % 12)]

# When the running total begins.
# Should be at or before the initial year-month of the forecast.
RT_START = "2026-06"

print("OUTPUT PARAMETERS")
print("Running Total Months:", RT_MONTHS)

# Full parsed ERA5
ERA5_URI = os.environ["POREALLAS_PARSED_ERA5_URI"]
# Recent ERA5 2026
ERA5_SIM_URI = os.environ[
    "POREALLAS_PARSED_FORECAST_RT_URI"
]  # NEW Running Total Parsed "Forecast" URI
# Reference Set: GMFD
GMFD_URI = os.environ["POREALLAS_PARSED_GMFD_URI"]
OUT_ZARR = os.environ[
    "POREALLAS_TAS_FORECAST_RT_URI"
]  # NEW Running Total Adjusted "Forecast" URI

# Clean GMFD Record Years
HISTREF_START_YEAR = 1981
HISTREF_STOP_YEAR = 1997
# Inclusive 20-yr simulation period distribution(ERA5)
SIM_START_YEAR = 2007
SIM_STOP_YEAR = 2026
QDM_N_QUANTILES = 100
UID = str(uuid.uuid4())
START_TIME = datetime.datetime.now(datetime.UTC).isoformat()

gmfd = xr.open_dataset(
    GMFD_URI,
    engine="zarr",
    chunks={},
)

# Parsed Hist ERA5
era5_hist = xr.open_dataset(
    ERA5_URI,
    engine="zarr",
    chunks={},
)

# Running ERA5 (2026)
era5_sim = xr.open_dataset(
    ERA5_SIM_URI,
    engine="zarr",
    chunks={},
)
# Concatenate the ERA5 2026 data with the historical ERA5 data
era5_sim = xr.concat([era5_hist, era5_sim], dim="time")

ref = gmfd.sel(time=slice(str(HISTREF_START_YEAR), str(HISTREF_STOP_YEAR)))
hist = era5_hist.sel(time=slice(str(HISTREF_START_YEAR), str(HISTREF_STOP_YEAR)))
sim = era5_sim.sel(time=slice(str(SIM_START_YEAR), str(SIM_STOP_YEAR)))

# # "time" dim cannot be chunked for QDM.
ref = ref.chunk({"time": -1})
hist = hist.chunk({"time": -1})
sim = sim.chunk({"time": -1})

qdm = QuantileDeltaMapping.train(
    ref["tas"], hist["tas"], nquantiles=QDM_N_QUANTILES, kind="+", group="time.month"
)

sim_adj = qdm.adjust(sim["tas"]).rename("tas").to_dataset()

# Select window for running total analysis.
sim_adj = sim_adj.sel(time=slice(RT_START, None))

# Add additional general metadata.
sim_adj.attrs |= {
    "poreallas_created_at": START_TIME,
    "poreallas_uid": UID,
    "poreallas_description": "QDM bias-adjusted ERA5 (running 2026) climate fields",
}
sim_adj["tas"].attrs |= {
    "poreallas_created_at": START_TIME,
    "poreallas_uid": UID,
    "poreallas_description": "QDM bias-adjusted ERA5 (running 2026) tas field",
    "poreallas_adjustment_method": "QDM",
    "poreallas_histref_start_year": HISTREF_START_YEAR,
    "poreallas_histref_stop_year": HISTREF_STOP_YEAR,
    "poreallas_sim_start_year": SIM_START_YEAR,
    "poreallas_sim_stop_year": SIM_STOP_YEAR,
    "poreallas_qdm_nquantiles": QDM_N_QUANTILES,
    "poreallas_ref_uri": GMFD_URI,
    "poreallas_hist_uri": ERA5_URI,
    "poreallas_sim_uri": ERA5_SIM_URI,
}

sim_adj = sim_adj.chunk("auto").compute()

sim_adj.to_zarr(OUT_ZARR, consolidated=True)
print(f"Output written to {OUT_ZARR}")
