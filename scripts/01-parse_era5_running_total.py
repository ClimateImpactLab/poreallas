# Parses and harmonizes the newer batch of ERA5 data downloaded from CDS.
#
# This data is used for the "running totals" portion of mortality projections.
# This part script, in particular, has a difficult environment with dependencies that are usually difficult to install on a local environment.
# I usually run this script in a container, for consistency and ease.
#
# First, I ensure my .env file is updated. If I am storing output in cloud storage I'll activate my Application Default Credentials (ADC) with the appropriate permissions.
# Next, I can run a container with Docker. Assuming I'm at the root of the repository for example,:
#
# docker run -it --rm -v ".:/home/jovyan/poreallas" \
#   -v "$HOME/.config/gcloud/application_default_credentials.json:/tmp/adc.json:ro" \
#   -e "GOOGLE_APPLICATION_CREDENTIALS=/tmp/adc.json" \
#   pangeo/pangeo-notebook:2026.06.04 bash -c "cd /home/jovyan/poreallas && python scripts/01-parse_era5_running_total.py"
#
# This runs a pangeo-notebook container interactively. We're mounting the CWD as $HOME/poreallas within the container.
# Next, say because we're using Google Cloud credentials, we mount the default location of the ADC and set the GOOGLE_APPLICATION_CREDENTIALS to their path within the container.
# Finally, we run the bash in our container, cd'ing into the poreallas directory and running this script with the container's Python
# environment.

import datetime
import os
import uuid

import xarray as xr
import xesmf as xe  # type: ignore[ty:unresolved-import]
from dotenv import load_dotenv

load_dotenv()

ERA5_RAW_STEM = "./data/raw/26_era5_daily"
OUT_ZARR = os.environ["POREALLAS_PARSED_FORECAST_RT_URI"]  # Parsed Running ERA5
TARGET_REGRID_URI = "./data/raw/s51_hcm.nc"  # Any 1 degree ECMWF forecast data
UID = str(uuid.uuid4())
START_TIME = datetime.datetime.now(datetime.UTC).isoformat()


def open_regrid_target(uri: str) -> xr.Dataset:
    """Open/clean a dataset to use as a regridding target"""
    # Using the S51 seasonal monthly seasonal hindcast ensemble mean from copernicus as the target grid for our regrid...
    # Selecting so only have coords for latitude and longitude for regridding.
    target = xr.open_dataset(uri).isel(
        {"forecast_reference_time": 0, "forecastMonth": 0}, drop=True
    )
    return target


def avg_era5(base_file):
    """Open and clean daily mean surface air temperature"""
    # Daily average
    era5 = xr.open_dataset(f"{base_file}_mean.nc")
    # Rename the time dimension (CDS standard is "valid_time")
    era5 = era5.rename({"valid_time": "time"})
    return era5


def standardize_latlon(ds: xr.Dataset) -> xr.Dataset:
    """Harmonize latitude and longitude coordinates, returning a copy of the input dataset

    Input data with longitude from 0 to 360 is transformed to go from -180 to
    180 in ascending order. The "latitude" and "longitude" coordinates are renamed
    to "lat" and "lon", respectively.
    """
    _ds = ds.copy()

    _ds["longitude"] = (_ds["longitude"] + 180) % 360 - 180
    _ds = _ds.sortby("longitude")
    _ds = _ds.rename({"latitude": "lat", "longitude": "lon"})

    return _ds


regrid_target = open_regrid_target(TARGET_REGRID_URI)

era5 = avg_era5(ERA5_RAW_STEM)  # From 00_download_era5_running
era5 = era5.rename({"t2m": "tas"})

# Cannot have leap years in QDM bias adjustment so convert to a no-leapyear calendar.
era5 = era5.convert_calendar("noleap", dim="time")
# Regrid the era5 dataset to the target grid (ECMWF)
regridder = xe.Regridder(era5, regrid_target, method="bilinear", periodic=True)
era5_regrid = regridder(era5)
era5_regrid.attrs |= era5.attrs

# Transform lat/lon coords for later projection.
era5_regrid = standardize_latlon(era5_regrid)

# Metadata on units is required later in the workflow.
era5_regrid["tas"].attrs["units"] = "K"

# Add additional general metadata.
era5_regrid.attrs |= {
    "poreallas_created_at": START_TIME,
    "poreallas_uid": UID,
    "poreallas_description": "Parsed ERA5 climate fields",
}
era5_regrid["tas"].attrs |= {
    "poreallas_created_at": START_TIME,
    "poreallas_uid": UID,
    "poreallas_description": "Parsed ERA5 tas field",
}

# All of time needs to be in a single chunk for QDM bias adjustment.
# This generally gets you ~110 MiB chunks.
era5_regrid = era5_regrid.chunk({"time": -1, "lat": 30, "lon": 60})

era5_regrid.to_zarr(OUT_ZARR, consolidated=True)
print(f"Output written to {OUT_ZARR}")
