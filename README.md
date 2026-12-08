# poreallas

[![Test Python Package](https://github.com/ClimateImpactLab/poreallas/actions/workflows/python-test.yaml/badge.svg)](https://github.com/ClimateImpactLab/poreallas/actions/workflows/python-test.yaml)
[![codecov](https://codecov.io/gh/ClimateImpactLab/poreallas/graph/badge.svg?token=3VL5VTWGNV)](https://codecov.io/gh/ClimateImpactLab/poreallas)

Mortality rate projection using seasonal forecast ensembles. Loosely based on Carleton et al 2022 (https://doi.org/10.3386/w27599).

## Running

Fork/clone this repository.

You will need to have [uv](https://docs.astral.sh/uv/) installed and configured on your system to replicate this environment for analysis and development.

### Configuration

Key configurations are set through environment variables or a `.env` file (see `example.env`).

The current configurations are:

| Environment Variable | Description |
| --- | --- |
| `POREALLAS_FORECAST_INITIAL_MONTH` | Month the ECMWF S51 forecast is initialized in. e.g., `12`.
| `POREALLAS_FORECAST_INITIAL_YEAR` | Year the ECMWF S51 forecast is initialized in. e.g., `2026`.
| `POREALLAS_TAS_FORECAST_URI` | URI to the parsed and bias-adjusted ECMWF S51 ensemble air temperature Zarr Store. |
| `POREALLAS_TAS_FORECAST_RT_URI` | URI to the parsed and bias-adjusted 2026 ERA5 Zarr Store used for the running total. |
| `POREALLAS_ERA5_URI` | URI to the Zarr Store of parsed and bias-adjusted daily ERA5 dataset used for historical climate and impacts analysis. |
| `POREALLAS_GAMMA_URI` | URI to the Zarr Store of "gamma" parameters used to calculate a mortality response function. |
| `POREALLAS_REGIONS_URI` | URI to the Zarr Store of region and grid weights or "segment weights" for regionalizing grids to polygons. |
| `POREALLAS_SOCIOECONOMICS_URI` | URI to Zarr Store of each region's GDP per capita (gdppc) and population. |
| `POREALLAS_EFFECTS_URI` | URI to write Zarr store of projected mortality effects. Will not write output if unset. |
| `POREALLAS_EFFECTS_RT_URI` | URI to write Zarr store of projected mortality effects for the ERA5 running total. |
| `POREALLAS_REGIONS_POLYGONS_URI` | URI to geoparquet file with polygons for each region. Used for mapping. |
| `POREALLAS_PARSED_GMFD_URI` | URI to the Zarr Store of parsed GMFD air temperature data. |
| `POREALLAS_PARSED_ERA5_URI` | URI to the Zarr Store of parsed daily ERA5 air temperature data. |
| `POREALLAS_PARSED_FORECAST_URI` | URI to the Zarr Store of parsed ECMWF S51 ensemble air temperature. |
| `POREALLAS_PARSED_FORECAST_RT_URI` | URI to the Zarr Store of parsed recent ERA5 used for the running total. |

These are used to define the input/output paths when running the steps in `scripts/` for downloads, parsing/cleaning, bias adjustment, and projecting.

Each of these variables can point to data in cloud storage (`gs://this-is-an-example-gcs-bucket/with-data.zarr`) or local storage (`.data/raw/example.zarr`).

### Projecting

Projections can be run using the non-interactive script in `scripts/`. You will need access to the parsed input data described above before running a projection.

Run the projection script with

```shell
uv run scripts/05-project_effects.py
```

from the root of this repository.


### Data and parsing

If you do not already have access to parsed input data you will need to download and clean input data, running the scripts in `./scripts/` in ordered sequence. This creates and populates input data in the `./data/` directory. Note this requires downloading and processing a significant amount of data. Some steps will require access to a daskhub cluster. This will be noted in script comments and documentation.

Data downloads and processing for the prototype were run in the last week of August, 2026, and the second week of September, 2026.

Data downloads from Copernicus CDS (https://cds.climate.copernicus.eu/) require an ECMWF account. You will need to configure `cdsapi` with you account credentials (see https://github.com/ecmwf/cdsapi).


## Support

This is open-source software made available under the terms of the Apache License 2.0.

This repository is available online at https://github.com/ClimateImpactLab/poreallas.

Please file issues in the project's [issue tracker](https://github.com/ClimateImpactLab/poreallas/issues).
