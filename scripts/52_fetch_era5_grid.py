"""Stage 52 (Phase 12): gridded ERA5 for the foundation-model probe, from WeatherBench2 (public Google Cloud).

Source: gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr
(ERA5 reanalysis regridded to 5.625 degrees, 6-hourly; ends 2023-01-10). Keeps the 18 UTC analysis for
every day 2000-12-01 to 2022-12-31 (an 18 UTC stamp is inside the 09-21 UTC assimilation window, so it
respects the 21 UTC information cut-off when used for the forecast issued the next day at 03 UTC)
and the variables ClimaX expects: 2 m temperature, 10 m winds, and geopotential, wind, temperature and
specific humidity at 50, 250, 500, 600, 700, 850, 925 hPa, plus land-sea mask and orography.
Output: data/interim/era5_grid_18z.nc
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xarray as xr

from indiarain.config import DATA_INTERIM

URL = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
SURF = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
ATMO = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity"]
LEVELS = [50, 250, 500, 600, 700, 850, 925]


def main() -> int:
    ds = xr.open_zarr(URL, storage_options={"token": "anon"})
    t = pd.date_range("2000-12-01 18:00", "2022-12-31 18:00", freq="D")
    sub = ds[SURF + ATMO].sel(time=t, level=LEVELS)
    print(sub.sizes, flush=True)
    sub = sub.load()
    static = ds[["land_sea_mask", "geopotential_at_surface"]].load()
    for v in static.data_vars:
        sub[v] = static[v]
    out = DATA_INTERIM / "era5_grid_18z.nc"
    sub.astype(np.float32).to_netcdf(out)
    print("saved", out, out.stat().st_size / 1e6, "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
