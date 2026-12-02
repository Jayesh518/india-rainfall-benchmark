"""Stage 53 (Phase 12, E7): frozen ClimaX embeddings and a raw-grid control, one vector set per issue day.

Model: ClimaX 5.625 degree encoder (Nguyen et al. 2023, MIT licence, `tungnd/climax` on Hugging Face),
used frozen. Note: ClimaX was pretrained on CMIP6 climate-model output, not on ERA5. Weights are loaded with
`weights_only=True` (tensors only). Input: ERA5 18 UTC analysis of the day before issue (inside the
09-21 UTC window, so the 21 UTC information cut-off holds), 48 channels in the checkpoint's order:
land-sea mask, orography, latitude, 2 m temperature, 10 m winds, and geopotential, u, v, temperature,
relative humidity, specific humidity at 50/250/500/600/700/850/925 hPa. Relative humidity is computed
from specific humidity and temperature (Bolton). Each channel is standardised with the mean and std
of 2001-2014 (no labels, no test years). Lead time input is 0.

Outputs per issue date: mean of the encoder tokens over the India box (token rows 8-11, columns 6-8,
i.e. 0-45 N, 67-101 E) and over the whole globe, each reduced by PCA (fit on 2001-2014 days only) to
16 components; and, as a control that uses the same gridded data without any pretrained model, a
16-component PCA of the raw standardised fields over the India box.
Output: data/interim/climax_embed.parquet (date, climax_india_0-15, climax_global_0-15, rawgrid_0-15)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr
from sklearn.decomposition import PCA

from indiarain.config import DATA_INTERIM
from indiarain.foundation.arch import ClimaX

CKPT = "C:/Users/jayes/climax_ckpt/5.625deg.ckpt"
LEVELS = [50, 250, 500, 600, 700, 850, 925]
ATMO = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "relative_humidity",
        "specific_humidity"]
VARS = (["land_sea_mask", "orography", "lattitude", "2m_temperature", "10m_u_component_of_wind",
         "10m_v_component_of_wind"] + [f"{n}_{lv}" for n in ATMO for lv in LEVELS])
NPC = 16


def build_channels(ds: xr.Dataset) -> np.ndarray:
    """(T, 48, 32 lat, 64 lon) in the checkpoint's channel order."""
    ds = ds.transpose("time", "level", "latitude", "longitude")
    t = ds["temperature"]
    p = ds["level"].astype(float)
    q = ds["specific_humidity"]
    e = q * p / (0.622 + 0.378 * q)  # hPa
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    rh = (100 * e / es).clip(0, 100)
    n_t = ds.sizes["time"]
    lat = np.broadcast_to(ds["latitude"].values[None, :, None], (n_t, 32, 64))
    land = np.broadcast_to(ds["land_sea_mask"].transpose("latitude", "longitude").values[None], (n_t, 32, 64))
    oro = np.broadcast_to(ds["geopotential_at_surface"].transpose("latitude", "longitude").values[None], (n_t, 32, 64))
    ch = [land, oro, lat, ds["2m_temperature"].transpose("time", "latitude", "longitude").values,
          ds["10m_u_component_of_wind"].transpose("time", "latitude", "longitude").values,
          ds["10m_v_component_of_wind"].transpose("time", "latitude", "longitude").values]
    fields = {"geopotential": ds["geopotential"], "u_component_of_wind": ds["u_component_of_wind"],
              "v_component_of_wind": ds["v_component_of_wind"], "temperature": t, "relative_humidity": rh,
              "specific_humidity": q}
    for name in ATMO:
        arr = fields[name].transpose("time", "level", "latitude", "longitude").sel(level=LEVELS).values
        ch += [arr[:, i] for i in range(len(LEVELS))]
    return np.stack(ch, axis=1).astype(np.float32)


def load_model() -> ClimaX:
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["state_dict"]
    ren = {"channel_embed": "var_embed", "channel_query": "var_query", "channel_agg": "var_agg"}
    new = {}
    for k, v in sd.items():
        k = k[4:]
        for a, b in ren.items():
            k = k.replace(a, b)
        new[k] = v
    m = ClimaX(VARS)
    m.load_state_dict(new)
    return m.eval()


def main() -> int:
    ds = xr.open_dataset(DATA_INTERIM / "era5_grid_18z.nc").load()
    x = build_channels(ds)
    dates = pd.to_datetime(ds["time"].values).normalize()
    train = np.asarray(dates <= pd.Timestamp("2014-12-01")) & np.asarray(dates >= pd.Timestamp("2001-01-01"))
    mu = x[train].mean((0, 2, 3), keepdims=True)
    sd = x[train].std((0, 2, 3), keepdims=True) + 1e-6
    xn = ((x - mu) / sd).astype(np.float32)
    model = load_model().to("cuda")
    lead = torch.zeros(8, device="cuda")
    ind, glob = [], []
    with torch.no_grad():
        for i in range(0, len(xn), 8):
            b = torch.tensor(xn[i:i + 8], device="cuda")
            tok = model.forward_encoder(b, lead[: len(b)], VARS).float()  # B, 512, 1024 (16 x 32 tokens)
            grid = tok.reshape(len(b), 16, 32, -1)
            ind.append(grid[:, 8:12, 6:9].mean((1, 2)).cpu().numpy())
            glob.append(tok.mean(1).cpu().numpy())
            if (i // 8) % 100 == 0:
                print(i, len(xn), flush=True)
    ind, glob = np.concatenate(ind), np.concatenate(glob)
    # raw-grid control: India box, 0-45 N and 67-101 E on the 5.625 degree grid
    lat_i = np.where((ds["latitude"].values >= 0) & (ds["latitude"].values <= 45))[0]
    lon_i = np.where((ds["longitude"].values >= 67) & (ds["longitude"].values <= 101))[0]
    raw = xn[:, 3:, :, :][:, :, lat_i][:, :, :, lon_i].reshape(len(xn), -1)
    out = pd.DataFrame({"date": dates})
    for name, arr in (("climax_india", ind), ("climax_global", glob), ("rawgrid", raw)):
        pca = PCA(NPC, random_state=0).fit(arr[train])
        z = pca.transform(arr)
        print(name, "explained variance", pca.explained_variance_ratio_.sum().round(3), flush=True)
        for j in range(NPC):
            out[f"{name}_{j}"] = z[:, j].astype(np.float32)
    out.to_parquet(DATA_INTERIM / "climax_embed.parquet", index=False)
    print("saved", out.shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
