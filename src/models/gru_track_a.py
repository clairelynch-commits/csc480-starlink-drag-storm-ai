"""Track A GRU residual forecast with competition-legal inputs only.

The model predicts the 72 h / 432-step log-density residual
y = log(rho_obs) - log(rho_msis). Inference inputs match the official
bundle: the t0 initial state plus OMNI2 history at timestamps <= t0.
Observed density is the target, not an input. SDI is not used (Starlink
TLEs start in 2019 and would be missing for most of Track A; it remains
validation / future work). GOES X-ray is an allowed input but is not on
disk here and is not downloaded.

Architecture (kept small and stable):

* Encoder: a 1-layer GRU over a regularly sampled 14-day (336-hour)
  OMNI2 window that ends at the last hour <= t0. Fourteen days covers a
  typical CME/CIR storm and its pre-conditioning; the official 60-day
  history is longer than a small GRU needs on this hardware. A trailing
  81-day F10.7 mean (same forecast-valid rolling window as the MSIS
  prior and the LightGBM baseline) is included as a static feature so
  the 27-day solar rotation is not lost. AE is dropped (missing from
  2020 on), consistent with LightGBM.
* Static features: t0 orbit state (altitude, inclination, SMA, ecc,
  latitude, cyclic longitude) and calendar cycles of t0. Satellite
  identity is not used; it is not an official inference input.
* Decoder: a non-autoregressive GRU, initialized from the encoder state
  plus a projection of the static features, unrolled over the sample's
  actual target timestamps. Each step sees a horizon encoding and the
  frozen-at-t0 log(rho_msis) at that epoch (computable from the allowed
  initial state and OMNI2). This is more stable than teacher-forced
  y-autoregression, supports the few files with fewer than 432 points
  via a mask, and matches the official PS early-lead weighting as a
  per-step loss weight. A fixed 432-wide linear head would assume a
  shared time grid; cadences are 10 min but a few files are shorter.

Training uses a time-safe valid split of Track A train files only
(same 10% / seed rule as LightGBM). Early stopping is on validation
Propagation Score. Predictions are rho_hat = rho_msis * exp(y_hat).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data.splits import make_track_split
from src.data.storm_ai import REPO, build_index
from src.eval.official_metric import lead_time_weights, propagation_score
from src.eval.score_baselines import _score_subset, _storm_flags, _subset_frame
from src.models.lgbm_track_a import (
    ORBIT_COLS,
    add_calendar_features,
    rho_from_residual,
    _split_train_valid,
)

CACHE_PATH = REPO / "data" / "interim" / "msis_prior.parquet"
TIMELINE_PATH = REPO / "data" / "interim" / "omni2_timeline.parquet"
CONFIG_PATH = REPO / "configs" / "gru_track_a.json"
MODEL_PATH = REPO / "data" / "interim" / "gru_track_a.pt"
OUT_PATH = REPO / "results" / "baselines.csv"
NUMBERS_PATH = REPO / "reports" / "data_numbers.json"
MODEL_NAME = "gru_track_a"
MAX_HORIZONS = 432
Z_CLIP = 6.0  # |z| cap after standardization
DEFAULT_OMNI = [
    "Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s",
]
STATIC_COLS = [
    "alt_km", "inc_deg", "sma_km", "ecc", "lat_deg",
    "lon_sin", "lon_cos", "doy_sin", "doy_cos", "hour_sin", "hour_cos",
    "f10.7_trail81d",
]
# Stop a Mac run after a short smoke if a full early-stopping budget
# would clearly exceed this wall time (seconds).
FULL_TRAIN_BUDGET_S = 2 * 3600


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text())


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def trailing_f107(timeline: pd.DataFrame, hours: int = 1944) -> pd.DataFrame:
    """Forecast-valid trailing F10.7 mean on the hourly grid (t' <= t)."""
    t = timeline.sort_values("Timestamp").copy()
    t["Timestamp"] = pd.to_datetime(t["Timestamp"])
    if t["Timestamp"].duplicated().any():
        raise ValueError("OMNI2 timeline has duplicate hours")
    s = t.set_index("Timestamp")["f10.7_index"].ffill()
    roll = s.rolling(f"{int(hours)}h", min_periods=max(24, int(hours) // 4), closed="right").mean()
    return roll.reset_index(name="f10.7_trail81d")


def prepare_omni_grid(timeline: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Hourly OMNI2 array with past-only ffill. Leading NaNs stay NaN."""
    missing = [c for c in columns if c not in timeline.columns]
    if missing:
        raise KeyError(f"OMNI2 columns not in timeline: {missing}")
    t = timeline.sort_values("Timestamp").copy()
    t["Timestamp"] = pd.to_datetime(t["Timestamp"])
    if t["Timestamp"].duplicated().any():
        raise ValueError("OMNI2 timeline has duplicate hours")
    t = t.loc[t["Timestamp"].notna()].drop(columns=["AE_index_nT"], errors="ignore")
    t[columns] = t[columns].ffill()
    times = t["Timestamp"].to_numpy(dtype="datetime64[ns]")
    values = t[columns].to_numpy(dtype=np.float32)
    return times, values


def windows_at_t0(
    times: np.ndarray,
    values: np.ndarray,
    t0: np.ndarray,
    window_hours: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Left-padded OMNI windows ending at the last hour <= each t0.

    Returns (windows, valid_mask, last_hour). last_hour is NaT when no
    OMNI2 hour exists at or before t0. A future hour is a hard error.
    """
    t0 = np.asarray(t0, dtype="datetime64[ns]")
    # last index with times[i] <= t0
    end = np.searchsorted(times, t0, side="right") - 1
    n, width, channels = len(t0), int(window_hours), values.shape[1]
    windows = np.zeros((n, width, channels), dtype=np.float32)
    mask = np.zeros((n, width), dtype=np.float32)
    last_hour = np.empty(n, dtype="datetime64[ns]")
    last_hour[:] = np.datetime64("NaT", "ns")
    for i, e in enumerate(end):
        if e < 0:
            continue
        if times[e] > t0[i]:
            raise RuntimeError("forecast-validity violation: OMNI2 hour after t0")
        start = max(0, int(e) - width + 1)
        sl = int(e) - start + 1
        chunk = values[start:int(e) + 1]
        finite = np.isfinite(chunk).all(axis=1)
        windows[i, width - sl:, :] = np.where(np.isfinite(chunk), chunk, 0.0)
        mask[i, width - sl:] = finite.astype(np.float32)
        last_hour[i] = times[e]
    return windows, mask, last_hour


def _lookup_trail_f107(trail: pd.DataFrame, t0: pd.Series) -> np.ndarray:
    left = pd.DataFrame({"t0": pd.to_datetime(t0.to_numpy()), "_i": np.arange(len(t0))}).sort_values("t0")
    right = trail.sort_values("Timestamp")
    joined = pd.merge_asof(left, right, left_on="t0", right_on="Timestamp", direction="backward")
    if (joined["Timestamp"].notna() & (joined["Timestamp"] > joined["t0"])).any():
        raise RuntimeError("forecast-validity violation: F10.7 trail hour after t0")
    return joined.sort_values("_i")["f10.7_trail81d"].to_numpy(dtype=np.float32)


def build_static_features(meta: pd.DataFrame, trail: pd.DataFrame) -> pd.DataFrame:
    static = add_calendar_features(meta[["file_id", *ORBIT_COLS, "lon_deg"]].copy(), meta["t0"])
    static["f10.7_trail81d"] = _lookup_trail_f107(trail, meta["t0"])
    missing = [c for c in STATIC_COLS if c not in static.columns]
    if missing:
        raise KeyError(f"missing static columns: {missing}")
    return static[["file_id", *STATIC_COLS]]


def pack_horizons(cache: pd.DataFrame, meta: pd.DataFrame, max_len: int = MAX_HORIZONS) -> dict[str, np.ndarray]:
    """Pad each file's target sequence to max_len. Raises if any row is at or before t0."""
    t0_map = meta.set_index("file_id")["t0"]
    need = cache.loc[cache["file_id"].isin(t0_map.index),
                     ["file_id", "Timestamp", "rho_obs", "rho_msis", "y_log_resid"]].copy()
    need["t0"] = need["file_id"].map(t0_map)
    dt_h = (pd.to_datetime(need["Timestamp"]) - pd.to_datetime(need["t0"])).dt.total_seconds() / 3600.0
    if (dt_h.to_numpy() <= 0).any():
        raise RuntimeError(f"cache has {int((dt_h.to_numpy() <= 0).sum())} rows at or before t0")
    need["horizon_hours"] = dt_h.astype(np.float32)
    need["log_rho_msis"] = np.log(need["rho_msis"].to_numpy(dtype=float)).astype(np.float32)
    files = meta["file_id"].astype(int).to_numpy()
    n = len(files)
    horizon = np.zeros((n, max_len), dtype=np.float32)
    log_msis = np.zeros((n, max_len), dtype=np.float32)
    y = np.zeros((n, max_len), dtype=np.float32)
    rho_msis = np.zeros((n, max_len), dtype=np.float32)
    rho_obs = np.full((n, max_len), np.nan, dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=np.float32)
    weights = np.zeros((n, max_len), dtype=np.float32)
    # keep timestamps as int64 ns for scoring; 0 means pad
    ts_ns = np.zeros((n, max_len), dtype=np.int64)
    grouped = {int(fid): g.sort_values("Timestamp") for fid, g in need.groupby("file_id", sort=False)}
    for i, fid in enumerate(files):
        g = grouped.get(int(fid))
        if g is None or g.empty:
            continue
        if len(g) > max_len:
            raise RuntimeError(f"file_id {fid} has {len(g)} target rows > {max_len}")
        sl = len(g)
        horizon[i, :sl] = g["horizon_hours"].to_numpy(dtype=np.float32)
        log_msis[i, :sl] = g["log_rho_msis"].to_numpy(dtype=np.float32)
        y[i, :sl] = np.nan_to_num(g["y_log_resid"].to_numpy(dtype=np.float32), nan=0.0,
                                  posinf=0.0, neginf=0.0)
        rho_msis[i, :sl] = g["rho_msis"].to_numpy(dtype=np.float32)
        rho_obs[i, :sl] = g["rho_obs"].to_numpy(dtype=np.float32)
        ts_ns[i, :sl] = pd.to_datetime(g["Timestamp"]).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        finite = (np.isfinite(g["y_log_resid"].to_numpy(dtype=np.float32))
                  & np.isfinite(log_msis[i, :sl]) & np.isfinite(rho_msis[i, :sl]))
        mask[i, :sl] = finite.astype(np.float32)
        dt = (g["Timestamp"].to_numpy(dtype="datetime64[ns]") - g["Timestamp"].to_numpy(dtype="datetime64[ns]")[0])
        dt_s = dt.astype("timedelta64[s]").astype(np.float64)
        w = lead_time_weights(dt_s)
        weights[i, :sl] = np.where(finite, w, 0.0).astype(np.float32)
    return {
        "horizon_hours": horizon,
        "log_rho_msis": log_msis,
        "y": y,
        "rho_msis": rho_msis,
        "rho_obs": rho_obs,
        "mask": mask,
        "ps_weight": weights,
        "ts_ns": ts_ns,
        "file_id": files,
    }


@dataclass
class FeatureScaler:
    omni_mean: np.ndarray
    omni_std: np.ndarray
    static_mean: np.ndarray
    static_std: np.ndarray
    msis_mean: float
    msis_std: float

    def transform_omni(self, windows: np.ndarray, mask: np.ndarray) -> np.ndarray:
        z = (windows - self.omni_mean) / self.omni_std
        z = np.clip(z, -Z_CLIP, Z_CLIP)  # storm tails: bounded inputs, keeps GRU stable
        z = np.where(mask[..., None] > 0, z, 0.0)
        return z.astype(np.float32)

    def transform_static(self, static: np.ndarray) -> np.ndarray:
        z = np.clip((static - self.static_mean) / self.static_std, -Z_CLIP, Z_CLIP)
        return z.astype(np.float32)

    def transform_msis(self, log_msis: np.ndarray, mask: np.ndarray) -> np.ndarray:
        z = np.clip((log_msis - self.msis_mean) / self.msis_std, -Z_CLIP, Z_CLIP)
        return np.where(mask > 0, z, 0.0).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "omni_mean": self.omni_mean.tolist(),
            "omni_std": self.omni_std.tolist(),
            "static_mean": self.static_mean.tolist(),
            "static_std": self.static_std.tolist(),
            "msis_mean": float(self.msis_mean),
            "msis_std": float(self.msis_std),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureScaler":
        return cls(
            omni_mean=np.asarray(d["omni_mean"], dtype=np.float32),
            omni_std=np.asarray(d["omni_std"], dtype=np.float32),
            static_mean=np.asarray(d["static_mean"], dtype=np.float32),
            static_std=np.asarray(d["static_std"], dtype=np.float32),
            msis_mean=float(d["msis_mean"]),
            msis_std=float(d["msis_std"]),
        )


def fit_scaler(windows: np.ndarray, omni_mask: np.ndarray,
               static: np.ndarray, log_msis: np.ndarray, tgt_mask: np.ndarray) -> FeatureScaler:
    """Fit on the provided samples only (fit split, not valid or test)."""
    flat = windows[omni_mask > 0]
    if flat.size == 0:
        raise RuntimeError("no valid OMNI2 steps to fit the scaler")
    omni_mean = flat.mean(axis=0).astype(np.float32)
    omni_std = flat.std(axis=0).astype(np.float32)
    omni_std = np.where(omni_std < 1e-6, 1.0, omni_std).astype(np.float32)
    static_mean = np.nanmean(static, axis=0).astype(np.float32)
    static_std = np.nanstd(static, axis=0).astype(np.float32)
    static_std = np.where(static_std < 1e-6, 1.0, static_std).astype(np.float32)
    msis_vals = log_msis[tgt_mask > 0]
    if msis_vals.size == 0:
        raise RuntimeError("no valid MSIS values to fit the scaler")
    msis_std = float(msis_vals.std())
    if msis_std < 1e-6:
        msis_std = 1.0
    return FeatureScaler(
        omni_mean=omni_mean,
        omni_std=omni_std,
        static_mean=static_mean,
        static_std=static_std,
        msis_mean=float(msis_vals.mean()),
        msis_std=msis_std,
    )


def decoder_inputs(horizon_hours: np.ndarray, log_msis_z: np.ndarray) -> np.ndarray:
    """Horizon as a fraction of 72 h, 24 h cycles, and scaled log MSIS."""
    h = horizon_hours / 72.0
    ang = 2.0 * np.pi * horizon_hours / 24.0
    return np.stack([h, np.sin(ang), np.cos(ang), log_msis_z], axis=-1).astype(np.float32)


class SampleDataset(Dataset):
    def __init__(self, omni, omni_mask, static, dec_in, y, tgt_mask, ps_weight, file_id,
                 rho_msis, rho_obs, ts_ns):
        self.omni = torch.from_numpy(omni)
        self.omni_mask = torch.from_numpy(omni_mask)
        self.static = torch.from_numpy(static)
        self.dec_in = torch.from_numpy(dec_in)
        self.y = torch.from_numpy(y)
        self.tgt_mask = torch.from_numpy(tgt_mask)
        self.ps_weight = torch.from_numpy(ps_weight)
        self.file_id = torch.from_numpy(file_id.astype(np.int64))
        self.rho_msis = torch.from_numpy(rho_msis)
        self.rho_obs = torch.from_numpy(rho_obs)
        self.ts_ns = torch.from_numpy(ts_ns)

    def __len__(self) -> int:
        return int(self.omni.shape[0])

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "omni": self.omni[i],
            "omni_mask": self.omni_mask[i],
            "static": self.static[i],
            "dec_in": self.dec_in[i],
            "y": self.y[i],
            "tgt_mask": self.tgt_mask[i],
            "ps_weight": self.ps_weight[i],
            "file_id": self.file_id[i],
            "rho_msis": self.rho_msis[i],
            "rho_obs": self.rho_obs[i],
            "ts_ns": self.ts_ns[i],
        }


class ResidualGRU(nn.Module):
    """OMNI2 encoder GRU + non-autoregressive horizon decoder GRU."""

    def __init__(self, n_omni: int, n_static: int, n_dec: int,
                 encoder_hidden: int = 64, encoder_layers: int = 1,
                 decoder_hidden: int = 64, decoder_layers: int = 1,
                 static_hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.encoder = nn.GRU(
            input_size=n_omni + 1,  # channels + valid-hour mask
            hidden_size=encoder_hidden,
            num_layers=encoder_layers,
            batch_first=True,
            dropout=dropout if encoder_layers > 1 else 0.0,
        )
        self.static_mlp = nn.Sequential(
            nn.Linear(n_static, static_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(static_hidden, static_hidden),
            nn.ReLU(),
        )
        self.h0_proj = nn.Linear(encoder_hidden + static_hidden, decoder_hidden * decoder_layers)
        self.decoder = nn.GRU(
            input_size=n_dec,
            hidden_size=decoder_hidden,
            num_layers=decoder_layers,
            batch_first=True,
            dropout=dropout if decoder_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(decoder_hidden, 1),
        )
        self.decoder_layers = decoder_layers
        self.decoder_hidden = decoder_hidden

    def forward(self, omni, omni_mask, static, dec_in) -> torch.Tensor:
        # omni: (B, T, C), dec_in: (B, L, D)
        enc_in = torch.cat([omni, omni_mask.unsqueeze(-1)], dim=-1)
        _, h_enc = self.encoder(enc_in)  # (layers, B, H)
        s = self.static_mlp(static)
        h0 = torch.tanh(self.h0_proj(torch.cat([h_enc[-1], s], dim=-1)))
        h0 = h0.view(h0.size(0), self.decoder_layers, self.decoder_hidden).transpose(0, 1).contiguous()
        dec_out, _ = self.decoder(dec_in, h0)
        return self.head(dec_out).squeeze(-1)


def ps_weighted_mse(y_hat: torch.Tensor, y: torch.Tensor,
                    mask: torch.Tensor, weights: torch.Tensor,
                    use_ps_weights: bool = True) -> torch.Tensor:
    """PS-weighted MSE that is safe against non-finite targets.

    Non-finite y are replaced by y_hat.detach() *before* the square so neither
    the forward nor the backward pass touches NaN (torch.where after pow still
    back-propagates 0 * NaN = NaN into every parameter; this was the cause of
    the first failed run).
    """
    w = mask if not use_ps_weights else mask * weights
    valid = (w > 0) & torch.isfinite(y)
    w = torch.where(valid, w, torch.zeros_like(w))
    y_safe = torch.where(valid, y, y_hat.detach())
    err = (y_hat - y_safe).pow(2)
    return (err * w).sum() / w.sum().clamp_min(1e-8)


def _ids_to_indices(all_ids: np.ndarray, subset: list[int]) -> np.ndarray:
    pos = {int(i): k for k, i in enumerate(all_ids)}
    missing = [i for i in subset if int(i) not in pos]
    if missing:
        raise RuntimeError(f"{len(missing)} requested file_ids are not in the assembled arrays")
    return np.array([pos[int(i)] for i in subset], dtype=int)


def _slice_pack(pack: dict, ix: np.ndarray) -> dict:
    return {k: (v[ix] if isinstance(v, np.ndarray) and v.shape[0] == pack["file_id"].shape[0] else v)
            for k, v in pack.items()}


def build_pack(idx: pd.DataFrame, cache: pd.DataFrame, timeline: pd.DataFrame,
               file_ids: list[int], cfg: dict) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble unscaled windows, static features, and padded targets for file_ids."""
    ids = sorted(int(i) for i in file_ids)
    meta = (idx.loc[idx["file_id"].isin(ids) & ~idx["orphan_density"]]
            .sort_values("file_id").reset_index(drop=True))
    if len(meta) != len(ids):
        have = set(meta["file_id"].astype(int))
        raise RuntimeError(f"missing index rows for {len(set(ids) - have)} file_ids")
    omni_cols = list(cfg.get("omni_columns") or DEFAULT_OMNI)
    times, values = prepare_omni_grid(timeline, omni_cols)
    windows, omni_mask, last_hour = windows_at_t0(
        times, values, meta["t0"].to_numpy(), int(cfg["window_hours"]),
    )
    late = pd.notna(last_hour) & (last_hour > meta["t0"].to_numpy(dtype="datetime64[ns]"))
    if np.any(late):
        raise RuntimeError("forecast-validity violation after window assembly")
    trail = trailing_f107(timeline, hours=int(cfg.get("f107_trail_hours") or 1944))
    static = build_static_features(meta, trail)
    static_arr = static[STATIC_COLS].to_numpy(dtype=np.float32)
    if not np.isfinite(static_arr).all():
        # rare leading-NaN F10.7 trail; leave 0 and record
        static_arr = np.where(np.isfinite(static_arr), static_arr, 0.0).astype(np.float32)
    targets = pack_horizons(cache, meta)
    if not np.array_equal(targets["file_id"], meta["file_id"].astype(int).to_numpy()):
        raise RuntimeError("static / target file_id order mismatch")
    return targets, windows, omni_mask, static_arr


class _Subset:
    def __init__(self, pack, windows, omni_mask, static, scaler: FeatureScaler):
        log_z = scaler.transform_msis(pack["log_rho_msis"], pack["mask"])
        self.omni = scaler.transform_omni(windows, omni_mask)
        self.omni_mask = omni_mask.astype(np.float32)
        self.static = scaler.transform_static(static)
        self.dec_in = decoder_inputs(pack["horizon_hours"], log_z)
        self.y = pack["y"]
        self.tgt_mask = pack["mask"]
        self.ps_weight = pack["ps_weight"]
        self.file_id = pack["file_id"]
        self.rho_msis = pack["rho_msis"]
        self.rho_obs = pack["rho_obs"]
        self.ts_ns = pack["ts_ns"]

    def dataset(self) -> SampleDataset:
        return SampleDataset(
            self.omni, self.omni_mask, self.static, self.dec_in, self.y,
            self.tgt_mask, self.ps_weight, self.file_id, self.rho_msis,
            self.rho_obs, self.ts_ns,
        )


def _loader(ds: SampleDataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen,
                      drop_last=False, num_workers=0)


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        y_hat = model(
            batch["omni"].to(device),
            batch["omni_mask"].to(device),
            batch["static"].to(device),
            batch["dec_in"].to(device),
        ).cpu().numpy()
        mask = batch["tgt_mask"].numpy() > 0
        rho_msis = batch["rho_msis"].numpy()
        rho_obs = batch["rho_obs"].numpy()
        ts = batch["ts_ns"].numpy()
        fids = batch["file_id"].numpy()
        rho_pred = rho_from_residual(y_hat, rho_msis)
        for i in range(len(fids)):
            m = mask[i]
            if not m.any():
                continue
            rows.append(pd.DataFrame({
                "file_id": int(fids[i]),
                "Timestamp": pd.to_datetime(ts[i, m], unit="ns"),
                "rho_obs": rho_obs[i, m],
                "rho_msis": rho_msis[i, m],
                "rho_pred": rho_pred[i, m],
            }))
    if not rows:
        return pd.DataFrame(columns=["file_id", "Timestamp", "rho_obs", "rho_msis", "rho_pred"])
    return pd.concat(rows, ignore_index=True)


def _ps_from_pred(pred: pd.DataFrame) -> float:
    if pred.empty:
        return float("nan")
    return float(propagation_score(pred["rho_obs"], pred["rho_pred"], pred["rho_msis"],
                                   pred["Timestamp"], pred["file_id"]))


def train_loop(model: nn.Module, train_loader: DataLoader, valid_loader: DataLoader,
               cfg: dict, device: torch.device, model_path: Path,
               max_epochs: int | None = None, max_batches: int | None = None,
               stop_after: int | None = None) -> dict:
    use_w = bool(cfg.get("ps_weights", True))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                            weight_decay=float(cfg.get("weight_decay") or 0.0))
    patience = int(cfg.get("patience") or 6)
    grad_clip = float(cfg.get("grad_clip") or 0.0)
    epochs = int(max_epochs if max_epochs is not None else cfg["max_epochs"])
    best_ps, best_state, bad = -np.inf, None, 0
    history = []
    epoch1_s = None
    stopped_reason = "completed"

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        losses = []
        skipped = 0
        for b, batch in enumerate(train_loader, start=1):
            opt.zero_grad(set_to_none=True)
            y_hat = model(
                batch["omni"].to(device),
                batch["omni_mask"].to(device),
                batch["static"].to(device),
                batch["dec_in"].to(device),
            )
            loss = ps_weighted_mse(
                y_hat, batch["y"].to(device),
                batch["tgt_mask"].to(device), batch["ps_weight"].to(device),
                use_ps_weights=use_w,
            )
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss.backward()
            gnorm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip if grad_clip > 0 else 1e9)
            if not torch.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                skipped += 1
                continue
            opt.step()
            losses.append(float(loss.detach().cpu()))
            if max_batches is not None and b >= max_batches:
                break
        train_s = time.perf_counter() - t0
        val_t0 = time.perf_counter()
        pred = predict_loader(model, valid_loader, device)
        val_ps = _ps_from_pred(pred)
        val_s = time.perf_counter() - val_t0
        train_loss = float(np.mean(losses)) if losses else float("nan")
        if epoch == 1:
            epoch1_s = train_s + val_s
            print(f"  epoch 1 wall {epoch1_s:.1f}s (train {train_s:.1f}s, valid PS {val_s:.1f}s)",
                  flush=True)
        print(f"  epoch {epoch:02d}/{epochs}  train_loss={train_loss:.5f}  "
              f"valid_PS={val_ps:.6f}  skipped={skipped}  {train_s + val_s:.1f}s", flush=True)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_ps": val_ps,
                        "seconds": train_s + val_s})
        improved = np.isfinite(val_ps) and val_ps > best_ps + 1e-6
        if improved:
            best_ps = float(val_ps)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if stop_after is not None and epoch >= stop_after:
            stopped_reason = f"stopped after {stop_after} epoch(s) by request"
            break
        if bad >= patience:
            stopped_reason = f"early stop at epoch {epoch} (patience {patience})"
            break

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    return {
        "best_valid_ps": float(best_ps) if np.isfinite(best_ps) else None,
        "history": history,
        "epoch1_seconds": epoch1_s,
        "stopped_reason": stopped_reason,
        "state_dict": best_state,
        "epochs_run": len(history),
    }


def score_track_a(idx: pd.DataFrame, cache: pd.DataFrame, pred: pd.DataFrame,
                  timeline: pd.DataFrame, model_name: str = MODEL_NAME) -> pd.DataFrame:
    split = make_track_split(idx, "A", drop_same_day_swarm_a=False)
    test_ids = set(split["roles"]["test"])
    test = idx.loc[idx["file_id"].isin(test_ids) & ~idx["orphan_density"]].copy()
    test["storm_kp5"] = _storm_flags(test, timeline)
    scored = cache.loc[cache["file_id"].isin(test_ids)].merge(
        pred[["file_id", "Timestamp", "rho_pred"]],
        on=["file_id", "Timestamp"],
        how="left",
    )
    subsets = {
        "trackA_test": scored,
        "trackA_test_2024": _subset_frame(scored, set(test.loc[test["year"] == 2024, "file_id"])),
        "trackA_test_kp5": _subset_frame(scored, set(test.loc[test["storm_kp5"], "file_id"])),
    }
    rows = []
    for name, df in subsets.items():
        if df.empty:
            continue
        rows.append(_score_subset(name, model_name, df, df["rho_pred"].to_numpy()))
    return pd.DataFrame(rows)


def append_gru_scores(rows: pd.DataFrame, out_path: Path = OUT_PATH,
                      model_name: str = MODEL_NAME) -> pd.DataFrame:
    """Write GRU rows only; leave MSIS / persistence / LightGBM untouched."""
    out_path = Path(out_path)
    prev = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    if len(prev):
        prev = prev.loc[prev["model"] != model_name]
        out = pd.concat([prev, rows], ignore_index=True)
    else:
        out = rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"wrote {out_path}", flush=True)
    return out


def _update_numbers(info: dict, scores: pd.DataFrame, path: Path = NUMBERS_PATH) -> None:
    path = Path(path)
    N = json.loads(path.read_text()) if path.exists() else {}
    N["gru_track_a"] = info
    for _, r in scores.iterrows():
        N[f"gru_{r['subset']}_ps"] = float(r["propagation_score"])
        N[f"gru_{r['subset']}_n_points"] = int(r["n_points"])
        N[f"gru_{r['subset']}_n_samples"] = int(r["n_samples"])
        N[f"gru_{r['subset']}_rmse"] = float(r["rmse_pred"])
    path.write_text(json.dumps(N, indent=1, default=str) + "\n")
    print(f"updated {path}", flush=True)


def _make_model(cfg: dict) -> ResidualGRU:
    return ResidualGRU(
        n_omni=len(cfg.get("omni_columns") or DEFAULT_OMNI),
        n_static=len(STATIC_COLS),
        n_dec=4,
        encoder_hidden=int(cfg["encoder_hidden"]),
        encoder_layers=int(cfg.get("encoder_layers") or 1),
        decoder_hidden=int(cfg["decoder_hidden"]),
        decoder_layers=int(cfg.get("decoder_layers") or 1),
        static_hidden=int(cfg.get("static_hidden") or 32),
        dropout=float(cfg.get("dropout") or 0.0),
    )


def run(config_path: Path = CONFIG_PATH, cache_path: Path = CACHE_PATH,
        out_path: Path = OUT_PATH, model_path: Path = MODEL_PATH,
        skip_train: bool = False, device_name: str | None = None,
        max_epochs: int | None = None, max_batches: int | None = None,
        force_full: bool = False) -> pd.DataFrame:
    cfg = load_config(config_path)
    if cfg.get("use_rho_t0"):
        raise ValueError("use_rho_t0 must be false: observed density is not a legal inference input")
    set_seeds(int(cfg["seed"]))
    device = pick_device(device_name)
    print(f"device {device}  torch {torch.__version__}  seed {cfg['seed']}", flush=True)

    print("loading index, MSIS cache, OMNI2 timeline ...", flush=True)
    idx = build_index()
    cache = pd.read_parquet(cache_path)
    timeline = pd.read_parquet(TIMELINE_PATH)
    split = make_track_split(idx, cfg.get("track", "A"),
                             drop_same_day_swarm_a=bool(cfg.get("drop_same_day_swarm_a", False)))
    train_ids = split["roles"]["train"]
    test_ids = split["roles"]["test"]
    fit_ids, valid_ids = _split_train_valid(train_ids, float(cfg["valid_file_fraction"]), int(cfg["seed"]))
    if set(valid_ids) & set(test_ids) or set(fit_ids) & set(test_ids) or set(fit_ids) & set(valid_ids):
        raise RuntimeError("fit / valid / test file_id leakage")
    print(f"  Track {cfg.get('track', 'A')} train {len(train_ids)}  test {len(test_ids)}  "
          f"fit {len(fit_ids)}  valid {len(valid_ids)}", flush=True)

    needed = sorted(set(train_ids) | set(test_ids))
    pack, windows, omni_mask, static = build_pack(idx, cache, timeline, needed, cfg)
    all_ids = pack["file_id"]
    fit_ix = _ids_to_indices(all_ids, fit_ids)
    val_ix = _ids_to_indices(all_ids, valid_ids)
    test_ix = _ids_to_indices(all_ids, test_ids)
    # scaler on the fit split only so early-stopping data does not leak into features
    scaler = fit_scaler(windows[fit_ix], omni_mask[fit_ix], static[fit_ix],
                        pack["log_rho_msis"][fit_ix], pack["mask"][fit_ix])

    def _part(ix):
        return _Subset(_slice_pack(pack, ix), windows[ix], omni_mask[ix], static[ix], scaler)

    fit, valid, test = _part(fit_ix), _part(val_ix), _part(test_ix)
    bs = int(cfg["batch_size"])
    seed = int(cfg["seed"])
    train_loader = _loader(fit.dataset(), bs, shuffle=True, seed=seed)
    valid_loader = _loader(valid.dataset(), bs, shuffle=False, seed=seed)
    test_loader = _loader(test.dataset(), bs, shuffle=False, seed=seed)

    model = _make_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model parameters {n_params:,}", flush=True)

    smoke = False
    train_info = {}
    if skip_train:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        print(f"loaded {model_path} (skip-train)", flush=True)
        train_info = {k: ckpt.get(k) for k in ("best_valid_ps", "epoch1_seconds", "stopped_reason", "epochs_run")}
    else:
        # Time a short first epoch; if a full 40-epoch budget would exceed
        # two hours, stop after two working epochs unless --force-full.
        print("training GRU ...", flush=True)
        stop_after = None
        planned = int(max_epochs if max_epochs is not None else cfg["max_epochs"])
        # run epoch 1 inside train_loop; we may cut the budget after seeing the time
        # A dedicated timing pass would double the first epoch, so we instead
        # start the full loop and cap it if epoch 1 is too slow — handled below
        # by a two-stage loop.
        # Stage 1: one epoch to measure.
        stage = train_loop(model, train_loader, valid_loader, cfg, device, model_path,
                           max_epochs=1, max_batches=max_batches, stop_after=1)
        epoch1 = stage["epoch1_seconds"] or 0.0
        estimate = epoch1 * planned
        print(f"  estimated full {planned} epochs ≈ {estimate / 60.0:.1f} min "
              f"(budget {FULL_TRAIN_BUDGET_S / 60.0:.0f} min)", flush=True)
        remaining = planned - 1
        if (not force_full) and estimate > FULL_TRAIN_BUDGET_S and remaining > 1:
            remaining = 1  # one more epoch so the small run is more than a timing pass
            smoke = True
            print("  full training exceeds the Mac budget; running one more epoch "
                  "as a working small run, then writing a Slurm script for CRC", flush=True)
        if remaining > 0:
            more = train_loop(model, train_loader, valid_loader, cfg, device, model_path,
                              max_epochs=remaining, max_batches=max_batches)
            # keep the better of the two stages
            if (more["best_valid_ps"] or -np.inf) >= (stage["best_valid_ps"] or -np.inf):
                train_info = more
            else:
                model.load_state_dict(stage["state_dict"])
                train_info = stage
                train_info["history"] = stage["history"] + more["history"]
                train_info["epochs_run"] = len(train_info["history"])
                train_info["stopped_reason"] = more["stopped_reason"]
            train_info["epoch1_seconds"] = epoch1
        else:
            train_info = stage
        if smoke:
            train_info["stopped_reason"] = (
                f"small run after {train_info['epochs_run']} epoch(s): "
                f"estimated {estimate / 60.0:.1f} min exceeds the Mac budget"
            )
        payload = {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "scaler": scaler.to_dict(),
            "config": cfg,
            "static_cols": STATIC_COLS,
            "best_valid_ps": train_info.get("best_valid_ps"),
            "epoch1_seconds": train_info.get("epoch1_seconds"),
            "stopped_reason": train_info.get("stopped_reason"),
            "epochs_run": train_info.get("epochs_run"),
            "history": train_info.get("history"),
            "n_params": n_params,
            "device": str(device),
            "smoke": smoke,
        }
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, model_path)
        print(f"  wrote {model_path}  best valid PS {train_info.get('best_valid_ps')}", flush=True)

    print("scoring Track A test ...", flush=True)
    pred = predict_loader(model, test_loader, device)
    rows = score_track_a(idx, cache, pred, timeline, model_name=MODEL_NAME)
    # n_points sanity vs LightGBM / MSIS (expected 772739 / 198434 / 156429)
    for _, r in rows.iterrows():
        print(f"  {r['subset']} n_samples={r['n_samples']} n_points={r['n_points']} "
              f"PS={r['propagation_score']:.6f}", flush=True)
    out = append_gru_scores(rows, out_path=out_path)
    if not rows["propagation_score"].notna().any():
        print("skipping data_numbers update: no finite GRU PS", flush=True)
        return out
    info = {
        "architecture": (
            "GRU encoder on a 14-day hourly OMNI2 window ending at the last hour "
            "<= t0; non-autoregressive GRU decoder over the sample timestamps, "
            "conditioned on frozen log(rho_msis) and orbit/calendar static features. "
            "PS-weighted MSE. No observed density, no SDI, no GOES (not on disk)."
        ),
        "window_hours": int(cfg["window_hours"]),
        "seed": int(cfg["seed"]),
        "device": str(device),
        "n_params": n_params,
        "epochs_run": train_info.get("epochs_run"),
        "epoch1_seconds": train_info.get("epoch1_seconds"),
        "best_valid_ps": train_info.get("best_valid_ps"),
        "stopped_reason": train_info.get("stopped_reason"),
        "smoke": smoke,
        "goes_used": False,
        "goes_on_disk": False,
        "sdi_used": False,
        "use_rho_t0": False,
    }
    _update_numbers(info, rows)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    p.add_argument("--cache", type=Path, default=CACHE_PATH)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--model", type=Path, default=MODEL_PATH)
    p.add_argument("--device", type=str, default=None, help="cpu, mps, or cuda (default: auto)")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--max-batches", type=int, default=None,
                   help="Cap train batches per epoch (smoke / timing).")
    p.add_argument("--force-full", action="store_true",
                   help="Train the full epoch budget even if the Mac estimate exceeds 2 hours.")
    args = p.parse_args(argv)
    run(config_path=args.config, cache_path=args.cache, out_path=args.out,
        model_path=args.model, skip_train=args.skip_train, device_name=args.device,
        max_epochs=args.max_epochs, max_batches=args.max_batches, force_full=args.force_full)


if __name__ == "__main__":
    main()
