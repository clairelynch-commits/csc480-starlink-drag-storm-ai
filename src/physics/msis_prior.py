"""NRLMSIS 2.0 prior along a sample's orbit (via pymsis 0.13.0).

The first-look helper `msis_orbit_mean` still uses pymsis's built-in indices
(centered 81-day F10.7). The cache path is forecast-valid:

- F10.7 and a *trailing* 81-day F10.7 average are frozen at t0 (no centered
  window, which would leak ~40 days of future flux).
- 3-hourly ap history is also frozen at t0 (storm-time mode).
- Altitude is taken from the file (metres already corrected in `build_index`);
  Kepler+J2 is used only for lat/lon and for the altitude *variation* around
  the file value. Placeholder lat/lon/alt fall back to the propagated state
  / `alt_from_sma_km`.

Run:
  python -m src.physics.msis_prior --time-batch 100
  python -m src.physics.msis_prior --full --workers 6
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean import clean_density
from src.data.storm_ai import DENS_COL, REPO, TARGET_ROWS, build_index, load_density

MU = 398600.4418
RE = 6378.137
J2 = 1.08263e-3
F_WGS84 = 1 / 298.257223563

# Cache / model options (override on the CLI or function call)
MSIS_VERSION = 2.0
F107A_DAYS = 81
F107A_TRAILING = True
GEOMAGNETIC_ACTIVITY = -1       # storm-time 3-hourly ap
STEP_S = 60
FREEZE_DRIVERS_AT_T0 = True
USE_FILE_ALTITUDE = True
WORKERS = 6
BATCH_SIZE = 200
SEED = 0
CACHE_DIR = REPO / "data" / "interim" / "msis_prior_shards"
CACHE_PATH = REPO / "data" / "interim" / "msis_prior.parquet"
TIMELINE_PATH = REPO / "data" / "interim" / "omni2_timeline.parquet"


def _gmst_rad(t: pd.DatetimeIndex) -> np.ndarray:
    jd = t.to_julian_date().to_numpy()
    d = jd - 2451545.0
    return np.deg2rad((280.46061837 + 360.98564736629 * d) % 360)


def propagate(state: pd.Series, times: pd.DatetimeIndex) -> pd.DataFrame:
    a, e = state["sma_km"], state["ecc"]
    i, raan0, w0, nu0 = np.deg2rad([state["inc_deg"], state["raan_deg"],
                                    state["argp_deg"], state["ta_deg"]])
    n = np.sqrt(MU / a**3)
    p = a * (1 - e**2)
    raan_dot = -1.5 * n * J2 * (RE / p) ** 2 * np.cos(i)
    w_dot = 0.75 * n * J2 * (RE / p) ** 2 * (5 * np.cos(i) ** 2 - 1)
    E0 = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu0 / 2), np.sqrt(1 + e) * np.cos(nu0 / 2))
    M0 = E0 - e * np.sin(E0)
    dt = (times - pd.Timestamp(state["t0"])).total_seconds().to_numpy()
    M = M0 + n * dt
    E = M.copy()
    for _ in range(10):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))
    raan, w = raan0 + raan_dot * dt, w0 + w_dot * dt
    u = w + nu
    x = r * (np.cos(raan) * np.cos(u) - np.sin(raan) * np.sin(u) * np.cos(i))
    y = r * (np.sin(raan) * np.cos(u) + np.cos(raan) * np.sin(u) * np.cos(i))
    z = r * np.sin(u) * np.sin(i)
    th = _gmst_rad(times)
    xe, ye = np.cos(th) * x + np.sin(th) * y, -np.sin(th) * x + np.cos(th) * y
    lat = np.arctan2(z, np.hypot(xe, ye))
    lon = np.rad2deg(np.arctan2(ye, xe))
    alt = r - RE * (1 - F_WGS84 * np.sin(lat) ** 2)
    return pd.DataFrame({"Timestamp": times, "lat": np.rad2deg(lat), "lon": lon, "alt_km": alt})


def file_alt_km(state: pd.Series) -> float:
    """File altitude in km (metres already fixed in build_index), else SMA-derived."""
    a = state.get("alt_km")
    if pd.notna(a) and 50 < float(a) < 2000:
        return float(a)
    return float(state["alt_from_sma_km"])


def _daily_f107(timeline: pd.DataFrame) -> pd.Series:
    d = timeline.dropna(subset=["f10.7_index"]).copy()
    d["day"] = d["Timestamp"].dt.normalize()
    return d.groupby("day")["f10.7_index"].first().sort_index()


def trailing_f107a(daily: pd.Series, t0: pd.Timestamp, days: int = F107A_DAYS) -> float:
    """Mean of `days` daily F10.7 values ending the day before t0 (no future)."""
    end = pd.Timestamp(t0).normalize() - pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=days - 1)
    w = daily.loc[(daily.index >= start) & (daily.index <= end)]
    return float(w.mean()) if len(w) else np.nan


def previous_day_f107(daily: pd.Series, t0: pd.Timestamp) -> float:
    """MSIS wants the previous day's F10.7; only uses values known before t0."""
    end = pd.Timestamp(t0).normalize() - pd.Timedelta(days=1)
    w = daily.loc[daily.index <= end]
    return float(w.iloc[-1]) if len(w) else np.nan


def _ap_3hr(timeline: pd.DataFrame) -> pd.Series:
    t = timeline.dropna(subset=["ap_index_nT"])[["Timestamp", "ap_index_nT"]].copy()
    t["block"] = t["Timestamp"].dt.floor("3h")
    return t.groupby("block")["ap_index_nT"].first().sort_index()


def aps_at_t0(ap3: pd.Series, t0: pd.Timestamp) -> np.ndarray:
    """7-element MSIS ap array using only 3-hourly blocks at or before t0."""
    t0 = pd.Timestamp(t0)
    avail = ap3.loc[ap3.index <= t0]
    if avail.empty:
        return np.full(7, np.nan)
    block = avail.index[-1]

    def at_offset(hours: int) -> float:
        t = block + pd.Timedelta(hours=hours)
        if t in avail.index:
            return float(avail.loc[t])
        earlier = avail.loc[avail.index <= t]
        return float(earlier.iloc[-1]) if len(earlier) else np.nan

    current = at_offset(0)
    # Daily Ap: mean of the 8 three-hourly values in the 24 h ending at this block
    hist24 = [at_offset(-3 * k) for k in range(8)]
    daily = float(np.nanmean(hist24))
    ap5 = float(np.nanmean([at_offset(-3 * k) for k in range(4, 12)]))   # 12–33 h prior
    ap6 = float(np.nanmean([at_offset(-3 * k) for k in range(12, 20)]))  # 36–57 h prior
    return np.array([daily, current, at_offset(-3), at_offset(-6), at_offset(-9), ap5, ap6], dtype=float)


def drivers_at_t0(timeline: pd.DataFrame, t0: pd.Timestamp,
                  daily: pd.Series | None = None, ap3: pd.Series | None = None) -> dict:
    daily = _daily_f107(timeline) if daily is None else daily
    ap3 = _ap_3hr(timeline) if ap3 is None else ap3
    return {
        "f107": previous_day_f107(daily, t0),
        "f107a": trailing_f107a(daily, t0),
        "aps": aps_at_t0(ap3, t0),
    }


def msis_orbit_mean(state: pd.Series, target_times: pd.Series, version: float = 2.0,
                    step_s: int = 60, **space_weather) -> np.ndarray:
    """NRLMSIS mass density along the orbit, averaged over one orbital period
    centred on each target timestamp (to match 'orbit mean density').

    Uses pymsis built-in indices unless space_weather supplies f107s/f107as/aps.
    Kept for the first-look notebook; the cache uses `msis_orbit_mean_forecast`.
    """
    import pymsis

    space_weather.setdefault("geomagnetic_activity", -1)
    period = 2 * np.pi * np.sqrt(state["sma_km"] ** 3 / MU)
    t_start = pd.Timestamp(target_times.min()) - pd.Timedelta(seconds=period)
    t_end = pd.Timestamp(target_times.max()) + pd.Timedelta(seconds=period)
    times = pd.date_range(t_start, t_end, freq=f"{step_s}s")
    trk = propagate(state, times)
    out = pymsis.calculate(trk["Timestamp"].to_numpy().astype("datetime64[s]"),
                           trk["lon"].to_numpy(), trk["lat"].to_numpy(), trk["alt_km"].to_numpy(),
                           version=version, **space_weather)
    rho = np.asarray(out[..., pymsis.Variable.MASS_DENSITY]).reshape(-1)
    s = pd.Series(rho, index=times)
    win = max(int(round(period / step_s)), 1)
    om = s.rolling(win, center=True, min_periods=win // 2).mean()
    return om.reindex(pd.DatetimeIndex(target_times), method="nearest").to_numpy()


def msis_orbit_mean_forecast(state: pd.Series, target_times: pd.Series,
                             f107: float, f107a: float, aps: np.ndarray,
                             version: float = MSIS_VERSION, step_s: int = STEP_S,
                             use_file_altitude: bool = USE_FILE_ALTITUDE) -> np.ndarray:
    """Orbit-mean NRLMSIS 2.0 density with forecast-valid drivers and file altitude."""
    import pymsis

    period = 2 * np.pi * np.sqrt(state["sma_km"] ** 3 / MU)
    t_start = pd.Timestamp(pd.Series(target_times).min()) - pd.Timedelta(seconds=period)
    t_end = pd.Timestamp(pd.Series(target_times).max()) + pd.Timedelta(seconds=period)
    times = pd.date_range(t_start, t_end, freq=f"{step_s}s")
    trk = propagate(state, times)
    if use_file_altitude:
        t0 = pd.Timestamp(state["t0"])
        i0 = int(np.argmin(np.abs((times - t0).total_seconds())))
        trk = trk.copy()
        trk["alt_km"] = file_alt_km(state) + (trk["alt_km"].to_numpy() - trk["alt_km"].iloc[i0])
    n = len(trk)
    ap = np.repeat(np.asarray(aps, dtype=float).reshape(1, 7), n, axis=0)
    out = pymsis.calculate(
        trk["Timestamp"].to_numpy().astype("datetime64[s]"),
        trk["lon"].to_numpy(), trk["lat"].to_numpy(), trk["alt_km"].to_numpy(),
        f107s=np.full(n, f107), f107as=np.full(n, f107a), aps=ap,
        version=version, geomagnetic_activity=GEOMAGNETIC_ACTIVITY,
    )
    rho = np.asarray(out[..., pymsis.Variable.MASS_DENSITY]).reshape(-1)
    s = pd.Series(rho, index=times)
    win = max(int(round(period / step_s)), 1)
    om = s.rolling(win, center=True, min_periods=max(win // 2, 1)).mean()
    return om.reindex(pd.DatetimeIndex(target_times), method="nearest").to_numpy()


def _done_ids(cache_dir: Path) -> set[int]:
    p = cache_dir / "done_ids.txt"
    if not p.exists():
        return set()
    return {int(x) for x in p.read_text().split() if x.strip()}


def _append_done_ids(cache_dir: Path, ids: list[int]) -> None:
    p = cache_dir / "done_ids.txt"
    with p.open("a") as f:
        for i in ids:
            f.write(f"{i}\n")


def _cache_one(payload: dict) -> dict | None:
    """Process one sample. Returns a dict of arrays, or None on failure."""
    try:
        dens = load_density(payload["density_path"], t0=payload["t0"])
        if dens.empty:
            return None
        dens, _ = clean_density(dens)
        state = pd.Series(payload["state"])
        rho_msis = msis_orbit_mean_forecast(
            state, dens["Timestamp"],
            f107=payload["f107"], f107a=payload["f107a"],
            aps=np.asarray(payload["aps"], dtype=float),
        )
        rho_obs = dens[DENS_COL].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.log(rho_obs) - np.log(rho_msis)
        return {
            "file_id": int(payload["file_id"]),
            "Timestamp": dens["Timestamp"].to_numpy(),
            "rho_obs": rho_obs,
            "rho_msis": rho_msis,
            "y_log_resid": y,
        }
    except Exception as e:  # noqa: BLE001 — keep the cache going; log the failure
        return {"file_id": int(payload["file_id"]), "error": f"{type(e).__name__}: {e}"}


def _state_dict(row: pd.Series) -> dict:
    keys = ["t0", "sma_km", "ecc", "inc_deg", "raan_deg", "argp_deg", "ta_deg",
            "lat_deg", "lon_deg", "alt_km", "alt_from_sma_km"]
    d = {k: (row[k] if k in row.index else np.nan) for k in keys}
    d["t0"] = pd.Timestamp(d["t0"])
    return d


def _prepare_payloads(idx: pd.DataFrame, timeline: pd.DataFrame) -> list[dict]:
    daily, ap3 = _daily_f107(timeline), _ap_3hr(timeline)
    out = []
    for _, row in idx.iterrows():
        drv = drivers_at_t0(timeline, row["t0"], daily=daily, ap3=ap3)
        out.append({
            "file_id": int(row["file_id"]),
            "t0": pd.Timestamp(row["t0"]),
            "density_path": row["density_path"],
            "state": _state_dict(row),
            "f107": drv["f107"],
            "f107a": drv["f107a"],
            "aps": drv["aps"].tolist(),
        })
    return out


def _shard_to_frame(parts: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    rows, errors = [], []
    for p in parts:
        if p is None:
            continue
        if "error" in p:
            errors.append(p)
            continue
        n = len(p["Timestamp"])
        rows.append(pd.DataFrame({
            "file_id": np.full(n, p["file_id"], dtype=np.int32),
            "Timestamp": pd.to_datetime(p["Timestamp"]),
            "rho_obs": p["rho_obs"],
            "rho_msis": p["rho_msis"],
            "y_log_resid": p["y_log_resid"],
        }))
    frame = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["file_id", "Timestamp", "rho_obs", "rho_msis", "y_log_resid"])
    return frame, errors


def cache_msis_priors(idx: pd.DataFrame | None = None, cache_dir: Path = CACHE_DIR,
                      out_path: Path = CACHE_PATH, workers: int = WORKERS,
                      batch_size: int = BATCH_SIZE, resume: bool = True,
                      limit: int | None = None, seed: int = SEED) -> Path:
    """Cache orbit-mean MSIS and log-residual targets. Resumable via shards + done_ids."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    timeline = pd.read_parquet(TIMELINE_PATH)
    if idx is None:
        idx = build_index()
    use = idx.loc[~idx["orphan_density"]].copy()
    if resume:
        done = _done_ids(cache_dir)
        use = use.loc[~use["file_id"].isin(done)]
    if limit is not None:
        use = use.sample(n=min(limit, len(use)), random_state=seed) if seed is not None else use.head(limit)
    use = use.reset_index(drop=True)
    print(f"MSIS cache: {len(use)} samples to run, workers={workers}, batch={batch_size}",
          flush=True)
    if len(use) == 0:
        print("nothing to do", flush=True)
        return Path(out_path)

    print("precomputing forecast-valid F10.7 / ap at each t0 ...", flush=True)
    payloads = _prepare_payloads(use, timeline)
    n_ok = n_err = 0
    t_all = time.perf_counter()
    for start in range(0, len(payloads), batch_size):
        batch = payloads[start:start + batch_size]
        t0b = time.perf_counter()
        parts = []
        if workers <= 1:
            for p in batch:
                parts.append(_cache_one(p))
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_cache_one, p) for p in batch]
                for f in as_completed(futs):
                    parts.append(f.result())
        frame, errors = _shard_to_frame(parts)
        shard_ids = sorted({int(x["file_id"]) for x in parts if x and "error" not in x})
        if len(frame):
            shard = cache_dir / f"shard_{shard_ids[0]:05d}_{shard_ids[-1]:05d}_{len(shard_ids)}.parquet"
            # unique name if a clash
            k = 1
            while shard.exists():
                shard = cache_dir / f"shard_{shard_ids[0]:05d}_{shard_ids[-1]:05d}_{len(shard_ids)}_{k}.parquet"
                k += 1
            frame.to_parquet(shard, index=False)
            _append_done_ids(cache_dir, shard_ids)
        if errors:
            err_path = cache_dir / "errors.jsonl"
            with err_path.open("a") as f:
                for e in errors:
                    f.write(json.dumps(e) + "\n")
        n_ok += len(shard_ids)
        n_err += len(errors)
        dt = time.perf_counter() - t0b
        print(f"  batch {start // batch_size + 1}: {len(shard_ids)} ok, {len(errors)} err "
              f"in {dt:.1f}s ({dt / max(len(batch), 1):.3f}s/sample)  "
              f"total {n_ok}/{len(payloads)}", flush=True)

    elapsed = time.perf_counter() - t_all
    print(f"cache loop done in {elapsed / 60:.2f} min  ok={n_ok} err={n_err}", flush=True)
    return assemble_cache(cache_dir, out_path)


def assemble_cache(cache_dir: Path = CACHE_DIR, out_path: Path = CACHE_PATH) -> Path:
    shards = sorted(Path(cache_dir).glob("shard_*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no shards in {cache_dir}")
    print(f"assembling {len(shards)} shards -> {out_path}", flush=True)
    frames = [pd.read_parquet(s) for s in shards]
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(["file_id", "Timestamp"], keep="last")
    out = out.sort_values(["file_id", "Timestamp"]).reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    n_id = out.file_id.nunique()
    print(f"wrote {out_path}  rows={len(out):,}  samples={n_id}  "
          f"mean rows/sample={len(out) / max(n_id, 1):.1f}", flush=True)
    return Path(out_path)


def time_batch(n: int = 100, workers: int = WORKERS, seed: int = SEED) -> dict:
    """Run n samples and estimate the full-cache runtime."""
    idx = build_index()
    use = idx.loc[~idx["orphan_density"]]
    n_full = len(use)
    sample = use.sample(n=min(n, n_full), random_state=seed)
    t0 = time.perf_counter()
    # write to a throwaway dir? use a temp shard dir so we don't pollute resume state
    tmp = REPO / "data" / "interim" / f"_msis_timing_{seed}"
    if tmp.exists():
        for p in tmp.glob("*"):
            p.unlink()
    tmp.mkdir(parents=True, exist_ok=True)
    cache_msis_priors(idx=sample, cache_dir=tmp, out_path=tmp / "timing.parquet",
                      workers=workers, batch_size=min(BATCH_SIZE, n), resume=False,
                      limit=None, seed=seed)
    elapsed = time.perf_counter() - t0
    per = elapsed / max(len(sample), 1)
    est = per * n_full / max(workers, 1) if workers > 1 else per * n_full
    # cache_msis_priors already used `workers`, so elapsed already includes parallelism
    est_full = elapsed / max(len(sample), 1) * n_full
    report = {
        "n_timed": int(len(sample)),
        "n_full": int(n_full),
        "workers": int(workers),
        "elapsed_s": elapsed,
        "sec_per_sample": per,
        "estimated_full_s": est_full,
        "estimated_full_min": est_full / 60,
        "estimated_full_h": est_full / 3600,
        "msis_version": MSIS_VERSION,
        "f107a_days": F107A_DAYS,
        "f107a_trailing": F107A_TRAILING,
        "target_rows": TARGET_ROWS,
    }
    print(json.dumps(report, indent=1), flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--time-batch", type=int, default=0,
                   help="time this many samples and estimate the full run")
    p.add_argument("--full", action="store_true", help="cache all usable samples (resumable)")
    p.add_argument("--assemble-only", action="store_true")
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)
    if args.time_batch:
        time_batch(n=args.time_batch, workers=args.workers, seed=args.seed)
    elif args.assemble_only:
        assemble_cache()
    elif args.full:
        cache_msis_priors(workers=args.workers, batch_size=args.batch_size,
                          resume=not args.no_resume, seed=args.seed)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
