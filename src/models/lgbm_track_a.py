"""Track A LightGBM residual baseline (horizon as a feature).

Forecast-valid features at t0 only:

* trailing OMNI2 drivers (AE dropped: it is missing from 2020 on). Kp in the
  timeline is already in 0-9 units (Kp/10). Remaining driver NaNs (F10.7, Bz,
  Vsw) are filled with a past-only ffill; no bfill or interpolation, which
  would leak later hours into earlier bins.
* t0 orbit state from the index (altitude, inclination, SMA, eccentricity,
  latitude, cyclic longitude).
* calendar cycles of t0 (doy, UTC hour).
* the frozen-at-t0 MSIS prior at the prediction epoch, as log(rho_msis).
  MSIS is not a provided file, but it is computable from the allowed
  initial state and OMNI2 drivers (same rule as the official PersistenceMSIS
  baseline).

Observed density is the 72 h *target*, not a competition inference input
(docs/dataset.md, docs/submission.md: initial_states + 60 d OMNI2 + 60 d
GOES only). `use_rho_t0` is therefore False by default, so train and test
see the same features. If enabled, both sides use only timestamp <= t0
(no post-t0 fallback); that is still not a legal official-inference input.

Training rows can be weighted with the official PS early-lead exponential
schedule (weight 1 at the sample's first target, epsilon at the last).
After training, a residual-decay blend ŷ(h) * α(h) shrinks the residual
toward 0 (MSIS) at later leads; α_end is chosen on the train-only valid
split by Propagation Score. Predictions are rho_hat = rho_msis * exp(ŷ).
SDI is not used: Starlink TLEs start in 2019 and would be missing for
most of Track A.

Published BiMA numbers in docs/results.md are a normalized composite
(M_norm = 1.000), a ~44% error reduction, ~67.7% RMSE reduction vs MSIS,
and a minimum private-set score around 0.44. Those are not a raw
Propagation Score and are not treated as one here.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.clean import clean_density
from src.data.splits import make_track_split
from src.data.storm_ai import DENS_COL, REPO, build_index, load_density
from src.eval.score_baselines import _score_subset, _storm_flags, _subset_frame

CACHE_PATH = REPO / "data" / "interim" / "msis_prior.parquet"
TIMELINE_PATH = REPO / "data" / "interim" / "omni2_timeline.parquet"
T0_DENS_PATH = REPO / "data" / "interim" / "t0_density.parquet"
CONFIG_PATH = REPO / "configs" / "lgbm_track_a.json"
MODEL_PATH = REPO / "data" / "interim" / "lgbm_track_a.txt"
OUT_PATH = REPO / "results" / "baselines.csv"
MODEL_NAME = "lgbm_track_a"

ORBIT_COLS = ["alt_km", "inc_deg", "sma_km", "ecc", "lat_deg"]
DEFAULT_OMNI = [
    "Kp", "ap_index_nT", "Dst_index_nT", "f10.7_index", "BZ_nT_GSM", "SW_Plasma_Speed_km_s",
]


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text())


def build_omni_feature_frame(
    timeline: pd.DataFrame,
    omni_columns: list[str] | None = None,
    lags_hours: list[int] | None = None,
    roll_windows_hours: list[int] | None = None,
    roll_stats: list[str] | None = None,
    f107_trail_hours: int = 1944,
) -> pd.DataFrame:
    """Trailing OMNI2 features on the hourly grid. Every column at time t uses t' <= t."""
    omni_columns = list(omni_columns or DEFAULT_OMNI)
    lags_hours = list(lags_hours or [1, 3, 6, 12, 24, 48, 72])
    roll_windows_hours = list(roll_windows_hours or [24, 72, 648])
    roll_stats = list(roll_stats or ["mean", "max", "std"])
    t = timeline.sort_values("Timestamp").copy()
    if t["Timestamp"].duplicated().any():
        raise ValueError("OMNI2 timeline has duplicate hours")
    t = t.drop(columns=["AE_index_nT"], errors="ignore")
    missing = [c for c in omni_columns if c not in t.columns]
    if missing:
        raise KeyError(f"OMNI2 columns not in timeline: {missing}")
    t = t.set_index("Timestamp")
    # Past-only fill of remaining driver NaNs (fill values were already mapped to NaN).
    t[omni_columns] = t[omni_columns].ffill()
    out = t[omni_columns].copy()
    for col in omni_columns:
        for lag in lags_hours:
            if lag <= 0:
                continue
            out[f"{col}_lag{lag}h"] = t[col].shift(int(lag))
        for win in roll_windows_hours:
            # time-based window (t-win, t], closed on the right: no future hours
            r = t[col].rolling(f"{int(win)}h", min_periods=max(3, int(win) // 4), closed="right")
            for stat in roll_stats:
                out[f"{col}_{stat}{int(win)}h"] = getattr(r, stat)()
    if f107_trail_hours and "f10.7_index" in t.columns:
        r = t["f10.7_index"].rolling(
            f"{int(f107_trail_hours)}h",
            min_periods=max(24, int(f107_trail_hours) // 4),
            closed="right",
        )
        out["f10.7_trail81d"] = r.mean()
    return out.reset_index()


def lookup_omni_at_t0(omni_feat: pd.DataFrame, t0: pd.Series) -> pd.DataFrame:
    """Last OMNI2 feature row at or before each t0 (merge_asof backward)."""
    left = pd.DataFrame({"t0": pd.to_datetime(t0.to_numpy())})
    left["_i"] = np.arange(len(left))
    left = left.sort_values("t0")
    right = omni_feat.sort_values("Timestamp")
    joined = pd.merge_asof(left, right, left_on="t0", right_on="Timestamp", direction="backward")
    if (joined["Timestamp"] > joined["t0"]).any():
        raise RuntimeError("forecast-validity violation: OMNI2 hour after t0")
    return joined.sort_values("_i").drop(columns=["_i", "t0", "Timestamp"]).reset_index(drop=True)


def add_calendar_features(frame: pd.DataFrame, t0: pd.Series) -> pd.DataFrame:
    ts = pd.to_datetime(t0)
    doy = ts.dt.day_of_year.to_numpy(dtype=float)
    hour = ts.dt.hour.to_numpy(dtype=float) + ts.dt.minute.to_numpy(dtype=float) / 60.0
    lon = frame["lon_deg"].to_numpy(dtype=float) if "lon_deg" in frame.columns else None
    out = frame.copy()
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    if lon is not None:
        out["lon_sin"] = np.sin(np.deg2rad(lon))
        out["lon_cos"] = np.cos(np.deg2rad(lon))
        out = out.drop(columns=["lon_deg"])
    return out


def _one_t0_density(row: pd.Series) -> float:
    raw = load_density(row, trim=False)
    raw, _ = clean_density(raw)
    t0 = pd.Timestamp(row["t0"])
    v = raw.loc[raw["Timestamp"] <= t0, DENS_COL].dropna()
    return float(v.iloc[-1]) if len(v) else np.nan


def build_t0_density(idx: pd.DataFrame, path: Path = T0_DENS_PATH, workers: int = 6) -> pd.Series:
    """Last cleaned density at t <= t0, cached by file_id (forecast-valid)."""
    path = Path(path)
    need = idx.loc[~idx["orphan_density"], ["file_id", "t0", "density_path"]].copy()
    have = pd.DataFrame(columns=["file_id", "rho_t0"])
    if path.exists():
        have = pd.read_parquet(path)
    have_ids = set(have["file_id"].astype(int)) if len(have) else set()
    missing = need.loc[~need["file_id"].astype(int).isin(have_ids)]
    if len(missing):
        print(f"extracting t0 density for {len(missing)} samples ...", flush=True)
        rows = [r for _, r in missing.iterrows()]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            vals = list(ex.map(_one_t0_density, rows))
        add = pd.DataFrame({"file_id": missing["file_id"].astype(int).to_numpy(), "rho_t0": vals})
        have = pd.concat([have, add], ignore_index=True) if len(have) else add
        path.parent.mkdir(parents=True, exist_ok=True)
        have.to_parquet(path, index=False)
        print(f"  wrote {path} ({len(have)} ids, finite {np.isfinite(have['rho_t0']).sum()})", flush=True)
    return have.drop_duplicates("file_id").set_index("file_id")["rho_t0"]


def assemble_frame(
    idx: pd.DataFrame,
    cache: pd.DataFrame,
    omni_feat: pd.DataFrame,
    file_ids: list[int],
    rho_t0: pd.Series | None = None,
    use_rho_t0: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Long (sample x horizon) frame for the given file_ids.

    When use_rho_t0 is False (the default, and the competition-legal
    setting), train and test get identical feature columns with no
    observed-density input. When True, both sides use the same
    timestamp <= t0 rule; missing values stay NaN (no post-t0 fallback).
    """
    ids = set(int(i) for i in file_ids)
    meta = idx.loc[idx["file_id"].isin(ids) & ~idx["orphan_density"]].copy()
    meta = meta.sort_values("file_id").reset_index(drop=True)
    omni_at = lookup_omni_at_t0(omni_feat, meta["t0"])
    static = pd.concat([meta[["file_id", "satellite", *ORBIT_COLS, "lon_deg"]].reset_index(drop=True), omni_at], axis=1)
    static = add_calendar_features(static, meta["t0"])
    static["satellite"] = static["satellite"].astype("category")

    long = cache.loc[cache["file_id"].isin(ids),
                     ["file_id", "Timestamp", "rho_obs", "rho_msis", "y_log_resid"]].copy()
    t0_map = meta.set_index("file_id")["t0"]
    long["t0"] = long["file_id"].map(t0_map)
    # horizon in hours; targets are t0 < t <= t0+72 h by construction of the cache
    dt_h = (pd.to_datetime(long["Timestamp"]) - pd.to_datetime(long["t0"])).dt.total_seconds() / 3600.0
    if (dt_h.to_numpy() <= 0).any():
        bad = int((dt_h.to_numpy() <= 0).sum())
        raise RuntimeError(f"cache has {bad} rows at or before t0")
    long["horizon_hours"] = dt_h
    long["log_rho_msis"] = np.log(long["rho_msis"].to_numpy(dtype=float))
    long = long.merge(static, on="file_id", how="left")
    if use_rho_t0:
        if rho_t0 is None:
            raise ValueError("use_rho_t0=True requires a rho_t0 series (timestamp <= t0 only)")
        rho_map = rho_t0.copy()
        rho_map.index = rho_map.index.astype(int)
        long["log_rho_t0"] = np.log(long["file_id"].astype(int).map(rho_map).to_numpy(dtype=float))
        long["persist_log_resid"] = long["log_rho_t0"] - long["log_rho_msis"]

    drop = {"Timestamp", "t0", "rho_obs", "rho_msis", "rho_t0", "y_log_resid", "file_id"}
    features = [c for c in long.columns if c not in drop]
    return long, features


def _seed_params(cfg: dict) -> dict:
    seed = int(cfg["seed"])
    params = dict(cfg["lgbm"])
    params.update({
        "seed": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
        "data_random_seed": seed,
        "num_threads": int(cfg.get("num_threads", 6)),
    })
    return params


def _split_train_valid(train_ids: list[int], fraction: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(int(i) for i in train_ids))
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * fraction)))
    valid_ids = sorted(int(i) for i in ids[:n_val])
    fit_ids = sorted(int(i) for i in ids[n_val:])
    return fit_ids, valid_ids


def rho_from_residual(y_hat: np.ndarray, rho_msis: np.ndarray) -> np.ndarray:
    """rho_hat = rho_msis * exp(y_hat); y is log(rho_obs) - log(rho_msis)."""
    return np.asarray(rho_msis, dtype=float) * np.exp(np.asarray(y_hat, dtype=float))


def ps_row_weights(file_ids, timestamps, epsilon: float = 1e-5) -> np.ndarray:
    """Per-row official PS early-lead weights (1 at each sample's first target)."""
    from src.eval.official_metric import lead_time_weights
    df = pd.DataFrame({
        "file_id": np.asarray(file_ids),
        "ts": pd.to_datetime(timestamps),
    }).reset_index(drop=True)
    w = np.ones(len(df), dtype=float)
    for _, g in df.groupby("file_id", sort=False):
        order = g.sort_values("ts")
        dt = (order["ts"] - order["ts"].iloc[0]).dt.total_seconds().to_numpy()
        w[order.index.to_numpy()] = lead_time_weights(dt, epsilon=epsilon)
    return w


def apply_decay_blend(y_hat, timestamps, file_ids, alpha_end: float) -> np.ndarray:
    """Shrink residual toward 0 (MSIS) at later leads: ŷ_blend = ŷ * α(h).

    α is the official early-lead schedule ending at `alpha_end` (1 means
    no blend; 1e-5 matches the PS weight at the last lead).
    """
    y_hat = np.asarray(y_hat, dtype=float)
    if alpha_end >= 1.0:
        return y_hat.copy()
    from src.eval.official_metric import lead_time_weights
    df = pd.DataFrame({
        "file_id": np.asarray(file_ids),
        "ts": pd.to_datetime(timestamps),
        "y": y_hat,
    }).reset_index(drop=True)
    out = np.empty(len(df), dtype=float)
    for _, g in df.groupby("file_id", sort=False):
        order = g.sort_values("ts")
        dt = (order["ts"] - order["ts"].iloc[0]).dt.total_seconds().to_numpy()
        alpha = lead_time_weights(dt, epsilon=float(alpha_end))
        out[order.index.to_numpy()] = order["y"].to_numpy() * alpha
    return out


def select_blend_alpha(frame: pd.DataFrame, y_hat: np.ndarray, grid: list[float]) -> tuple[float, dict]:
    """Pick alpha_end on a validation frame by official Propagation Score."""
    from src.eval.official_metric import propagation_score
    scores = {}
    best_a, best_ps = 1.0, -np.inf
    for a in grid:
        yb = apply_decay_blend(y_hat, frame["Timestamp"], frame["file_id"], float(a))
        rho = rho_from_residual(yb, frame["rho_msis"].to_numpy())
        ps = propagation_score(frame["rho_obs"], rho, frame["rho_msis"],
                               frame["Timestamp"], frame["file_id"])
        scores[float(a)] = float(ps)
        if np.isfinite(ps) and ps > best_ps:
            best_a, best_ps = float(a), float(ps)
    return best_a, scores


def train_model(frame: pd.DataFrame, features: list[str], fit_ids: list[int],
                valid_ids: list[int], cfg: dict, model_path: Path = MODEL_PATH) -> lgb.Booster:
    cat = ["satellite"] if "satellite" in features else []
    ycol = "y_log_resid"
    use_w = bool(cfg.get("ps_weights", False))

    def _xy(ids):
        cols = features + [ycol, "file_id", "Timestamp"]
        part = frame.loc[frame["file_id"].isin(ids), cols].copy()
        ok = np.isfinite(part[ycol].to_numpy())
        part = part.loc[ok].reset_index(drop=True)
        w = ps_row_weights(part["file_id"], part["Timestamp"]) if use_w else None
        return part[features], part[ycol], w

    x_fit, y_fit, w_fit = _xy(fit_ids)
    x_val, y_val, w_val = _xy(valid_ids)
    print(f"  fit rows {len(x_fit):,}  valid rows {len(x_val):,}  features {len(features)}"
          f"  ps_weights={use_w}", flush=True)
    dfit = lgb.Dataset(x_fit, label=y_fit, weight=w_fit, feature_name=features,
                       categorical_feature=cat, free_raw_data=False)
    dval = lgb.Dataset(x_val, label=y_val, weight=w_val, feature_name=features,
                       categorical_feature=cat, reference=dfit, free_raw_data=False)
    callbacks = [lgb.log_evaluation(50)]
    es = int(cfg.get("early_stopping_rounds") or 0)
    if es:
        callbacks.append(lgb.early_stopping(es, verbose=True))
    booster = lgb.train(
        _seed_params(cfg),
        dfit,
        num_boost_round=int(cfg["num_boost_round"]),
        valid_sets=[dval],
        valid_names=["valid"],
        callbacks=callbacks,
    )
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(model_path))
    print(f"  best_iteration {booster.best_iteration}  wrote {model_path}", flush=True)
    imp = pd.Series(booster.feature_importance(importance_type="gain"), index=features).sort_values(ascending=False)
    print("  top features (gain):\n" + imp.head(15).to_string(), flush=True)
    return booster


def score_predictions(idx: pd.DataFrame, cache: pd.DataFrame, pred: pd.DataFrame,
                      timeline: pd.DataFrame, model_name: str = MODEL_NAME) -> pd.DataFrame:
    """pred must have file_id, Timestamp, rho_pred. Scored on official Track A subsets."""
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


def append_baselines(rows: pd.DataFrame, out_path: Path = OUT_PATH,
                     model_name: str = MODEL_NAME,
                     previous_name: str = "lgbm_track_a_v1") -> pd.DataFrame:
    """Write new scores; keep the prior LightGBM rows under `previous_name`."""
    out_path = Path(out_path)
    prev = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    if len(prev):
        if previous_name and (prev["model"] == model_name).any() and not (prev["model"] == previous_name).any():
            prev = prev.copy()
            prev.loc[prev["model"] == model_name, "model"] = previous_name
        else:
            prev = prev.loc[prev["model"] != model_name]
    out = pd.concat([prev, rows], ignore_index=True) if len(prev) else rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"wrote {out_path}", flush=True)
    return out


def run(config_path: Path = CONFIG_PATH, cache_path: Path = CACHE_PATH,
        out_path: Path = OUT_PATH, model_path: Path = MODEL_PATH,
        skip_train: bool = False) -> pd.DataFrame:
    cfg = load_config(config_path)
    use_rho_t0 = bool(cfg.get("use_rho_t0", False))
    print("loading index, MSIS cache, OMNI2 timeline ...", flush=True)
    idx = build_index()
    cache = pd.read_parquet(cache_path)
    timeline = pd.read_parquet(TIMELINE_PATH)
    split = make_track_split(idx, cfg.get("track", "A"),
                             drop_same_day_swarm_a=bool(cfg.get("drop_same_day_swarm_a", False)))
    train_ids = split["roles"]["train"]
    test_ids = split["roles"]["test"]
    print(f"  Track {cfg.get('track', 'A')} train {len(train_ids)}  test {len(test_ids)}"
          f"  use_rho_t0={use_rho_t0}", flush=True)

    omni_feat = build_omni_feature_frame(
        timeline,
        omni_columns=cfg["omni_columns"],
        lags_hours=cfg["lags_hours"],
        roll_windows_hours=cfg["roll_windows_hours"],
        roll_stats=cfg["roll_stats"],
        f107_trail_hours=int(cfg.get("f107_trail_hours") or 0),
    )
    rho_t0 = None
    if use_rho_t0:
        rho_t0 = build_t0_density(idx.loc[idx["file_id"].isin(set(train_ids) | set(test_ids))])
        def _frac(ids):
            s = rho_t0.reindex([int(i) for i in ids])
            return float(s.notna().mean()), int(s.notna().sum()), int(len(s))
        tr, te = _frac(train_ids), _frac(test_ids)
        print(f"  t0 density finite: train {tr[1]}/{tr[2]} ({tr[0]:.3f}), "
              f"test {te[1]}/{te[2]} ({te[0]:.3f})  (timestamp <= t0 only)", flush=True)
    needed = sorted(set(train_ids) | set(test_ids))
    frame, features = assemble_frame(idx, cache, omni_feat, needed, rho_t0=rho_t0, use_rho_t0=use_rho_t0)
    banned = {"persist_log_resid", "log_rho_t0", "rho_t0", "rho_obs", "y_log_resid"}
    if not use_rho_t0 and (banned & set(features)):
        raise RuntimeError(f"observed-density features leaked into the legal set: {banned & set(features)}")
    fit_ids, valid_ids = _split_train_valid(train_ids, float(cfg["valid_file_fraction"]), int(cfg["seed"]))
    overlap = set(valid_ids) & set(test_ids)
    if overlap:
        raise RuntimeError(f"valid split leaked {len(overlap)} test ids")
    if set(fit_ids) & set(test_ids) or set(fit_ids) & set(valid_ids):
        raise RuntimeError("fit ids overlap test or valid")
    if skip_train:
        print(f"loading LightGBM from {model_path} (skip-train)", flush=True)
        booster = lgb.Booster(model_file=str(model_path))
    else:
        print(f"training LightGBM (seed {cfg['seed']}, valid files {len(valid_ids)}) ...", flush=True)
        booster = train_model(frame, features, fit_ids, valid_ids, cfg, model_path=model_path)

    def _predict(ids):
        part = frame.loc[frame["file_id"].isin(ids)].copy()
        part["y_raw"] = booster.predict(part[features], num_iteration=booster.best_iteration)
        return part

    val_part = _predict(valid_ids)
    grid = [float(a) for a in cfg.get("blend_alpha_end_grid", [1.0])]
    alpha_end, blend_scores = select_blend_alpha(val_part, val_part["y_raw"].to_numpy(), grid)
    print(f"  selected blend alpha_end={alpha_end}  valid PS by alpha_end={blend_scores}", flush=True)

    test_frame = _predict(test_ids)
    test_frame["y_hat"] = apply_decay_blend(test_frame["y_raw"].to_numpy(), test_frame["Timestamp"],
                                            test_frame["file_id"], alpha_end)
    test_frame["rho_pred"] = rho_from_residual(test_frame["y_hat"].to_numpy(), test_frame["rho_msis"].to_numpy())
    rows = score_predictions(idx, cache, test_frame[["file_id", "Timestamp", "rho_pred"]], timeline)
    return append_baselines(rows, out_path=out_path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    p.add_argument("--cache", type=Path, default=CACHE_PATH)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--model", type=Path, default=MODEL_PATH)
    p.add_argument("--skip-train", action="store_true",
                   help="Load an existing model and only select the blend and score.")
    args = p.parse_args(argv)
    run(config_path=args.config, cache_path=args.cache, out_path=args.out,
        model_path=args.model, skip_train=args.skip_train)


if __name__ == "__main__":
    main()
