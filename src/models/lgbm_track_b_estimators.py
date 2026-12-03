"""Track B LightGBM ablation for each alternative SDI estimator.

Same protocol as src/models/lgbm_track_b.py: legal LightGBM (OMNI2 + t0
state + derived MSIS prior, no observed density), PS early-lead weights,
blend fixed at 1.0, seeds 480-484, Track B train/test. The no-SDI
boosters are the ones already trained by lgbm_track_b.py
(data/interim/lgbm_track_b_{official,noleak}_nosdi_{seed}.txt) and are
reloaded, so every estimator is compared against the identical baseline.
With-SDI boosters go to data/interim/sdi_estimators/models/ so the
original SDI boosters are not overwritten.

Feature sets (all from bins whose end is <= t0):
  * an estimator series -> the same 10 SDI features as the original
    (last value, raw rate, minus 27-day quiet, 24/72 h mean and max,
    12/24/48 h lags);
  * "rawseq": the last 7 days of the 12 h constellation-median TLE-pair
    decay anomaly as 14 separate features (lag 0..156 h), so the model
    learns the weighting instead of a fixed fit.

Also writes, per test sample, the no-SDI model's early error (first 6 h)
so the SDI can be checked against what the model actually gets wrong.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.splits import make_track_split
from src.data.storm_ai import REPO, build_index
from src.models.lgbm_track_a import (
    CACHE_PATH,
    TIMELINE_PATH,
    _split_train_valid,
    assemble_frame,
    build_omni_feature_frame,
    load_config,
    rho_from_residual,
    train_model,
)
from src.models.lgbm_track_b import (
    BANNED_DENSITY,
    CONFIG_PATH,
    MODEL_DIR as NOSDI_DIR,
    _model_tag,
    add_sdi_lags,
    attach_sdi,
    build_sdi_feature_frame,
    lookup_sdi_at_t0,
    score_frame,
    sdi_feature_names,
    subset_masks,
)
from src.starlink.sdi_estimators import OUT_DIR as EST_DIR
from src.starlink.sdi_eval import load_series

OUT_PATH = REPO / "results" / "track_b_sdi_estimators.csv"
RESID_PATH = REPO / "results" / "track_b_nosdi_early_error.csv"
MODEL_DIR = EST_DIR / "models"
RAWSEQ_BINS = 14


def rawseq_features(t0: pd.Series, base: str = "const_ll", col: str = "sdi_meas") -> pd.DataFrame:
    """Constellation 12 h pair-rate anomaly at t0 - 12 k h, k = 0..13 (bins with end <= t0 - 12 k h)."""
    s = load_series(base)[["t", col]].copy()
    s["t"] = pd.to_datetime(s["t"]).astype("datetime64[ns]")
    s = s.sort_values("t")
    left0 = pd.DataFrame({"t0": pd.to_datetime(t0.to_numpy()).astype("datetime64[ns]"),
                          "_i": np.arange(len(t0))}).sort_values("t0")
    out = {}
    for k in range(RAWSEQ_BINS):
        left = left0.copy()
        left["key"] = left["t0"] - pd.Timedelta(hours=12 * k)
        j = pd.merge_asof(left, s, left_on="key", right_on="t", direction="backward")
        if (j["t"].notna() & (j["t"] > j["key"])).any():
            raise RuntimeError("rawseq used a bin after t0")
        out[f"sdi_seq_{12 * k:03d}h"] = j.sort_values("_i")[col].to_numpy()
    df = pd.DataFrame(out)
    df.insert(0, "t", np.nan)
    return df


def estimator_features(name: str, sdi_windows, lag_hours, t0_series: pd.Series) -> pd.DataFrame:
    if name == "rawseq":
        return rawseq_features(t0_series)
    sdi = load_series(name)
    sdi["t"] = pd.to_datetime(sdi["t"]).astype("datetime64[ns]")
    feat = build_sdi_feature_frame(sdi[["t", "sdi", "sdi_raw", "kp_max"]], windows_hours=sdi_windows)
    at = lookup_sdi_at_t0(feat, t0_series.astype("datetime64[ns]"))
    if at["t"].notna().any() and (pd.to_datetime(at["t"]).to_numpy() >
                                  pd.to_datetime(t0_series).astype("datetime64[ns]").to_numpy()).any():
        raise RuntimeError(f"{name}: SDI bin after t0")
    lags = add_sdi_lags(feat, t0_series.astype("datetime64[ns]"), lag_hours=lag_hours)
    return pd.concat([at.reset_index(drop=True), lags], axis=1)


def early_error(test_frame: pd.DataFrame, y_hat: np.ndarray, hours: float = 6.0) -> pd.Series:
    d = test_frame[["file_id", "Timestamp", "t0", "y_log_resid"]].copy()
    d["e"] = d["y_log_resid"].to_numpy() - y_hat
    dt = (pd.to_datetime(d["Timestamp"]) - pd.to_datetime(d["t0"])).dt.total_seconds() / 3600
    return d.loc[dt <= hours].groupby("file_id")["e"].median()


def run(names: list[str], drops=(False,), seeds=None, config_path: Path = CONFIG_PATH) -> pd.DataFrame:
    cfg = load_config(config_path)
    cfg = dict(cfg)
    cfg["blend_alpha_end_grid"] = [1.0]
    cfg["use_rho_t0"] = False
    cfg["ps_weights"] = True
    seeds = [int(s) for s in (seeds or cfg.get("seeds", [480]))]
    sdi_windows = list(cfg.get("sdi_windows_hours", [24, 72]))
    lag_hours = list(cfg.get("sdi_lag_hours", [12, 24, 48]))
    gannon = (pd.Timestamp(cfg.get("gannon_start")), pd.Timestamp(cfg.get("gannon_end")))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(OUT_PATH) if OUT_PATH.exists() else pd.DataFrame()

    print("loading index, MSIS cache, OMNI2 ...", flush=True)
    idx = build_index()
    cache = pd.read_parquet(CACHE_PATH)
    timeline = pd.read_parquet(TIMELINE_PATH)
    omni_feat = build_omni_feature_frame(
        timeline, omni_columns=cfg["omni_columns"], lags_hours=cfg["lags_hours"],
        roll_windows_hours=cfg["roll_windows_hours"], roll_stats=cfg["roll_stats"],
        f107_trail_hours=int(cfg.get("f107_trail_hours") or 0))

    for drop in drops:
        leak = "noleak" if drop else "official"
        split = make_track_split(idx, "B", drop_same_day_swarm_a=drop)
        train_ids, test_ids = split["roles"]["train"], split["roles"]["test"]
        needed = sorted(set(train_ids) | set(test_ids))
        base, base_features = assemble_frame(idx, cache, omni_feat, needed, use_rho_t0=False)
        if BANNED_DENSITY & set(base_features):
            raise RuntimeError("density features leaked")
        meta = (idx.loc[idx["file_id"].isin(needed) & ~idx["orphan_density"], ["file_id", "t0"]]
                .drop_duplicates("file_id"))
        files_in_base = base[["file_id"]].drop_duplicates().sort_values("file_id")["file_id"]
        t0_series = files_in_base.map(meta.set_index("file_id")["t0"])
        test_idx = idx.loc[idx["file_id"].isin(test_ids) & ~idx["orphan_density"]].copy()
        subsets = subset_masks(test_idx, timeline, gannon=gannon)
        test_base = base.loc[base["file_id"].isin(test_ids)].copy()

        # no-SDI predictions from the existing boosters (identical baseline for every estimator)
        nosdi = {}
        err_rows = []
        for seed in seeds:
            path = NOSDI_DIR / f"{_model_tag(drop, False, seed)}.txt"
            booster = lgb.Booster(model_file=str(path))
            if booster.feature_name() != base_features:
                raise RuntimeError(f"{path.name}: feature list differs from the current base frame")
            y_hat = booster.predict(test_base[base_features], num_iteration=booster.best_iteration)
            nosdi[seed] = y_hat
            rows = score_frame(test_base, rho_from_residual(y_hat, test_base["rho_msis"].to_numpy()),
                               subsets, _model_tag(drop, False, seed))
            rows["estimator"], rows["use_sdi"], rows["seed"], rows["split"] = "none", False, seed, leak
            if done.empty or not ((done["estimator"] == "none") & (done["seed"] == seed) & (done["split"] == leak)).any():
                done = pd.concat([done, rows], ignore_index=True)
            e = early_error(test_base, y_hat)
            err_rows.append(pd.DataFrame({"file_id": e.index, "seed": seed, "split": leak, "e_early": e.values}))
        pd.concat(err_rows).to_csv(RESID_PATH if not drop else RESID_PATH.with_name(RESID_PATH.stem + "_noleak.csv"),
                                   index=False)
        done.to_csv(OUT_PATH, index=False)

        for name in names:
            feats = estimator_features(name, sdi_windows, lag_hours, t0_series)
            with_sdi, features = attach_sdi(base, t0_series, feats, files_in_base)
            sdi_cols = [c for c in features if c.startswith("sdi")]
            expect = (len(sdi_feature_names(sdi_windows, lag_hours)) if name != "rawseq" else RAWSEQ_BINS)
            if len(sdi_cols) != expect or set(features) - set(sdi_cols) != set(base_features):
                raise RuntimeError(f"{name}: unexpected feature set {sdi_cols}")
            cov_test = float(feats.loc[files_in_base.isin(test_ids).to_numpy(), sdi_cols[0]].notna().mean())
            print(f"\n[{leak}] {name}: {len(sdi_cols)} SDI features, test coverage {cov_test:.3f}", flush=True)
            test_frame = with_sdi.loc[with_sdi["file_id"].isin(test_ids)]
            for seed in seeds:
                if not done.empty and ((done["estimator"] == name) & (done["seed"] == seed)
                                       & (done["split"] == leak)).any():
                    print(f"  skip {name} {seed} (done)", flush=True)
                    continue
                t_start = time.time()
                fit_ids, valid_ids = _split_train_valid(train_ids, float(cfg["valid_file_fraction"]), seed)
                run_cfg = dict(cfg)
                run_cfg["seed"] = seed
                tag = f"lgbm_track_b_{leak}_{name}_{seed}"
                booster = train_model(with_sdi, features, fit_ids, valid_ids, run_cfg,
                                      model_path=MODEL_DIR / f"{tag}.txt")
                gain = pd.Series(booster.feature_importance("gain"), index=features)
                y_hat = booster.predict(test_frame[features], num_iteration=booster.best_iteration)
                rows = score_frame(test_frame, rho_from_residual(y_hat, test_frame["rho_msis"].to_numpy()),
                                   subsets, tag)
                rows["estimator"], rows["use_sdi"], rows["seed"], rows["split"] = name, True, seed, leak
                rows["sdi_gain_frac"] = float(gain[sdi_cols].sum() / gain.sum())
                base_ps = done.loc[(done["estimator"] == "none") & (done["seed"] == seed) & (done["split"] == leak)]
                rows = rows.merge(base_ps[["subset", "propagation_score"]].rename(
                    columns={"propagation_score": "ps_nosdi"}), on="subset", how="left")
                rows["delta_ps"] = rows["propagation_score"] - rows["ps_nosdi"]
                done = pd.concat([done, rows], ignore_index=True)
                done.to_csv(OUT_PATH, index=False)
                d = rows.set_index("subset")["delta_ps"]
                print(f"  {name} seed {seed}: dPS all {d.get('trackB_test', np.nan):+.5f}  "
                      f"2024 {d.get('trackB_test_2024', np.nan):+.5f}  kp5 {d.get('trackB_test_kp5', np.nan):+.5f}  "
                      f"gannon {d.get('trackB_test_gannon', np.nan):+.5f}  gain {rows['sdi_gain_frac'].iloc[0]:.4f}  "
                      f"({time.time() - t_start:.0f}s)", flush=True)
                del booster
                gc.collect()
            del with_sdi, test_frame, feats
            gc.collect()
        del base, test_base
        gc.collect()
    return done


def summarize(path: Path = OUT_PATH) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d.loc[d["use_sdi"].astype(bool)]
    s = d.groupby(["split", "estimator", "subset"])["delta_ps"].agg(["mean", "std", "count"]).reset_index()
    s["sem"] = s["std"] / np.sqrt(s["count"])
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--noleak", action="store_true", help="also run the same-day-Swarm-A-dropped split")
    p.add_argument("--only-noleak", action="store_true")
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    a = p.parse_args(argv)
    drops = (True,) if a.only_noleak else ((False, True) if a.noleak else (False,))
    run(a.names, drops=drops, seeds=a.seeds)
    print(summarize().to_string(index=False, float_format=lambda x: f"{x:+.5f}"), flush=True)


if __name__ == "__main__":
    main()
