"""Track B LightGBM ablation: legal inputs with vs without forecast-valid SDI.

Track B (src/data/storm_ai.py, src/data/splits.py): train on samples with
t0 >= 2019-01-01, excluding all Swarm-C and all of 2024 (held out as test)
and a 7-day buffer before the 2024 block; gap-flagged samples stay out of
train. Both same-day-Swarm-A leakage options are trained and scored.

The model matches the legal Track A LightGBM (OMNI2 + t0 state + derived
MSIS prior, no observed density, PS early-lead weights, seed 480 and
siblings). SDI features, when enabled, use only bins whose *end* is <= t0:
the last SDI value, 1- and 3-day trailing mean/max, and SDI minus a 27-day
trailing quiet baseline (closed="left"). Starlink TLEs begin late 2019, so
SDI is missing for early-2019 samples (LightGBM sees NaN). Blend grid is
fixed at 1.0 so a selected decay does not confound the SDI contrast
(Track A already chose alpha_end=1.0).

SDI is extra phenomenology, not part of the official inference bundle
(initial_states + OMNI2 + GOES). This experiment asks whether a
forecast-valid Starlink drag index helps on the split where it exists.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.splits import make_track_split
from src.data.storm_ai import REPO, build_index
from src.eval.official_metric import propagation_score
from src.eval.score_baselines import _score_subset, _storm_flags, _subset_frame
from src.models.lgbm_track_a import (
    CACHE_PATH,
    CONFIG_PATH as CONFIG_A,
    MODEL_PATH as MODEL_A,
    TIMELINE_PATH,
    _seed_params,
    _split_train_valid,
    add_calendar_features,
    assemble_frame,
    build_omni_feature_frame,
    load_config,
    lookup_omni_at_t0,
    rho_from_residual,
    train_model,
)
from src.starlink.sdi import BASELINE_DAYS, OUT_PATH as SDI_PATH, QUIET_KP

CONFIG_PATH = REPO / "configs" / "lgbm_track_b.json"
OUT_PATH = REPO / "results" / "track_b_sdi.csv"
IMP_PATH = REPO / "results" / "track_b_sdi_importance.csv"
NUMBERS_PATH = REPO / "reports" / "data_numbers.json"
MODEL_DIR = REPO / "data" / "interim"
GANNON = (pd.Timestamp("2024-05-10"), pd.Timestamp("2024-05-17"))
SDI_VALUE_COLS = ["sdi", "sdi_raw"]
BANNED_DENSITY = {"persist_log_resid", "log_rho_t0", "rho_t0", "rho_obs", "y_log_resid"}


def sdi_feature_names(windows_hours: list[int] | None = None,
                      lag_hours: list[int] | None = None) -> list[str]:
    windows_hours = list(windows_hours if windows_hours is not None else [24, 72])
    lag_hours = list(lag_hours if lag_hours is not None else [12, 24, 48])
    names = ["sdi", "sdi_raw", "sdi_minus_quiet"]
    for w in windows_hours:
        names.extend([f"sdi_mean{int(w)}h", f"sdi_max{int(w)}h"])
    for lag in lag_hours:
        names.append(f"sdi_lag{int(lag)}h")
    return names


def build_sdi_feature_frame(
    sdi: pd.DataFrame,
    windows_hours: list[int] | None = None,
    quiet_days: int = BASELINE_DAYS,
    quiet_kp: float = QUIET_KP,
) -> pd.DataFrame:
    """Trailing SDI features on the 12 h bin-end grid. Each row at t uses t' <= t."""
    windows_hours = list(windows_hours or [24, 72])
    d = sdi.sort_values("t").copy()
    d["t"] = pd.to_datetime(d["t"])
    if d["t"].duplicated().any():
        raise ValueError("SDI has duplicate bin ends")
    d = d.set_index("t")
    out = pd.DataFrame(index=d.index)
    out["sdi"] = d["sdi"]
    out["sdi_raw"] = d["sdi_raw"]
    for win in windows_hours:
        r = d["sdi"].rolling(f"{int(win)}h", min_periods=2, closed="right")
        out[f"sdi_mean{int(win)}h"] = r.mean()
        out[f"sdi_max{int(win)}h"] = r.max()
    quiet = d["sdi"].where(d["kp_max"] < quiet_kp) if "kp_max" in d.columns else d["sdi"]
    # closed=left so the current bin is not in its own quiet baseline
    base = quiet.rolling(f"{int(quiet_days)}D", min_periods=4, closed="left").median()
    out["sdi_minus_quiet"] = out["sdi"] - base
    return out.reset_index()


def lookup_sdi_at_t0(sdi_feat: pd.DataFrame, t0: pd.Series) -> pd.DataFrame:
    """Last SDI feature row with bin end <= t0. Raises if any attached bin is after t0."""
    left = pd.DataFrame({"t0": pd.to_datetime(t0.to_numpy())})
    left["_i"] = np.arange(len(left))
    left = left.sort_values("t0")
    right = sdi_feat.sort_values("t")
    joined = pd.merge_asof(left, right, left_on="t0", right_on="t", direction="backward")
    late = joined["t"].notna() & (joined["t"] > joined["t0"])
    if late.any():
        raise RuntimeError(f"forecast-validity violation: {int(late.sum())} SDI bins after t0")
    out = joined.sort_values("_i").drop(columns=["_i", "t0"]).reset_index(drop=True)
    return out


# Diagnosis (sdi_diagnose): SDI lags Kp by ~2 days; lag-12/24/48 h slightly
# raise residual partial correlation. MSIS altitude scaling, a 3-day slope,
# and loosening the maneuver mask were not supported.
def add_sdi_lags(sdi_feat: pd.DataFrame, t0: pd.Series,
                 lag_hours: list[int] | None = None, col: str = "sdi") -> pd.DataFrame:
    """SDI at t0 - lag, using only bins whose end is <= t0 - lag (hence <= t0)."""
    lag_hours = list(lag_hours if lag_hours is not None else [12, 24, 48])
    feat = sdi_feat[["t", col]].sort_values("t")
    left0 = pd.DataFrame({"t0": pd.to_datetime(t0.to_numpy()), "_i": np.arange(len(t0))}).sort_values("t0")
    pieces = []
    for lag in lag_hours:
        left = left0.copy()
        left["key"] = left["t0"] - pd.Timedelta(hours=int(lag))
        joined = pd.merge_asof(left, feat, left_on="key", right_on="t", direction="backward")
        late = joined["t"].notna() & (joined["t"] > joined["key"])
        if late.any():
            raise RuntimeError(f"forecast-validity violation: sdi_lag{int(lag)}h used a bin after t0-{int(lag)}h")
        pieces.append(joined.sort_values("_i")[col].rename(f"sdi_lag{int(lag)}h").reset_index(drop=True))
    return pd.concat(pieces, axis=1)


def attach_sdi(frame: pd.DataFrame, t0_by_file: pd.Series, sdi_at: pd.DataFrame,
               file_ids_ordered: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Merge SDI features (one row per file_id, already aligned to file_ids_ordered)."""
    feat_cols = [c for c in sdi_at.columns if c != "t"]
    static = pd.DataFrame({"file_id": file_ids_ordered.astype(int).to_numpy()})
    for c in feat_cols:
        static[c] = sdi_at[c].to_numpy()
    long = frame.merge(static, on="file_id", how="left")
    drop = {"Timestamp", "t0", "rho_obs", "rho_msis", "rho_t0", "y_log_resid", "file_id", "t"}
    features = [c for c in long.columns if c not in drop]
    return long, features


def subset_masks(idx_test: pd.DataFrame, timeline: pd.DataFrame,
                 gannon: tuple[pd.Timestamp, pd.Timestamp] = GANNON) -> dict[str, set[int]]:
    t0 = pd.to_datetime(idx_test["t0"])
    storm = _storm_flags(idx_test, timeline)
    return {
        "trackB_test": set(idx_test["file_id"].astype(int)),
        "trackB_test_2024": set(idx_test.loc[idx_test["year"] == 2024, "file_id"].astype(int)),
        "trackB_test_kp5": set(idx_test.loc[storm, "file_id"].astype(int)),
        "trackB_test_gannon": set(idx_test.loc[(t0 >= gannon[0]) & (t0 < gannon[1]), "file_id"].astype(int)),
    }


def score_frame(df: pd.DataFrame, pred: np.ndarray, subsets: dict[str, set[int]],
                model: str) -> pd.DataFrame:
    scored = df[["file_id", "Timestamp", "rho_obs", "rho_msis"]].copy()
    scored["rho_pred"] = pred
    rows = []
    for name, ids in subsets.items():
        part = _subset_frame(scored, ids)
        if part.empty:
            continue
        rows.append(_score_subset(name, model, part, part["rho_pred"].to_numpy()))
    return pd.DataFrame(rows)


def _sample_lead_matrices(df: pd.DataFrame, pred_a: np.ndarray, pred_b: np.ndarray):
    """Per-sample squared errors on the union of official DeltaTime leads."""
    work = df[["file_id", "Timestamp", "rho_obs", "rho_msis"]].copy()
    work["pred_a"] = np.asarray(pred_a, dtype=float)
    work["pred_b"] = np.asarray(pred_b, dtype=float)
    work["Timestamp"] = pd.to_datetime(work["Timestamp"])
    parts = []
    for fid, g in work.groupby("file_id", sort=False):
        g = g.sort_values("Timestamp")
        g = g.replace(9.99e32, np.nan).dropna(subset=["rho_obs", "rho_msis", "pred_a", "pred_b"])
        if g.empty:
            continue
        dt = (g["Timestamp"] - g["Timestamp"].iloc[0]).dt.total_seconds().to_numpy()
        parts.append(pd.DataFrame({
            "file_id": int(fid),
            "dt": dt,
            "err_a": (g["pred_a"].to_numpy() - g["rho_obs"].to_numpy()) ** 2,
            "err_b": (g["pred_b"].to_numpy() - g["rho_obs"].to_numpy()) ** 2,
            "err_m": (g["rho_msis"].to_numpy() - g["rho_obs"].to_numpy()) ** 2,
        }))
    tall = pd.concat(parts, ignore_index=True)
    leads = np.sort(tall["dt"].unique())
    ids = tall["file_id"].drop_duplicates().to_numpy()
    id_index = {int(fid): i for i, fid in enumerate(ids)}
    n, p = len(ids), len(leads)
    lead_index = {float(dt): j for j, dt in enumerate(leads)}
    a = np.full((n, p), np.nan)
    b = np.full((n, p), np.nan)
    m = np.full((n, p), np.nan)
    for row in tall.itertuples(index=False):
        i = id_index[int(row.file_id)]
        j = lead_index[float(row.dt)]
        a[i, j] = row.err_a
        b[i, j] = row.err_b
        m[i, j] = row.err_m
    return ids, leads, a, b, m


def _ps_from_error_mats(err_pred: np.ndarray, err_msis: np.ndarray, leads: np.ndarray,
                        epsilon: float = 1e-5) -> float:
    from src.eval.official_metric import lead_time_weights
    pred_mse = np.nanmean(err_pred, axis=0)
    msis_mse = np.nanmean(err_msis, axis=0)
    ok = np.isfinite(pred_mse) & np.isfinite(msis_mse)
    if not ok.any():
        return float("nan")
    dt = leads[ok]
    pred_rmse = np.sqrt(pred_mse[ok])
    msis_rmse = np.sqrt(msis_mse[ok])
    msis_rmse = np.where(msis_rmse == 0, 1e-32, msis_rmse)
    skill = 1.0 - (pred_rmse / msis_rmse)
    return float(np.average(skill, weights=lead_time_weights(dt, epsilon=epsilon)))


def paired_ps_bootstrap(df: pd.DataFrame, pred_a: np.ndarray, pred_b: np.ndarray,
                        n_boot: int = 1000, seed: int = 480,
                        ci: float = 0.95) -> dict:
    """Paired bootstrap of PS_b - PS_a over test file_ids (with replacement).

    `pred_a` is the no-SDI model, `pred_b` the with-SDI model. PS is the
    official lead-time-weighted skill, computed from per-sample DeltaTime
    error matrices so a 1000-draw bootstrap is tractable. The observed
    (non-bootstrapped) difference is also returned.
    """
    ids, leads, err_a, err_b, err_m = _sample_lead_matrices(df, pred_a, pred_b)
    observed = _ps_from_error_mats(err_b, err_m, leads) - _ps_from_error_mats(err_a, err_m, leads)
    rng = np.random.default_rng(seed)
    n = len(ids)
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.integers(0, n, size=n)
        deltas[i] = (_ps_from_error_mats(err_b[draw], err_m[draw], leads)
                     - _ps_from_error_mats(err_a[draw], err_m[draw], leads))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(deltas, [alpha, 1.0 - alpha])
    return {
        "n_samples": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "delta_ps_observed": float(observed),
        "delta_ps_boot_mean": float(deltas.mean()),
        "delta_ps_ci_lo": float(lo),
        "delta_ps_ci_hi": float(hi),
        "frac_boot_positive": float((deltas > 0).mean()),
        "ci_includes_zero": bool(lo <= 0 <= hi),
    }


def _model_tag(drop_same_day: bool, use_sdi: bool, seed: int) -> str:
    leak = "noleak" if drop_same_day else "official"
    sdi = "sdi" if use_sdi else "nosdi"
    return f"lgbm_track_b_{leak}_{sdi}_{int(seed)}"


def _importance_rows(booster: lgb.Booster, features: list[str], tag: str,
                     sdi_names: list[str]) -> pd.DataFrame:
    gain = pd.Series(booster.feature_importance(importance_type="gain"), index=features, dtype=float)
    total = float(gain.sum()) if float(gain.sum()) else np.nan
    rows = []
    for name, g in gain.items():
        rows.append({
            "model": tag,
            "feature": name,
            "gain": float(g),
            "gain_frac": float(g) / total if np.isfinite(total) else np.nan,
            "is_sdi": name in sdi_names or name.startswith("sdi"),
        })
    return pd.DataFrame(rows)


def run_experiment(config_path: Path = CONFIG_PATH, cache_path: Path = CACHE_PATH,
                   out_path: Path = OUT_PATH, imp_path: Path = IMP_PATH,
                   n_boot: int | None = None,
                   reuse_nosdi: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = load_config(config_path)
    seeds = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 480)])]
    # Ablation uses no residual-decay blend so alpha_end cannot confound SDI.
    cfg = dict(cfg)
    cfg["blend_alpha_end_grid"] = [1.0]
    cfg["use_rho_t0"] = False
    cfg["ps_weights"] = True
    gannon = (pd.Timestamp(cfg.get("gannon_start", GANNON[0])),
              pd.Timestamp(cfg.get("gannon_end", GANNON[1])))
    n_boot = int(n_boot if n_boot is not None else cfg.get("bootstrap_n", 1000))
    sdi_windows = list(cfg.get("sdi_windows_hours", [24, 72]))
    lag_hours = list(cfg.get("sdi_lag_hours", [12, 24, 48]))
    sdi_names = sdi_feature_names(sdi_windows, lag_hours=lag_hours)

    print("loading index, MSIS cache, OMNI2, SDI ...", flush=True)
    idx = build_index()
    cache = pd.read_parquet(cache_path)
    timeline = pd.read_parquet(TIMELINE_PATH)
    sdi = pd.read_parquet(SDI_PATH)
    omni_feat = build_omni_feature_frame(
        timeline,
        omni_columns=cfg["omni_columns"],
        lags_hours=cfg["lags_hours"],
        roll_windows_hours=cfg["roll_windows_hours"],
        roll_stats=cfg["roll_stats"],
        f107_trail_hours=int(cfg.get("f107_trail_hours") or 0),
    )
    sdi_feat = build_sdi_feature_frame(
        sdi, windows_hours=sdi_windows,
        quiet_days=int(cfg.get("sdi_quiet_days", BASELINE_DAYS)),
        quiet_kp=float(cfg.get("sdi_quiet_kp", QUIET_KP)),
    )

    score_rows = []
    imp_rows = []
    boot_report = {}
    preds_store = {}  # (drop, seed, use_sdi) -> (test_frame, pred)

    for drop in (False, True):
        split = make_track_split(idx, "B", drop_same_day_swarm_a=drop)
        train_ids = split["roles"]["train"]
        test_ids = split["roles"]["test"]
        print(f"\nTrack B drop_same_day_swarm_a={drop}  train {len(train_ids)}  "
              f"test {len(test_ids)}  dropped_leakage {split['n_dropped_leakage']}", flush=True)
        needed = sorted(set(train_ids) | set(test_ids))
        base, base_features = assemble_frame(idx, cache, omni_feat, needed, use_rho_t0=False)
        if BANNED_DENSITY & set(base_features):
            raise RuntimeError(f"density features leaked: {BANNED_DENSITY & set(base_features)}")

        # SDI lookup at each sample t0 (one row per needed file_id in base's static order)
        meta = (idx.loc[idx["file_id"].isin(needed) & ~idx["orphan_density"], ["file_id", "t0"]]
                .drop_duplicates("file_id"))
        # attach_sdi needs features aligned by file_id present in base
        files_in_base = (base[["file_id"]].drop_duplicates().sort_values("file_id")["file_id"])
        t0_series = files_in_base.map(meta.set_index("file_id")["t0"])
        sdi_at = lookup_sdi_at_t0(sdi_feat, t0_series)
        if sdi_at["t"].notna().any() and (pd.to_datetime(sdi_at["t"]) > pd.to_datetime(t0_series).to_numpy()).any():
            raise RuntimeError("post-attachment SDI leakage")
        lag_hours = list(cfg.get("sdi_lag_hours", [12, 24, 48]))
        sdi_at = pd.concat([sdi_at.reset_index(drop=True),
                            add_sdi_lags(sdi_feat, t0_series, lag_hours=lag_hours)], axis=1)
        n_sdi = int(sdi_at["sdi"].notna().sum())
        print(f"  finite last-bin SDI: {n_sdi}/{len(sdi_at)} "
              f"(train/test looked up together; NaN before SDI start is expected)", flush=True)
        # coverage by role
        cov = pd.DataFrame({"file_id": files_in_base.astype(int).to_numpy(),
                            "sdi": sdi_at["sdi"].to_numpy(),
                            "sdi_t": sdi_at["t"].to_numpy()})
        for role, ids in (("train", train_ids), ("test", test_ids)):
            part = cov.loc[cov["file_id"].isin(set(int(i) for i in ids))]
            print(f"  {role} finite SDI {int(part['sdi'].notna().sum())}/{len(part)} "
                  f"({part['sdi'].notna().mean():.3f})", flush=True)
            if role == "test" and part["sdi_t"].notna().any():
                t0_test = part["file_id"].map(meta.set_index("file_id")["t0"])
                if (pd.to_datetime(part.loc[part["sdi_t"].notna(), "sdi_t"]) >
                        pd.to_datetime(t0_test.loc[part["sdi_t"].notna()])).any():
                    raise RuntimeError("test SDI bin end after t0")

        with_sdi, sdi_features = attach_sdi(base, t0_series, sdi_at, files_in_base)
        if not set(sdi_names).issubset(sdi_features):
            missing = set(sdi_names) - set(sdi_features)
            raise RuntimeError(f"missing SDI features: {missing}")
        frames = {False: (base, base_features), True: (with_sdi, sdi_features)}

        test_idx = idx.loc[idx["file_id"].isin(test_ids) & ~idx["orphan_density"]].copy()
        subsets = subset_masks(test_idx, timeline, gannon=gannon)
        for name, ids in subsets.items():
            print(f"  subset {name}: {len(ids)} samples", flush=True)

        for seed in seeds:
            fit_ids, valid_ids = _split_train_valid(train_ids, float(cfg["valid_file_fraction"]), seed)
            if set(valid_ids) & set(test_ids) or set(fit_ids) & set(test_ids):
                raise RuntimeError("valid/fit ids leaked into test")
            for use_sdi in (False, True):
                frame, features = frames[use_sdi]
                if (not use_sdi) and (set(sdi_names) & set(features)):
                    raise RuntimeError("SDI features present in the no-SDI model")
                tag = _model_tag(drop, use_sdi, seed)
                print(f"  training {tag}  features {len(features)}  "
                      f"fit {len(fit_ids)} valid {len(valid_ids)}", flush=True)
                run_cfg = dict(cfg)
                run_cfg["seed"] = seed
                model_path = MODEL_DIR / f"{tag}.txt"
                if reuse_nosdi and (not use_sdi) and model_path.exists():
                    print(f"  reusing no-SDI booster {model_path.name}", flush=True)
                    booster = lgb.Booster(model_file=str(model_path))
                else:
                    booster = train_model(frame, features, fit_ids, valid_ids, run_cfg,
                                          model_path=model_path)
                imp_rows.append(_importance_rows(booster, features, tag, sdi_names))
                if use_sdi:
                    sdi_imp = (pd.concat(imp_rows[-1:]) if False else imp_rows[-1])
                    sdi_frac = float(sdi_imp.loc[sdi_imp["is_sdi"], "gain_frac"].sum())
                    print(f"    SDI gain fraction {sdi_frac:.4f}", flush=True)

                test_frame = frame.loc[frame["file_id"].isin(test_ids)].copy()
                pred = booster.predict(test_frame[features], num_iteration=booster.best_iteration)
                rho = rho_from_residual(pred, test_frame["rho_msis"].to_numpy())
                preds_store[(drop, seed, use_sdi)] = (test_frame, rho)
                rows = score_frame(test_frame, rho, subsets, tag)
                rows["drop_same_day_swarm_a"] = drop
                rows["use_sdi"] = use_sdi
                rows["seed"] = seed
                rows["family"] = "lgbm_track_b_sdi" if use_sdi else "lgbm_track_b_nosdi"
                score_rows.append(rows)
                print(rows[["family", "subset", "n_samples", "propagation_score", "rmse_pred"]]
                      .to_string(index=False, float_format=lambda x: f"{x:.6g}"), flush=True)

        # paired bootstrap on the primary seed for this split
        seed0 = seeds[0]
        df_a, pred_a = preds_store[(drop, seed0, False)]
        df_b, pred_b = preds_store[(drop, seed0, True)]
        # align on file_id, Timestamp
        a = df_a[["file_id", "Timestamp", "rho_obs", "rho_msis"]].copy()
        a["pred_a"] = pred_a
        b = df_b[["file_id", "Timestamp"]].copy()
        b["pred_b"] = pred_b
        merged = a.merge(b, on=["file_id", "Timestamp"], how="inner")
        if len(merged) != len(a) or len(merged) != len(b):
            raise RuntimeError("with/without SDI prediction rows do not align")
        print(f"  paired bootstrap n={n_boot} seed={seed0} ...", flush=True)
        for name, ids in subsets.items():
            part = merged.loc[merged["file_id"].isin(ids)]
            if part["file_id"].nunique() < 8:
                boot_report[(drop, name)] = {
                    "subset": name, "drop_same_day_swarm_a": drop,
                    "n_samples": int(part["file_id"].nunique()),
                    "note": "too few samples for a stable bootstrap CI",
                }
                # still compute observed delta
                ps_a = propagation_score(part["rho_obs"], part["pred_a"], part["rho_msis"],
                                         part["Timestamp"], part["file_id"])
                ps_b = propagation_score(part["rho_obs"], part["pred_b"], part["rho_msis"],
                                         part["Timestamp"], part["file_id"])
                boot_report[(drop, name)]["delta_ps_observed"] = float(ps_b - ps_a)
                print(f"    {name}: n={part['file_id'].nunique()}  "
                      f"delta_ps={ps_b - ps_a:.5f}  (no CI, n<8)", flush=True)
                continue
            stats = paired_ps_bootstrap(part, part["pred_a"].to_numpy(), part["pred_b"].to_numpy(),
                                        n_boot=n_boot, seed=seed0)
            stats["subset"] = name
            stats["drop_same_day_swarm_a"] = drop
            boot_report[(drop, name)] = stats
            print(f"    {name}: delta_ps={stats['delta_ps_observed']:.5f}  "
                  f"95% CI [{stats['delta_ps_ci_lo']:.5f}, {stats['delta_ps_ci_hi']:.5f}]  "
                  f"includes0={stats['ci_includes_zero']}", flush=True)

    scores = pd.concat(score_rows, ignore_index=True)
    importance = pd.concat(imp_rows, ignore_index=True)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_path, index=False)
    Path(imp_path).write_text(importance.to_csv(index=False))
    print(f"wrote {out_path} and {imp_path}", flush=True)
    numbers = _update_numbers(scores, importance, boot_report, split_counts=True)
    return scores, importance, {"bootstrap": boot_report, "numbers": numbers}


def _update_numbers(scores: pd.DataFrame, importance: pd.DataFrame,
                    boot_report: dict, split_counts: bool = False) -> dict:
    path = Path(NUMBERS_PATH)
    N = json.loads(path.read_text()) if path.exists() else {}
    N["trackB_sdi_note"] = (
        "Legal LightGBM on Track B with vs without forecast-valid SDI "
        "(bin end <= t0 only). Observed density is not used. "
        "blend_alpha_end fixed at 1.0 so decay does not confound the ablation."
    )
    # seed-480 official and noleak, all subsets
    for drop in (False, True):
        leak = "noleak" if drop else "official"
        for use_sdi in (False, True):
            fam = "sdi" if use_sdi else "nosdi"
            sub = scores.loc[(scores["drop_same_day_swarm_a"] == drop) & (scores["use_sdi"] == use_sdi)]
            # primary seed
            if "seed" in sub.columns and 480 in set(sub["seed"]):
                prim = sub.loc[sub["seed"] == 480]
                for _, r in prim.iterrows():
                    N[f"trackB_{leak}_{fam}_{r['subset']}_ps"] = float(r["propagation_score"])
                    N[f"trackB_{leak}_{fam}_{r['subset']}_rmse"] = float(r["rmse_pred"])
                    N[f"trackB_{leak}_{fam}_{r['subset']}_n"] = int(r["n_samples"])
            # seed mean/std on trackB_test
            all_test = sub.loc[sub["subset"] == "trackB_test", "propagation_score"]
            if len(all_test):
                N[f"trackB_{leak}_{fam}_trackB_test_ps_mean"] = float(all_test.mean())
                N[f"trackB_{leak}_{fam}_trackB_test_ps_std"] = float(all_test.std(ddof=1)) if len(all_test) > 1 else 0.0
        # seed-wise delta on trackB_test
        a = scores.loc[(scores["drop_same_day_swarm_a"] == drop) & (~scores["use_sdi"]) &
                       (scores["subset"] == "trackB_test"), ["seed", "propagation_score"]]
        b = scores.loc[(scores["drop_same_day_swarm_a"] == drop) & (scores["use_sdi"]) &
                       (scores["subset"] == "trackB_test"), ["seed", "propagation_score"]]
        d = a.merge(b, on="seed", suffixes=("_no", "_yes"))
        if len(d):
            delta = d["propagation_score_yes"] - d["propagation_score_no"]
            N[f"trackB_{leak}_delta_ps_mean"] = float(delta.mean())
            N[f"trackB_{leak}_delta_ps_std"] = float(delta.std(ddof=1)) if len(delta) > 1 else 0.0
    for key, stats in boot_report.items():
        drop, name = key
        leak = "noleak" if drop else "official"
        prefix = f"trackB_{leak}_{name}_boot"
        for k, v in stats.items():
            if k in {"subset", "drop_same_day_swarm_a", "note"}:
                continue
            N[f"{prefix}_{k}"] = v
        if "note" in stats:
            N[f"{prefix}_note"] = stats["note"]
    # SDI importance, mean over official / seed / with-SDI models
    sdi_imp = importance.loc[importance["is_sdi"] & importance["model"].str.contains("_sdi_")]
    if len(sdi_imp):
        by_feat = sdi_imp.groupby("feature")["gain_frac"].mean().sort_values(ascending=False)
        N["trackB_sdi_importance_mean_frac"] = {k: float(v) for k, v in by_feat.items()}
        tot = sdi_imp.groupby("model")["gain_frac"].sum()
        N["trackB_sdi_total_gain_frac_mean"] = float(tot.mean())
        N["trackB_sdi_total_gain_frac_std"] = float(tot.std(ddof=1)) if len(tot) > 1 else 0.0
    path.write_text(json.dumps(N, indent=1, default=str) + chr(10))
    print(f"updated {path}", flush=True)
    return {k: N[k] for k in N if str(k).startswith("trackB_")}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    p.add_argument("--cache", type=Path, default=CACHE_PATH)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--importance", type=Path, default=IMP_PATH)
    p.add_argument("--bootstrap-n", type=int, default=None)
    p.add_argument("--reuse-nosdi", action="store_true",
                   help="Reload existing no-SDI boosters; only retrain with-SDI models.")
    args = p.parse_args(argv)
    run_experiment(config_path=args.config, cache_path=args.cache, out_path=args.out,
                   imp_path=args.importance, n_boot=args.bootstrap_n,
                   reuse_nosdi=args.reuse_nosdi)


if __name__ == "__main__":
    main()
