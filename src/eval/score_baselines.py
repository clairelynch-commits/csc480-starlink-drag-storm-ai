"""Score MSIS-only and persistence baselines with the official Propagation Score.

Competition inference inputs (docs/dataset.md, docs/submission.md) are the
t0 initial state (orbital elements and geodetic position; no density) plus
60 days of OMNI2 and GOES immediately before t0. The density file is the
72 h *target*, not an input. The official devkit "persistence" baseline
(baselines/Codabench/persistence) is PersistenceMSIS: NRLMSIS along the
propagated orbit with OMNI2 drivers, not persistence of observed density.

This module still scores two *diagnostic* observed-density persistences:

* persistence_leaky — last density at t0, else the first post-t0 target
  (the previous default; the fallback is inside the official window).
* persistence — last density with timestamp <= t0, else residual 0
  (MSIS at each horizon). Forecast-valid, but still not a legal
  competition input whenever it uses observed density.

The competition-legal empirical baseline is the `msis` row (PS = 0).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.clean import clean_density
from src.data.splits import make_track_split
from src.data.storm_ai import DENS_COL, REPO, build_index, load_density
from src.eval.official_metric import propagation_score, rmse

CACHE_PATH = REPO / "data" / "interim" / "msis_prior.parquet"
TIMELINE_PATH = REPO / "data" / "interim" / "omni2_timeline.parquet"
OUT_PATH = REPO / "results" / "baselines.csv"


def _storm_flags(idx: pd.DataFrame, timeline: pd.DataFrame) -> pd.Series:
    T = timeline.set_index("Timestamp").sort_index()

    def kp_max(t0):
        w = T.loc[t0: t0 + pd.Timedelta(hours=71), "Kp"]
        return float(w.max()) if len(w) else np.nan

    return idx["t0"].apply(kp_max) >= 5


def persist_rho_from_series(timestamps, density, t0, leaky: bool = False) -> float:
    """Last finite density at timestamp <= t0.

    If none exists and `leaky` is True, fall back to the first finite
    post-t0 value (inside the official target window). Otherwise return NaN
    so the caller can use residual 0 (MSIS) at each horizon.
    """
    ts = pd.to_datetime(timestamps)
    rho = np.asarray(density, dtype=float)
    t0 = pd.Timestamp(t0)
    ok = np.isfinite(rho)
    at_or_before = ok & (ts <= t0)
    if at_or_before.any():
        i = np.flatnonzero(at_or_before)[-1]
        return float(rho[i])
    if leaky:
        after = ok & (ts > t0)
        if after.any():
            return float(rho[np.flatnonzero(after)[0]])
    return float("nan")


def _load_cleaned_density(row: pd.Series) -> pd.DataFrame:
    raw = load_density(row["density_path"], trim=False)
    raw, _ = clean_density(raw)
    return raw


def _persistence_value(row: pd.Series, rho_obs: np.ndarray | None = None, leaky: bool = False) -> float:
    """Read the sample file and return a forecast-valid (or leaky) t0 density."""
    raw = _load_cleaned_density(row)
    return persist_rho_from_series(raw["Timestamp"], raw[DENS_COL], row["t0"], leaky=leaky)


def persist_predictions(rho_t0: np.ndarray, rho_msis: np.ndarray) -> np.ndarray:
    """Constant rho_t0 when it is finite; otherwise MSIS (residual 0)."""
    rho_t0 = np.asarray(rho_t0, dtype=float)
    rho_msis = np.asarray(rho_msis, dtype=float)
    return np.where(np.isfinite(rho_t0), rho_t0, rho_msis)


def _subset_frame(cache: pd.DataFrame, file_ids: set[int]) -> pd.DataFrame:
    return cache.loc[cache["file_id"].isin(file_ids)].copy()


def _score_subset(name: str, model: str, df: pd.DataFrame, pred: np.ndarray) -> dict:
    truth, msis = df["rho_obs"].to_numpy(), df["rho_msis"].to_numpy()
    ps = propagation_score(truth, pred, msis, df["Timestamp"], df["file_id"])
    return {
        "model": model,
        "subset": name,
        "n_samples": int(df["file_id"].nunique()),
        "n_points": int((np.isfinite(truth) & np.isfinite(msis) & np.isfinite(pred)).sum()),
        "propagation_score": ps,
        "rmse_pred": rmse(truth, pred),
        "rmse_msis": rmse(truth, msis),
    }


def score_baselines(idx: pd.DataFrame | None = None, cache_path: Path = CACHE_PATH,
                    out_path: Path = OUT_PATH, drop_same_day_swarm_a: bool = False) -> pd.DataFrame:
    if idx is None:
        idx = build_index()
    cache = pd.read_parquet(cache_path)
    timeline = pd.read_parquet(TIMELINE_PATH)
    split = make_track_split(idx, "A", drop_same_day_swarm_a=drop_same_day_swarm_a)
    test_ids = set(split["roles"]["test"])
    test = idx.loc[idx["file_id"].isin(test_ids) & ~idx["orphan_density"]].copy()
    test["storm_kp5"] = _storm_flags(test, timeline)
    cache_test = _subset_frame(cache, test_ids)

    # t0 densities: forecast-valid (timestamp <= t0) and leaky (post-t0 fallback)
    persist_valid = {}
    persist_leaky = {}
    for _, row in test.iterrows():
        fid = int(row["file_id"])
        raw = _load_cleaned_density(row)
        persist_valid[fid] = persist_rho_from_series(raw["Timestamp"], raw[DENS_COL], row["t0"], leaky=False)
        persist_leaky[fid] = persist_rho_from_series(raw["Timestamp"], raw[DENS_COL], row["t0"], leaky=True)
    cache_test = cache_test.copy()
    cache_test["rho_t0"] = cache_test["file_id"].map(persist_valid)
    cache_test["rho_t0_leaky"] = cache_test["file_id"].map(persist_leaky)
    cache_test["rho_persist"] = persist_predictions(cache_test["rho_t0"].to_numpy(),
                                                    cache_test["rho_msis"].to_numpy())
    cache_test["rho_persist_leaky"] = persist_predictions(cache_test["rho_t0_leaky"].to_numpy(),
                                                          cache_test["rho_msis"].to_numpy())

    subsets = {
        "trackA_test": cache_test,
        "trackA_test_2024": _subset_frame(cache_test, set(test.loc[test["year"] == 2024, "file_id"])),
        "trackA_test_kp5": _subset_frame(cache_test, set(test.loc[test["storm_kp5"], "file_id"])),
    }
    rows = []
    coverage = {}
    for name, df in subsets.items():
        if df.empty:
            continue
        n_ids = int(df["file_id"].nunique())
        n_t0 = int(df.groupby("file_id")["rho_t0"].first().notna().sum())
        coverage[name] = {"n_samples": n_ids, "n_rho_t0": n_t0, "frac_rho_t0": n_t0 / n_ids if n_ids else float("nan")}
        print(f"  {name}: {n_t0}/{n_ids} samples have density at timestamp <= t0 "
              f"({coverage[name]['frac_rho_t0']:.3f})", flush=True)
        rows.append(_score_subset(name, "msis", df, df["rho_msis"].to_numpy()))
        rows.append(_score_subset(name, "persistence_leaky", df, df["rho_persist_leaky"].to_numpy()))
        rows.append(_score_subset(name, "persistence", df, df["rho_persist"].to_numpy()))
    out = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        prev = pd.read_csv(out_path)
        keep = prev.loc[~prev["model"].isin(["msis", "persistence", "persistence_leaky"])]
        out = pd.concat([out, keep], ignore_index=True)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"wrote {out_path}")
    _update_persist_numbers(coverage, out)
    return out


def _update_persist_numbers(coverage: dict, scores: pd.DataFrame,
                            path: Path = REPO / "reports" / "data_numbers.json") -> None:
    import json
    path = Path(path)
    N = json.loads(path.read_text()) if path.exists() else {}
    N["persist_competition_inputs"] = (
        "initial_states (elements+geodetic, no density) + 60d OMNI2 + 60d GOES; "
        "density file is the 72h target, not an inference input. "
        "Official devkit persistence is PersistenceMSIS, not observed density."
    )
    N["persist_observed_density_allowed_at_inference"] = False
    for name, c in coverage.items():
        N[f"persist_{name}_n_rho_t0"] = c["n_rho_t0"]
        N[f"persist_{name}_n_samples"] = c["n_samples"]
        N[f"persist_{name}_frac_rho_t0"] = c["frac_rho_t0"]
    for _, r in scores.iterrows():
        if r["model"] in {"persistence", "persistence_leaky"}:
            N[f"{r['model']}_{r['subset']}_ps"] = float(r["propagation_score"])
    path.write_text(json.dumps(N, indent=1, default=str) + chr(10))
    print(f"updated {path}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE_PATH)
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--drop-same-day-swarm-a", action="store_true")
    args = p.parse_args(argv)
    score_baselines(cache_path=args.cache, out_path=args.out,
                    drop_same_day_swarm_a=args.drop_same_day_swarm_a)


if __name__ == "__main__":
    main()
