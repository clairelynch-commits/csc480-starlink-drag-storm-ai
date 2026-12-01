"""Score MSIS-only and persistence baselines with the official Propagation Score."""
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


def _persistence_value(row: pd.Series, rho_obs: np.ndarray) -> float:
    """Last known density at t0 if the raw file has it, else first finite target."""
    raw = load_density(row["density_path"], trim=False)
    raw, _ = clean_density(raw)
    t0 = pd.Timestamp(row["t0"])
    at = raw.loc[raw["Timestamp"] == t0, DENS_COL]
    if len(at) and np.isfinite(at.iloc[0]):
        return float(at.iloc[0])
    before = raw.loc[raw["Timestamp"] <= t0, DENS_COL].dropna()
    if len(before):
        return float(before.iloc[-1])
    finite = rho_obs[np.isfinite(rho_obs)]
    return float(finite[0]) if len(finite) else np.nan


def _subset_frame(cache: pd.DataFrame, file_ids: set[int]) -> pd.DataFrame:
    return cache.loc[cache["file_id"].isin(file_ids)].copy()


def _score_subset(name: str, model: str, df: pd.DataFrame, pred: np.ndarray) -> dict:
    truth, msis = df["rho_obs"].to_numpy(), df["rho_msis"].to_numpy()
    ps = propagation_score(truth, pred, msis, df["Timestamp"], df["file_id"])
    return {
        "model": model,
        "subset": name,
        "n_samples": int(df["file_id"].nunique()),
        "n_points": int(np.isfinite(truth) & np.isfinite(msis) & np.isfinite(pred)).sum()
        if False else int((np.isfinite(truth) & np.isfinite(msis) & np.isfinite(pred)).sum()),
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

    # persistence constant per file_id
    persist = {}
    for _, row in test.iterrows():
        sub = cache_test.loc[cache_test["file_id"] == row["file_id"], "rho_obs"].to_numpy()
        persist[int(row["file_id"])] = _persistence_value(row, sub)
    cache_test = cache_test.copy()
    cache_test["rho_persist"] = cache_test["file_id"].map(persist)

    subsets = {
        "trackA_test": cache_test,
        "trackA_test_2024": _subset_frame(cache_test, set(test.loc[test["year"] == 2024, "file_id"])),
        "trackA_test_kp5": _subset_frame(cache_test, set(test.loc[test["storm_kp5"], "file_id"])),
    }
    rows = []
    for name, df in subsets.items():
        if df.empty:
            continue
        rows.append(_score_subset(name, "msis", df, df["rho_msis"].to_numpy()))
        rows.append(_score_subset(name, "persistence", df, df["rho_persist"].to_numpy()))
    out = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"wrote {out_path}")
    return out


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
