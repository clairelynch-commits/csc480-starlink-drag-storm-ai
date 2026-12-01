"""Track A (official) and Track B (blocked-time) splits.

Roles come from `build_index` (including `dropped_gap` when
DROP_GAP_FROM_TRAIN is True, and Track B's 7-day buffer before 2024).

Leakage option: drop Swarm-A training samples that share a calendar day
with a Swarm-C test sample. `make_splits(..., drop_same_day_swarm_a=...)`
reports both versions when called from the CLI.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from src.data.storm_ai import BUFFER, REPO, build_index

# Default is False so Track A matches the official leaky split unless asked.
DROP_SAME_DAY_SWARM_A = False
BUFFER_DAYS = int(BUFFER / pd.Timedelta(days=1))


def same_day_swarm_a_train_ids(idx: pd.DataFrame, track_col: str) -> set[int]:
    """Swarm-A *train* file IDs whose t0 date matches a Swarm-C *test* t0."""
    train = idx.loc[(idx[track_col] == "train") & (idx["satellite"] == "Swarm-A")]
    test_c = idx.loc[(idx[track_col] == "test") & (idx["satellite"] == "Swarm-C")]
    days = set(pd.to_datetime(test_c["t0"]).dt.normalize())
    hit = train.loc[pd.to_datetime(train["t0"]).dt.normalize().isin(days)]
    return set(hit["file_id"].astype(int))


def apply_same_day_swarm_a_drop(idx: pd.DataFrame, track_col: str) -> pd.DataFrame:
    """Copy of idx with same-day Swarm-A train rows relabeled `dropped_leakage`."""
    out = idx.copy()
    drop = same_day_swarm_a_train_ids(out, track_col)
    out.loc[out["file_id"].isin(drop) & (out[track_col] == "train"), track_col] = "dropped_leakage"
    return out


def _roles(idx: pd.DataFrame, track_col: str) -> dict[str, list[int]]:
    roles = {}
    for role, g in idx.groupby(track_col, observed=False):
        roles[str(role)] = sorted(int(i) for i in g.loc[~g["orphan_density"], "file_id"])
    return roles


def _counts(roles: dict[str, list[int]]) -> dict[str, int]:
    return {k: len(v) for k, v in roles.items()}


def make_track_split(idx: pd.DataFrame, track: str, drop_same_day_swarm_a: bool = DROP_SAME_DAY_SWARM_A) -> dict:
    """Return role -> file_id lists for Track A or B.

    `track` is 'A' or 'B'. When drop_same_day_swarm_a is True, Swarm-A training
    samples on a Swarm-C test day are moved to `dropped_leakage`.
    """
    col = "trackA_role" if track.upper() == "A" else "trackB_role"
    used = apply_same_day_swarm_a_drop(idx, col) if drop_same_day_swarm_a else idx
    roles = _roles(used, col)
    return {
        "track": f"track{track.upper()}",
        "drop_same_day_swarm_a": bool(drop_same_day_swarm_a),
        "buffer_days": BUFFER_DAYS,
        "roles": roles,
        "counts": _counts(roles),
        "n_dropped_leakage": len(roles.get("dropped_leakage", [])),
    }


def make_splits(idx: pd.DataFrame | None = None, drop_same_day_swarm_a: bool | None = None) -> dict:
    """Build Track A and Track B splits. If drop_same_day_swarm_a is None, include both variants."""
    if idx is None:
        idx = build_index()
    variants = [False, True] if drop_same_day_swarm_a is None else [bool(drop_same_day_swarm_a)]
    out = {"n_samples": int((~idx["orphan_density"]).sum())}
    for track in ("A", "B"):
        for flag in variants:
            key = f"track{track}" + ("_no_swarma_sameday" if flag else "_official_roles")
            out[key] = {k: v for k, v in make_track_split(idx, track, drop_same_day_swarm_a=flag).items()
                        if k != "roles"}
            out[key]["roles"] = make_track_split(idx, track, drop_same_day_swarm_a=flag)["roles"]
    return out


def split_summary(idx: pd.DataFrame | None = None) -> pd.DataFrame:
    """One-row-per-variant count table (both leakage options)."""
    if idx is None:
        idx = build_index()
    rows = []
    for track in ("A", "B"):
        for flag in (False, True):
            s = make_track_split(idx, track, drop_same_day_swarm_a=flag)
            rows.append({
                "track": s["track"],
                "drop_same_day_swarm_a": s["drop_same_day_swarm_a"],
                "train": s["counts"].get("train", 0),
                "test": s["counts"].get("test", 0),
                "dropped_gap": s["counts"].get("dropped_gap", 0),
                "dropped_leakage": s["counts"].get("dropped_leakage", 0),
                "buffer": s["counts"].get("buffer", 0),
                "unused": s["counts"].get("unused", 0),
            })
    return pd.DataFrame(rows)


def file_ids(split: dict, role: str) -> list[int]:
    return list(split["roles"].get(role, []))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true", help="print counts as JSON")
    args = p.parse_args(argv)
    idx = build_index()
    tab = split_summary(idx)
    if args.json:
        print(json.dumps(tab.to_dict(orient="records"), indent=1))
    else:
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
