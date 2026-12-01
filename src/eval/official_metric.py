"""Official STORM-AI Propagation Score (PS).

This is a cleaned copy of `baselines/evaluation.py` (the upstream file has an
IndentationError on `_pad_or_truncate`). Scoring semantics are unchanged:

- Align truth, MSIS, and prediction on each File ID's timestamps
- Pad or truncate arrays to the timestamp length (pad with NaN)
- Replace the 9.99e32 placeholder with NaN and drop rows with any NaN
- Per lead time (DeltaTime from the first timestamp of that sample):
  RMSE_pred and RMSE_MSIS, skill = 1 - RMSE_pred / RMSE_MSIS
- PS is the exponentially weighted average of skill, with weight 1 at the
  first lead time and epsilon (default 1e-5) at the last.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

PLACEHOLDER = 9.99e32
EPSILON = 1e-5


def _pad_or_truncate(array, target_length):
    """Adjusts the length of an array by padding with NaNs or truncating."""
    array = np.asarray(array, dtype=float)
    current_length = len(array)
    if current_length == target_length:
        return array
    if current_length < target_length:
        padding = np.full(target_length - current_length, np.nan)
        return np.concatenate([array, padding])
    return array[:target_length]


def _coerce_datetime(values) -> pd.DatetimeIndex:
    return pd.to_datetime(values, errors="coerce")


def prepare_combined_frame(ground_truth: dict, participant: dict) -> pd.DataFrame:
    """Build the official combined DataFrame from File-ID-keyed JSON dicts."""
    if set(ground_truth.keys()) != set(participant.keys()):
        raise ValueError("Mismatch between ground truth and participant data structure.")
    combined_data = []
    for file_id in ground_truth.keys():
        timestamps = _coerce_datetime(ground_truth[file_id]["Timestamp"])
        num_timestamps = len(timestamps)
        truth_density = _pad_or_truncate(ground_truth[file_id]["Orbit Mean Density (kg/m^3)"], num_timestamps)
        msis_density = _pad_or_truncate(ground_truth[file_id]["MSIS Orbit Mean Density (kg/m^3)"], num_timestamps)
        pred_density = _pad_or_truncate(participant[file_id]["Orbit Mean Density (kg/m^3)"], num_timestamps)
        file_df = pd.DataFrame({
            "FileID": [file_id] * num_timestamps,
            "Timestamp": timestamps,
            "TruthDensity": truth_density,
            "MSISDensity": msis_density,
            "PredictDensity": pred_density,
        })
        file_df["DeltaTime"] = (file_df["Timestamp"] - file_df["Timestamp"].iloc[0]).dt.total_seconds()
        combined_data.append(file_df)
    combined_df = pd.concat(combined_data, ignore_index=True)
    combined_df = combined_df.replace(PLACEHOLDER, np.nan)
    combined_df = combined_df.dropna(subset=["TruthDensity", "MSISDensity", "PredictDensity"])
    return combined_df


def lead_time_weights(delta_times, epsilon: float = EPSILON) -> np.ndarray:
    """Exponential early-lead weights used by the official Propagation Score.

    Weight is 1 at the first lead time and `epsilon` at the last. A single
    lead time gets weight 1. `delta_times` must be in ascending order.
    """
    dt = np.asarray(delta_times, dtype=float)
    if dt.size < 2:
        return np.ones_like(dt, dtype=float)
    total_duration = max(float(dt[-1] - dt[0]), 1e-12)
    decay_rate = -np.log(epsilon) / total_duration
    return np.exp(-decay_rate * (dt - dt[0]))


def score_combined(combined_df: pd.DataFrame, epsilon: float = EPSILON) -> float:
    """Propagation Score from an already-combined official DataFrame."""
    if combined_df.empty:
        return float(np.nan)
    df = combined_df.copy()
    df["MSIS_ErrorSq"] = (df["MSISDensity"] - df["TruthDensity"]) ** 2
    df["Pred_ErrorSq"] = (df["PredictDensity"] - df["TruthDensity"]) ** 2
    mse_grouped = df.groupby("DeltaTime")[["MSIS_ErrorSq", "Pred_ErrorSq"]].mean()
    rmse_df = mse_grouped.apply(np.sqrt)
    rmse_df.columns = ["MSIS_RMSE", "Pred_RMSE"]
    weights = lead_time_weights(rmse_df.index.values, epsilon=epsilon)
    rmse_df["MSIS_RMSE"] = rmse_df["MSIS_RMSE"].replace(0, 1e-32)
    rmse_df["Skill"] = 1 - (rmse_df["Pred_RMSE"] / rmse_df["MSIS_RMSE"])
    skill_scores = rmse_df["Skill"].values
    if np.all(np.isnan(skill_scores)):
        return float(np.nan)
    return float(np.average(skill_scores, weights=weights))


def propagation_score(truth, pred, msis, timestamps, file_ids, epsilon: float = EPSILON) -> float:
    """PS from aligned arrays (one row per sample-time). Empty after NaN drop → NaN."""
    df = pd.DataFrame({
        "FileID": np.asarray(file_ids),
        "Timestamp": _coerce_datetime(timestamps),
        "TruthDensity": np.asarray(truth, dtype=float),
        "MSISDensity": np.asarray(msis, dtype=float),
        "PredictDensity": np.asarray(pred, dtype=float),
    })
    df = df.replace(PLACEHOLDER, np.nan)
    df = df.dropna(subset=["TruthDensity", "MSISDensity", "PredictDensity"])
    if df.empty:
        return float(np.nan)
    parts = []
    for _, g in df.groupby("FileID", sort=False):
        g = g.sort_values("Timestamp").copy()
        g["DeltaTime"] = (g["Timestamp"] - g["Timestamp"].iloc[0]).dt.total_seconds()
        parts.append(g)
    return score_combined(pd.concat(parts, ignore_index=True), epsilon=epsilon)


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float(np.nan)
    return float(np.sqrt(np.mean((y_pred[mask] - y_true[mask]) ** 2)))


class DensityModelEvaluator:
    def __init__(self, ground_truth_file, participant_file):
        self.ground_truth = self._load_json(ground_truth_file)
        self.participant = self._load_json(participant_file)
        if not self._validate_data():
            raise ValueError("Mismatch between ground truth and participant data structure.")

    def _load_json(self, file_path):
        with open(file_path, "r") as f:
            return json.load(f)

    def _validate_data(self):
        return set(self.ground_truth.keys()) == set(self.participant.keys())

    def _pad_or_truncate(self, array, target_length):
        return _pad_or_truncate(array, target_length)

    def _prepare_dataframe(self):
        return prepare_combined_frame(self.ground_truth, self.participant)

    def score(self, epsilon=EPSILON):
        return score_combined(self._prepare_dataframe(), epsilon=epsilon)


def run_evaluator(ground_truth_path=None, participant_path=None):
    evaluator = DensityModelEvaluator(ground_truth_path, participant_path)
    ps = evaluator.score()
    print(f"Propagation Score (PS): {ps:.6f}")
    return ps


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground_truth", type=str, required=True)
    parser.add_argument("--participant", type=str, required=True)
    args = parser.parse_args(argv)
    run_evaluator(args.ground_truth, args.participant)


if __name__ == "__main__":
    main()
