"""How many satellites and which altitude band does the SDI need?

Uses only the 150 satellites already in data/starlink/gp_history.parquet (no download).
1. Shell: where the TLE mean altitudes sit, and whether the index band (530-565 km)
   versus narrower bands changes the series.
2. Convergence: the constellation median of n randomly drawn satellites versus the
   median of all 150, for the original 7-day OLS, the TLE-pair rate and the TLE ndot rate.
   Each satellite's rate and quiet baseline use only that satellite's own TLEs, so a subset
   median is exactly what the same index would be with fewer satellites (no min_sats gate,
   compared on bins where the full index is defined).
3. Satellites per 12 h bin (unmasked, usable) against the min_sats = 20 gate.

Writes results/sdi_coverage_shell.csv, sdi_coverage_n.csv, sdi_coverage_counts.csv.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.starlink import sdi_estimators as E
from src.starlink.inspect import load_gp
from src.starlink.sdi import TIMELINE_PATH, SHELL_ALT_KM, mask_maneuvers
from src.starlink.sdi_eval import quiet_noise, storm_response

RES = E.REPO / "results"
NAMES = ("ols7", "pair1", "ndot")
EVAL_FROM = pd.Timestamp("2021-01-01")   # after orbit raising; comparisons use bins from here on
N_GRID = (5, 10, 25, 50, 75, 100, 125)
N_DRAWS = 200


def per_sat_anomaly(name: str, sats: dict, bins, kp_bins) -> pd.DataFrame:
    """Per-satellite quiet-normalized rate (m/day) at each bin end; same steps as build_index_series."""
    kind, kw, all_ep = E.ESTIMATORS[name]
    t_days = E.days_since(bins)
    parts = []
    for norad, sat in sats.items():
        first, last = sat["ep"][0], sat["ep"][-1]
        m = (t_days >= first) & (t_days <= last + E.MAX_AGE_DAYS)
        if not m.any():
            continue
        r = E.sat_rates(sat, t_days[m], kind, kw, all_ep, None)
        parts.append(pd.DataFrame({"NORAD_CAT_ID": norad, "t": bins[m], "drag": -r * 1000.0}))
    sb = pd.concat(parts, ignore_index=True)
    sb = sb.loc[np.isfinite(sb["drag"])]
    return E.quiet_normalize(sb, kp_bins)[["NORAD_CAT_ID", "t", "drag_anom"]]


def median_index(w: pd.DataFrame, ids=None, min_sats: int = 1) -> pd.DataFrame:
    """w: bins x satellites matrix of drag_anom."""
    x = w if ids is None else w[list(ids)]
    n = x.notna().sum(axis=1)
    s = x.median(axis=1)
    s[n < min_sats] = np.nan
    return pd.DataFrame({"t": x.index, "sdi": s.to_numpy(), "sdi_n": n.to_numpy()})


def summarize(sdi: pd.DataFrame, timeline: pd.DataFrame) -> dict:
    return {"gannon_amp": storm_response(sdi, timeline)["gannon_amp"], **{
        k: v for k, v in quiet_noise(sdi, timeline).items() if k in ("quiet_std", "quiet_robust_std")}}


def shell_table(gp: pd.DataFrame, timeline, bins_kp) -> pd.DataFrame:
    rows = []
    alt = gp["alt_km"]
    for lo, hi in ((530, 565), (540, 560), (545, 550)):
        rows.append({"kind": "epoch_share", "band": f"{lo}-{hi}", "value": float(((alt >= lo) & (alt <= hi)).mean())})
    rows.append({"kind": "alt_median_km", "band": "all", "value": float(alt.median())})
    inb = alt[(alt >= 530) & (alt <= 565)]
    rows.append({"kind": "alt_median_km", "band": "530-565", "value": float(inb.median())})
    rows.append({"kind": "alt_p5_km", "band": "530-565", "value": float(inb.quantile(.05))})
    rows.append({"kind": "alt_p95_km", "band": "530-565", "value": float(inb.quantile(.95))})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws", type=int, default=N_DRAWS)
    p.add_argument("--seed", type=int, default=480)
    args = p.parse_args(argv)
    gp = mask_maneuvers(load_gp())
    timeline = pd.read_parquet(TIMELINE_PATH)
    rng = np.random.default_rng(args.seed)

    base = E.shell_satellites(gp)
    bins = E.default_bins(base)
    kp_bins = E.bin_kp(timeline, bins)

    # 1. shell
    shell = shell_table(gp, timeline, kp_bins)
    band_rows = []
    refs = {}
    for label, band in (("530-565", SHELL_ALT_KM), ("540-560", (540.0, 560.0)), ("545-550", (545.0, 550.0))):
        sats = E.shell_satellites(gp, band)
        for name in NAMES:
            w = per_sat_anomaly(name, sats, bins, kp_bins).pivot(index="t", columns="NORAD_CAT_ID", values="drag_anom")
            s = median_index(w, min_sats=20)
            if label == "530-565":
                refs[name] = s.set_index("t")["sdi"]
            ref = refs[name]
            cur = s.set_index("t")["sdi"].reindex(ref.index)
            ok = ref.notna() & cur.notna() & (ref.index >= EVAL_FROM)
            band_rows.append({"name": name, "band": label, "n_epochs": int(sum(len(v["ep"]) for v in sats.values())),
                              "corr_with_530_565": float(np.corrcoef(ref[ok], cur[ok])[0, 1]),
                              "median_abs_diff": float((ref[ok] - cur[ok]).abs().median()),
                              "bins": int(cur.notna().sum()), **summarize(s, timeline)})
        print("band", label, flush=True)
    pd.concat([shell, pd.DataFrame(band_rows).assign(kind="band_effect")]).to_csv(RES / "sdi_coverage_shell.csv", index=False)

    # 2. n convergence and 3. counts
    n_rows, c_rows = [], []
    ids_all = sorted(base)
    for name in NAMES:
        w = per_sat_anomaly(name, base, bins, kp_bins).pivot(index="t", columns="NORAD_CAT_ID", values="drag_anom")
        full = median_index(w, min_sats=20)
        saved = E.load_estimator(name) if name != "pair1" or True else None
        chk = saved.set_index("t")["sdi"].reindex(full["t"]).to_numpy()
        ok = np.isfinite(chk) & np.isfinite(full["sdi"].to_numpy())
        assert np.allclose(chk[ok], full["sdi"].to_numpy()[ok], atol=1e-6), f"{name}: rebuild differs from saved index"
        ref = full.set_index("t")["sdi"]
        valid = ref.notna() & (ref.index >= EVAL_FROM)
        f21 = full.copy()
        f21.loc[f21["t"] < EVAL_FROM, "sdi"] = np.nan
        n_rows.append({"name": name, "n": len(ids_all), "stat": "full", "corr": 1.0, **summarize(f21, timeline)})
        for n in N_GRID:
            res = []
            for _ in range(args.draws):
                ids = rng.choice(ids_all, size=n, replace=False)
                s = median_index(w, ids)
                s.loc[~s["t"].isin(ref.index[valid]), "sdi"] = np.nan
                cur = s.set_index("t")["sdi"].reindex(ref.index)
                ok = valid & cur.notna()
                res.append({"corr": float(np.corrcoef(ref[ok], cur[ok])[0, 1]),
                            "rmse": float(np.sqrt(np.mean((ref[ok] - cur[ok]) ** 2))), **summarize(s, timeline)})
            r = pd.DataFrame(res)
            for col in r.columns:
                for q, lab in ((0.05, "p05"), (0.5, "median"), (0.95, "p95")):
                    n_rows.append({"name": name, "n": n, "stat": f"{col}_{lab}", "value": float(r[col].quantile(q))})
        print("n-grid", name, flush=True)
        # counts: usable satellites per bin
        cnt = full.set_index("t")["sdi_n"]
        tl = timeline.copy()
        tl["Timestamp"] = E._to_naive(tl["Timestamp"]).astype("datetime64[ns]")
        for lab, (s0, s1) in (("all", (cnt.index.min(), cnt.index.max())),
                              ("2021-2024", (EVAL_FROM, pd.Timestamp("2024-12-31"))),
                              ("2024", (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))),
                              ("gannon", (pd.Timestamp("2024-05-10"), pd.Timestamp("2024-05-17")))):
            c = cnt[(cnt.index >= s0) & (cnt.index <= s1)]
            c_rows.append({"name": name, "window": lab, "median": float(c.median()), "p05": float(c.quantile(.05)),
                           "min": float(c.min()), "share_below_20": float((c < 20).mean()), "bins": int(len(c))})
        kw = tl.loc[(tl["Timestamp"] >= "2024-05-10") & (tl["Timestamp"] <= "2024-05-17")]
        kt = kw.loc[kw["Kp"].idxmax(), "Timestamp"]
        d1 = cnt[(cnt.index > kt + pd.Timedelta(hours=12)) & (cnt.index <= kt + pd.Timedelta(hours=36))]
        c_rows.append({"name": name, "window": "gannon_day+1", "median": float(d1.median()), "p05": float(d1.quantile(.05)),
                       "min": float(d1.min()), "share_below_20": float((d1 < 20).mean()), "bins": int(len(d1))})
    pd.DataFrame(n_rows).to_csv(RES / "sdi_coverage_n.csv", index=False)
    pd.DataFrame(c_rows).to_csv(RES / "sdi_coverage_counts.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
