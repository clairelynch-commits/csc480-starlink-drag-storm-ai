"""LaTeX table snippets for reports/progress_report/ from result files (no hand-typed numbers).

    python -m src.viz.report_tables
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.storm_ai import REPO
from src.viz.progress_figures import LABEL, ORDER

RES = REPO / "results"
OUT = REPO / "reports" / "progress_report" / "tables"
SUBS = ["trackB_test", "trackB_test_2024", "trackB_test_kp5", "trackB_test_gannon"]


def _pm(v, digits=4):
    v = pd.Series(v).dropna()
    if v.empty:
        return "--"
    if len(v) == 1:
        return f"{v.iloc[0]:+.{digits}f}"
    return f"${v.mean():+.{digits}f} \\pm {v.std(ddof=1):.{digits}f}$"


def original_ablation():
    d = pd.read_csv(RES / "track_b_sdi.csv")
    d = d.loc[~d["drop_same_day_swarm_a"].astype(bool)]
    p = d.pivot_table(index=["seed", "subset"], columns="use_sdi", values="propagation_score").reset_index()
    p["delta"] = p[True] - p[False]
    n = d.drop_duplicates("subset").set_index("subset")["n_samples"]
    names = {"trackB_test": "All test", "trackB_test_2024": "2024", "trackB_test_kp5": "Kp$\\geq$5",
             "trackB_test_gannon": "Gannon week"}
    lines = ["\\begin{tabular}{lrccc}", "\\toprule",
             "Subset & $n$ & PS without SDI & PS with SDI & $\\Delta$PS \\\\", "\\midrule"]
    for s in SUBS:
        g = p.loc[p["subset"] == s]
        lines.append(f"{names[s]} & {int(n[s]):,} & {g[False].mean():.3f} & {g[True].mean():.3f} & {_pm(g['delta'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_original_ablation.tex").write_text("\n".join(lines) + "\n")


def _neg(x: str) -> str:
    return x.replace("-", "$-$")


def sea_peak_0_72() -> pd.Series:
    """Hour (0-72 h after the Kp peak) of the maximum of the mean superposed-epoch response."""
    sea = pd.read_csv(RES / "sdi_estimators_superposed.csv")
    m = sea.groupby(["estimator", "hours"])["value"].mean().reset_index()
    m = m.loc[(m["hours"] >= 0) & (m["hours"] <= 72)]
    return m.loc[m.groupby("estimator")["value"].idxmax()].set_index("estimator")["hours"]


def _dps_cells(split):
    p = RES / "track_b_sdi_estimators.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p).drop_duplicates(["estimator", "seed", "subset", "split", "use_sdi"], keep="last")
    d = d.loc[(d["split"] == split) & d["use_sdi"].astype(bool)]
    return {(e, sub): g["delta_ps"].dropna().values for (e, sub), g in d.groupby(["estimator", "subset"])}


def _k(v):
    """mean +- SD in 1e-3 PS units (needs >=2 seeds)."""
    if v is None or len(v) == 0:
        return "n/a"
    if len(v) == 1:
        return f"{1e3 * v[0]:+.1f}$^{{\\dagger}}$"
    return f"{1e3 * v.mean():+.1f} $\\pm$ {1e3 * v.std(ddof=1):.1f}"


def estimator_metrics():
    m = pd.read_csv(RES / "sdi_estimators_metrics.csv").set_index("estimator")
    mr = pd.read_csv(RES / "sdi_estimators_model_resid.csv").set_index("estimator") \
        if (RES / "sdi_estimators_model_resid.csv").exists() else None
    off, nol = _dps_cells("official"), _dps_cells("noleak")
    allnames = set(m.index) | {e for e, _ in off}
    names = [n for n in ORDER if n in allnames] + sorted(n for n in allnames if n not in ORDER)
    lines = ["\\begin{tabular}{lrrrcrrrrrr}", "\\toprule",
             " & \\multicolumn{3}{c}{Storm response} & \\multicolumn{3}{c}{Partial $r$ $\\mid$ OMNI2} & $r$ with & "
             "\\multicolumn{3}{c}{$\\Delta$PS ($10^{-3}$), 5 seeds} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){9-11}",
             "Estimator & Gannon & Quiet & SNR & all [95\\% CI] & storm & test & model & all & Gannon & all, \\\\"
             .replace("all, \\\\", "all$^\\ddagger$ \\\\"),
             " & (m/day) & (m/day) & & & & & error & & wk & no-leak \\\\", "\\midrule"]
    for n in names:
        lab = LABEL.get(n, n.replace("_", "\\_"))
        if n.endswith("_nb"):
            lab = LABEL.get(n[:-3], n[:-3]) + ", no B$^*$ mask"
        if n in m.index:
            r = m.loc[n]
            mm = (f"{mr.loc[n, 'r_model_err_test']:+.2f}" if mr is not None and n in mr.index else "--")
            left = _neg(f"{r['gannon_amp']:.1f} & {r['quiet_std']:.1f} & {r['gannon_snr']:.1f} & "
                        f"{r['partial_all']:+.3f} [{r['partial_all_lo']:+.2f}, {r['partial_all_hi']:+.2f}] & "
                        f"{r['partial_storm']:+.3f} & {r['partial_test']:+.3f} & {mm}")
        else:
            left = "-- & -- & -- & -- & -- & -- & --"
        cells = " & ".join(_neg(_k(c.get((n, sub)))) for c, sub in
                           ((off, "trackB_test"), (off, "trackB_test_gannon"), (nol, "trackB_test")))
        lines.append(lab + " & " + left + " & " + cells + " \\\\")
        if n in ("ols7", "kalman_infl", "const_llt", "rawseq"):
            lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_estimators.tex").write_text("\n".join(lines) + "\n")


def estimator_ablation(split="official"):
    p = RES / "track_b_sdi_estimators.csv"
    if not p.exists():
        return
    d = pd.read_csv(p).drop_duplicates(["estimator", "seed", "subset", "split", "use_sdi"], keep="last")
    d = d.loc[(d["split"] == split) & d["use_sdi"].astype(bool)]
    if d.empty:
        return
    names = [n for n in ORDER + sorted(set(d["estimator"]) - set(ORDER)) if n in set(d["estimator"])]
    lines = ["\\begin{tabular}{lcccccr}", "\\toprule",
             "Estimator & seeds & $\\Delta$PS all & $\\Delta$PS 2024 & $\\Delta$PS Kp$\\geq$5 & $\\Delta$PS Gannon & SDI gain \\\\",
             "\\midrule"]
    for n in names:
        g = d.loc[d["estimator"] == n]
        k = g["seed"].nunique()
        cells = [_pm(g.loc[g["subset"] == s, "delta_ps"], 4 if s != "trackB_test_gannon" else 3) for s in SUBS]
        gain = g.drop_duplicates("seed")["sdi_gain_frac"].mean() * 100
        lab = LABEL.get(n, n)
        if n.endswith("_nb"):
            lab = LABEL.get(n[:-3], n[:-3]) + ", no B$^*$ mask"
        lines.append(f"{lab} & {k} & " + " & ".join(cells) + f" & {gain:.1f}\\% \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"tab_ablation{'' if split == 'official' else '_' + split}.tex").write_text("\n".join(lines) + "\n")


def ablation_text():
    """Data-driven prose for the ablation section (no hand-typed numbers). Units: 1e-3 PS."""
    p = RES / "track_b_sdi_estimators.csv"
    if not p.exists():
        return
    d = pd.read_csv(p).drop_duplicates(["estimator", "seed", "subset", "split", "use_sdi"], keep="last")
    d = d.loc[d["use_sdi"].astype(bool)]
    names_sp = {"official": "Official split", "noleak": "No-leak split"}
    out = []
    for split in ("official", "noleak"):
        g = d.loc[d["split"] == split]
        if g.empty:
            continue
        st = g.groupby(["estimator", "subset"])["delta_ps"].agg(
            mean="mean", sd=lambda v: v.std(ddof=1), npos=lambda v: int((v > 0).sum()), n="count").reset_index()
        n_est = st["estimator"].nunique()
        a = st.loc[st["subset"] == "trackB_test"].sort_values("mean", ascending=False)
        pos = a.loc[a["mean"] > 0]
        items = ", ".join(f"{LABEL.get(r.estimator, r.estimator)} ${1e3 * r.mean:+.1f} \\pm {1e3 * r.sd:.1f}$ "
                          f"({r.npos} of {r.n} seeds)" for r in pos.itertuples())
        all5 = st.loc[(st["npos"] == st["n"]) & (st["mean"] > 0)]
        gan = st.loc[st["subset"] == "trackB_test_gannon"]
        kp = st.loc[st["subset"] == "trackB_test_kp5"]
        txt = (f"{names_sp[split]} ({n_est} estimators, $10^{{-3}}$ PS units): mean $\\Delta$PS on all test samples is "
               f"positive for {len(pos)}" + (f": {items}." if len(pos) else ".") +
               f" Estimator--subset pairs with a gain on all five seeds: {len(all5)}."
               f" Seed-to-seed SD on all test samples ranges {1e3 * a['sd'].min():.1f}--{1e3 * a['sd'].max():.1f}."
               f" At Kp$\\geq$5 the mean is positive for {int((kp['mean'] > 0).sum())} of {len(kp)}"
               f" (largest ${1e3 * kp['mean'].max():+.1f}$); in the Gannon week for {int((gan['mean'] > 0).sum())} of"
               f" {len(gan)} (range ${1e3 * gan['mean'].min():+.1f}$ to ${1e3 * gan['mean'].max():+.1f}$).")
        out.append(txt)
    (OUT / "ablation_text.tex").write_text("\n\n".join(out) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original_ablation()
    estimator_metrics()
    estimator_ablation("official")
    estimator_ablation("noleak")
    ablation_text()
    print(f"wrote tables to {OUT}")


if __name__ == "__main__":
    main()
