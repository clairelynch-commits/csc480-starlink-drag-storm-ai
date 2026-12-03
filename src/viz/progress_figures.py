"""Figures for the progress report (reports/progress_report/). PDF + PNG in reports/figures/.

Every plotted number is read from files produced by the project code:
results/baselines.csv, results/sdi_estimators_*.csv, results/track_b_sdi_estimators.csv,
results/sdi_maneuver_superposed.csv, results/density_superposed.csv,
data/interim/sdi.parquet, data/interim/sdi_estimators/*.parquet, data/starlink/gp_history.parquet.

    python -m src.viz.progress_figures            # all figures
    python -m src.viz.progress_figures --only gannon_window
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.storm_ai import REPO
from src.starlink.sdi_eval import load_series
from src.starlink.sdi_estimators import TIMELINE_PATH, _to_naive

FIG_DIR = REPO / "reports" / "figures"
RES = REPO / "results"
WIDTH = 6.3   # in, article text width (1 in margins) so figure fonts print at true size

# Okabe-Ito colorblind-safe palette, with lighter/darker tints inside one family
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
STORM_SHADE = dict(color=OI["yellow"], alpha=0.35, lw=0)     # storm intervals, every figure
KP_FILL = "0.86"

LABEL = {
    "ols7_orig": "OLS 7 d (original)",
    "ols7": "OLS 7 d (causal quiet flag)",
    "ols3": "OLS 3 d",
    "ewls1": "Exp.-weighted LS, $h$=1 d",
    "ewls2": "Exp.-weighted LS, $h$=2 d",
    "hinge7": "Piecewise linear (1 break)",
    "quad7": "Local quadratic",
    "kalman": "Kalman, MLE $q$",
    "kalman_infl": "Kalman, maneuver-inflate",
    "kalman3": "Kalman + acceleration",
    "kalman_q1e-5": r"Kalman, $q$=10$^{-5}$",
    "kalman_q1e-4": r"Kalman, $q$=10$^{-4}$",
    "kalman_q1e-3": r"Kalman, $q$=10$^{-3}$",
    "pair1": "TLE-pair rate, 1 d",
    "ndot": r"TLE $\dot n$ field",
    "const_ll": "Constellation KF (level)",
    "const_llt": "Constellation KF (trend)",
    "rawseq": "Raw 7-d sequence (14 features)",
}
COLOR = {
    "ols7_orig": OI["black"], "ols7": "#555555", "ols3": OI["grey"],
    "ewls1": OI["blue"], "ewls2": OI["sky"], "hinge7": OI["green"], "quad7": "#7FCEB8",
    "kalman": "#A9467F", "kalman_infl": "#E3B5D0", "kalman3": "#6B2550",
    "kalman_q1e-5": "#DDA3C4", "kalman_q1e-4": OI["purple"], "kalman_q1e-3": "#8C3A6B",
    "pair1": OI["vermillion"], "ndot": OI["orange"], "const_ll": "#8A7A00", "const_llt": "#C9BC4A",
    "rawseq": "#2B5D7D",
}
ORDER = ["ols7_orig", "ols7", "ols3", "ewls2", "ewls1", "hinge7", "quad7", "kalman", "kalman_q1e-5",
         "kalman_q1e-4", "kalman_q1e-3", "kalman3", "kalman_infl", "pair1", "ndot", "const_ll", "const_llt",
         "rawseq", "ols7_nb", "ewls2_nb", "ewls1_nb", "hinge7_nb", "kalman_q1e-4_nb", "pair1_nb", "ndot_nb"]
for _n in ("ols7", "ewls2", "ewls1", "hinge7", "kalman_q1e-4", "pair1", "ndot"):
    LABEL[f"{_n}_nb"] = LABEL[_n] + r", no B$^*$ mask"
    COLOR[f"{_n}_nb"] = COLOR[_n]
FOCUS = ["ols7_orig", "ewls1", "hinge7", "kalman_q1e-4", "ndot", "const_ll"]


def style():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "legend.fontsize": 6.8, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "legend.frameon": False,
        "axes.grid": False, "pdf.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.titlelocation": "left",
        "axes.titleweight": "normal", "figure.dpi": 150,
    })


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {FIG_DIR / name}.pdf/.png", flush=True)


def timeline() -> pd.DataFrame:
    tl = pd.read_parquet(TIMELINE_PATH)
    tl["Timestamp"] = _to_naive(tl["Timestamp"]).astype("datetime64[ns]")
    return tl.sort_values("Timestamp")


# ------------------------------------------------------------------ F2
def fig_models():
    b = pd.read_csv(RES / "baselines.csv")
    models = [("lgbm_track_a", "LightGBM (1 seed)", OI["blue"]), ("gru_track_a", "GRU (1 seed)", OI["vermillion"]),
              ("persistence", "density persistence (not legal)", "0.8")]
    subsets = [("trackA_test", "All official\n($n$=1,810)"), ("trackA_test_2024", "2024 only, clean\n($n$=463)"),
               ("trackA_test_kp5", "Storm, Kp$\\geq$5\n($n$=366)")]
    fig, ax = plt.subplots(figsize=(WIDTH * 0.6, 2.0))
    x = np.arange(len(subsets))
    w = 0.26
    for i, (m, lab, c) in enumerate(models):
        vals = [float(b.loc[(b.model == m) & (b.subset == s), "propagation_score"].iloc[0]) for s, _ in subsets]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=c, label=lab,
                      hatch="////" if m == "persistence" else None, edgecolor="white" if m == "persistence" else None)
        for xb, v in zip(x + (i - 1) * w, vals):
            ax.text(xb, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, [s[1] for s in subsets])
    ax.set_ylabel("Propagation Score")
    ax.set_ylim(0, 0.85)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.text(0.99, 0.02, "MSIS = 0", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color="0.3")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.18), fontsize=6)
    save(fig, "fig_models")


# ------------------------------------------------------------------ F3
def fig_window_sim():
    """Synthetic storm (src/starlink/sdi_simulation.py): the window mechanism with a known rate."""
    from src.starlink import sdi_simulation as S
    sim = pd.read_csv(RES / "sdi_window_simulation.csv")
    rng = np.random.default_rng(7)
    ep = S.epochs(rng, t_start=-9.0, t_end=6.0)
    a = S.true_a(ep) + rng.normal(0, S.SIGMA_M / 1000, len(ep))
    tt = np.linspace(-9, 6, 600)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.3})
    ax = axes[0]
    ref = S.true_a(np.array([0.0]))[0]
    ax.plot(ep, (a - ref) * 1000, ".", ms=2.5, color="0.6", label="TLE-like samples ($\\sigma$=18 m)")
    ax.plot(tt, (S.true_a(tt) - ref) * 1000, color="0.2", lw=1.0, label="true $a(t)$")
    ends = [0.5, 1.5, 3.5]
    cols = ["#F2C76E", OI["orange"], "#8F5A00"]
    for e, c in zip(ends, cols):
        x = np.linspace(e - 7, e, 50)
        xa = np.linspace(e - 7, e, 400)
        p = np.polyfit(xa, (S.true_a(xa) - ref) * 1000, 1)
        ax.plot(x, np.polyval(p, x), color=c, lw=1.6, label=f"7-d OLS on true $a$, end +{e:g} d: {-p[0]:.0f} m/day")
    ax.axvspan(0, 2, zorder=0, **STORM_SHADE)
    ax.set_xlabel("Days since storm onset")
    ax.set_ylabel("$a - a(0)$ (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=5.8)
    ax.set_title("(a) Window fits on one satellite", loc="left")
    ax = axes[1]
    ax.axvspan(0, 2, zorder=0, **STORM_SHADE)
    ax.plot(sim["t_days"], sim["true"], color="0.55", lw=2.4, label="true excess rate")
    for n in ["ols7", "hinge7", "ewls1", "kalman_q1e-4", "pair1"]:
        ax.plot(sim["t_days"], sim[n], color="black" if n == "ols7" else COLOR[n], lw=1.4 if n == "ols7" else 1.0,
                label="OLS 7 d" if n == "ols7" else LABEL[n])
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlim(-3, 8)
    ax.set_xlabel("Days since storm onset")
    ax.set_ylabel("Excess decay (m/day)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=5.8)
    ax.set_title("(b) Median over 150 simulated satellites", loc="left")
    save(fig, "fig_window_sim")


def fig_gannon_window():
    tl = timeline()
    start, end = pd.Timestamp("2024-05-03"), pd.Timestamp("2024-05-20")
    kp = tl.set_index("Timestamp").loc[start:end, "Kp"]
    kp_peak = kp.idxmax()
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.4), sharex=True, gridspec_kw={"hspace": 0.18})

    def kp_bg(ax):
        ax2 = ax.twinx()
        ax2.fill_between(kp.index, kp.values, step="mid", color="0.88", lw=0, zorder=0)
        ax2.set_ylim(0, 9.5)
        ax2.set_ylabel("Kp", color="0.5")
        ax2.spines["right"].set_visible(True)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

    o = load_series("ols7_orig")
    o = o.loc[(o["t"] >= start) & (o["t"] <= end)]
    ax = axes[0]
    for n in ["ols7_orig", "hinge7", "ewls1", "kalman_q1e-4"]:
        d = load_series(n)
        d = d.loc[(d["t"] >= start) & (d["t"] <= end)]
        ax.plot(d["t"], d["sdi"], color=COLOR[n], lw=1.5 if n == "ols7_orig" else 1.0, label=LABEL[n])
    g = o.loc[(o["t"] >= kp_peak) & (o["t"] <= kp_peak + pd.Timedelta(hours=72))]
    i = g["sdi"].idxmax()
    ax.annotate(f"OLS: +{(g.loc[i, 't'] - kp_peak).total_seconds() / 3600:.0f} h, {g.loc[i, 'sdi']:.1f} m/day",
                (g.loc[i, "t"], g.loc[i, "sdi"]), xytext=(4, 6), textcoords="offset points", fontsize=6.3)
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_ylabel("SDI (m/day)")
    ax.legend(loc="upper left", ncol=2, fontsize=6)
    ax.set_title("(a) Window and state-space estimators (12 h bins)", loc="left")
    kp_bg(ax)
    ax = axes[1]
    for n in ["ndot", "pair1", "const_ll"]:
        d = load_series(n)
        d = d.loc[(d["t"] >= start) & (d["t"] <= end)]
        ax.plot(d["t"], d["sdi"], color=COLOR[n], lw=1.0, label=LABEL[n])
    ax.plot(o["t"], o["sdi"], color="black", lw=1.5, label=LABEL["ols7_orig"])
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_ylabel("SDI (m/day)")
    ax.legend(loc="upper left", ncol=2, fontsize=6)
    ax.set_title("(b) Fastest estimators: larger response, then negative swings (thrust)", loc="left")
    kp_bg(ax)
    for a in axes:
        a.axvline(kp_peak, color="0.4", lw=0.6, ls="--")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=2))
    save(fig, "fig_gannon_window")


# ------------------------------------------------------------------ F4
def fig_lag():
    """(a) storm-averaged responses with 95% event-bootstrap bands, (b) cross-correlation with Kp."""
    sea = pd.read_csv(RES / "sdi_estimators_superposed.csv")
    dens = pd.read_csv(RES / "density_superposed.csv")
    lags = pd.read_csv(RES / "sdi_estimators_lags.csv")
    tl = timeline()
    from src.starlink.sdi_eval import storm_events, superposed_epoch
    ev = storm_events(pd.read_parquet(TIMELINE_PATH))
    kp12 = tl.set_index("Timestamp")["Kp"].rolling("12h", closed="right").max()
    kp_sea = superposed_epoch(pd.DataFrame({"t": kp12.index, "sdi": kp12.values}), ev)
    rng = np.random.default_rng(0)

    def curve(df, n_boot=1000):
        w = df.pivot_table(index="event", columns="hours", values="value")
        mean = w.mean()
        scale = np.nanmax(np.abs(mean.loc[(mean.index >= -24) & (mean.index <= 96)]))
        idx = rng.integers(0, len(w), (n_boot, len(w)))
        boots = np.stack([np.nanmean(w.values[i], axis=0) for i in idx])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        return mean.index.values, mean.values / scale, lo / scale, hi / scale

    names = ["ols7_orig", "ewls1", "ndot_nb", "kalman_q1e-4"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.28})
    ax = axes[0]
    kx = kp_sea.groupby("hours")["value"].mean()
    kx = kx / kx.max()
    ax.fill_between(kx.index, 0, kx.values, color=KP_FILL, step="mid", lw=0, label="Kp (12 h max)")
    x, m, lo, hi = curve(dens)
    ax.fill_between(x, lo, hi, color=OI["vermillion"], alpha=0.18, lw=0)
    ax.plot(x, m, color=OI["vermillion"], lw=2.0, label="density error vs MSIS (STORM-AI)")
    for n in names:
        x, m, lo, hi = curve(sea.loc[sea["estimator"] == n])
        if n == "ols7_orig":
            ax.fill_between(x, lo, hi, color="0.5", alpha=0.18, lw=0)
        ax.plot(x, m, color=COLOR[n], lw=1.5 if n == "ols7_orig" else 1.0, label=LABEL[n])
    ax.axvline(0, color="0.4", lw=0.6, ls="--")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlim(-72, 168)
    ax.set_xticks(np.arange(-72, 169, 24))
    ax.set_xlabel("Hours relative to Kp peak (27 storms, Kp$\\geq$6)")
    ax.set_ylabel("Storm-mean response (scaled to peak)")
    ax.set_title("(a) Density error is over before the indices peak")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=6.2,
               bbox_to_anchor=(0.5, -0.2))
    ax = axes[1]
    for n in names:
        d = lags.loc[(lags["estimator"] == n) & (lags["kind"] == "kp_daily")]
        ax.plot(d["lag"], d["r"], color=COLOR[n], lw=1.5 if n == "ols7_orig" else 1.0, marker="o", ms=2)
    ax.axvline(0, color="0.4", lw=0.6, ls="--")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("Lag of index behind daily max Kp (days)")
    ax.set_ylabel("Pearson $r$ (daily, 2020-2024)")
    ax.set_title("(b) Every index lags Kp")
    save(fig, "fig_lag")


# ------------------------------------------------------------------ F5
def fig_timeseries():
    tl = timeline()
    kpd = tl.set_index("Timestamp")["Kp"].resample("1D").max()
    kpd = kpd.loc["2020-01-01":"2024-12-31"]
    names = ["ols7_orig", "ewls1", "ndot"]
    fig, axes = plt.subplots(len(names), 1, figsize=(WIDTH, 3.4), sharex=True, gridspec_kw={"hspace": 0.12})
    for ax, n in zip(axes, names):
        d = load_series(n)
        d = d.loc[(d["t"] >= "2020-06-01") & (d["t"] <= "2024-12-31")]
        lo, hi = np.nanpercentile(d["sdi"], [0.2, 99.8])
        for day in kpd.index[kpd.values >= 6]:
            ax.axvline(day + pd.Timedelta(hours=12), zorder=0, color="#E8D530", lw=0.5, alpha=0.9)
        ax.plot(d["t"], d["sdi"], color=COLOR[n], lw=0.45)
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.axhline(0, color="0.6", lw=0.4)
        ax.set_ylabel("m/day")
        ax.text(0.005, 0.97, LABEL[n], transform=ax.transAxes, ha="left", va="top", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    axes[0].text(pd.Timestamp("2024-05-11"), axes[0].get_ylim()[1], "Gannon", ha="center", va="bottom", fontsize=6)
    axes[0].text(pd.Timestamp("2022-02-03"), axes[0].get_ylim()[1], "Feb 2022", ha="center", va="bottom", fontsize=6)
    axes[-1].set_xlim(pd.Timestamp("2020-06-01"), pd.Timestamp("2025-01-01"))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, "fig_timeseries")


# ------------------------------------------------------------------ F6
def fig_redundancy():
    """Small multiples: partial r (all), partial r (storm samples), r with the model's own error, with 95% CIs."""
    m = pd.read_csv(RES / "sdi_estimators_metrics.csv").set_index("estimator")
    names = [n for n in ORDER if n in m.index]
    p = RES / "sdi_estimators_model_resid.csv"
    mr = pd.read_csv(p).set_index("estimator") if p.exists() else None
    panels = [("(a) All Track B samples", m, "partial_all", "partial $r$ given OMNI2"),
              ("(b) Storm samples (Kp$\\geq$5 in 72 h)", m, "partial_storm", "partial $r$ given OMNI2")]
    if mr is not None:
        panels.append(("(c) No-SDI LightGBM error, test", mr, "r_model_err_test", "Pearson $r$"))
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 0.16 * len(names) + 0.75), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    y = np.arange(len(names))[::-1]
    for ax, (title, df, col, xl) in zip(axes, panels):
        ax.axvspan(-1, 0, color="0.96", lw=0, zorder=0)
        for yi, n in zip(y, names):
            if n not in df.index:
                continue
            r = df.loc[n]
            lo, hi = r[f"{col}_lo"], r[f"{col}_hi"]
            sig = lo > 0 or hi < 0
            c = COLOR.get(n, "k")
            ax.plot([lo, hi], [yi, yi], color=c, lw=1.2, solid_capstyle="butt")
            ax.plot(r[col], yi, "o", color=c, ms=3.6, mfc=c if sig else "white", mew=1.0)
        ax.axvline(0, color="0.3", lw=0.6)
        ax.axhline(y[names.index("const_llt")] - 0.5 if "const_llt" in names else -1, color="0.8", lw=0.5)
        ax.set_xlim(-0.33, 0.33)
        ax.set_xlabel(xl)
        ax.set_title(title, fontsize=7.5)
    axes[0].set_yticks(y, [LABEL.get(n, n) for n in names], fontsize=6.5)
    save(fig, "fig_redundancy")


# ------------------------------------------------------------------ F7
def fig_ablation(split="official"):
    d = pd.read_csv(RES / "track_b_sdi_estimators.csv")
    d = d.loc[(d["split"] == split) & (d["use_sdi"].astype(bool))]
    d = d.drop_duplicates(["estimator", "seed", "subset"], keep="last")
    subs = [("trackB_test", "All ($n$=1,070)"), ("trackB_test_2024", "2024 ($n$=463)"),
            ("trackB_test_kp5", "Kp$\\geq$5 ($n$=196)"), ("trackB_test_gannon", "Gannon week ($n$=12)")]
    names = [n for n in ORDER if n in set(d["estimator"])]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 0.17 * len(names) + 0.7), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    y = np.arange(len(names))[::-1]
    for ax, (s, lab) in zip(axes, subs):
        for yi, n in zip(y, names):
            v = d.loc[(d["estimator"] == n) & (d["subset"] == s), "delta_ps"]
            if v.empty:
                continue
            ax.errorbar(v.mean(), yi, xerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=3,
                        color=COLOR.get(n, "k"), elinewidth=1, capsize=1.5)
            ax.plot(v, np.full(len(v), yi), ".", ms=1.6, color=COLOR.get(n, "k"), alpha=0.5)
        ax.axvline(0, color="0.4", lw=0.6)
        ax.set_title(lab)
        ax.set_xlabel("$\\Delta$PS vs no SDI")
    axes[0].set_yticks(y, [LABEL.get(n, n) for n in names])
    save(fig, f"fig_ablation{'' if split == 'official' else '_' + split}")


# ------------------------------------------------------------------ F9
def _short(n):
    return LABEL.get(n, n).replace(" (original)", " (orig.)").replace("(causal quiet flag)", "(causal)") \
        .replace(", no B$^*$ mask", ", no B$^*$").replace("Exp.-weighted LS", "EW-LS").replace("Piecewise linear (1 break)", "Piecewise (1 break)")


def _family(n):
    b = n[:-3] if n.endswith("_nb") else n
    if b.startswith("ols7"):
        return "OLS 7 d"
    if b in ("ols3", "ewls1", "ewls2"):
        return "short / weighted window"
    if b in ("hinge7", "quad7"):
        return "changepoint / curvature"
    if b.startswith("kalman"):
        return "per-satellite Kalman"
    if b in ("pair1", "ndot"):
        return "physics rate"
    return "constellation Kalman"


FAMILY_MARKER = {"OLS 7 d": "o", "short / weighted window": "s", "changepoint / curvature": "D",
                 "per-satellite Kalman": "^", "physics rate": "*", "constellation Kalman": "P"}


def fig_gannon_multiples():
    """Every estimator through Gannon, same time axis, own y scale."""
    m = pd.read_csv(RES / "sdi_estimators_metrics.csv").set_index("estimator")
    names = [n for n in ORDER if n in m.index]
    tl = timeline().set_index("Timestamp")["Kp"]
    t0, t1 = pd.Timestamp("2024-05-04"), pd.Timestamp("2024-05-19")
    kp = tl.loc[t0:t1]
    kp_peak = pd.Timestamp(m["gannon_kp_peak_t"].iloc[0])
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 1.18 * nrow), sharex=True,
                             gridspec_kw={"hspace": 0.62, "wspace": 0.3})
    axes = axes.ravel()
    for ax, n in zip(axes, names):
        d = load_series(n)
        d = d.loc[(d["t"] >= t0) & (d["t"] <= t1)]
        for t, v in kp.items():
            if v >= 6:
                ax.axvspan(t, t + pd.Timedelta(hours=1), zorder=0, **STORM_SHADE)
        ax.axvline(kp_peak, color="0.4", lw=0.5, ls="--")
        ax.axhline(0, color="0.7", lw=0.4)
        ax.plot(d["t"], d["sdi"], color=COLOR.get(n, "k"), lw=1.0, marker=".", ms=1.8)
        r = m.loc[n]
        ax.set_title(f"{_short(n)}\n{r['gannon_amp']:.1f} m/day, SNR {r['gannon_snr']:.1f}", fontsize=5.8,
                     loc="left", pad=1.5, linespacing=1.1)
        ax.tick_params(labelsize=5.5, length=2, pad=1)
    for ax in axes[len(names):]:
        ax.axis("off")
    for ax in axes[(nrow - 1) * ncol:]:
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[6, 11, 16]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d May"))
    fig.supylabel("SDI (m/day above quiet)", fontsize=7, x=0.06)
    save(fig, "fig_gannon_multiples")


def fig_speed_snr():
    """(a) response timing per estimator, (b) quiet noise vs storm response."""
    m = pd.read_csv(RES / "sdi_estimators_metrics.csv").set_index("estimator")
    lags = pd.read_csv(RES / "sdi_estimators_lags.csv")
    lags = lags.loc[(lags["kind"] == "kp_daily") & (lags["lag"].between(-2, 3))]
    best = lags.loc[lags.groupby("estimator")["r"].idxmax()].set_index("estimator")
    sea = pd.read_csv(RES / "sdi_estimators_superposed.csv")
    sm = sea.groupby(["estimator", "hours"])["value"].mean().reset_index()
    sm = sm.loc[sm["hours"].between(0, 72)]
    seapk = sm.loc[sm.groupby("estimator")["value"].idxmax()].set_index("estimator")["hours"]
    names = [n for n in ORDER if n in m.index]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 0.15 * len(names) + 0.9),
                             gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 0.55})
    ax = axes[0]
    y = np.arange(len(names))[::-1]
    ax.axvspan(0, 12, color=OI["vermillion"], alpha=0.15, lw=0, label="MSIS error window (0-12 h)")
    for yi, n in zip(y, names):
        c = COLOR.get(n, "k")
        ax.plot(m.loc[n, "sea_half_h"], yi, marker="|", color=c, ms=6, mew=1.4)
        ax.plot(seapk.get(n, np.nan), yi, "o", color=c, ms=3.5)
        if n in best.index:
            ax.plot(best.loc[n, "lag"] * 24, yi - 0.3, "x", color="0.3", ms=3)
    ax.set_yticks(y, [_short(n) for n in names], fontsize=6)
    ax.set_xlabel("Hours after Kp peak")
    ax.set_xlim(-6, 115)
    ax.set_xticks([0, 12, 24, 48, 72, 96])
    h = [plt.Line2D([], [], marker="|", color="k", ls="", ms=6, mew=1.4, label="half of peak (storm mean)"),
         plt.Line2D([], [], marker="o", color="k", ls="", ms=3.5, label="peak (storm mean)"),
         plt.Line2D([], [], marker="x", color="0.3", ls="", ms=3.5, label="best daily-Kp lag (-2..3 d)"),
         mpl.patches.Patch(color=OI["vermillion"], alpha=0.15, label="MSIS error window (0-12 h)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.35, -0.09), ncol=2, fontsize=5.5)
    ax.set_title("(a) Response timing (27 storms, 12 h bins)", loc="left")
    ax = axes[1]
    xs = np.logspace(-1, 2, 50)
    for snr in (1, 2, 4, 8):
        ax.plot(xs, snr * xs, color="0.8", lw=0.6, zorder=0)
        ax.text(0.12, 0.12 * snr * 1.15, f"SNR {snr}", fontsize=5.2, color="0.5", ha="left", va="bottom",
                rotation=33)
    for n in names:
        r = m.loc[n]
        fam = _family(n)
        hollow = n.endswith("_nb")
        ax.plot(r["quiet_std"], r["gannon_amp"], FAMILY_MARKER[fam], color=COLOR.get(n, "k"),
                mfc="white" if hollow else COLOR.get(n, "k"), ms=5 if fam != "physics rate" else 7, mew=0.9)
        if n in ("ols7_orig", "ndot_nb", "pair1_nb", "kalman", "kalman_infl", "ols7_nb", "const_llt", "ewls2_nb"):
            ax.annotate(_short(n), (r["quiet_std"], r["gannon_amp"]), xytext=(3, 2), textcoords="offset points",
                        fontsize=5.2, color="0.25")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 60)
    ax.set_ylim(0.05, 200)
    ax.set_xlabel("Quiet-time noise (m/day)")
    ax.set_ylabel("Gannon response (m/day)")
    hf = [plt.Line2D([], [], marker=mk, color="0.3", ls="", ms=4.5, label=f) for f, mk in FAMILY_MARKER.items()]
    hf.append(plt.Line2D([], [], marker="o", color="0.3", mfc="white", ls="", ms=4.5, label="open: no B$^*$ mask"))
    ax.legend(handles=hf, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2, fontsize=5.5)
    ax.set_title("(b) Storm response vs noise", loc="left")
    save(fig, "fig_speed_snr")


# ------------------------------------------------------------------ F8
def fig_maneuver():
    m = pd.read_csv(RES / "sdi_maneuver_superposed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.35})
    ax = axes[0]
    ax.axvspan(-0.5, 0.5, zorder=0, **STORM_SHADE)
    ax.fill_between(m["day"], m["masked_event_q25"], m["masked_event_q75"], color=OI["sky"], alpha=0.3, lw=0,
                    step="mid", label="masked, IQR over storms")
    ax.step(m["day"], m["masked"], where="mid", color=OI["blue"], lw=1.4, label="masked (all rules)")
    ax.step(m["day"], m["maneuver"], where="mid", color=OI["vermillion"], lw=1.1, label="thrust flags (burn or rise)")
    ax.step(m["day"], m["bstar_out"], where="mid", color=OI["purple"], lw=1.1, ls="--", label="$B^*$-outlier rule")
    ax.set_xlabel("Day relative to Kp peak (27 storms)")
    ax.set_ylabel("Fraction of shell TLE epochs")
    ax.set_ylim(0, 1.0)
    ax.axvline(0, color="0.4", lw=0.6, ls="--")
    ax.legend(loc="upper left", fontsize=5.6, ncol=2, columnspacing=0.8, handlelength=1.6)
    ax.set_title("(a) Masking surges right after storms", loc="left")
    # (b) one satellite through Gannon
    from src.starlink.inspect import load_gp
    from src.starlink.sdi import SHELL_ALT_KM, mask_maneuvers
    gp = mask_maneuvers(load_gp())
    gp["EPOCH"] = _to_naive(gp["EPOCH"]).astype("datetime64[ns]")
    start, end = pd.Timestamp("2024-05-03"), pd.Timestamp("2024-05-20")
    w = gp.loc[(gp["EPOCH"] >= start) & (gp["EPOCH"] <= end) & (gp["alt_km"] >= SHELL_ALT_KM[0])
               & (gp["alt_km"] <= SHELL_ALT_KM[1])]
    # satellite with the most thrust flags inside the storm week and good coverage
    cnt = w.groupby("NORAD_CAT_ID").agg(n=("a_km", "size"), thr=("mask_rise", "sum"))
    pick = int(cnt.loc[cnt["n"] >= 25].sort_values(["thr", "n"], ascending=False).index[0])
    g = w.loc[w["NORAD_CAT_ID"] == pick].sort_values("EPOCH")
    a0 = float(g["a_km"].iloc[0])
    ax = axes[1]
    thr = g["mask_burn"] | g["mask_rise"]
    other = g["masked"] & ~thr
    ax.plot(g["EPOCH"], (g["a_km"] - a0) * 1000, color="0.6", lw=0.7)
    ax.plot(g.loc[~g["masked"], "EPOCH"], (g.loc[~g["masked"], "a_km"] - a0) * 1000, "o", ms=2.2,
            color=OI["blue"], label="kept")
    ax.plot(g.loc[thr, "EPOCH"], (g.loc[thr, "a_km"] - a0) * 1000, "^", ms=3, color=OI["vermillion"],
            label="thrust (rise/burn)")
    ax.plot(g.loc[other, "EPOCH"], (g.loc[other, "a_km"] - a0) * 1000, "s", ms=2.2, mfc="none",
            color="0.3", label="$B^*$ / short gap")
    tl = timeline().set_index("Timestamp").loc[start:end, "Kp"]
    ax2 = ax.twinx()
    ax2.fill_between(tl.index, tl.values, step="mid", color=KP_FILL, lw=0, zorder=0)
    ax2.set_ylim(0, 9.5)
    ax2.set_ylabel("Kp", color="0.45")
    ax2.spines["right"].set_visible(True)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_ylabel("$a - a$(3 May) (m)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.legend(loc="lower left", fontsize=6)
    ax.set_title(f"(b) One satellite (NORAD {pick}) through Gannon", loc="left")
    save(fig, "fig_maneuver")
    return pick


FIGS = {"models": fig_models, "window_sim": fig_window_sim, "lag": fig_lag,
        "timeseries": fig_timeseries, "redundancy": fig_redundancy, "ablation": fig_ablation,
        "maneuver": fig_maneuver, "gannon_multiples": fig_gannon_multiples, "speed_snr": fig_speed_snr}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args(argv)
    style()
    for name in (a.only or FIGS):
        FIGS[name]()


if __name__ == "__main__":
    main()
