"""Builds notebooks/01_data_exploration.ipynb (run, then execute with nbconvert)."""
import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# 01 · Data exploration (pre-training)

Goal: know what the data contains, where its limits are, and what each proposal objective can rely on, before any model is trained.

Acronyms: **OMNI2** (NASA's hourly solar-wind and geomagnetic data set), **Kp** (planetary geomagnetic index, 0–9), **Dst** (Disturbance storm-time index, nT; more negative = stronger storm), **F10.7** (solar radio flux at 10.7 cm, a solar-activity proxy), **MSIS** (NRLMSIS 2.0, the empirical atmosphere model), **TLE** (Two-Line Element set), **SDI** (Starlink Drag Index), **t0** (forecast start time).

All numbers below come from the cells' own outputs.""")

code("""import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
from IPython.display import display
warnings.filterwarnings("ignore")
REPO = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO))
from src.data.storm_ai import build_index, load_density, load_omni2, DENS_COL
from src.data.clean import run_qc, clean_density, clean_omni2, INTERIM
FIG = REPO / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 72, "savefig.dpi": 72, "font.size": 9})
N = {}   # every number that goes into reports/data_findings.md
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png"); plt.show()
pd.set_option("display.width", 160)""")

md("## 1. Sample index and cleaning pass\n`build_index()` gives one row per sample. `run_qc()` applies the cleaning rules (detected OMNI2 fills → NaN, density inf/1e32 → NaN, gap flags) and caches results in `data/interim/` (gitignored).")
code("""idx = build_index()
if (INTERIM / "sample_qc.parquet").exists():
    qc = pd.read_parquet(INTERIM / "sample_qc.parquet")
    tl = pd.read_parquet(INTERIM / "omni2_timeline.parquet")
    rep = json.loads((INTERIM / "clean_report.json").read_text())
else:
    qc, tl, rep = run_qc(idx)
df = idx[~idx.orphan_density].merge(qc.drop(columns="density_path"), on="file_id", how="left")
N["n_density_files"] = len(idx); N["n_orphan"] = int(idx.orphan_density.sum()); N["n_samples"] = len(df)
N["n_state_placeholder"] = int(idx.state_placeholder.sum())
N["n_alt_in_metres"] = int(idx.alt_units_fixed.sum())
print({k: N[k] for k in N})
print({k: v for k, v in rep.items() if k not in ("omni2_fill_values_detected", "omni2_fill_counts_by_column")})""")

md("## 2. Sample counts by satellite, year and split\nTrack A = official training → scored test (Phase 1.2 Swarm-B/C 2014–2020 + 2024). Track B (fusion) = t0 ≥ 2019, Swarm-C and 2024 held out, 7-day buffer before 2024.")
code("""t = pd.crosstab([df.source, df.set_name], df.satellite, margins=True); display(t)
display(pd.crosstab(df.year, df.satellite))
ra = pd.crosstab(df.satellite, df.trackA_role, margins=True); rb = pd.crosstab(df.satellite, df.trackB_role, margins=True)
display(ra); display(rb)
N["trackA"] = df.trackA_role.value_counts().to_dict(); N["trackB"] = df.trackB_role.value_counts().to_dict()
N["scored_in_data"] = int(df.is_scored.sum())
N["scored_2003_missing"] = int(idx[idx.in_list_private_eval].shape[0])  # present in data
print("scored IDs present:", N["scored_in_data"], "| post-2019 training samples:", int((df.is_training & (df.t0 >= '2019-01-01')).sum()))""")
code("""from src.data.storm_ai import DATA, _read_states
pe_list = _read_states(DATA / "private_eval" / "initial_states" / "initial_states_private_eval.csv")
p12 = _read_states(DATA / "private_eval" / "initial_states" / "initial_states_phase_1_2.csv")
miss = pe_list[~pe_list.file_id.isin(df.file_id)]
N["private_eval_ids"] = len(pe_list); N["private_eval_missing_ids"] = len(miss)
N["private_eval_missing_years"] = miss.t0.dt.year.value_counts().to_dict()
N["phase_1_2_ids"] = len(p12); N["phase_1_2_missing"] = int((~p12.file_id.isin(df.file_id)).sum())
print(N["private_eval_ids"], "final-eval IDs;", N["private_eval_missing_ids"], "have no data on disk, by year:", N["private_eval_missing_years"])
print(N["phase_1_2_ids"], "Phase 1.2 IDs;", N["phase_1_2_missing"], "missing")""")

md("## 3. Coverage timeline\nEach dot is one sample's t0. Starlink TLE history covers Nov 2019 – Dec 2024 (shaded).")
code("""sats = ["CHAMP", "GRACE-1", "GRACE-2", "GRACE-FO1", "Swarm-A", "Swarm-B", "Swarm-C"]
col = {"train": "tab:blue", "test": "tab:red", "unused": "lightgray", "buffer": "orange", "orphan": "k"}
fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for k, (track, off) in enumerate([("trackA_role", -0.17), ("trackB_role", 0.17)]):
    for role, c in col.items():
        s = df[df[track] == role]
        ax[0].scatter(s.t0, s.satellite.map({x: i for i, x in enumerate(sats)}).astype(float) + off, s=2, c=c,
                      label=role if k == 0 else None)
ax[0].set_yticks(range(len(sats)), sats); ax[0].set_title("Sample t0 by satellite (lower row of each = Track A, upper = Track B)")
ax[0].axvspan(pd.Timestamp("2019-11-01"), pd.Timestamp("2024-12-31"), color="green", alpha=0.08, label="Starlink TLEs")
ax[0].legend(markerscale=4, ncol=6, loc="upper left", fontsize=7)
d = tl.set_index("Timestamp")["f10.7_index"].resample("27D").mean()
ax[1].plot(d.index, d.values, lw=1); ax[1].set_ylabel("F10.7 (sfu)"); ax[1].set_title("Solar cycle (27-day mean F10.7)")
save(fig, "coverage_timeline")""")

md("## 4. Missing data\nFill values are detected per column (see `src/data/clean.py`). Missing share of key drivers by year, from the de-duplicated hourly OMNI2 timeline:")
code("""print("fill value detected per column:", rep["omni2_fill_values_detected"])
m = (tl.assign(y=tl.Timestamp.dt.year).drop(columns="Timestamp").groupby("y").apply(lambda g: g.isna().mean()) * 100).round(1)
display(m)
N["AE_missing_pct_by_year"] = m["AE_index_nT"].loc[2019:].to_dict()
N["BZ_missing_pct_2022"] = float(m.loc[2022, "BZ_nT_GSM"]) if 2022 in m.index else None
N["timeline_hours"] = rep["timeline_hours"]; N["timeline_start"] = str(tl.Timestamp.min()); N["timeline_end"] = str(tl.Timestamp.max())
gap = df.groupby("set_name")[["flag_omni_gappy", "flag_dens_gappy", "flag_dens_short", "flag_any"]].sum()
gap["n"] = df.groupby("set_name").size(); display(gap)
dens = df.groupby("set_name").agg(placeholder_values=("dens_placeholder_1e32", "sum"), samples_with_placeholder=("dens_placeholder_1e32", lambda x: int((x > 0).sum())),
                                  nan_raw=("dens_nan_raw", "sum"), inf=("dens_inf", "sum"), median_missing_pct=("dens_nan_frac", lambda x: 100 * x.median()))
display(dens)
N["gap_flags"] = gap.sum().to_dict(); N["dens_rows_counts"] = df.dens_rows.value_counts().head(3).to_dict()
N["dens_first_offset_gt_10min"] = int((df.dens_first_offset_min > 10).sum())
N["omni_last_row_before_t0_max_h"] = float(df.omni_last_h_before_t0.max()); N["omni_last_row_after_t0"] = int((df.omni_last_h_before_t0 < 0).sum())
print("density rows per file:", N["dens_rows_counts"], "| files whose first density is >10 min after t0:", N["dens_first_offset_gt_10min"])
print("OMNI2 last row is at most", round(N["omni_last_row_before_t0_max_h"], 2), "h before t0; rows after t0:", N["omni_last_row_after_t0"])""")

md("## 5. Density distributions and altitude dependence")
code("""fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for s in sats:
    v = np.log10(df.loc[df.satellite == s, "dens_median"].dropna())
    ax[0].hist(v, bins=60, histtype="step", label=s)
ax[0].set_xlabel("log10 median density per sample (kg/m^3)"); ax[0].legend(fontsize=7)
sc = ax[1].scatter(df.alt_km, np.log10(df.dens_median), c=df.f107_mean_60d, s=2, cmap="viridis", vmin=65, vmax=250)
ax[1].set_xlabel("initial altitude (km)"); ax[1].set_ylabel("log10 density"); plt.colorbar(sc, ax=ax[1], label="60-day mean F10.7")
save(fig, "density_distributions")
s = df.groupby("satellite").agg(alt_min=("alt_km", "min"), alt_med=("alt_km", "median"), alt_max=("alt_km", "max"),
        dens_med=("dens_median", "median"), dens_p01=("dens_median", lambda x: x.quantile(.01)), dens_p99=("dens_median", lambda x: x.quantile(.99)),
        within_sample_max_over_min_med=("dens_max_over_min", "median"))
display(s.round(3))
N["alt_range_km"] = [float(df.alt_km.min()), float(df.alt_km.max())]
N["dens_range"] = [float(df.dens_median.min()), float(df.dens_median.max())]
N["within_sample_ratio_p99"] = float(df.dens_max_over_min.quantile(.99))
c = df[["alt_km", "f107_mean_60d", "dens_median"]].dropna()
N["corr_logdens_alt"] = float(np.corrcoef(c.alt_km, np.log10(c.dens_median))[0, 1])
N["corr_logdens_f107"] = float(np.corrcoef(c.f107_mean_60d, np.log10(c.dens_median))[0, 1])
print({k: N[k] for k in ["alt_range_km", "dens_range", "within_sample_ratio_p99", "corr_logdens_alt", "corr_logdens_f107"]})""")

md("## 6. Space weather and storm counts\nStorm labels use the OMNI2 timeline *inside each 72 h target window* (labels only, never inputs). Thresholds: Kp ≥ 5 (G1 storm), Kp ≥ 7 (G3), Dst ≤ −100 nT (intense), Dst ≤ −200 nT (super-intense-ish).")
code("""T = tl.set_index("Timestamp").sort_index()
def window_stats(t0):
    w = T.loc[t0: t0 + pd.Timedelta(hours=71)]
    return pd.Series({"kp_max_72h": w.Kp.max(), "dst_min_72h": w.Dst_index_nT.min(), "hours": len(w)})
ws = df.t0.apply(window_stats); df = pd.concat([df, ws], axis=1)
df["storm_kp5"] = df.kp_max_72h >= 5; df["storm_kp7"] = df.kp_max_72h >= 7
df["storm_dst100"] = df.dst_min_72h <= -100; df["storm_dst200"] = df.dst_min_72h <= -200
fig, ax = plt.subplots(1, 3, figsize=(11, 3))
ax[0].hist(T.Kp.dropna(), bins=np.arange(0, 9.5, 1/3)); ax[0].set_yscale("log"); ax[0].set_xlabel("Kp (hourly)")
ax[1].hist(T.Dst_index_nT.dropna(), bins=100); ax[1].set_yscale("log"); ax[1].set_xlabel("Dst (nT)")
ax[2].hist(T["f10.7_index"].dropna(), bins=80); ax[2].set_xlabel("F10.7 (sfu)")
save(fig, "space_weather_distributions")
flags = ["storm_kp5", "storm_kp7", "storm_dst100", "storm_dst200"]
tabA = df.groupby("trackA_role")[flags].sum(); tabA["n"] = df.groupby("trackA_role").size()
tabB = df.groupby("trackB_role")[flags].sum(); tabB["n"] = df.groupby("trackB_role").size()
print("Track A"); display(tabA); print("Track B"); display(tabB)
tabS = df.groupby(["set_name"])[flags].sum(); tabS["n"] = df.groupby("set_name").size(); display(tabS)
N["storms_trackA"] = tabA.to_dict(orient="index"); N["storms_trackB"] = tabB.to_dict(orient="index")
N["kp_hourly_ge5_pct"] = float((T.Kp >= 5).mean() * 100); N["kp_max"] = float(T.Kp.max()); N["dst_min"] = float(T.Dst_index_nT.min())
N["dst_min_time"] = str(T.Dst_index_nT.idxmin())
print("hours with Kp>=5: %.2f%% | max Kp %.1f | min Dst %d nT at %s" % (N["kp_hourly_ge5_pct"], N["kp_max"], N["dst_min"], N["dst_min_time"]))""")
code("""# distinct storm events (Dst <= -100 nT episodes separated by > 3 days) per track/role
ev = T.Dst_index_nT.le(-100); starts = T.index[ev & ~ev.shift(1, fill_value=False)]
events = []; last = None
for s in starts:
    if last is None or s - last > pd.Timedelta(days=3): events.append(s)
    last = s
events = pd.Series(events)
N["dst100_events_total"] = len(events); N["dst100_events_2019_2024"] = int((events >= "2019-01-01").sum())
print("Dst<=-100 episodes in the OMNI2 timeline:", len(events), "| from 2019:", N["dst100_events_2019_2024"])
print(events[events >= "2019-01-01"].dt.strftime("%Y-%m-%d").tolist())""")

md("## 7. One sample: density vs time next to space weather")
code("""cand = df[(df.satellite == "Swarm-A") & df.is_training & df.storm_kp7 & ~df.flag_any]
row = cand.sort_values("kp_max_72h").iloc[-1]
d, _ = clean_density(load_density(row)); o, _ = clean_omni2(load_omni2(row), rep["omni2_fill_values_detected"])
w = T.loc[row.t0 - pd.Timedelta(days=5): row.t0 + pd.Timedelta(hours=72)]
fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
ax[0].plot(d.Timestamp, d[DENS_COL], "k"); ax[0].set_ylabel("density (kg/m^3)"); ax[0].set_title(f"File {row.file_id} {row.satellite} t0={row.t0} alt={row.alt_km:.0f} km")
ax[1].step(w.index, w.Kp, where="post"); ax[1].set_ylabel("Kp"); ax[1].axhline(5, ls=":", c="r")
ax[2].plot(w.index, w.Dst_index_nT); ax[2].set_ylabel("Dst (nT)")
for a in ax: a.axvline(row.t0, c="g", ls="--")
save(fig, "one_sample")
print("density max/min within the 72 h window:", round(np.nanmax(d[DENS_COL]) / np.nanmin(d[DENS_COL]), 2))""")

md("## 8. Storm windows: Feb 2022 and Gannon (May 2024) in the density data\nDensity of every sample whose window touches the period, divided by that satellite's median over the period.")
code("""WIN = {"Feb 2022": ("2022-01-25", "2022-02-15"), "Gannon May 2024": ("2024-05-01", "2024-05-22")}
fig, ax = plt.subplots(2, 2, figsize=(11, 5), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
for j, (name, (a, b)) in enumerate(WIN.items()):
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    s = df[(df.t0 >= a - pd.Timedelta(days=3)) & (df.t0 <= b)]
    N[f"samples_{name}"] = s.groupby("satellite").size().to_dict()
    for sat, g in s.groupby("satellite"):
        series = pd.concat([clean_density(load_density(r))[0] for _, r in g.iterrows()])
        series = series.drop_duplicates("Timestamp").set_index("Timestamp")[DENS_COL].sort_index().loc[a:b]
        ax[0, j].plot(series.index, series / series.median(), lw=0.8, label=sat)
        N[f"peak_over_median_{name}_{sat}"] = float((series / series.median()).max())
    ax[0, j].set_title(name); ax[0, j].legend(fontsize=7); ax[0, j].set_ylabel("density / period median")
    w = T.loc[a:b]; ax[1, j].plot(w.index, w.Dst_index_nT); ax[1, j].set_ylabel("Dst (nT)")
    N[f"kp_max_{name}"] = float(w.Kp.max()); N[f"dst_min_{name}"] = float(w.Dst_index_nT.min())
save(fig, "storm_windows_density")
print({k: v for k, v in N.items() if k.startswith(("samples_", "peak_over"))})""")

md("## 9. Starlink orbit history (feasibility for the SDI)\nAltitude = semi-major axis − 6378.137 km (SGP4 mean elements, so use changes, not absolute values). A rise in *a* > 0.3 km between consecutive epochs is treated as a thruster burn (drag only lowers *a*).")
code("""from src.starlink.inspect import load_gp, cadence, add_deltas, daily_decay, constellation_decay, GP_PATH
HAVE_GP = GP_PATH.exists()
print("gp_history present:", HAVE_GP)
if HAVE_GP:
    gp = add_deltas(load_gp())
    N["gp_rows"] = len(gp); N["gp_sats"] = int(gp.NORAD_CAT_ID.nunique()); N["gp_dupes_dropped"] = int(gp.attrs.get("duplicates_dropped", 0))
    N["gp_epoch_range"] = [str(gp.EPOCH.min()), str(gp.EPOCH.max())]
    cad = cadence(gp); display(cad.describe().round(2))
    N["cadence_median_dt_h"] = float(cad.median_dt_h.median()); N["epochs_per_day_median"] = float(cad.epochs_per_day.median())
    N["sats_with_gap_gt_2d"] = int((cad.gaps_gt_2d > 0).sum()); N["max_gap_days"] = float(cad.max_gap_days.max())
    N["burn_epochs"] = int(gp.burn.sum()); N["sats_with_burn"] = int(gp.groupby("NORAD_CAT_ID").burn.any().sum())
    N["first_epoch_median"] = str(cad["first"].median())
    print({k: N[k] for k in N if k.startswith(("gp_", "cadence", "epochs", "sats_", "max_gap", "burn", "first_epoch"))})""")
code("""if HAVE_GP:
    gp["month"] = gp.EPOCH.dt.to_period("M").dt.to_timestamp()
    alt = gp.groupby(["NORAD_CAT_ID", "month"]).alt_km.median().unstack(0)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    ax[0].plot(alt.index, alt.values, lw=0.3, c="gray", alpha=0.5); ax[0].plot(alt.index, alt.median(axis=1), c="k", lw=1.5)
    ax[0].set_ylabel("mean altitude (km)"); ax[0].set_ylim(250, 600); ax[0].set_title("Selected Starlinks: monthly median altitude (black = across satellites)")
    b = gp.groupby("month").burn.sum(); ax[1].bar(b.index, b.values, width=25); ax[1].set_ylabel("burn epochs / month")
    save(fig, "starlink_altitude")
    in_shell = gp[(gp.alt_km > 530) & (gp.alt_km < 565)]
    N["shell_epoch_frac"] = float(len(in_shell) / len(gp))
    print("share of epochs with altitude 530-565 km:", round(N["shell_epoch_frac"], 3))""")
code("""if HAVE_GP:
    daily = daily_decay(gp)
    shell = daily[(daily.a_km - 6378.137).between(530, 565)]
    cd = constellation_decay(shell)
    cd["smooth"] = cd["median"].rolling(3, center=True).median()
    N["coasting_sat_days_frac"] = float(shell.coasting.mean())
    fig, ax = plt.subplots(2, 2, figsize=(11, 5), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
    for j, (name, (a, b)) in enumerate(WIN.items()):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        c = cd[(cd.day >= a) & (cd.day <= b)]
        ax[0, j].plot(c.day, -c["median"] * 1000, "k", label="median"); ax[0, j].fill_between(c.day, -c.q25 * 1000, -c.q75 * 1000, alpha=0.3)
        ax[0, j].set_ylabel("decay rate (m/day, coasting)"); ax[0, j].set_title(f"Starlink 530-565 km: {name}")
        w = T.loc[a:b]; ax[1, j].plot(w.index, w.Dst_index_nT); ax[1, j].set_ylabel("Dst (nT)")
        quiet = c[(c.day < a + pd.Timedelta(days=7))]["median"].median()
        storm = {"Feb 2022": ("2022-02-03", "2022-02-06"), "Gannon May 2024": ("2024-05-10", "2024-05-14")}[name]
        peak = c[(c.day >= storm[0]) & (c.day <= storm[1])]["median"].min()
        N[f"starlink_decay_quiet_m_day_{name}"] = float(-quiet * 1000); N[f"starlink_decay_storm_peak_m_day_{name}"] = float(-peak * 1000)
        N[f"starlink_decay_ratio_{name}"] = float(peak / quiet) if quiet else None
        N[f"starlink_sats_per_day_{name}"] = float(c.n_sats.median())
    save(fig, "starlink_storm_decay")
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in N.items() if k.startswith(("starlink", "coasting"))})""")

code("""# Daily TLE differences are noisy, so also fit one slope per satellite over 7-day blocks
if HAVE_GP:
    BLOCKS = {"Feb 2022": ["2022-01-20", "2022-01-27", "2022-02-03", "2022-02-10"],
              "Gannon May 2024": ["2024-04-26", "2024-05-03", "2024-05-10", "2024-05-17"]}
    sh = gp[gp.alt_km.between(530, 565)]
    for name, starts in BLOCKS.items():
        out = {}
        for s0 in starts:
            a0 = pd.Timestamp(s0); w = sh[(sh.EPOCH >= a0) & (sh.EPOCH < a0 + pd.Timedelta(days=7))]
            def slope(g):
                if len(g) < 6 or g.burn.any(): return np.nan
                x = (g.EPOCH - a0).dt.total_seconds() / 86400; return np.polyfit(x, g.a_km, 1)[0]
            sl = w.groupby("NORAD_CAT_ID").apply(slope, include_groups=False).dropna()
            out[s0] = {"decay_m_day_median": round(float(-sl.median() * 1000), 1), "iqr_m_day": round(float((sl.quantile(.75) - sl.quantile(.25)) * 1000), 1), "n_sats": int(len(sl))}
        N[f"starlink_week_slopes_{name}"] = out
        print(name); display(pd.DataFrame(out).T)""")

md("## 10. Leakage checks\n(a) Swarm-A and Swarm-C fly side by side: test Swarm-C samples whose t0 equals a Swarm-A training t0. (b) Adjacent samples' 72 h targets overlap. (c) Same-day samples from other satellites in train vs test.")
code("""A = df[(df.satellite == "Swarm-A") & df.is_training][["t0", "dens_median", "alt_km"]]
for s in ["Swarm-C", "Swarm-B"]:
    X = df[df.satellite == s][["t0", "dens_median", "alt_km", "trackA_role", "is_scored"]]
    m = X.merge(A, on="t0", suffixes=("", "_A"))
    r = np.corrcoef(np.log(m.dens_median), np.log(m.dens_median_A))[0, 1] if len(m) > 2 else np.nan
    ratio = (m.dens_median / m.dens_median_A).median()
    N[f"{s}_t0_eq_SwarmA_train"] = len(m); N[f"{s}_scored_t0_eq_SwarmA_train"] = int(m.is_scored.sum())
    N[f"{s}_vs_A_logcorr"] = float(r); N[f"{s}_vs_A_median_ratio"] = float(ratio)
    N[f"{s}_vs_A_alt_diff_med_km"] = float((m.alt_km - m.alt_km_A).median())
    print(f"{s}: {len(m)} samples share t0 with Swarm-A training ({int(m.is_scored.sum())} scored); log-density corr={r:.3f}, median ratio={ratio:.2f}, alt diff={N[f'{s}_vs_A_alt_diff_med_km']:.1f} km")
# Track B: Swarm-C test vs concurrent Swarm-A/B training
B = df[df.trackB_role == "train"]; Ct = df[(df.trackB_role == "test") & (df.satellite == "Swarm-C")]
N["trackB_swarmC_test_with_same_day_swarmA_train"] = int(Ct.t0.dt.normalize().isin(B[B.satellite == "Swarm-A"].t0.dt.normalize()).sum())
print("Track B: Swarm-C test samples with a same-day Swarm-A training sample:", N["trackB_swarmC_test_with_same_day_swarmA_train"], "of", len(Ct))""")
code("""rows = []
for (src, sat), g in df.sort_values("t0").groupby(["set_name", "satellite"]):
    gap_h = g.t0.diff().dt.total_seconds() / 3600
    rows.append({"set": src, "sat": sat, "n": len(g), "median_gap_h": gap_h.median(), "pct_overlap_next_<72h": 100 * (gap_h < 72).mean()})
ov = pd.DataFrame(rows); display(ov.round(1))
N["adjacent_overlap_pct_training"] = float(100 * (df[df.is_training].sort_values("t0").groupby("satellite").t0.diff().dt.total_seconds() / 3600 < 72).mean())
# Track A: test windows that overlap in time with any training window (any satellite)
tr = df[df.trackA_role == "train"].sort_values("t0"); te = df[df.trackA_role == "test"]
pos = np.searchsorted(tr.t0.values, te.t0.values)
near = [((tr.t0.iloc[max(p-50,0):p+50] - t).abs() < pd.Timedelta(hours=72)).any() for p, t in zip(pos, te.t0)]
N["trackA_test_overlap_train_time"] = int(np.sum(near)); N["trackA_test_n"] = len(te)
print("Track A test samples whose 72 h window overlaps a training window in time (any satellite):", N["trackA_test_overlap_train_time"], "of", len(te))
print("training samples whose target overlaps the next sample of the same satellite: %.1f%%" % N["adjacent_overlap_pct_training"])""")

md("## 11. Initial-state consistency\nTwo-body + J2 propagation of the orbital elements to t0 should reproduce the file's latitude/altitude. Where it doesn't, the elements and the lat/lon/alt columns disagree, which matters for the MSIS prior.")
code("""from src.physics.msis_prior import propagate, msis_orbit_mean
res = []
for _, r in df[~df.state_placeholder].iterrows():
    p = propagate(r, pd.DatetimeIndex([r.t0])).iloc[0]
    res.append((r.satellite, r.set_name, abs(p.lat - r.lat_deg), abs((p.lon - r.lon_deg + 180) % 360 - 180), p.alt_km - r.alt_km))
cons = pd.DataFrame(res, columns=["sat", "set", "dlat", "dlon", "dalt"])
tab = cons.groupby(["set", "sat"]).agg(lat_ok=("dlat", lambda x: (x < 2).mean()), lon_ok=("dlon", lambda x: (x < 5).mean()),
                                        alt_diff_med_km=("dalt", "median"), alt_ok=("dalt", lambda x: (x.abs() < 5).mean()))
display(tab.round(2))
N["t0_midnight_frac_by_set"] = (df.t0 == df.t0.dt.normalize()).groupby(df.set_name).mean().round(2).to_dict()
N["state_consistency"] = tab.round(2).reset_index().to_dict(orient="records")
print("share of t0 exactly at 00:00:00:", N["t0_midnight_frac_by_set"])""")

md("## 12. First look at the MSIS prior\nNRLMSIS 2.0 via `pymsis` along the propagated orbit, averaged over one orbit to match *orbit-mean* density. pymsis pulls F10.7/ap from CelesTrak (storm-time 3-hourly ap mode). Note: MSIS's 81-day F10.7 average is *centred*, so it uses ~40 days after t0, which needs a decision for strict forecasting.")
code("""try:
    import pymsis
    r = row  # the storm sample from section 7
    d, _ = clean_density(load_density(r))
    d["MSIS"] = msis_orbit_mean(r, d.Timestamp, version=2.0)
    d["ratio"] = d[DENS_COL] / d["MSIS"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    ax[0].plot(d.Timestamp, d[DENS_COL], "k", label="observed"); ax[0].plot(d.Timestamp, d.MSIS, "tab:orange", label="NRLMSIS 2.0"); ax[0].legend()
    ax[1].plot(d.Timestamp, d.ratio); ax[1].axhline(1, c="gray", ls=":"); ax[1].set_ylabel("observed / MSIS")
    ax[0].set_title(f"File {r.file_id} {r.satellite}"); save(fig, "msis_one_sample")
    N["msis_one_sample"] = {"file_id": int(r.file_id), "ratio_median": float(d.ratio.median()), "ratio_min": float(d.ratio.min()), "ratio_max": float(d.ratio.max())}
    print(N["msis_one_sample"])
    # small batch: 6 random clean samples per satellite
    out = []
    for sat, g in df[~df.flag_any & ~df.state_placeholder].groupby("satellite"):
        for _, rr in g.sample(min(6, len(g)), random_state=0).iterrows():
            dd, _ = clean_density(load_density(rr)); mm = msis_orbit_mean(rr, dd.Timestamp, version=2.0)
            out.append({"sat": sat, "file_id": rr.file_id, "log_ratio_med": float(np.nanmedian(np.log(dd[DENS_COL] / mm))),
                        "log_ratio_std": float(np.nanstd(np.log(dd[DENS_COL] / mm)))})
    bt = pd.DataFrame(out).groupby("sat")[["log_ratio_med", "log_ratio_std"]].median()
    bt["ratio_med"] = np.exp(bt.log_ratio_med); display(bt.round(3))
    N["msis_batch_ratio_by_sat"] = bt.ratio_med.round(3).to_dict(); N["pymsis_version"] = pymsis.__version__
except ImportError as e:
    print("pymsis not available:", e)""")

code("""(REPO / "reports" / "data_numbers.json").write_text(json.dumps(N, indent=1, default=str))
print("saved", len(N), "numbers to reports/data_numbers.json")""")

nb = nbf.v4.new_notebook(); nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/01_data_exploration.ipynb")
print("wrote notebook")
