# STORM-AI + Starlink Drag Index

CSC 480 final project, Claire Lynch, Fall 2026 (advisor: Prof. Jason Pacheco). Due Wednesday 9 December 2026: a 6-page report plus code.

This private repository is a working fork of the [MIT ARCLab STORM-AI 2025 devkit](https://github.com/ARCLab-MIT/STORM-AI-devkit-2025). Project code, tests, and results live here; official challenge documentation is unchanged in `docs/`. **Push only to the `private` remote** (`clairelynch-commits/csc480-starlink-drag-storm-ai`). Never push to `origin` (ARCLab).

## Goal

Forecast 72 hours of orbit-mean thermospheric density after a start time t0. The official metric is the Propagation Score (PS): an exponentially weighted skill score against the NRLMSIS 2.0 physics baseline (MSIS), with the earliest hours weighted most. PS = 0 is MSIS; PS = 1 is a perfect forecast.

The novelty under test is a forecast-valid Starlink Drag Index (SDI) built from public two-line element sets (TLEs / general perturbations). The remaining model comparison is a gated recurrent unit (GRU) against LightGBM, using only competition-legal inputs.

## Data

- **STORM-AI** (Harvard Dataverse, MIT ARCLab): 14,182 usable samples from 14,205 density files. All **1,810 / 1,810 official scored File IDs** are on disk, including **10 CHAMP + 10 GRACE-2** from 2003. Each sample has an initial orbit state at t0, 60 days of hourly OMNI2 (NASA solar-wind and geomagnetic data) immediately before t0, and 432 densities at 10-minute cadence for 72 h after t0. Legal inference inputs are the t0 state plus 60 days of OMNI2 and GOES; observed density is the target, not an input.
- **Starlink TLE history** (Space-Track): 150 satellites, 2019-11-14 to 2024-12-31, 492,469 unique epochs after dropping 107,777 duplicate re-issues. Median cadence 9.6 h.

`data/` is gitignored and must be present locally (extracted STORM-AI plus `data/interim/` caches). Space-Track credentials stay in `.env` and are never committed.

## Two-track design

- **Track A (official split).** Train 7,116 samples (1,003 gap-flagged training samples dropped); test = the 1,810 official scored IDs. 1,347 of those 1,810 overlap a training window in time (all of Phase 1.2 and all 20 scored 2003 samples). The 463 samples from 2024 do not overlap and are the only clean official test. SDI is not used on Track A: Starlink TLEs start in late 2019.
- **Track B (blocked time, SDI-eligible).** Train on t0 ≥ 2019-01-01, holding out all Swarm-C and all of 2024 plus a 7-day buffer. Train 3,349, test 1,070. This is the split used to test whether SDI adds forecast skill.

## How to run

From the repo root, with `.venv` and `PYTHONPATH=.`:

```bash
source .venv/bin/activate
export PYTHONPATH=.

python -m src.data.storm_ai                 # sample index
python -m src.data.clean                    # quality flags + OMNI2 timeline
python -m src.data.splits                   # Track A/B counts
python -m src.physics.msis_prior --full --workers 6   # forecast-valid MSIS cache
python -m src.eval.score_baselines          # MSIS and diagnostic persistence
python -m src.models.lgbm_track_a           # legal LightGBM, Track A
python -m src.models.gru_track_a            # legal GRU, Track A
python -m src.starlink.fetch_tles --download  # Space-Track history (needs .env)
python -m src.starlink.sdi                  # build the drag index
python -m src.starlink.sdi_diagnose         # why SDI did or did not help
python -m src.models.lgbm_track_b           # Track B ablation, with vs without SDI
python -m src.starlink.sdi_estimators       # alternative causal SDI estimators
python -m src.starlink.sdi_simulation       # synthetic storm: lag and attenuation of each estimator
python -m src.starlink.sdi_eval             # storm response, SNR, partial correlations
python -m src.models.lgbm_track_b_estimators --names ols7 kalman ndot --noleak  # 5-seed ablation per estimator
python -m src.viz.progress_figures          # report figures (reports/figures/)
python -m src.viz.report_tables             # report tables (reports/progress_report/tables/)
python -m unittest discover -s tests
```

The official scorer (a syntax-fixed copy of the upstream evaluator; semantics unchanged):

```bash
python -m src.eval.official_metric --ground_truth PATH --participant PATH
```

Caches and scores write to `data/interim/msis_prior.parquet`, `data/interim/sdi.parquet`, `results/baselines.csv`, `results/track_b_sdi.csv`, and `reports/data_numbers.json`.

## Repo layout

| Path | Role |
|---|---|
| `src/data/` | Loaders, cleaning, Track A/B splits |
| `src/physics/msis_prior.py` | MSIS prior with F10.7 and ap frozen at t0 (no centered 81-day window) |
| `src/eval/` | Official PS and baseline scoring |
| `src/models/` | LightGBM Track A and Track B; GRU Track A |
| `src/starlink/` | TLE fetch, SDI, diagnosis |
| `configs/` | Model configs |
| `tests/` | Forecast-validity and metric unit tests |
| `results/` | Published scores |
| `reports/` | Numbers, findings, meeting notes, figures |
| `scripts/` | CS CRC Slurm script for a multi-seed GRU (not run yet) |
| `docs/` | Upstream STORM-AI installation, dataset, submission, and baseline docs |
| `data/` | Local dataset and caches (not in git) |

## Results so far

Numbers below are from `results/baselines.csv`, `results/track_b_sdi.csv`, and `reports/data_numbers.json`.

**Track A, legal inputs only** (seed 480). LightGBM and the GRU predict the log residual relative to MSIS, with training weighted on the official early-lead schedule. Observed density is not a feature. The GRU result is one seed; it is not a multi-seed mean.

| Model | All 1,810 | 2024 (n=463) | Storms, Kp ≥ 5 (n=366) |
|---|---:|---:|---:|
| MSIS (official baseline) | 0.000 | 0.000 | 0.000 |
| LightGBM | 0.6734 | 0.6344 | 0.6260 |
| GRU (seed 480 only) | **0.7223** | **0.7151** | **0.6713** |
| Persistence of observed density (not a legal input; reference only) | 0.773 | 0.796 | 0.759 |

**Leakage.** 1,347 / 1,810 official test samples overlap training in time. Headline a 2024-only number alongside the official all-test score.

**Starlink Drag Index.** 12-hour bins, 7-day trailing slope of semi-major axis, thruster burns masked (~47% of satellite-time bins). During the May 2024 Gannon storm, SDI peaked 7.1 m/day above quiet levels. On Track B, adding SDI to LightGBM does not change PS within seed-to-seed noise (five seeds, 480–484; mean ΔPS = with-SDI minus without-SDI):

| Test set | ΔPS (mean ± std) |
|---|---|
| All 1,070 | −0.0006 ± 0.002 |
| 2024 | −0.0006 ± 0.002 |
| Storms, Kp ≥ 5 (n=196) | −0.003 ± 0.004 |
| Gannon (n=12) | −0.018 ± 0.018 |

SDI features take 0.68% of total LightGBM gain. After controlling for OMNI2, the partial correlation of SDI with the early density residual is +0.014 (n=3,010) and −0.056 on the test set. The 7-day index lags Kp by about 2 days. The unmasked index correlates *worse* with Kp (0.03 vs 0.09). The maneuver mask is not harmless, though: by calendar day the masked fraction looks flat (0.476 quiet vs 0.469 at Kp ≥ 5), but aligned on the Kp peak of 27 storms it rises from 0.42–0.45 on days −4 to −1 to 0.51 on the storm day, 0.61 on day +1 and 0.58 on day +2, and the B* outlier rule flags 19% of storm-day epochs vs 5–8% otherwise. Storm-time thrust is common and TLEs cannot separate it from drag (see `reports/data_findings.md`). Starlink sits at ~547 km; most Track B test samples are Swarm-C at a median 456 km, where MSIS density is about 3.85× higher; scaling SDI by that ratio made the residual relationship worse.

**Better SDI estimators.** `src/starlink/sdi_estimators.py` adds causal alternatives to the 7-day OLS slope (3-day OLS, exponentially weighted LS, one-break hinge, local quadratic, per-satellite Kalman filters, 1-day TLE-pair rate, TLE ṅ rate, constellation Kalman filters, a raw 7-day sequence), each also without the B* rule. Faster estimators respond several times more strongly to Gannon (TLE ṅ rate 46 m/day, 86 m/day without the B* rule, vs 7.1 for the original), but every storm-mean peak comes at +24 h or later, after the 0–12 h window where the MSIS error lives.

Five-seed Track B LightGBM ablation (`results/track_b_sdi_estimators.csv`; ΔPS ×10⁻³, mean ± SD over seeds 480–484, official split):

| Estimator | All 1,070 | 2024 | Kp ≥ 5 | Gannon |
|---|---|---|---|---|
| OLS 7 d (original) | −0.6 ± 1.9 | −0.6 ± 1.7 | −2.6 ± 3.6 | −17.6 ± 18.0 |
| EW-LS, h = 1 d | −1.0 ± 3.3 | −1.4 ± 3.9 | −6.7 ± 4.7 | −15.9 ± 11.5 |
| Kalman, MLE q | +0.1 ± 3.3 | +0.7 ± 4.0 | −3.9 ± 3.7 | −14.3 ± 11.2 |
| Kalman, maneuver-inflate | +1.7 ± 2.1 | +2.2 ± 3.2 | +0.5 ± 5.3 | −8.6 ± 7.7 |
| TLE-pair rate, 1 d | −0.8 ± 3.5 | −0.8 ± 4.7 | −4.4 ± 5.6 | −21.5 ± 16.9 |
| TLE ṅ rate | +5.4 ± 5.5 | +6.7 ± 7.7 | +0.1 ± 6.8 | −21.5 ± 12.7 |
| TLE ṅ rate, no B* rule | +2.6 ± 2.6 | +3.0 ± 2.6 | −2.9 ± 2.2 | −20.8 ± 15.0 |

All 25 estimators are in the report (Table 2, Fig. 10). No estimator improves PS on all five seeds on any subset; the best (TLE ṅ rate, with and without the B* rule) are positive on 4 of 5 seeds on all and 2024, with means about one SD. Every estimator lowers Gannon-week PS on average on the official split. On the no-leak split (same-day Swarm-A training samples dropped) seed-to-seed SDs are 10.6–16.5 ×10⁻³, too large to separate estimators.

**Progress report.** `reports/progress_report/main.tex` (build with `tectonic main.tex`) covers the hypothesis, the 7-day SDI test, its failure modes, redundancy with OMNI2, the estimator trials, and a data proposal starting with the CelesTrak SupGP archive (no request submitted).

## Status (3 December 2026)

Data, cleaning, MSIS cache, splits, metric fix, legal LightGBM, SDI, diagnosis, the Track B ablation, and a legal Track A GRU are committed. 57 unit tests pass, including checks that no input after t0 is used. On seed 480, the GRU scores PS 0.7223 / 0.7151 / 0.6713 (all / 2024 / Kp ≥ 5) against LightGBM 0.6734 / 0.6344 / 0.6260; that comparison is a single seed. A 5-seed GRU run on the CS CRC cluster is the next step after a go-ahead. It still needs tested SSH, a partition and gres, a data copy (`msis_prior.parquet`, `omni2_timeline`, dataset files; no `.env`), a seed loop or Slurm array, and a conda env. Five seeds take about 3 hours on the Mac.

## Upstream STORM-AI devkit

Installation, dataset description, submission rules, official baselines, and related documentation remain in [`docs/`](docs/README.md).
