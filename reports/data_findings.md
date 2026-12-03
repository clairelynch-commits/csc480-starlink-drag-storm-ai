# Data findings (pre-training)

Produced by `notebooks/01_data_exploration.ipynb`, `src/data/clean.py` and `src/starlink/inspect.py`. Every number is copied from those outputs (raw values in `reports/data_numbers.json`). Figures: `reports/figures/`.

Acronyms: OMNI2 (NASA hourly solar-wind and geomagnetic data), Kp (planetary geomagnetic index, 0–9), Dst (Disturbance storm-time index, nT), F10.7 (10.7 cm solar radio flux), MSIS (NRLMSIS 2.0 empirical atmosphere model), TLE (Two-Line Element set), SDI (Starlink Drag Index), t0 (forecast start), SGP4 (Simplified General Perturbations 4 orbit model).

## 1. What the data contains

| Set | Satellites | Samples | Years | Role |
|---|---|---|---|---|
| phase_1 training | CHAMP 2,285 · GRACE-1 117 · GRACE-2 2,964 · GRACE-FO1 1,306 · Swarm-A 1,447 | 8,119 | 2000–2020 | Track A train (1,003 gap-flagged dropped from training) |
| 2000–2010 CHAMP | CHAMP 1,143 | 1,143 | 2000–2010 | 10 scored (2003) are Track A test; rest unused |
| 2002–2010 GRACE-2 (scored only) | GRACE-2 10 | 10 | 2003 | 10 scored (2003) are Track A test; rest of the set not downloaded |
| 2014–2020 Swarm-B / Swarm-C | Swarm-B 848 · Swarm-C 849 | 1,697 | 2014–2020 | 1,327 scored (Phase 1.2) |
| 2018–2020 GRACE-FO1, 2020 Swarm-A | 652 · 118 | 770 | 2018–2020 | unscored (Phase 1.1 list) |
| 2021–2024 GRACE-FO1 / Swarm-A/B/C | 1,015 · 467 · 487 · 474 | 2,443 | 2021–2024 | 463 scored (2024); 2021–2023 unscored but labeled |

- **14,205 density files → 14,182 usable samples.** 23 extra files in 2021–2024 GRACE-FO1 reuse another sample's File ID; their start date doesn't match the initial state, so they have no inputs of their own (`orphan_density`). These are the "23 files missing inputs".
- **Scored IDs on disk: 1,810 of 1,810.** All 1,327 Phase 1.2 IDs and all 483 final-eval IDs are present, including the **20 from 2003** (10 CHAMP + 10 GRACE-2).
- Each sample: initial state at t0, 1,440–1,441 hourly OMNI2 rows (60 days, last row ≤ 1.0 h before t0, none after t0), and 432 or 433 density rows at 10-min cadence. The 433-row files include t0 itself; `load_density` trims to the official 432 rows after t0 (`TARGET_ROWS = 432`).
- Altitudes span **266–545 km** (CHAMP lowest, Swarm-B highest at a 513 km median). **Starlink's 550 km shell is above every STORM-AI satellite.**
- Hourly OMNI2 timeline (de-duplicated across all lookbacks): **215,444 hours, 2000-06-03 → 2024-12-31**, with 0 hours where overlapping files disagree on Kp or Dst.

## 2. Cleaning (rules from the proposal, counts from `clean_report.json`)

- **OMNI2 fills detected per column, not assumed:** 47 columns have a fill, with 13 distinct values (9.999, 9.9999, 99, 99.9, 99.99, 999, 999.9, 999.99, 9999, 99999, 99999.99, 999999.99, 9999999), so a single "999.9" rule would miss most of them. Kp, ap, Dst, sunspot number and Lyman-α had no fills. Kp is stored ×10 (`Kp_index` 37 = Kp 3.7); `clean_omni2` adds a `Kp` column.
- **AE (auroral electrojet) is 100% missing 2020–2023 and 98.6% in 2024.** AE (and AL/AU) can't be a feature for Track B or the 2024 test.
- IMF (interplanetary magnetic field) Bz is 8.7% missing in 2022 and 5.6% in 2023; solar-wind speed ≤ 2.4% missing per year.
- **Density:** 91,234 values are ~9.99e32 placeholders (in 2,429 samples), 11,771 are NaN, **0 are inf**, 0 are ≤ 0. All become NaN.
- **Initial states:** 39 samples have 9.99e32 placeholders in lat/lon/alt (fixed to NaN; `alt_from_sma_km` is a fallback). 1,791 states give altitude in metres (650 in 2018–2020 GRACE-FO1 and 1,141 of the newly added 2000–2010 CHAMP / 2003 GRACE-2 samples; auto-converted).
- **Gap flags (thresholds kept at 25% / 60 d, 10% / 7 d, and 10% of targets / 6 h runs):** 1,109 samples have a key driver above those missingness cuts; 760 have > 10% of targets missing or a ≥ 6 h hole; 131 have < 432 rows after trim. **1,798 of 14,182 (12.7%) are flagged in total.** By set: phase_1 training 1,003, 2000–2010 CHAMP 240, 2021–24 GRACE-FO 159, 2021–24 Swarm-A/B/C 88/80/89, scored 2003 GRACE-2 6. Of the 20 scored 2003 samples, 11 are flagged but stay in the test set.
- **Drop from training only (`DROP_GAP_FROM_TRAIN = True`):** flagged samples are given role `dropped_gap` in Track A/B train and are kept in eval/test so official scores stay comparable. Track A train is 8,119 → 7,116 (1,003 dropped); Track B train is 3,723 → 3,349 (374 dropped). Pass `drop_gap_train=False` to `build_index` to include them.
- 16 density files start > 10 min after t0 (one starts ~60 h late).

## 3. Storms: are there enough?

Storm labels use OMNI2 inside each 72 h target window (labels only, never inputs).

| | n | Kp ≥ 5 | Kp ≥ 7 | Dst ≤ −100 | Dst ≤ −200 |
|---|---|---|---|---|---|
| Track A train | 7,116 | 1,239 | 141 | 165 | 19 |
| Track A test | 1,810 | 366 | 64 | 87 | 18 |
| Track B train | 3,349 | 391 | 21 | 28 | 4 |
| Track B test | 1,070 | 196 | 49 | 61 | 12 |

- Counts use the default split (`DROP_GAP_FROM_TRAIN = True`). The 1,003 / 374 dropped training samples are not in the train rows above.
- Only 2.55% of hours have Kp ≥ 5. The timeline has **95 Dst ≤ −100 episodes in total, but only 17 from 2019 on, all from Nov 2021 or later** (2019–2020 was solar minimum). **Track B trains on 6 intense-storm episodes (2021–2023) and tests on 11 (2024).** Samples overlap in time, so the 28 Track B "Dst ≤ −100" training samples are really those ~6 events seen repeatedly.
- **Feb 2022 was a minor storm:** max Kp 5.3, min Dst −66 nT. Density peaked at 1.9–2.1× the period median. **Gannon:** Kp 9.0, Dst −412 nT, density 3.8–4.8× the median.
- **The 20 scored 2003 samples (now in Track A test) include the Halloween 2003 storm:** 14 have Kp ≥ 5, 6 have Kp ≥ 7, 4 have Dst ≤ −100, and 3 have Dst ≤ −200.
- Track A is fine for overall skill; storm-time skill on the test set rests on 18 Dst ≤ −200 samples, so bootstrap confidence intervals will be wide.

## 4. Leakage checks

- **Swarm-A/C:** 478 Swarm-C samples share t0 with a Swarm-A training sample (476 of them are scored). Their log-densities correlate at **r = 0.997, median ratio 1.00, altitude difference 0.0 km**, so Swarm-A is a near-copy of the Swarm-C target. Swarm-B pairs: r = 0.981, ratio 0.32, 59 km higher.
- **Track A:** 1,347 of 1,810 test samples overlap a training window in time on the official split (`drop_gap_train=False`): all 1,327 Phase 1.2 samples and all 20 scored 2003 samples. None of the 463 scored 2024 samples overlap. That's how the benchmark is designed, but it means Track A's Swarm-C score is **not** a clean held-out-satellite test. After dropping gap-flagged training samples, the overlap is 1,316 of 1,810.
- **Track B:** 480 of 716 Swarm-C test samples have a same-day Swarm-A training sample. Holding out Swarm-C only works if concurrent Swarm-A samples are also dropped (or the test is reported both ways).
- **Adjacent windows:** 97.7% of training samples' 72 h targets overlap the next sample of the same satellite (median spacing 16–48 h; GRACE-1 is sparser). Eval Swarm sets are every 72 h with 0% overlap; GRACE-FO eval sets overlap 98.3%. Random splits would leak, so use blocked time splits with buffers.
- No OMNI2 row is at or after t0, so the inputs themselves are leak-free.

## 5. Initial-state consistency and MSIS prior

- A two-body + J2 propagation of the orbital elements to t0 reproduces the file's latitude and altitude for **every Swarm and 2021–24 GRACE-FO sample (≤ 0.3 km)**. It **fails for CHAMP, GRACE-1/2 and 2018–2020 GRACE-FO** (lat match ≈ 0%; altitude off by a median −8 to −25 km). For those, the elements and the lat/lon/alt columns describe different points or frames.
- Swarm t0 values are all exactly 00:00:00 and their longitudes don't match the elements (3% within 5°), so the Swarm timestamps look rounded to the day.
- **MSIS first look (pymsis 0.13.0, NRLMSIS 2.0, storm-time ap):** observed/MSIS for storm sample 7558 (Swarm-A, Sept 2017) has a median of 0.57 (range 0.44–0.80). Median ratio over 6 clean samples per satellite: CHAMP 0.84, GRACE-1 0.87, GRACE-2 0.94, GRACE-FO1 0.75, **Swarm-A 0.47, Swarm-B 0.47, Swarm-C 0.38**. Swarm densities sit about 2× below MSIS. The log-residual target absorbs a constant offset, but a per-satellite bias this big matters for pooling satellites and for the held-out-satellite test.
- MSIS's 81-day F10.7 average is centred on the date, so it uses ~40 days of solar flux after t0. That's standard for the official MSIS baseline, but strictly it's future information.

## 6. Starlink orbit history (SDI feasibility)

- **600,246 rows → 492,469 after dropping 107,777 duplicate (satellite, epoch) rows**, which are re-issued element sets for the same epoch. 150 satellites, 2019-11-14 → 2024-12-31.
- **Cadence:** a median 9.6 h between epochs (2.15 per day). Every satellite has at least one gap > 2 days, and the longest gap is 32.8 days. Median first epoch is 2020-10-30, since launches ran 2019–2021.
- **Altitude:** 91.6% of epochs are in the 530–565 km shell. Orbit raising runs through 2020–2021, and several satellites are lowered in late 2024 (`starlink_altitude.png`).
- **Burns:** 18,340 epoch-to-epoch rises in semi-major axis of > 0.3 km. All 150 satellites have some, mostly during orbit raising in 2019–2021 and few after 2022. 85% of shell satellite-days count as "coasting" under this simple filter.
- **Storm signal, as the median per-satellite 7-day slope of semi-major axis, burn-free satellites only:**
  - Gannon: −0.3 and +0.3 m/day decay in the two quiet weeks before, **9.8 m/day in the storm week (May 10–17, 124 satellites)**, then 0.0 the week after. **That's a clear signal.**
  - Feb 2022: 1.0 and 0.3 m/day before, then **−8.4 and −9.7 m/day (the orbits rose)** in the storm weeks. **No drag signal shows.**
  - Daily differences are too noisy to use alone. The daily median's interquartile range is about ±20 m/day, against a 134 m/day single-day peak during Gannon.
- **Key concern:** in quiet weeks, decay is about 0 m/day. At 550 km, Starlinks appear to be **continuously station-kept**, with small thrust that offsets drag and stays below the 0.3 km burn threshold. Their decay rate then measures drag minus thrust, not drag. The coasting filter has to catch low-level station-keeping, for example sustained ȧ ≥ 0 or a drop in B* (the TLE drag term), not just jumps.

## 7. What each objective can rely on

| Objective | Supported? | Limits |
|---|---|---|
| MSIS prior + log-residual target | Yes | Propagation is only reliable for Swarm and 2021–24 GRACE-FO; older missions need the devkit's Orekit propagator or the file's lat/alt. Swarm bias ~0.4–0.5×. |
| Driver-only Ridge / LightGBM / GRU (Track A) | Yes: 7,116 train samples with 165 Dst ≤ −100 (8,119 / 245 before the gap-train drop) | AE unusable after 2019. Phase 1.2 test is concurrent with Swarm-A training. |
| SDI + fusion (Track B) | At risk | Gannon is visible in 7-day decay (9.8 vs ~0 m/day), but Feb 2022 isn't, and quiet-time decay of ~0 suggests constant station-keeping. Only 34 Dst ≤ −100 training samples (~6 events, 2021–2023). Starlink (~550 km) sits 5–284 km above the STORM-AI satellites. |
| Held-out satellite (Swarm-C) | Only with Swarm-A removal | Swarm-A ≈ Swarm-C (r = 0.997). |
| Held-out storms | Gannon: strong. Feb 2022: weak | Feb 2022 Dst only −66 nT, and it sits in Track B *train*. |
| Storm alert (>1.5× / >3× MSIS in 24 h) | Base rates still to compute from residuals | Swarm's ~0.45 baseline ratio means ">1.5× MSIS" will be rare for Swarm unless ratios are normalized. |
| GOES features | Not yet (deferred) | Optional ablation at home. |

## 8. Risks

1. Too few intense storms for Track B training (≈ 6 events).
2. Swarm-A/C leakage inflating held-out-satellite results.
3. MSIS prior quality: inconsistent states for older missions, and the large Swarm bias.
4. **SDI may mostly measure station-keeping, not drag:** quiet-week decay is ~0 m/day, and Feb 2022 shows the orbits rising. Starlink also flies above all the STORM-AI satellites (5–284 km).
5. The 2003 scored samples are now on disk (10 CHAMP + 10 GRACE-2), so a full official score is possible. 11 of the 20 are gap-flagged but kept in the test set.

## 9. Open questions

**For Claire** (1, 2 and 4 decided)
1. Gap thresholds: kept 25% / 60 d, 10% / 7 d and 10% of targets / 6 h runs. Flagged samples are dropped from training only (1,798 flagged now, including newly added CHAMP / GRACE-2).
2. Target length: decided — trim to the 432 rows after t0 (`TARGET_ROWS = 432`).
3. MSIS prior: propagate with the devkit's Orekit (slower, matches the benchmark), or use the file's lat/alt for older missions plus two-body for Swarm?
4. Done — 2000–2010 CHAMP is on disk, plus the 10 scored 2003 GRACE-2 IDs. Scored IDs are 1,810 of 1,810.
5. Track B Swarm-C holdout: drop same-day Swarm-A training samples (loses about 480 days of Swarm-A), or report both versions?

**For Pacheco**
1. Held-out-satellite validity: Swarm-A and Swarm-C densities correlate at r = 0.997. Is dropping concurrent Swarm-A enough, or should the held-out satellite be Swarm-B (59 km higher)?
2. Track B has only ~6 intense-storm events for training (2021–2023). Is that acceptable if storm skill is reported with bootstrap confidence intervals, or should Track B also train on pre-2019 data without SDI (SDI masked)?
3. Feb 2022 was a minor storm (Dst −66 nT). Should it stay a named case study or be replaced by a stronger 2023 event?
4. Starlinks at 550 km look continuously station-kept: quiet decay ~0 m/day, Gannon visible (9.8 m/day), Feb 2022 not. Is it acceptable to build the SDI only from satellites/weeks with no thrust signature (or from deorbiting/failed satellites, as the proposal's fallback says), even if that leaves far fewer than 100–200 per window?
5. Is the centred 81-day F10.7 in MSIS acceptable for a forecast prior, given the official benchmark uses it?
6. (Already on the list) GOES and AI-use disclosure.

## 10. Next steps

1. Remaining open questions: MSIS propagator (Claire #3) and the Swarm-C holdout (Claire #5), plus the Pacheco list.
2. Step 4: cache MSIS priors for all samples (choose the propagator first) and build `y = log ρ_obs − log ρ_MSIS`.
3. Step 5: write `src/data/splits.py` from `trackA_role`/`trackB_role`, adding Swarm-A same-day removal and 7-day buffers.
4. Fix the devkit metric (`baselines/evaluation.py` line 39) into `src/eval/official_metric.py` and score MSIS and persistence.
5. Starlink: before building the SDI, test whether thrust can be detected (B*, sustained ȧ ≥ 0, residuals to an MSIS-predicted decay). Try the proposal's fallback too: satellites that are deorbiting or have failed. Then correlate a first SDI series with Swarm's density ratio.

## Update 2026-12-02: storm-time thrust (supersedes "mask rate 47.6% quiet vs 46.9% Kp ≥ 5")

The earlier conclusion that the maneuver mask is not the cause of the SDI null (README and the 2 December meeting notes: masked fraction 0.476 quiet vs 0.469 at Kp ≥ 5, by calendar day) was too coarse. Aligned on the Kp peak of 27 storms (Kp ≥ 6, at least 7 days apart, 2020-02 to 2024-12; `python -m src.starlink.sdi_eval`, `results/sdi_maneuver_superposed.csv`):

- **Masked fraction** about 0.42–0.45 on days −4 to −1, **0.51 on the storm day, 0.61 on day +1, 0.58 on day +2**, then about 0.39.
- **Thrust flags** (burn or rise) about 0.26 before, **0.43 on day +1**; large burns (> 0.3 km) 0.004 → **0.024** of epochs on day +1.
- **B\*-outlier rule** flags **19% of epochs on the storm day** vs 5–8% otherwise, so it removes storm epochs themselves. Dropping that rule raises the Gannon response of most estimators, roughly doubling it for several (`*_nb` variants in `results/sdi_estimators_metrics.csv`).
- **Median decay over all epochs** (masked or not) is **−24 m/day on day +1**: on that day the typical shell satellite is net rising, consistent with operators compensating for drag (Parker & Linares 2024 report thousands of LEO satellites, mostly Starlink, maneuvering en masse after the Gannon storm).
- Example: NORAD 47165 through Gannon (`reports/figures/fig_maneuver.pdf`); its ~300 m storm-time drop and the following raises are all masked.

Conclusion: thrust is concentrated exactly in storms, and TLEs carry no thrust information, so no TLE mask can separate drag from compensation when it matters. This is one reason for the operator-ephemeris data proposal in `reports/progress_report/`.
