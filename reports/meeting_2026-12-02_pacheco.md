# Office hours with Prof. Jason Pacheco

2 December 2026, 3:30 PM America/Phoenix. Claire Lynch, CSC 480/580. Due Wednesday 9 December 2026: 6-page NeurIPS-style report plus code, CSC 580 novelty bar. Private repo: [csc480-starlink-drag-storm-ai](https://github.com/clairelynch-commits/csc480-starlink-drag-storm-ai) (not the public ARCLab devkit).

## 1. Status

A legal Track A gated recurrent unit (GRU), seed 480 only, scores Propagation Score (PS) 0.722 / 0.715 / 0.671 on the official / 2024 / Kp ≥ 5 tests, above LightGBM at 0.673 / 0.634 / 0.626 and the official NRLMSIS 2.0 (MSIS) baseline at 0. A forecast-valid Starlink Drag Index (SDI) clearly sees the May 2024 Gannon storm but adds no 72-hour forecast skill once OMNI2 (NASA solar-wind and geomagnetic data) is in the model. The GRU comparison is a single seed.

## 2. What's done

STORM-AI (Harvard Dataverse): 14,182 usable samples; **1,810 / 1,810 scored File IDs**, including **10 CHAMP + 10 GRACE-2** (2003). Starlink two-line element (TLE) history from Space-Track: 150 satellites, 2019-11-14 to 2024-12-31 (492,469 unique epochs). Cleaning: per-column OMNI2 fill detection; density placeholders to NaN; targets trimmed to 432 rows (72 h); gap-flagged samples dropped from training only (1,003 Track A, 374 Track B); AE (auroral electrojet) dropped (missing from 2020 on). MSIS cache with F10.7 and ap frozen at t0. **Track A** = official split (train 7,116; test 1,810). **Track B** = blocked time for SDI (train t0 ≥ 2019-01-01; hold out Swarm-C, all of 2024, and a 7-day buffer; train 3,349, test 1,070). Official PS scorer fixed; 44 unit tests pass, including no-data-after-t0 checks. Legal LightGBM (Track A, seed 480), the SDI Track B ablation (five seeds), and a legal Track A GRU (seed 480) are in.

## 3. Key results

From `results/baselines.csv`, `results/track_b_sdi.csv`, and `reports/data_numbers.json`.

**Track A, legal inputs only** (t0 orbit state + 60 days of OMNI2; MSIS is derived from those). Observed density is not an input, so density persistence is not a legal baseline. The official baseline is MSIS (PS = 0).

| Model | All 1,810 | 2024 (n=463) | Kp ≥ 5 (n=366) |
|---|---:|---:|---:|
| MSIS | 0.000 | 0.000 | 0.000 |
| LightGBM | 0.6734 | 0.6344 | 0.6260 |
| GRU (seed 480 only) | **0.7223** | **0.7151** | **0.6713** |
| Density persistence (illegal at inference; reference only) | 0.773 | 0.796 | 0.759 |

**Leakage.** 1,347 / 1,810 official test samples overlap a training window in time (all 1,327 Phase 1.2 IDs and all 20 scored 2003 IDs). The 463 samples from 2024 have no overlap; 2024, including Gannon, is the only clean official test.

**SDI** (12 h bins, 7-day trailing slope, burns masked). Gannon peak minus quiet = **7.1 m/day**. Adding SDI to LightGBM on Track B does not improve PS (five seeds 480–484; ΔPS = with-SDI minus without): all 1,070 **−0.0006 ± 0.002**; 2024 **−0.0006 ± 0.002**; Kp ≥ 5 (n=196) **−0.003 ± 0.004**; Gannon (n=12) **−0.018 ± 0.018**. Every change is within noise. SDI features take 0.68% of total LightGBM gain.

**Why: redundancy with OMNI2, not leftover thrust.** After controlling for OMNI2, SDI's partial correlation with the early density residual is **+0.014** (n=3,010) and **−0.056** on the test set. The 7-day index lags Kp by about 2 days (r = 0.155 at lag 2 vs 0.092 at lag 0). A 3-day slope was noisier (r = 0.038 vs Kp). The ~47% maneuver mask is not the cause (0.476 quiet vs 0.469 at Kp ≥ 5; unmasked SDI correlates worse with Kp, 0.031 vs 0.092). TLEs are not slower in storms (median age 0.51 d at Kp ≥ 5 vs 0.58 d quiet). Altitude is a real mismatch (Starlink ~547 km; most test samples are Swarm-C at median 456 km, MSIS density ratio ≈ 3.85), but scaling SDI by that ratio made the relationship worse. Added 12/24/48 h lag features; best remaining partial was +0.051 at 48 h, still small. Still a null.

## 4. GRU status

Committed and trained on the same legal inputs and splits as LightGBM (35,201 parameters; 14-day hourly OMNI2 window). **Seed 480 only.** 29 epochs, about 35 minutes on Apple MPS. Test PS: **0.7223 / 0.7151 / 0.6713** (all / 2024 / Kp ≥ 5) vs LightGBM 0.6734 / 0.6344 / 0.6260. Best validation PS 0.676; validation PS ranged about 0.63–0.68 over the last epochs. An earlier run produced NaNs because non-finite targets in padded rows were back-propagated; the fix was to replace non-finite targets before squaring, clip z-scores at ±6, skip non-finite steps, and use learning rate 5e-4. 44 unit tests pass. Caveat: one seed, so this is not yet an uncertainty-aware result.

## 5. Next steps

A 5-seed GRU run on the CS CRC cluster is the clear next step **after a go-ahead** (five seeds ≈ 3 hours on the Mac). It still needs: tested SSH, the partition and GPU request (gres), a data copy (`msis_prior.parquet` is 167 MB, plus `omni2_timeline` and the dataset files; no `.env`), a seed loop or Slurm array, and a conda env. Then write the report this week; a Track B GRU is optional.

## 6. Questions

- **(a) Novelty / null result.** Is a rigorous negative result on SDI acceptable as the CSC 580 novelty (forecast-valid index; sees Gannon; no 72 h skill once OMNI2 is present; lag and redundancy diagnosed; data named that would test the claim properly)? Or pivot: SDI as nowcast/validation, or the GRU / PS-weighted training as the contribution?
- **(b) Which test set to headline:** official 1,810 (includes 1,347 time-overlapping samples) vs 2024-only (the clean 463)?
- **(c) Uncertainty.** Track A LightGBM and the GRU are each a single seed (480). Track B used five seeds plus a bootstrap. Is a multi-seed requirement and an uncertainty standard expected?
- **(g) 5-seed GRU / CRC.** Is a 5-seed GRU result needed, and is CRC use appropriate?
- **(d) AI-use disclosure expectations.**
- **(e) Report scope for 6 pages** (what to cut: diagnosis vs models vs related work).
- **(f) After the class:** is continuing toward a workshop or conference paper realistic, and what venue?

## 7. More data / continuing later

Public TLEs update about every 10 hours and average drag over days, so they largely repeat OMNI2. What would add information: **SpaceX historical GPS ephemerides and maneuver times** (lag of hours, not days; clean thrust vs drag). The public ephemeris mirror keeps only about the latest 3 days; a Figshare archive covers only 25 November–1 December 2024. Path: former SpaceX manager Steve, and Pat Oleniuk, toward Starlink Space Safety. Also: self-archive public ephemerides going forward; a nowcast experiment (correct density now with the latest drag); deferred GOES ablation.

## 8. Feedback wanted

Priorities for the remaining week: report writing vs a 5-seed GRU vs reframing the novelty, given the SDI null and a single-seed GRU that currently leads LightGBM.
