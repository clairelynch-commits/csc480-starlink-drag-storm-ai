# Public-data check, 2026-12-09

Notes for the final write-up (not the report itself). Follows Prof. Pacheco's 2026-12-07 reply: try additional data, and if none arrives in time, write up the negative result with a postmortem. All checks were done on Dec 9, 2026 (times in MST, UTC-7, unless marked UTC). No Space-Track downloads, no requests or forms submitted, nobody contacted. Existing result numbers in `results/` and the progress report are unchanged.

Scratch scripts and the small Figshare sample are in `data/figshare_sample/` (gitignored).

## Summary

| Option | Covers Feb 2022 / May 2024? | Separates thrust from drag? | Before the deadline? |
|---|---|---|---|
| Live SpaceX ephemerides (MEME + OCM) | No, current files only | OCM lists planned burns; MEME does not | No (future archive only) |
| Ephemera third-party archive | No, starts 2026-08-30 | Same as the source | No |
| Figshare SpaceTrack-TimeSeries | No, Nov 26 - Dec 1 2024, quiet | No | Done: TLE precision check below |
| CelesTrak SupGP | Maybe; history by form request only | No (SGP4 fit to SpaceX predictions) | Only if Claire submits the form |
| Passive Starlinks in the existing data | No clean case | Yes in principle | Done: none usable |
| Passive Starlinks outside the 150 | Probably | Yes in principle | Needs Space-Track download (Claire's yes) |
| Slow Kalman background offset (2024) | Uses existing data | n/a | Done: no gain |
| Nowcast correction at t0 | Uses existing data | n/a | Done: small, mostly a 2024 offset |
| Other precise LEO orbits (Swarm, GRACE-FO, ILRS, Sentinel, Planet) | Yes for some | Some have no thrusters | Not as a Starlink test (see below) |

Conclusion unchanged: no public source has storm-time Starlink orbits that separate thrust from drag. Public data is still the bottleneck.

## 1. Live SpaceX public ephemerides
Source: https://api.starlink.com/public-files/ephemerides/ (README.md and MANIFEST.txt, fetched 15:50 MST).
- README: mirror of the files Starlink uploads to Space-Track, Modified ITC format with position/velocity covariance, "72 hours of prediction, and updated every 8 hours".
- MANIFEST.txt lists **11,158 MEME files**, all status "Operational", all with epochs on day 343 (Dec 9) between **16:xx and 21:xx UTC**. One file sampled: created 2026-12-09 18:18:18 UTC (11:18 MST), 60 s steps, 72 h span (18:07 UTC Dec 9 to 18:07 UTC Dec 12), source "blend", 17,287 lines. Every listed epoch was under 7 h old at the time of the check, which fits the stated 8 h cadence. Not watched over several cycles.
- Per-satellite OCM file (`STARLINK-34567.txt`, CCSDS OCM 3.0, NORAD 64795): the copy saved on the box at 10:24 MST had CREATION_DATE 2026-12-07T21:36Z (14:36 MST Dec 7); at 15:50 MST it had CREATION_DATE 2026-12-09T21:47Z (14:47 MST Dec 9). So at 10:24 MST the OCM file was about 1.8 days old, and this file does **not** seem to follow the 8 h cadence. Each OCM covers 7 days, carries covariance, and has `MAN_BASIS = PLANNED` burn records (now 2 SK burns: 2026-12-10T01:38Z for 124.7 s and 2026-12-11T01:33Z for 63.8 s, about 3.2e-7 km/s^2 along-track). No OCM manifest was found (MANIFEST_OCM.txt returns 404).
- Only the current set is online, so it has no history and is future work. A logger saving each manifest (about 11k files × about 2 MB, 3 times a day, so about 65 GB/day) would be too big for this Mac.
- Third-party archive: github.com/Kira-Ryan/ephemera (created 2026-08-31) says it archives every manifest since 30 Aug 2026, 3 manifests a day, median about 11,130 files each. It also says Space-Track stopped mirroring the files on 28 Jul 2025 (not verified). It doesn't cover 2022 or 2024.

## 2. Figshare SpaceTrack-TimeSeries (doi:10.6084/m9.figshare.29067764, arXiv 2506.13034)
- One 10.46 GB `data.zip` (7,110 members): 6,761 ephemeris CSVs (one per Starlink, MEME frame, 60 s), 330 daily TLE files (2024-04-28 to 2025-04-01), and 8 "overlapped" TLE days. The member list was read with HTTP range requests; only 12 ephemeris files (39 MB) were pulled.
- **148 of the 150 SDI satellites are in it.**
- What each file really is: a stitch of successive SpaceX prediction releases. Integrating each 60 s step with two-body + J2 leaves 0.2-0.3 m, but there are jumps at the release boundaries about every 8 h (sometimes 16 or 24 h when a release is missing). **Jump size median 143 m (IQR 108-294 m, n = 41, max 5.3 km)**, which is SpaceX's own 8-16 h prediction error in quiet conditions. The last release in each file then runs 48-72 h as pure prediction; from about Nov 29 21:00 UTC the steps are also not self-consistent (constant 107 m per step), so I used only the first 50 h. GPS-anchored coverage is about Nov 26 04:00 UTC to Nov 28/29 per satellite.
- **TLE vs operator ephemeris (12 satellites, 85 TLEs, SGP4 TEME converted to GCRS with astropy):**

  | Lead after TLE epoch | median 3D error | 90th pct | radial RMS | along-track RMS | cross-track RMS |
  |---|---|---|---|---|---|
  | 0 h | 0.99 km | 3.0 km | 0.30 km | 4.5 km | 0.24 km |
  | 6 h | 1.5 km | 6.0 km | 0.42 km | 7.5 km | 0.26 km |
  | 12 h | 3.5 km | 11.3 km | 0.37 km | 12.3 km | 0.27 km |
  | 24 h | 8.6 km | 25.7 km | 0.43 km | 22.0 km | 0.29 km |

  The errors are mostly along-track, which is where drag and thrust show up. The operator files agree with the next release to about 0.1-0.3 m per step and about 100-300 m at release boundaries, so they are about 10x better than TLEs at epoch. (Results: `data/figshare_sample/tle_vs_eph_errors.csv` and `tle_vs_eph_decay.csv`; script `tle_vs_eph.py`, needs `sgp4` and `astropy`, which are not in `.venv`.)
- Side finding: 3 of the 12 sampled satellites (47594, 47880, 48016) were being lowered at about 2.3-2.7 km/day in late Nov 2024 (controlled deorbit; SATCAT decay Feb 2025), and both TLEs and ephemerides agree on it.
- Use for the write-up: it gives a measured number for "TLEs are about 1 km / 4.5 km along-track off at epoch" in a quiet week. It cannot test the storm hypothesis (quiet week, predictions, no maneuver records).

## 3. CelesTrak SupGP
Source: https://celestrak.org/NORAD/elements/supplemental/ and /NORAD/archives/sup-request.php (read only, no form submitted).
- SupGP are SGP4 element sets that CelesTrak fits to operator data. For Starlink the source is "SpaceX-E", fitted to the same public SpaceX prediction files, "from the current epoch forward". Current Starlink file: 11,161 sets, epochs 2026-12-08 09:16 to 2026-12-09 20:54 UTC, fit RMS about 0.25 km (first rows 0.247, 0.258).
- History: the request form says data is available "for many active unclassified objects from 2008". Limits are 10 requests per 24 h, up to 100 satellites and 20,000 records per request, sent by email within 2 h, with a CAPTCHA. It does not say from when Starlink SupGP history starts.
- Value: likely better positions than TLEs at about the same 8 h cadence. They are still mean elements with no thrust record, and fits across a burn are degraded. So SupGP would not fix the two main problems (cadence, thrust), only TLE noise.
- **Decision for Claire:** submit the SupGP history form herself, for example two requests covering 150 satellites for 2022-01-20 to 2022-02-17 and 2024-04-26 to 2024-05-24, if she wants a TLE-vs-SupGP check of the storm windows. I did not submit anything.

## 4. Inactive or deorbiting Starlinks (existing files only)
- Within the 150 SDI satellites (`gp_history.parquet`), I looked for satellites with no altitude rise > 50 m in ±10 days around each storm:
  - Feb 2022 (peak 2022-02-03 12 UTC): 16 satellites, but all have a net change of -0.06 to +0.06 km, so they are being held on station by small burns, not drifting passively.
  - Gannon (2024-05-11): 1 satellite, NORAD 47147 (median 546.4 km, net -2.48 km). Daily altitude change: about 0 m/day before May 10, then -58, -207, -333, -251, -462, -204, -271, -459, -198 m/day from May 10 to May 18, then +31 and +73 on May 20-21. The decay peaks on days +3 and +6, after the density peak, and is followed by raises, so it looks like the satellite was being operated (attitude or a paused thrust schedule). It is not a clean passive reference. 46152 and 48307 (SATCAT decay 2024-09 and 2024-07) were still holding station through the storm; 48307 began a fast descent on May 19 (-12 km/day).
- Outside the 150 (from the existing snapshots, last TLE per object, inclination 52.9-53.2°):
  - Jan 2022: 31 Starlinks at 450-540 km (median 535 km), 29 with ndot > 0.
  - Apr 2024: 52 Starlinks at 450-540 km (median 477 km), all 52 with ndot > 0.

  These are candidates for failed or deorbiting satellites. Their histories are not on disk. **They need a Space-Track gp_history download of about 83 NORAD IDs over two short windows (about 9 requests at 10 IDs each), which needs Claire's yes.** McDowell's Starlink statistics (planet4589.org/space/con/star/stats.html, updated 2026-12-08) sort satellites into "Failed, decaying" vs "Disposal underway", which would help separate drifting satellites from ones being thrust down. Even passive objects only remove the thrust problem; they keep the 9.6 h TLE cadence and the 1-2 day decay lag.

## 5. Slow Kalman as a 2024 background-offset feature, and a nowcast variant (existing outputs only)
Track B 2024 test samples (n = 463). The target is the no-SDI LightGBM early error e_early (median log error over the first 6 h, mean over 5 seeds, `results/track_b_nosdi_early_error*.csv`). The SDI is the value at t0. Script: `data/figshare_sample/offset_check.py`. "LOMO" means leave-one-month-out within 2024: the correction is fitted on the other 2024 months, so this is a diagnostic upper bound that uses 2024 labels, not a legal model.

| Split | SDI | r | partial r (6 OMNI2) | r of monthly means | r within month | e_early RMSE: none → 2024 bias only → bias + SDI |
|---|---|---|---|---|---|---|
| official | kalman_q1e-5 (slow), quiet-normalized | +0.061 | +0.069 | +0.12 | +0.06 | 0.2157 → 0.2147 → 0.2151 |
| official | kalman_q1e-5 (slow), raw level | +0.113 | +0.119 | +0.61 | +0.10 | → 0.2141 (-0.7%) |
| official | kalman (tuned) | +0.305 | +0.310 | +0.72 | +0.16 | → 0.2049 (-5.0%) |
| official | ndot | +0.241 | +0.319 | +0.56 | +0.20 | → 0.2098 (-2.7%) |
| official | ols7_orig | +0.050 | +0.055 | +0.36 | +0.03 | → 0.2150 (-0.3%) |
| noleak | kalman (tuned) | +0.200 | +0.201 | +0.42 | +0.13 | 0.3308 → 0.2721 → 0.2708 |
| noleak | kalman_q1e-5 raw | +0.077 | +0.099 | +0.23 | +0.08 | → 0.2720 |

- The **slow Kalman as a background-offset feature doesn't help** (at most 0.7% lower early-error RMSE, even with 2024 labels used for fitting).
- The tuned Kalman carries the only signal (r = 0.31, matches `results/sdi_estimators_model_resid.csv`), and **most of it is between months**, i.e. a slow 2024 background offset rather than storm-time information. In the noleak split a constant 2024 bias already removes 17.7% of the early-error RMSE, and the SDI adds only 0.4 percentage points more.
- Nowcast reading: even when fitted on 2024 itself, an SDI correction at t0 removes at most about 5% of the first-6 h error. That is consistent with the LightGBM SDI features' official 2024 ΔPS of +0.0007 (kalman) in `results/track_b_sdi_estimators.csv`, and with Prof. Pacheco's point that the Kalman estimate is not usable within the 12 h window.
- A legal version (fit the offset on out-of-fold 2019-2023 errors) would need retraining Track B with cross-validation. It is not done and is optional.

## 6. Other public precise LEO orbit or density sources (not checked in depth)
- **TU Delft thermosphere data** (thermosphere.tudelft.nl, CC BY 4.0): CHAMP, GRACE, GRACE-FO, GOCE and Swarm densities, Swarm POD densities updated monthly (June 2026 posted 2026-07-27), so it covers Feb 2022 and May 2024. These are the same satellites as the STORM-AI targets, so they are not an independent drag reference. Altitude about 430-520 km.
- **ESA Swarm PSO** (swarm-diss.eo.esa.int): reduced-dynamic and kinematic GPS orbits at cm level, 2013 to now (registration needed). Swarm maneuvers are rare and documented, which makes Swarm a clean drag reference, but again these are STORM-AI target satellites.
- **ILRS SLR** (CDDIS, NASA Earthdata login): passive spheres (Larets about 690 km, Stella/Starlette about 800+ km). No thrust, but they are high, drag is weak, and they would need my own orbit determination. Research-scale work.
- **Planet Doves:** CelesTrak SupGP has a "Planet-E" source (Planet's own ephemerides) at about 475-525 km. The satellites have no thrusters but use differential drag through attitude, so area changes. History only by SupGP request. A second CelesTrak query for this failed with a TLS error and was not retried.
- **HASDM SET database:** 2000-2019 only, so no 2022 or 2024.

None of these provides storm-time Starlink orbits with thrust separated. The only route to the original hypothesis is still SpaceX's own post-fit ephemerides plus maneuver logs (Claire is pursuing this herself).

## Open decisions for Claire
1. CelesTrak SupGP history request: submit it herself or skip it (low value, see §3).
2. Space-Track download of about 83 candidate passive Starlink histories (§4): yes or no.
3. Optional legal nowcast/offset retrain (§5): probably skip, given the upper bound.
4. Future work only: a small logger for the live OCM files (planned burns), for example the 150 SDI satellites only, on a machine with disk space. **The Mac has about 0.5 GB free** (`df` at 15:55 MST), which matters for any GRU training or new downloads.

## 7. Precision, added 2026-12-09 16:35 MST (Claire asked whether any option is more precise than the TLEs)
- Position: yes. SpaceX ephemerides are much more precise than the TLEs: TLE median 3D error 0.99 km at epoch (along-track RMS 4.5 km), while SpaceX release-to-release jumps are a median 143 m, and SupGP fits the SpaceX predictions to about 0.25 km. Ephemerides are also sampled every 60 s instead of about every 9.6 h.
- Decay (the quantity the index uses): in `data/figshare_sample/tle_vs_eph_decay.csv` (12 satellites, first 48 h, quiet), the scatter of semi-major axis around a linear fit has median 17.8 m for TLE mean SMA and 77.6 m for the 95-min orbit-averaged osculating SMA from the ephemeris. The two decay rates differ by a median 18.8 m/day (20.4 m/day excluding the 3 deorbiting satellites). So higher position precision did not give a cleaner decay estimate in this small quiet-week check; the osculating SMA still varies and the files are stitched predictions. The finer cadence remains a potential timing advantage.
- Coverage is the binding limit: the precise public data covers only the quiet Figshare week and the present, not Feb 2022 or May 2024.

## 8. Does any public option give more precise, more frequent data, or thrust separation? (Claire, 2026-12-09 16:34 MST)
- Figshare SpaceX ephemerides: more precise (about 0.1-0.3 km) and more frequent (60 s), but no burn records (MEME prediction files), and only Nov 26 - Dec 1 2024, a quiet week.
- Live SpaceX ephemerides: precise and 60 s; the OCM files list planned burns; current files only.
- CelesTrak SupGP: somewhat more precise (about 0.25 km fit), but about 8 h cadence, mean elements, no burns; history by request only.
- Decaying Starlinks from TLEs: thrust-free if truly passive, but same TLE precision and cadence; candidates' histories not downloaded.
- Why none helps the models: an index feature must exist at the forecast times in training and test; the precise, frequent files do not cover the 2022/2024 storm periods. And without burn records or passive satellites, storm-time thrust stays mixed into the decay.
