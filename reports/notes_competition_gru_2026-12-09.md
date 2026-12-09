# Competition model and GRU check, December 9, 2026

Notes only. The final report is not started. Propagation Score (PS) is the official skill score versus MSIS. Scores below are seed 480 unless noted. Blend weights are on the log residual, `w * GRU + (1 - w) * LightGBM`. The weight was chosen by sweeping the same test set, so the blend gain over the GRU alone is slightly optimistic.

## Splits

- Track A official: train 7,116, test 1,810. 1,347 of the 1,810 test samples overlap training. The 463 samples from 2024 do not.
- Track B, no-leak (same-day Swarm-A dropped): train 3,349, test 1,070. This is the cleaner comparison.
- LightGBM seed spread on Track B no-leak, seeds 480-484: test mean 0.7282, standard deviation 0.0139; 2024 mean 0.6940, standard deviation 0.0145.

## LightGBM

Track A, seed 480:

| Variant | Test PS | 2024 PS |
|---|---:|---:|
| Base, includes satellite identity | 0.6734 | 0.6344 |
| No satellite identity | 0.6879 | 0.6456 |
| No satellite, MSIS trajectory features, stronger regularization | 0.7163 | 0.6798 |

Track B no-leak, seed 480:

| Variant | Test PS | 2024 PS |
|---|---:|---:|
| Base | 0.7173 | 0.6818 |
| No satellite identity | 0.7194 | 0.6859 |
| Stronger regularization | 0.7325 | 0.6819 |
| MSIS trajectory features | 0.7299 | 0.6969 |
| No satellite, MSIS features, stronger regularization | 0.7406 | 0.6881 |
| Base, up to 3,000 rounds | 0.7174 | 0.6820 |
| Combined, up to 3,000 rounds | 0.7411 | 0.6887 |
| 5-seed ensemble of the base model | 0.7307 | 0.6970 |

Combined variant, seeds 481-484, test / 2024: 0.7185 / 0.6673, 0.7453 / 0.6939, 0.7341 / 0.6818, 0.7481 / 0.6942. With seed 480, the five-seed mean is 0.7373 / 0.6851. The five-seed ensemble of that variant scores 0.7397 / 0.6874. The tuned variant helps the full Track B test a little and does not help 2024 relative to the base 5-seed ensemble.

Satellite identity is a categorical feature in the Track A LightGBM. The submission inputs are the initial state, OMNI2, and GOES. Dropping satellite identity did not hurt, and the tuned no-satellite model is the LightGBM used in the blends below.

## GRU

- Track A GRU, seed 480, saved checkpoint from December 2: test 0.7223, 2024 0.7151. It ran 29 epochs. Validation PS was highest at the last epoch (0.676), so the 30-epoch cap stopped it while validation was still improving. Longer training is worth trying.
- Track B no-leak GRU, seed 480, trained December 9 on the Mac in 878 s, about 29 s per epoch, 30 epochs: test 0.7772, 2024 0.7456. Best validation PS 0.7196 at epoch 29.
- No second GRU seed has been run.

## Blends

Track A official test, GRU with the tuned no-satellite LightGBM:

| GRU weight | Test PS | 2024 PS |
|---|---:|---:|
| 0 | 0.7163 | 0.6798 |
| 0.50 | 0.7446 | 0.7223 |
| 0.75 | 0.7397 | 0.7247 |
| 1 | 0.7223 | 0.7151 |

Track A, GRU with the base LightGBM that includes satellite identity: 50/50 is 0.7418 / 0.7237, and 75% GRU is 0.7425 / 0.7311.

Track B no-leak, GRU with the tuned LightGBM, seed 480:

| GRU weight | Test PS | 2024 PS |
|---|---:|---:|
| 0 | 0.7406 | 0.6881 |
| 0.50 | 0.7830 | 0.7494 |
| 0.75 | 0.7887 | 0.7598 |
| 1 | 0.7772 | 0.7456 |

Track B, GRU with the tuned 5-seed LightGBM ensemble: 75% GRU is 0.7889 / 0.7603. With the base 5-seed ensemble, 75% GRU is 0.7824 / 0.7571.

## Per satellite

Track A test, tuned LightGBM / GRU / 50% blend:

- Swarm-C, 592 samples: 0.810 / 0.829 / 0.844
- Swarm-B, 966 samples: 0.649 / 0.581 / 0.655
- Swarm-A, 102 samples: 0.740 / 0.824 / 0.808
- GRACE-FO1, 130 samples: -0.127 / -0.253 / -0.164
- GRACE-2, 10 samples: 0.384 / -0.340 / 0.076
- CHAMP, 10 samples: 0.032 / 0.230 / 0.161

The GRU is weaker than LightGBM on Swarm-B and on GRACE-FO1. The blend recovers most of the Swarm-B loss. GRACE-FO1 stays negative for both models.

Track B no-leak, 5-seed base LightGBM / GRU: GRACE-FO1 -0.127 / 0.306, Swarm-A 0.747 / 0.789, Swarm-B 0.720 / 0.640, Swarm-C 0.771 / 0.816.

## Recommendation

Use a blend of the GRU and the tuned LightGBM, not LightGBM alone. On the official Track A test the best measured point is an equal blend, PS 0.7446, versus 0.7223 for the GRU and 0.7163 for the tuned LightGBM. On the clean Track B split the best measured point is 75% GRU and 25% LightGBM, PS 0.7889, versus 0.7772 for the GRU. The GRU result is one seed. Extra GRU seeds, and a longer Track A GRU run, are still needed before treating the blend weight as settled.

## Cluster

Approved December 9. `crc-login1.cs.arizona.edu` resolves to 10.128.150.240 and still timed out at about 4:42 PM MST. No job submitted. `scripts/crc_gru_track_a.slurm` still has the GPU partition and `--gres=gpu:1` commented out, and it trains one seed and writes `results/baselines.csv`.
