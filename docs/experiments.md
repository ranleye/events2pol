# Experiments

Index of experiments run on the project. Each entry gives the ID, title, date(s), and the main
result (for planned experiments, the question). Full write-ups, with the question, procedure,
results, and takeaways, are in the detail files. IDs are numbered globally across all files. Code
and theory are described in [src_overview.md](src_overview.md) and its detail files.

| Detail file | Contents |
|---|---|
| [exp_bias_and_sensor.md](exp_bias_and_sensor.md) | E1–E9, P1–P4: the `scene_b3` bias sweep |
| [exp_dataset.md](exp_dataset.md) | E10–E14: `indoor_50` checks, curation, augmentation, split, loading speed |
| [exp_gt_quality.md](exp_gt_quality.md) | E17, E20: noise and zero-light level of the FLIR GT |
| [exp_training.md](exp_training.md) | E15, E16, E18, E19, P5, P6, P8: overfit tests, screening runs, training runs |

**Conventions** (all detail files; each detail file lists its own additions and exceptions).
- IDs: E (completed) and P (planned) are two separate lists, each numbered globally across all
  detail files. When a planned experiment is completed, it gets the next E number, and its P
  number is retired. A retired P number is not reused: a new planned experiment gets the number
  after the highest P number ever used. P7 was completed as E19.
- Commands run from the repository root in PowerShell, with `$env:PYTHONPATH="src"` and the
  `events2pol` conda environment's Python (`C:\Users\oddly\.conda\envs\events2pol\python.exe`),
  which the Metavision SDK requires.
- Bias configurations are written as OFF/ON/FO/HPF, for example -10/-10/-35/0 for
  `bias_diff_off = -10`, `bias_diff_on = -10`, `bias_fo = -35`, `bias_hpf = 0`.
- Where an experiment used a temporary analysis script, the script is not in the repository and
  the procedure is described in enough detail to rewrite it.

---

## [exp_bias_and_sensor.md](exp_bias_and_sensor.md)

Completed:
- **E1.** Registering one GT capture to the `scene_b3` sweep (2026-09-29). Registration works only
  where the polarization signal stands out from noise within one period; one registration (the
  FO = -35 median) is used for every configuration.
- **E2.** Patch set selection (2026-09-29). `high_dolp` (monitor background) and `low_dolp` (one of
  the squares), each with a patch mean DoLP range below 0.015 and AoP deviations within 1 degree.
- **E3.** Box-restricted loading gives identical results (2026-09-30). Identical results, run time
  205 s (full array) against 16 s (boxes).
- **E4.** Rotation and static noise rates in noise-dominated configurations (2026-09-30). In these
  configurations the rotation rate is essentially all noise, so threshold ratios are undefined; the
  static rate is up to 21% above the rotation rate, which motivated P4.
- **E5.** Hot pixels (2026-09-30). One hot pixel dominates its 8x8 patch; without masking, OFF = -20
  and -30 configurations look much worse than they are.
- **E6.** Bias screening of `scene_b3` (2026-09-30). Best settings are OFF/ON of -10 or -20 with
  FO = -35 and HPF = 0; the top three cannot be ranked against each other.
- **E7.** Ranking robustness to the threshold ratio (2026-09-30). The screening argument identifies
  the best configurations but not the ranking of the rest; raw-ratio metrics (`Q_raw_r` etc.) were
  added, and which `Q` is more meaningful is open (P3).
- **E8.** Closure residuals across configurations (2026-09-30). At HPF = 60 the noise correction is
  large compared with the signal; the cause is not tested.
- **E9.** Threshold ratio values in the top configurations (2026-09-30). The noise correction
  changes `r` by a few percent at most; the data does not show which estimate is closer to
  `theta_ON / theta_OFF`.

Planned:
- **P1.** Patch/rotation independence. Are scatter across patches and scatter across rotations
  interchangeable, as pooling them into one `Q` assumes?
- **P2.** Phase angle calibration against ground truth. What constant offset and direction relate
  `phase_angle_deg()` to GT AoP?
- **P3.** `|c1|` against ground-truth DoLP. Does `|c1| / N` follow `beta(D)` on a line through the
  origin, giving an estimate of the OFF contrast threshold, and which threshold ratio gives
  waveforms closer to the expected amplitude?
- **P4.** Intensity dependence of the noise. Does the static noise rate differ from the
  rotation-time noise rate because of the intensity at the end angle?

## [exp_dataset.md](exp_dataset.md)

- **E10.** GT duplicate-frame check on `indoor_50` (2026-10-15). No duplicate frames, no duplicate
  or non-monotonic timestamps, and no saturation across all 50 scenes.
- **E11.** Registration quality assessment and dataset curation for `indoor_50` (2026-10-15 to
  2026-10-22). Parallax is real and scene-dependent: 24 of 74 collected scenes were excluded by
  visual review. Settled recipe: GT DoLP, heatmap denoising disabled, tight bounds derived per rig
  session, 8x20 grid, Powell capped at 50 iterations.
- **E12.** Phase-aware rotation-augmentation pipeline for `indoor_50` (2026-10-22 to 2026-10-23).
  Built: 4 crops x 2 rotations per scene, events binned by true polarizer phase (180 bins) instead
  of time, rotation variants made by a per-event phase shift.
- **E13.** Train/validation/test split for `indoor_50`, with a GT DoLP distribution check
  (2026-10-26). Scene-level split stratified by rig-mount group; `--seed 1` adopted after the DoLP
  check, since group stratification alone did not give similar DoLP distributions with 7 holdout
  scenes per split.
- **E14.** Data-loading speed of `build_phase_voxel()` (2026-11-03). `build_phase_voxel()` now
  uses a one-pass version; data loading (about 4.5 s per sample per worker) is still slower than the
  GPU step. Storing voxels on disk was not pursued (about 221 MB per sample).

## [exp_gt_quality.md](exp_gt_quality.md)

- **E17.** Noise of the `indoor_50` ground truth (2026-11-16). One pooled noise model describes all
  scenes; `tau_lo`/`tau_hi` set to 0.08/0.12 (median GT AoP noise about 20/15 deg). At median
  brightness, GT DoLP below about 0.07 cannot be told apart from 0.
- **E20.** Zero-light level of the FLIR camera (dark frames and exposure series) (2026-12-04 to
  2026-12-08). The exposure series gives `b` of about -17 DN; if that applies to the GT, the current
  GT DoLP is too high (median 0.096, corrected 0.067). The dark frames taken before warm-up do not
  agree with it.
  Decision: the GT is not corrected (`b` = 0).

## [exp_training.md](exp_training.md)

Completed:
- **E15.** Overfit one `indoor_50` scene, with LR-schedule and loss-weight follow-ups (2026-11-09 to
  2026-11-13). The pipeline check passes. The `loss_dolp` floor (about 0.032) is the error of a
  smoothed GT, and the resume schedule limited `loss_aop` (0.034 with threshold 1e-4 in FU1).
- **E16.** Overfit five `indoor_50` crops, both rotation variants (2026-11-11 to 2026-11-13). No
  sign of a rotation-augmentation error and no crop far worse than the others; the fit did not
  converge (training loss 0.233), and LR 1e-3 was too high for most of the run.
- **E18.** Screening runs on the full `indoor_50` split: LR schedule and AoP loss weight
  (2026-11-17 to 2026-11-21). Adopted `--lr 5e-4 --lr_factor 0.5 --lr_patience 5 --lr_threshold
  5e-3`; validation loss bottoms out at about 0.616-0.618 at LR 2.5e-4 to 1.25e-4. The AoP-weight
  comparison is inconclusive.
- **E19.** Loss components at AoP loss weights 1.0 and 0.6 (2026-12-04). Weight 0.6 gives no
  measurable benefit; validation `loss_dolp` (0.038-0.039) is at the level GT noise alone gives.
  `--aop_loss_weight` stays at 1.0.

Planned:
- **P5.** First training run on the full `indoor_50` split. How well does UNet_v2 generalize on
  the full seed-1 split, by validation loss and, for the chosen checkpoint, `eval.py` on `test/`?
- **P6.** Overfit one scene against blurred GT DoLP (optional). Does overfitting against a 5x5
  box-blurred GT DoLP bring `loss_dolp` far below 0.032, confirming the E15 floor is GT noise?
- **P8.** Deeper UNet (`UNet_v3`) on the full `indoor_50` split. Does a fourth UNet level, which
  doubles the theoretical receptive field, lower the validation loss compared with `UNet_v2` (P5)
  by more than the seed-to-seed spread?
