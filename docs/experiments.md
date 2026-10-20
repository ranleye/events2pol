# Experiments

Experiments run on the project, each with the question it answers, the procedure, the result,
and the main takeaways. Planned experiments are at the end. Code and theory are described in
[src_overview.md](src_overview.md); this file records what was tested and found.

**Conventions.**
- Commands run from the repository root in PowerShell, with `$env:PYTHONPATH="src"` and the
  `events2pol` conda environment's Python (`C:\Users\oddly\.conda\envs\events2pol\python.exe`),
  which the Metavision SDK requires.
- Bias configurations are written as OFF/ON/FO/HPF, for example -10/-10/-35/0 for
  `bias_diff_off = -10`, `bias_diff_on = -10`, `bias_fo = -35`, `bias_hpf = 0`.
- `scene_b3` is the bias sweep at `I:\events2pol_data\orig_events\scene_b3` (external HDD): 42
  configurations, 5 periods each, `.raw`. Its ground truth is
  `I:\events2pol_data\gt_raw\scene_b3.h5`. The scene is an LCD monitor with its polarizing film
  removed and three squares of lower DoLP in front of it.
- Where an experiment used a temporary analysis script, the script is not in the repository and
  the procedure is described in enough detail to rewrite it.
- E10 and E11 (`indoor_50` dataset quality checks) were instead run on macOS, from the repository
  root in bash/zsh, with `openeb-5.3.0/build/utils/scripts/setup_env.sh` and `.venv-metavision`
  sourced/activated (see project `CLAUDE.md`), not the Windows/PowerShell/conda setup above.
  `indoor_50` is a 50-scene dataset (`data/indoor_50_events/scene_I<N>/`,
  `data/indoor_50_gt/scene_I<N>.h5`) of static indoor scenes, EVK4 and FLIR mounted 2-3 inches
  apart, about 6-7 ft from the scene.

---

## Completed

### E1. Registering one GT capture to the `scene_b3` sweep (2026-09-29)

**Question.** Can the single FLIR capture be registered to the event data of every
configuration, and which event heatmap makes that possible?

**Procedure.**
1. Heatmap source: the static recording (pure noise, expected to follow intensity) was tried
   first, then the first 180-degree period of the rotation recording.
2. Scale estimated by hand: one object measured 218 px in the GT DoLP image and 314 px in a
   first-period rotation heatmap, giving 0.694 GT px per sensor px.
3. Registration of the first-period rotation heatmap against GT DoLP:
   ```
   python -m events2pol.register_sweep --sweep-dir I:/events2pol_data/orig_events/scene_b3 `
       --gt I:/events2pol_data/gt_raw/scene_b3.h5 --output-dir data/registration/scene_b3_fo_-35 `
       --min-scale 0.59 --max-scale 0.80 --configs "*_fo_-35_*" --plot-comparison
   ```
   A first run on `--configs "*_off_-20_on_-20_*"` (all FO and HPF values) went to
   `data/registration/scene_b3_subset/`.

**Results.**
- The static heatmap had no visible structure: GT intensity is nearly uniform across the monitor,
  so intensity-dependent noise has nothing to follow. The rotation heatmap showed the squares,
  darker (fewer events) where DoLP is lower.
- FO = -35: 12 of 14 configurations agreed to within about 2 sensor px (one outlier at about
  7 px). Median: scale 0.6951, center (584.7, 565.1) in GT px, written to
  `data/registration/scene_b3_fo_-35/registration.json`.
- FO = 0 and FO = 35 (tested at OFF = ON = -20), and OFF = ON = -30 at FO = -35: the heatmap had
  no visible structure and the fit was false. False fits landed on the same parameter values
  (scale 0.6425, center (464.7, 343.6) or (812.8, 568.1)) with mutual information 0.02–0.06.

**Takeaways.**
- Registration only works where the polarization signal stands out from noise within one period.
  Configurations where it fails are the same ones that later score worst.
- The mapping is a property of the optics, so one registration (the FO = -35 median) is used
  for every configuration.

**Reproducible:** yes, with the commands above.

### E2. Patch set selection (2026-09-29)

**Procedure.** `select_patches.py` with the E1 registration, placing one 6x6 grid of 8x8 px
patches (8 px gaps, 88x88 px overall) per session:
```
python -m events2pol.select_patches --registration data/registration/scene_b3_fo_-35/registration.json
```
The two saved grids were renamed `high_dolp` and `low_dolp` in
`data/registration/scene_b3_fo_-35/patch_sets.json`.

**Result.** `high_dolp` spans sensor x 51–139, y 581–669 (monitor background); `low_dolp` spans
x 606–694, y 190–278 (one of the squares). Each has a patch mean DoLP range below 0.015 and AoP
deviations within 1 degree.

**Reproducible:** the json file is the result; the selection itself is manual.

### E3. Box-restricted loading gives identical results (2026-09-30)

**Question.** Does keeping only the events inside the patch sets' bounding boxes (added to fit
the sweep in memory) change any result?

**Procedure.** On -10/-10/-35/60 with the E2 patch sets, run the full-array `evaluate_scene()`
from commit `67d4b6c` (with its `find_scene_files()` replaced by exact filenames) and the
box-restricted version, and compare phase histograms, `c1`, `Q`, SNR, noise rates, and threshold
ratios.

**Result.** All identical, with a maximum relative difference of 0. Run time 205 s (full array)
against 16 s (boxes).

**Reproducible:** only with the `67d4b6c` version of `eval_bias_configs.py`. The current version
also masks hot pixels, which this configuration does not have in its patches, so its results
should still match.

### E4. Rotation and static noise rates in noise-dominated configurations (2026-09-30)

**Question.** In the noisiest configurations nearly every threshold ratio was undefined. Is the
rotation-time ON rate really no higher than the static noise rate?

**Procedure.** For OFF/ON = -30/-30, HPF = 60 and FO = -35, 0, 35, before hot-pixel masking:
per patch, the rotation rate is the phase-histogram total divided by (64 px × period duration),
and the static rate is the stored `on_noise_rate` / `off_noise_rate`; the median over each set is
reported.

**Results** (ev/px/s):

| FO | Set | Rotation ON | Static ON | Rotation OFF | Static OFF |
|---|---|---|---|---|---|
| -35 | high_dolp | 3.58 | 3.50 | 4.41 | 4.38 |
| -35 | low_dolp | 3.60 | 3.97 | 4.52 | 5.13 |
| 0 | high_dolp | 6.37 | 6.95 | 7.01 | 7.64 |
| 0 | low_dolp | 6.96 | 8.40 | 8.08 | 9.71 |
| 35 | high_dolp | 6.62 | 7.34 | 7.11 | 7.86 |
| 35 | low_dolp | 7.37 | 8.92 | 8.14 | 9.96 |

**Takeaways.**
- In these configurations the rotation rate is essentially all noise, so the noise-corrected ON
  count is near zero or negative and the threshold ratio is undefined.
- The static rate is above the rotation rate by 10–21% in `low_dolp`, and by -2% (FO = -35) to
  11% (FO = 0 and 35) in `high_dolp`, with nearly the same ratio for ON and OFF. This motivated the end-angle intensity
  hypothesis (`src_overview.md`, **Intensity at the end angle**), tested by P4 below.

**Reproducible:** the same computation on `data/bias_eval/scene_b3_masked/arrays/` gives slightly
different numbers for these configurations, because 14–15 hot pixels per set are now excluded.
The pre-masking arrays were overwritten.

### E5. Hot pixels (2026-09-30)

**Question.** Why do a few patches in OFF = -20 and -30 configurations have a `|c1|` many times
the set median and a phase unrelated to the scene?

**Procedure.**
1. Per-patch `|mean c1|` and phase, arranged on the 6x6 grid, from the pre-masking sweep.
2. Per-pixel ON and OFF rotation counts over the 5 analyzed periods, within the patches, for
   -10/-10/-35/0, -20/-20/-35/0, and -30/-20/-35/0, each divided by its set's median for that
   polarity.

**Results.**
- The outlier patches (3.4–15 times the median `|c1|`) are isolated; neighbouring patches agree
  with each other.
- Each contains a hot pixel: OFF only, 1,500–6,000 times the median count in these three
  configurations, several with exactly the same count (521,634, about 11,800 ev/s), which
  suggests firing at a maximum rate. Normal pixels in these three configurations reach at most
  about 10 times the median.
- Over the whole masked sweep (E6), from the saved `pixel_counts`, the separation is not always
  that clean: at OFF = -30, 1–7 pixels per set lie between 10 and 20 times the median (not
  masked) and some masked pixels are only 20–30 times the median, so the choice of
  `HOT_PIXEL_FACTOR` matters there. Details in `src_overview.md`, **Hot pixels**.
- The number of hot pixels depends on the OFF bias only: in the masked sweep (E6), `high_dolp`
  has 0 masked pixels at OFF = -10, 3 at OFF = -20, and 14–15 at OFF = -30, whatever the ON, FO,
  and HPF values.
- Masking (`HOT_PIXEL_FACTOR = 20`) on -20/-20/-35/0: `high_dolp` `Q` 0.0418 → 0.0150 and maximum
  phase deviation 89° → 1.1°; `low_dolp` `Q` 0.1444 → 0.0383.

**Takeaways.** One hot pixel dominates its 8x8 patch. Without masking, OFF = -20 and -30
configurations look much worse than they are. At OFF = -30 the masking threshold is not in a clear
gap, so results for those configurations depend somewhat on it.

**Reproducible:** per-pixel counts are saved as `{set}__pixel_counts` in the E6 npz files.
Unmasked results need `HOT_PIXEL_FACTOR` set very large in the code (there is no CLI option).

### E6. Bias screening of `scene_b3` (2026-09-30)

**Question.** Which bias settings give the most repeatable single-shot measurement of the
polarization fundamental?

**Procedure.**
```
python -m events2pol.eval_bias_configs -i I:/events2pol_data/orig_events/scene_b3 `
    --patches data/registration/scene_b3_fo_-35/patch_sets.json -o data/bias_eval/scene_b3_masked
```
About 40 minutes for 42 configurations. Output: `bias_metrics.csv` and `arrays/*.npz`.

**Results** (`Q` lower is better, about ±4%; configurations with at least 90 of 180 valid
samples; rows sorted by `high_dolp` rank):

| high_dolp rank | OFF/ON/FO/HPF | high_dolp Q | high_dolp SNR | low_dolp Q | low_dolp SNR | low_dolp rank |
|---|---|---|---|---|---|---|
| 1 | -10/-10/-35/0 | 0.0112 | 408 | 0.0251 | 73.7 | 1 |
| 2 | -10/-20/-35/0 | 0.0116 | 405 | 0.0261 | 63.9 | 2 |
| 3 | -20/-10/-35/0 | 0.0121 | 387 | 0.0571 | 66.2 | 10 |
| 4 | -10/-10/35/0 | 0.0124 | 318 | 0.0300 | 48.6 | 3 |
| 5 | -10/-10/0/0 | 0.0126 | 321 | 0.0313 | 49.9 | 4 |
| 8 | -20/-20/-35/0 | 0.0150 | 387 | 0.0383 | 56.1 | 6 |

- FO = -35 gives the highest SNR (`high_dolp` about 390–410 against about 320; `low_dolp` about
  56–74 against about 49).
- HPF = 0 is better than HPF = 60 in almost every matched pair. At HPF = 60, `low_dolp` loses
  more than half of its samples (undefined threshold ratio) in 4 of the 6 OFF/ON = -10
  configurations (all with FO = 0 or 35).
- 8 configurations for `high_dolp` and 25 for `low_dolp` have fewer than 90 valid samples; for
  `high_dolp` these are all OFF = -30 or ON = -30 configurations at FO = 0 or 35.
- Some FO = 0 and 35 configurations in the OFF/ON = -20 and -30 groups keep large phase
  deviations (up to 55°) with no further hot pixels; not investigated.

**Takeaways.** The best settings are OFF/ON of -10 or -20 with FO = -35 and HPF = 0. The top
three differ by about 1.5 standard deviations of `Q`, so they cannot be ranked against each
other with this data.

**Reproducible:** yes, with the command above. The `_raw_r` columns (see E7) were added to this
run's csv afterwards, computed from its npz files with `raw_threshold_ratios()` and
`analyze_patch_set()`; a fresh run of the current code gives the same values.

### E7. Ranking robustness to the threshold ratio (2026-09-30)

**Question.** Does the ranking of configurations depend on how the threshold ratio `r` is
estimated? This tests the screening argument in `src_overview.md`, **Threshold ratio and the
static noise reference**.

**Procedure.** From the E6 npz files, for every configuration and set: recompute the per-period
threshold ratios from `phase_histograms`, the noise rates, `period_durations`, and the masks
(unmasked pixel count per patch; patches with more than 16 masked pixels dropped), then
recompute `Q` and SNR with `analyze_patch_set()`. Variants:
- baseline: `estimate_threshold_ratio()` as in the code (reproduced the stored `Q` exactly);
- raw: `OFF / ON` without noise subtraction;
- both noise rates × 0.8 and × 1.2;
- ON noise rate × 1.2 only, and OFF noise rate × 1.2 only.

Rank the configurations with at least 90 valid samples under both baseline and variant; compare
with Spearman rank correlation, the overlap of the top 5, and configurations moving more than 3
places.

**Results.**

| Variant | high_dolp Spearman Q / SNR | top-5 shared | low_dolp Spearman Q / SNR | top-5 shared |
|---|---|---|---|---|
| raw OFF/ON | 0.80 / 0.96 | 5/5 | 0.88 / 0.93 | 4/5 |
| noise × 0.8 | 0.95 / 0.99 | 5/5 | 0.94 / 0.92 | 4/5 |
| noise × 1.2 | 0.89 / 0.92 | 5/5 | 0.92 / 0.69 | 5/5 |
| ON noise × 1.2 | 0.82 / 0.68 | 5/5 | 0.85 / 0.85 | 4/5 |
| OFF noise × 1.2 | 0.95 / 0.44 | 5/5 | 0.92 / 0.56 | 4/5 |

- The top of the ranking is unchanged in every variant.
- Middle and lower ranks move by 4–15 places, mostly HPF = 60 configurations and FO = 0 or 35
  in the OFF/ON = -20 and -30 groups. SNR is most sensitive to scaling one polarity's noise
  only, which is the error that does not cancel between ON and OFF.
- Which configurations reach 90 valid samples depends on `r`: noise × 1.2 removes 12 from
  `high_dolp`; noise × 0.8 or raw adds 8.
- With the raw ratio, the poor `Q` of the noisier configurations mostly disappears, for example
  -20/-20/0/60 from 0.388 to 0.016 and -30/-20/-35/60 from 0.133 to 0.015.

**Takeaways.**
- The screening argument holds for identifying the best configurations, not for ranking the
  rest or deciding which are unusable.
- In noisy configurations, most of the baseline `Q` is rotation-to-rotation variation of the
  noise-corrected `r` rather than of the waveform. Uniform noise only adds a linear ramp to the
  running sum, which the closure detrend removes, so the raw ratio's error is a bounded bias
  (between the signal's and the noise's OFF/ON ratio) instead of an instability. Which of the two
  `Q` values is more meaningful has not been established; P3 could decide it.
- `eval_bias_configs.py` now reports the raw-ratio metrics as `Q_raw_r`, `q_dof_raw_r`,
  `snr_median_raw_r`, and `n_valid_raw_r`.

**Reproducible:** from `data/bias_eval/scene_b3_masked/arrays/`; the analysis script was
temporary.

### E8. Closure residuals across configurations (2026-09-30)

**Question.** How large are the closure residuals, and what do they indicate?

**Background.** Because `r_hat * (ON - n_on*T) = OFF - n_off*T`, the residual before detrending
is `r_hat * ON - OFF = r_hat * n_on*T - n_off*T`: the estimated ON noise, weighted by `r_hat`,
minus the estimated OFF noise. Divided by the closed waveform's standard deviation
(`closure_residuals_norm`), it measures how large the noise correction is compared with the
waveform. With the raw ratio it is zero by construction.

**Procedure.** Median, 90th percentile, and maximum of `|closure_residuals_norm|` over valid
samples, per configuration and set, from the E6 npz files.

**Results.**

| Group | high_dolp median | low_dolp median |
|---|---|---|
| FO = -35, HPF = 0, OFF/ON = -10 | 0.08–0.11 | 0.31–0.32 |
| Other OFF/ON = -10, HPF = 0 | 0.11–0.23 | 0.49–1.3 |
| HPF = 60, including configurations with good `Q` | 0.9–1.6 | 2.9–3.8 |
| `Q` above 0.2 | 1.9–4.4 (single samples up to 31) | 2.6–9.2 (up to 76) |

- Spearman correlation between `Q` and the median residual: 0.86 (`high_dolp`), 0.83
  (`low_dolp`).
- HPF = 60 configurations have residuals about 10 times those of their HPF = 0 counterparts even
  where `Q` is good (for example -10/-20/-35/60, `Q` 0.015).

**Takeaways.** At HPF = 60 the noise correction is large compared with the signal. A possible
reason, not tested: the high-pass filter attenuates slow intensity changes, and one polarizer
period takes about 8.9 s.

**Reproducible:** from `data/bias_eval/scene_b3_masked/arrays/`.

### E9. Threshold ratio values in the top configurations (2026-09-30)

**Question.** In the best configurations of E6, what are the noise-corrected and raw threshold
ratios, and how far apart are they?

**Procedure.** For the six configurations in the E6 table, from the E6 npz files, per set:
- noise-corrected `r`: the stored `{set}__threshold_ratios`, one value per (patch, rotation);
- raw `r`: per (patch, rotation), the sum of the OFF bins divided by the sum of the ON bins of
  `{set}__phase_histograms` (as in `raw_threshold_ratios()`), NaN where the ON sum is 0;
- noise OFF/ON: `{set}__off_noise_rate / {set}__on_noise_rate`, median over patches.

For both ratios, the 25th, 50th, and 75th percentiles over all finite (patch, rotation) values
are reported. The noise-corrected medians equal the csv column `threshold_ratio_median`.

**Results** (median [25th–75th percentile]):

| OFF/ON/FO/HPF | Set | noise-corrected r | raw r | noise OFF/ON |
|---|---|---|---|---|
| -10/-10/-35/0 | high_dolp | 1.067 [1.043–1.096] | 1.076 [1.055–1.113] | 1.124 |
| | low_dolp | 1.063 [1.040–1.089] | 1.094 [1.069–1.121] | 1.171 |
| -10/-20/-35/0 | high_dolp | 0.893 [0.864–0.912] | 0.898 [0.874–0.929] | 0.930 |
| | low_dolp | 0.906 [0.885–0.937] | 0.919 [0.894–0.946] | 0.940 |
| -20/-10/-35/0 | high_dolp | 1.231 [1.202–1.272] | 1.260 [1.224–1.298] | 1.313 |
| | low_dolp | 1.187 [1.150–1.224] | 1.252 [1.220–1.295] | 1.325 |
| -10/-10/35/0 | high_dolp | 1.006 [0.985–1.038] | 1.019 [0.994–1.054] | 1.043 |
| | low_dolp | 1.011 [0.982–1.053] | 1.026 [1.003–1.058] | 1.042 |
| -10/-10/0/0 | high_dolp | 1.025 [1.004–1.053] | 1.042 [1.019–1.078] | 1.075 |
| | low_dolp | 1.022 [0.986–1.065] | 1.045 [1.027–1.080] | 1.081 |
| -20/-20/-35/0 | high_dolp | 1.040 [1.008–1.064] | 1.047 [1.017–1.089] | 1.063 |
| | low_dolp | 1.030 [0.990–1.066] | 1.055 [1.023–1.092] | 1.089 |

- In every row the raw `r` lies between the noise-corrected `r` and the noise OFF/ON ratio. It
  exceeds the noise-corrected `r` by 0.6–2.4% in `high_dolp` and 1.4–5.5% in `low_dolp`.
- The two sets' noise-corrected medians differ by 0.003–0.013, except at -20/-10/-35/0 (0.044).
  Their raw medians differ by 0.003–0.021, including 0.008 at -20/-10/-35/0.
- `r` is below 1 when ON is the more negative bias (-10/-20), above 1 when OFF is (-20/-10), and
  1.006–1.067 when the two are equal.
- Interquartile width: in `high_dolp` the noise-corrected `r` is narrower in all six
  configurations (0.048–0.070 against 0.055–0.074). In `low_dolp` the two are about equal at
  OFF/ON = -10 with FO = -35, and the raw `r` is narrower in the other three configurations with
  OFF = ON (for example 0.053 against 0.079 at -10/-10/0/0).

**Takeaways.**
- In these configurations the noise correction changes `r` by a few percent at most, and less
  in `high_dolp`, where noise is a smaller share of the events.
- Neither estimate is clearly more consistent between the two sets, so this data does not show
  which one is closer to `theta_ON / theta_OFF`. At -20/-10/-35/0, the configuration with the
  worst `low_dolp` `Q` of the six (rank 10), the noise-corrected `r` differs between the sets and
  the raw `r` does not; not investigated.
- In `low_dolp` the noise correction already increases the per-sample scatter of `r` in some of
  the best configurations, which is the effect E7 found dominant in noisy configurations.

**Reproducible:** from `data/bias_eval/scene_b3_masked/arrays/`; the analysis script was
temporary.

### E10. GT duplicate-frame check on `indoor_50` (2026-10-15)

**Question.** Does the FLIR capture have a frame-grab bug producing duplicate frames among the 25
captured per scene?

**Procedure.** `check_gt_duplicates.py` (src_overview.md) over all 50 scenes: hash each frame's
bytes, confirm any hash match with `np.array_equal`, and check `camera/timestamp` for
duplicates/non-monotonicity. Verified against a deliberately planted duplicate (copied frame 0 into
frame 5 of a throwaway copy of one `.h5`) before trusting a "zero found" result on the real data --
confirmed caught correctly.
```
python3 src/events2pol/check_gt_duplicates.py --gt-dir data/indoor_50_gt \
    --output-dir data/indoor_50_qc/gt_duplicates
```
No Metavision SDK needed; runs in the plain system Python.

**Result.** Zero duplicate frames and zero duplicate/non-monotonic timestamps across all 50 scenes
x 25 frames. `max_plateau_frac` (fraction of a frame's pixels sitting at that frame's own max
value, a clipping signal) about 2e-7 everywhere -- no saturation.

**Takeaways.** The GT capture side of `indoor_50` has no detected frame-grab issues. Passes.

**Reproducible:** yes, with the command above.

### E11. Registration quality assessment on `indoor_50` (2026-10-15, in progress)

**Question.** Does the 2-3 inch baseline between the EVK4 and the FLIR camera produce noticeable
parallax/misregistration at this scene distance (about 6-7 ft), and if so, does it mean separate
scenes need independent registrations rather than one shared mapping?

**Procedure, in the order tried:**
1. `check_registration.py` (src_overview.md) over all 50 scenes, registering each scene's own
   event heatmap (full sensor, first period only) against its own GT **intensity**, denoised
   heatmap, `--min-scale 0.6 --max-scale 0.85` (validated by hand: `show_registration_images.py`
   on scene_I1 gave a heatmap/GT size ratio of 1.25-1.55 for a shared object, i.e. scale
   (GT px/sensor px) = 1/ratio = 0.645-0.80), default grid (5 heights x 16 positions).
2. 7 of 50 scenes landed at the scale search boundary (`at_bound`): scenes I10, I12, I13, I14,
   I21, I37, I42. Visually confirmed via `<scene>_comparison.png`: several (e.g. I13) registered a
   crop with no relation to the event heatmap's actual content.
3. Reran those 7 (+ I50, separately flagged as an outlier by `dev_from_clean_median_px`) with a
   denser grid. Full density (15 heights x 32 positions) fixed scene_I12 but cost about 10x more
   time per scene (confirmed the coarse grid's resize+MI-score loop, not `.raw` decoding, is the
   per-scene cost driver -- see `apply_shared_registration.py` in src_overview.md); dialed back to
   10x20 for the rest. Outcome: I12, I42, I50 fully fixed; I21, I37 still `at_bound` but visually
   plausible; I10, I13, I14 still clearly wrong (e.g. I10 matched entirely unrelated content).
4. Computed the dataset-wide median registration (scale=0.6971, crop_height=501.90,
   center=(645.56, 558.69)) over the 47 trusted scenes (excluding I10, I13, I14) and rendered it
   onto every scene with `apply_shared_registration.py` (no search, fixed mapping). For I16 and
   I50 this shared mapping visually looked better than their own independent per-scene fits.
5. Visual review of the dataset-wide shared mapping found a systematic issue: scenes I1-I15 are
   consistently offset in x relative to I17-I50 (I16 ambiguous). Quantified from the per-scene
   fits (excluding I10/I13/I14/I21/I37, still-unresolved): `center_x` median 603.15 (I1-I15, n=12)
   vs. 649.79 (I17-I50, n=32), a 46.6 GT px gap in a consistent direction; `scale` (0.6769 vs.
   0.6989) and `center_y` (564.84 vs. 555.45) close between the two groups and within each group's
   own spread. The camera mount was in fact physically readjusted at least once during collection
   (confirmed with the person who collected it), consistent with this being a real x-translation
   shift between (at least) two mount configurations rather than registration noise.
6. Rendered two group-specific shared mappings (group A = I1-I15: crop_height=487.39,
   center=(603.15, 564.84); group B = I16-I50: crop_height=503.21, center=(649.79, 555.45)) with
   `apply_shared_registration.py`. Visual review still found inconsistencies within each group
   (event heatmaps appearing shifted left or right of the GT crop by varying amounts, not
   explained by the two-cluster offset alone) -- suspected cause: parallax, i.e. true disparity
   that depends on each scene's own depth content, which no single per-group rigid mapping can
   correct for.
7. Current best approach (not yet concluded): independent per-scene registration as in step 1, but
   against GT **DoLP** instead of intensity, and with heatmap denoising disabled
   (`--no-denoise-heatmap`, added to `register_crop()`/`save_comparison_plot()` specifically for
   this test -- MI scored against the raw event heatmap rather than its median-filtered version).
   Same scale range and default grid density as step 1.
   ```
   python -m events2pol.check_registration --events-dir data/indoor_50_events \
       --gt-dir data/indoor_50_gt --output-dir data/indoor_50_qc/registration_dolp_no_denoise \
       --min-scale 0.6 --max-scale 0.85 --reference-channel dolp --no-denoise-heatmap \
       --scenes scene_I<N>   # looped per scene, since --scenes takes one glob
   ```
   Visual review of scenes I1-I25 (by the person who collected the data) judged this the best
   result so far. I26-I50 were still being generated when this entry was last updated.

**Result so far.** Not concluded. Open questions: whether DoLP + no-denoise per-scene registration
(step 7) is good enough to use as-is across all 50 scenes once I26-I50 are reviewed; whether the
remaining misalignment is genuinely parallax (untested directly -- would need the tiled/local
registration check discussed but not yet built, splitting each scene into sub-regions and checking
whether a single per-scene rigid mapping fits all of them equally well) or still partly a
registration-search artifact; and what to do about I10/I13/I14, which never successfully registered
under any approach tried so far.

**Takeaways so far.**
- `register.py`'s documented choice of intensity over DoLP as the default registration target (on
  the stated rationale that intensity structure correlates better with event-count structure for
  ordinary scenes) did not hold up on `indoor_50` -- DoLP performed better once the heatmap
  denoising confound was also removed. Worth retesting on other scenes/datasets before generalizing
  this back into the default.
- A sparse coarse position grid (register.py's original hardcoded 16x16) can strand Powell's
  refinement at the grid's own boundary rather than a real optimum; `num_positions` is now a
  parameter specifically to test for and fix this, but it is expensive to raise (~10x runtime at
  15x32) since the coarse grid's resize+MI evaluations, not `.raw` decoding, dominate per-scene
  cost.
- A single global per-scene registration search is not very robust on weak/ambiguous scenes --
  several scenes converged to confidently-wrong fits (low MI, visually nonsensical) rather than
  failing loudly, so a fitted result's plausibility needs a human visual check, not just whether
  the search technically converged (`at_bound`/`mi` alone were not sufficient flags).
- The camera mount being readjusted mid-collection produces a real, measurable cluster structure in
  the per-scene registration fits (confirmed, not just suspected) -- but a simple two-cluster model
  does not fully explain the remaining scene-to-scene inconsistency seen under either the
  dataset-wide or the group-specific shared mapping, which is why registration was moved back to a
  per-scene independent search (step 7) rather than any shared-mapping approach.

**Reproducible:** `check_registration.py`/`apply_shared_registration.py`/
`show_registration_images.py` commands above, with the same `--events-dir`/`--gt-dir`. The
per-scene denser-grid reruns (step 3) and the median computations (steps 4, 6) used ad hoc Python
snippets, not saved scripts; the exact fitted values are in this entry and in
`data/indoor_50_qc/registration/registration_report.csv` (step 1) /
`data/indoor_50_qc/registration_dolp_no_denoise/` (step 7, in progress).

---

## Planned

P1–P3 need only the `arrays/{config}.npz` files written by `eval_bias_configs.py`, not the
recordings.

### P1. Patch/rotation independence

**Question.** Are scatter across patches and scatter across rotations interchangeable, as pooling
them into one `Q` assumes?

**Procedure.** Compute `c1` for every (patch, rotation) pair, divide each patch's values by that
patch's own coherent mean, and subtract 1. The result is a dimensionless residual, comparable
between patches even when their AoP differs, and is the quantity `pooled_relative_q()` sums.
From it, compute:
- the mean over patches of the scatter across rotations;
- the mean over rotations of the scatter across patches;
- the RMS of the residual averaged over patches for each rotation, divided by
  `RMS(all residuals) / sqrt(num_patches)`, which is the value expected if patches are
  independent;
- the correlation of the residual series between every pair of patches.

Also check the spread of `period_durations` for rotations whose stage rate differs from the rest.
Run it on several configurations, including noisy ones, because a shared per-rotation effect may
only appear under some bias settings.

**Expected result if independent.** The two scatters are equal, the ratio is near 1, and the
pairwise correlations are centered on 0. A ratio well above 1, or mostly positive correlations,
means a per-rotation effect shared by all patches, such as a stage-rate change, which scatter
across patches cannot detect.

**Earlier result.** On the recording in `data/orig_events/` (9 patches on a 3x3 grid, 8
rotations): scatters of 0.0154 across rotations and 0.0152 across patches, a ratio of 0.86, and
36 pairwise correlations with a mean of -0.003 and 53% positive. That recording predates the
current code and layout.

### P2. Phase angle calibration against ground truth

Compare each patch's `phase_angle_deg()` with its ground-truth AoP, and fit the constant offset
and the direction (whether the angle increases or decreases with AoP). `sweep_bias_configs.py`
starts each period at 51.15 degrees, the same value as `LP_ANGLE_OFFSET`, which
`convert_positions()` does not apply. On `scene_b3` the GT AoP spans only about 145–165 degrees,
so the direction may be poorly determined.

### P3. `|c1|` against ground-truth DoLP

For a patch of `N` pixels over `B` bins, `|c1| = N * beta(D) * B / theta_OFF`, with
`beta(D) = (1 - sqrt(1 - D**2)) / D` (checked numerically against the DFT of
`log(1 + D * cos(x))`). `beta` is close to `D / 2` at low DoLP and approaches 1 as DoLP approaches
1. Plotting `|c1| / N` against `beta(D)` from ground truth should give a line through the origin
with slope `B / theta_OFF`, an estimate of the OFF contrast threshold. Noise events and refractory
losses are not included in this relation and may bend the line. With both the noise-corrected and
the raw threshold ratio available (E7), this can also show which of the two gives waveforms
closer to the expected amplitude. On `scene_b3` only two DoLP values are sampled (the two sets),
so a scene or patch selection covering more DoLP values would help.

### P4. Intensity dependence of the noise

**Question.** Does the static noise rate differ from the rotation-time noise rate because of the
intensity at the end angle (`src_overview.md`, **Intensity at the end angle**)?

**Procedure.** In noise-dominated configurations (where rotation events are nearly all noise),
count per-pixel events over the whole sensor in `static.raw` (after the 1 s trim) and in
`rotation.raw` (over the analyzed periods), average both in 8x8 blocks, and drop blocks that
straddle an edge in GT DoLP or AoP. Take `D` and `phi` per block from the registered GT
(`select_patches.sensor_frame_layers()`) and `theta_end` from the last entry of `positions.npy`.
Fit `log(static / rotation)` with that section's model plus a constant.

**Expected result if the hypothesis holds.** A clearly non-zero dependence on `D`, with the same
sign and similar size in every configuration. A dependence near zero, or one that changes sign
between configurations, means the static rate differs for another reason. On `scene_b3` only the
product of `beta` and the geometry term is identifiable.
