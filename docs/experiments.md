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
  `indoor_50` is a 50-scene dataset (`data/indoor_50/indoor_50_events/scene_I<N>/`,
  `data/indoor_50/indoor_50_gt/scene_I<N>.h5`, as curated at the end of E11 -- see
  `src_overview.md`'s "Dataset quality checks" section for the full layout) of static indoor
  scenes, EVK4 and FLIR mounted 2-3 inches apart, about 6-7 ft from the scene.
- `scene_b3` bias-sweep results: `data/bias_eval/scene_b3_masked/` (E6 onward) is the run with
  hot-pixel masking and the `_raw_r` columns. `data/bias_eval/scene_b3/` is an earlier run without
  masking; its npz files have no `pixel_counts` or `mask` keys.
- Training and evaluation (E15 onward) run on a remote Linux machine (shared cluster, 4 CPUs
  guaranteed, with a GPU), in bash from the repository root with the project's `.venv` activated
  (`pip install -e .`, which installs `opencv-python-headless`; the GUI build fails there for lack
  of `libGL.so.1`). DataLoaders use `--num_workers 4`.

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
An earlier unmasked run is kept in `data/bias_eval/scene_b3/arrays/`.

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
python3 src/events2pol/check_gt_duplicates.py --gt-dir data/indoor_50/indoor_50_gt \
    --output-dir data/indoor_50/gt_duplicates
```
No Metavision SDK needed; runs in the plain system Python.

**Result.** Zero duplicate frames and zero duplicate/non-monotonic timestamps across all 50 scenes
x 25 frames. `max_plateau_frac` (fraction of a frame's pixels sitting at that frame's own max
value, a clipping signal) about 2e-7 everywhere -- no saturation.

**Takeaways.** The GT capture side of `indoor_50` has no detected frame-grab issues. Passes.

**Reproducible:** yes, with the command above (paths updated to the post-E11 `data/indoor_50/`
layout). Note this ran against the *original* 50 scenes, before E11's 24-scene swap -- it has not
been rerun against the 24 replacement scenes (scene_I51-I74) or the final curated 50.

### E11. Registration quality assessment and dataset curation for `indoor_50` (2026-10-15 to 2026-10-22)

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
7. Tried independent per-scene registration as in step 1, but against GT **DoLP** instead of
   intensity, and with heatmap denoising disabled (`--no-denoise-heatmap`, added to
   `register_crop()`/`save_comparison_plot()` specifically for this test -- MI scored against the
   raw event heatmap rather than its median-filtered version). Same scale range and default grid
   density as step 1. Visual review of scenes I1-I25 (by the person who collected the data) judged
   this the best approach tried up to that point, better than either the dataset-wide or
   group-specific shared mappings (steps 4-6).
8. Pivoted from "register against all 50 scenes with one scale range" to an explicitly bounded,
   visually-calibrated search space, since the unbounded position search was still letting weak
   scenes converge to confidently-wrong fits. Added `min_center_x`/`max_center_x`/`min_center_y`/
   `max_center_y` to `register_crop()`/`check_registration.py` (previously only crop height/scale
   had a configurable range; center position was always searched over its full geometric range).
   The person reviewing the data picked 4 "good" examples (I1, I2, I6, I22), 3 "large translational
   offset" examples (I20, I30, I35), and 3 "large scale error" examples (I26, I33, I34) from the
   step-7 comparison plots; exact fitted values for these 9 (rerun individually, same step-7
   settings, to work around step 7's shared-output-dir CSV being overwritten each invocation)
   gave:
   - Good: scale 0.679-0.709, center_x 589-673, center_y 555-566.
   - Bad (translation): scale 0.60-0.605 (also near the scale floor), center_x 512/536/718,
     center_y 216/256/519.
   - Bad (scale): scale 0.60/0.60/0.7875, i.e. not always `at_bound` under [0.6, 0.85] -- I26's
     0.7875 is a real example the boundary flag alone would have missed.
   Derived bounds with margin beyond the good cluster: `--min-scale 0.64 --max-scale 0.74
   --min-center-x 560 --max-center-x 700 --min-center-y 540 --max-center-y 585`, grid density
   `--num-scales 8 --num-positions 20` (~3,200 coarse evaluations/scene, estimated ~4.6 min/scene
   extrapolating from step 3's default-grid-vs-full-density timing (~2 min at 1,280 evaluations,
   ~20-24 min at 15,360), i.e. ~0.085 s/evaluation and ~3.8 h total for all 50 scenes).
9. The full 50-scene run at those settings did not finish in the estimated time: individual scenes
   took 20 min to over 90 min (confirmed still running, not stalled, via `ps`/timestamps in the
   background task log) -- roughly 10-20x the estimate, continuing for about 20.5 hours before
   being stopped partway through (37 of 50 scenes done). Root cause: scipy's Powell step has no
   iteration cap by default (`maxiter`/`maxfev` default to `len(x0)*1000 = 3000`), and on the
   noisier, non-denoised MI landscape -- compounded by some scenes' true optimum sitting right at
   the new tight bounds, which can make Powell thrash near a boundary -- that uncapped refinement
   can run far longer than on the smooth, denoised landscape the original timing estimate (step 1)
   was based on. Added `powell_maxiter` to `register_crop()` (caps `maxiter` and `maxfev` at
   `20*maxiter`; `None`, the default, keeps the old unbounded behavior). Also fixed a related bug
   while here: the code only accepted Powell's refined result when `result.success` was `True`,
   discarding it (reverting to the coarse-grid point) whenever Powell merely ran out of iterations
   even if its best-found point already scored higher than the coarse grid -- changed to compare
   scores directly, since Powell tracks its best point throughout regardless of formal convergence.
   `powell_maxiter=50` (with the 20x `maxfev` margin) reproduced the step-8 estimate almost
   exactly (one previously-stuck scene: 4m38s, matching the original ~4.6 min/scene prediction),
   so the remaining 13 scenes were resumed with the cap; all 50 finished in about 21.5 h total
   (most of it the uncapped first 37). The first 37 scenes (uncapped Powell) and the last 13
   (`powell_maxiter=50`) are therefore not run under identical settings, though no visible quality
   difference was reported between them.
10. Visual review of all 50 comparison plots (by the person who collected the data) found 24 with
    noticeable parallax: I3, I7, I8, I9, I10, I11, I12, I13, I14, I15, I17, I18, I21, I24, I25,
    I26, I27, I30, I31, I32, I34, I35, I38, I40. Moved to `indoor_50_events_unused`/
    `indoor_50_gt_unused` (siblings of `indoor_50_events`/`indoor_50_gt`), leaving 26 scenes.
    Cross-check: all 4 scenes that had hit `at_bound=True` in this run (I15, I27, I30, I34) were
    among the 24 excluded -- i.e. the flag never left a known-boundary-pinned scene in the kept
    set -- but it was far from sufficient on its own: 20 of the 24 excluded scenes had not tripped
    any automated flag and were only caught by visual inspection.
11. The physical rig (EVK4 + FLIR mount) was reset by the person collecting the data, invalidating
    the step-8 search bounds for any further scenes; the new scenes were also deliberately shot
    8-9 ft from the scene rather than 6-7 ft, specifically to reduce parallax. 24 replacement scenes
    were recorded (`record_sweep.py` into `data/orig_events/`, GT into
    `data/gt_raw/FLIR Mono Polarization/`, both moved into the `indoor_50` event/GT directories),
    labeled scene_I51-I74 (continuing the existing numbering rather than restarting at 1, to keep
    scene names unique dataset-wide).
12. Ran a **broad** search (full `[0.4, 1.0]` scale range, no center restriction, default grid
    5x16, `--powell-maxiter 150` as a safety margin) on 4 of the new scenes (I51, I58, I64, I74) to
    relocate the reset rig's registration. Finished in ~7.5 min total for all 4 (confirming the
    step-9 slowdown was specifically a tight-bounds-plus-no-denoise interaction, not an inherent
    cost of `--no-denoise-heatmap` by itself). I64 and I74 agreed closely (scale 0.7027/0.7013,
    center (647.4, 465.9)/(628.9, 465.2)); I51 (scale 0.5422, center_y 321.0) and I58 (MI 0.0029,
    roughly an order of magnitude below the other three) looked like outliers and were set aside
    rather than folded into the reference set.
13. Derived new tight bounds from I64/I74 alone (margin sized similarly to step 8, larger in
    absolute terms since only 2 reference points were available this time):
    `--min-scale 0.65 --max-scale 0.75 --min-center-x 590 --max-center-x 690 --min-center-y 425
    --max-center-y 505`, same grid and cap as the (capped) step-9 run
    (`--num-scales 8 --num-positions 20 --powell-maxiter 50`). Ran all 24 new scenes: completed in
    the expected time (no repeat of the step-9 slowdown), zero `at_bound` flags and zero errors.
    Visual review (by the person who collected the data) judged every one of the 24 satisfactory.
14. Consolidated the dataset layout to `data/indoor_50/{indoor_50_events, indoor_50_gt,
    indoor_50_events_unused, indoor_50_gt_unused, registration}` -- `registration/` merges the
    step-9 and step-13 outputs (74 scene subfolders, scene_I1-I50 and scene_I51-I74, no name
    collisions) -- and deleted every other intermediate registration-experiment output directory
    from this entry (step 1's intensity+denoise run, step 4's dataset-wide median render, step 6's
    group-specific median render, step 7's DoLP+no-denoise run, step 12's broad search, and an
    untracked intensity+no-denoise sanity check run before step 7), plus the E10 GT-duplicate-check
    output (its underlying finding, zero duplicates, still holds for the kept scenes; the report
    artifact itself was not preserved at the new location). `check_registration.py`,
    `check_gt_duplicates.py`, `check_recording_health.py`, `apply_shared_registration.py`, and
    `show_registration_images.py` all had their default `--events-dir`/`--gt-dir`/`--output-dir`
    updated to the new `data/indoor_50/...` paths.

**Result.** `indoor_50` is finalized at 50 usable scenes (26 from the original rig setup, scene
numbers scattered through I1-I50; 24 from the reset setup, scene_I51-I74), with 24 scenes excluded
for visible parallax (`data/indoor_50/indoor_50_events_unused`/`indoor_50_gt_unused`). Parallax from
the 2-3 inch baseline at ~6-7 ft is real and scene-dependent (confirmed directly by the step-10
visual review, not just inferred from fit scatter as in steps 4-6) but not universal -- the majority
of scenes (50 of 74 collected, across two different physical rig configurations) register cleanly
once given a properly calibrated search space. (Batch 2's clean results, step 13, aren't attributable
to the search method alone -- those scenes were also shot 8-9 ft out rather than 6-7 ft, specifically
to reduce parallax; see step 11.) Registration method settled on: GT **DoLP** (not
intensity) as the reference channel, event heatmap denoising **disabled**, explicit scale and
center search bounds derived per physical-rig session from a handful of visually-inspected reference
scenes (covering both clearly-good and clearly-bad examples where available), grid density 8 heights
x 20 positions, Powell refinement capped at 50 iterations (1,000 function evaluations). This is now
the default recipe for registering `indoor_50` scenes, and the broad-search-then-derive-tight-bounds
step (12-13) needs to be repeated after any further physical rig change.

**Open question not resolved:** whether the remaining parallax in the 24 excluded scenes could be
corrected rather than discarded (e.g. per-region/tiled local registration instead of one rigid
mapping per scene, discussed but not built) was not pursued -- exclusion was simpler and the
replacement scenes (step 11) made it unnecessary for reaching 50 usable scenes this round.

**Takeaways.**
- `register.py`'s documented choice of intensity over DoLP as the default registration target (on
  the stated rationale that intensity structure correlates better with event-count structure for
  ordinary scenes) did not hold up on `indoor_50` -- DoLP performed better once the heatmap
  denoising confound was also removed. Worth retesting on other scenes/datasets before generalizing
  this back into the default.
- A sparse coarse position grid (register.py's original hardcoded 16x16) can strand Powell's
  refinement at the grid's own boundary rather than a real optimum; `num_positions` and explicit
  `min_center_x`/`max_center_x`/`min_center_y`/`max_center_y` bounds exist specifically to test for
  and fix this. Raising grid density is expensive (~10x runtime at 15x32 vs. the 5x16 default,
  confirmed in step 3) since the coarse grid's resize+MI evaluations, not `.raw` decoding, dominate
  per-scene cost (~0.085 s/evaluation, independent of search range width) -- narrowing the search
  range at fixed density is the cheap way to gain resolution, raising density itself is not.
- Combining `--no-denoise-heatmap` with a narrow center/scale range can make Powell's uncapped
  refinement pathologically slow (step 9: 20-90+ min/scene observed vs. ~4.6 min expected),
  apparently when a scene's true optimum sits at or near the restricted boundary. `powell_maxiter`
  (step 9) fixes this at a small, bounded cost in precision and should be set whenever
  `--no-denoise-heatmap` and a narrowed range are combined; a *broad*, unrestricted search (step
  12) does not show this slowdown even with denoising disabled, so the interaction is specifically
  about tight bounds plus a noisy objective, not either alone.
- A single global per-scene registration search is not very robust on weak/ambiguous scenes --
  several scenes converged to confidently-wrong fits (low MI, visually nonsensical) rather than
  failing loudly, so a fitted result's plausibility needs a human visual check, not just whether
  the search technically converged. This held up through the end: of the 24 scenes ultimately
  excluded, only 4 had tripped the `at_bound` flag (step 10) -- the flag never *missed* a real
  failure in the kept set, but it caught only a minority of the real failures, so it is a
  supplementary signal, not a substitute for visual review.
- A dataset-wide or even a two-group shared registration mapping (steps 4-6) was tried and
  abandoned: a simple cluster model never fully explained the scene-to-scene scatter. What
  ultimately worked was the opposite of pooling -- independent per-scene search, but with a tightly
  and explicitly bounded search space recalibrated from a few visually-checked reference scenes
  every time the physical rig changed (steps 8, 13).
- The camera mount being readjusted mid-collection (confirmed, not just suspected, via the step 11
  physical reset) means registration calibration is tied to a specific rig session, not to the
  dataset as a whole -- any future `indoor_50` collection batch needs its own steps 12-13 before
  trusting a search space carried over from a prior batch.

**Reproducible:** `check_registration.py`, `apply_shared_registration.py`,
`show_registration_images.py` commands as shown above, now against `data/indoor_50/indoor_50_events`
/ `data/indoor_50/indoor_50_gt` (the scripts' updated defaults). The reference-scene selection
(step 8), per-scene value extraction reruns (steps 8, 12), and bound derivation (steps 8, 13) used
ad hoc Python/shell, not saved scripts; the exact fitted values are recorded in this entry and in
`data/indoor_50/registration/scene_I<N>/registration_report.csv` for every one of the 74 collected
scenes.

### E12. Phase-aware rotation-augmentation pipeline for `indoor_50` (2026-10-22 to 2026-10-23)

**Question.** Can the 50 kept `indoor_50` scenes be turned into a rotation-augmented training set
(4 spatial crops x 2 rotations each = 8 examples per scene) whose event representation bins by
true polarizer phase rather than elapsed time, while preserving the physical relationship between
measured AoP and scene geometry under each rotation?

**Procedure.**
1. Designed and built `raw_to_phase_cropped_events.py` (time-syncs positions, interpolates each
   event's LP-angle phase, explicitly restricts to `[start_angle, start_angle+180)`, crops 4
   native-sensor windows -- `cropL`/`cropR`/`cropA`/`cropB`, see `src_overview.md`'s "Training data
   preparation" section for exact geometry -- and resamples GT once onto the full sensor via each
   scene's existing `check_registration.py` fit) and `augment_phase_cropped_events.py` (pure-numpy
   rotation augmentation: `rot0`/`rot180` from `cropL`/`cropR`, `rotp90`/`rotn90` from
   `cropA`/`cropB`, with the matching AoP/phase shift). Crop geometry for the `cropA`/`cropB` pair
   was iterated twice with the dataset owner via rendered ASCII previews before being fixed.
2. Built `utils/phase_voxel.py`'s `build_phase_voxel()`, a circular-wraparound analog of
   `events_to_voxel_torch()`, so that adding a constant to an event's phase before voxelizing is
   exactly equivalent to rolling the un-shifted voxel along its bin axis (the mechanism the +/-90
   deg augmentation's AoP shift relies on).
3. Verified, on synthetic data: `rotate_events_xy()` matches `np.rot90` exactly for all 4 rotation
   cases (307,200 pixels checked per case); the AoP-shift identities (`rot180` unchanged, `rotp90`/
   `rotn90` both `+pi/2 mod pi`); `build_phase_voxel(phase_deg + 90)` equals
   `torch.roll(build_phase_voxel(phase_deg), num_bins/2)` to float32 precision; and the circular
   wraparound itself (an event just before the period end contributes to both the last bin and bin
   0). Also ran an end-to-end smoke test (fabricated stage-(a)-style inputs through stage (b) and
   `EventsToPolDataset`) before touching real data.
4. Dry run on `scene_I4` (both stages), then crop-window diagnostic plots
   (`plot_phase_crop_windows.py`) for 25 of 50 scenes (every other scene by index) for the dataset
   owner's own visual review of crop placement and of whether `cropA`/`cropB` (which overlaps
   `cropL`/`cropR` in x-range) captures meaningfully different content.
5. Full run: `raw_to_phase_cropped_events.py` then `augment_phase_cropped_events.py` over all 50
   kept scenes (not the 24 excluded-for-parallax scenes).

**Results.**
- Stage (a) (SDK-dependent, ~25-40 min total): all 50 scenes processed with zero errors or skips,
  22.0-39.8M events per crop window per scene.
- Stage (b) (pure numpy): wrote all 400 final files (50 x 8) with zero errors.
- Dataset-discovery check (`EventsToPolDataset` against the full 400-file output): all 400
  variants discovered, all variant names and GT paths unique (no GT-sharing collisions, unlike the
  older bias-variant convention), spot-checked `__getitem__` calls all produced finite
  `(180, 480, 640)` voxels and `(3, 480, 640)` GT tensors.
- Crop-window plots: geometry confirmed correct by inspection (scene_I4's plot showed the 4
  rectangles landing exactly where specified); `cropA`/`cropB` content-diversity judgment was left
  to the dataset owner rather than evaluated automatically.

**Takeaways.**
- Binning by phase instead of time is a strict improvement even before considering augmentation,
  since it removes the implicit assumption (inherited from the older `raw_to_cropped_events.py` ->
  `register.py` pipeline) that the rotation stage moves at constant angular velocity.
- `--num_bins` dropped from the old time-based default (600) to 180 (one per degree of the 180 deg
  sweep) by design -- the two are not directly comparable, since the binned quantity itself
  changed.
- The per-event phase-shift trick (rather than materializing and rolling a dense voxel per
  variant) keeps `num_bins` a train-time choice and keeps the on-disk files in the project's
  existing flat, inspectable event-file convention rather than introducing a new dense-tensor
  format.

**Reproducible:** yes -- `raw_to_phase_cropped_events.py` (needs `.venv-metavision` +
OpenEB's `setup_env.sh` sourced) then `augment_phase_cropped_events.py` (pure numpy), both with no
`--scenes` filter, reproduce the full 400-file `indoor_50_events_aug`/`indoor_50_gt_aug` output
from `data/indoor_50/indoor_50_events`/`indoor_50_gt`/`registration`.

### E13. Train/validation/test split for `indoor_50`, with a GT DoLP distribution check (2026-10-26)

**Question.** How should the 400-file augmented `indoor_50` dataset (E12) be split into
training/validation/test such that (a) no scene's 8 variants are separated across splits, (b) the
two rig-mount groups (Group A: scene index <= 50, closer/more-parallax rig, 26 scenes; Group B:
index > 50, farther/reset rig, 24 scenes -- E11) are represented roughly equally within each split,
and (c) GT DoLP looks similarly distributed across the three splits?

**Procedure.**
1. Built `split_indoor50_scenes.py`: classifies each scene into Group A/B by index, draws a
   seeded-random split stratified by group (dataset owner's confirmed allocation: training
   18A+18B, validation 4A+3B, test 4A+3B -- train exactly 50/50, validation and test both leaning
   slightly toward Group A since 26 > 24), writes a manifest, and symlinks the existing augmented
   files into the resulting `training`/`validation`/`test` subdirectories (no data duplicated).
2. Built `check_split_dolp_distribution.py`: pools every split's GT DoLP pixels (across all 8
   variants of every scene in that split -- i.e. exactly what the model trains/validates/tests on)
   and reports mean/median/std plus an overlaid density histogram per split.
3. Ran the split with `--seed 0` (the script's default), then the DoLP check.
4. The seed-0 result showed validation and test visibly offset from each other and from training
   (see Results); re-ran step 1 with `--seed 1` and re-checked, archiving the seed-0 manifest/plot/
   stats alongside (`*_seed0.csv`/`*_seed0.png` in `data/indoor_50/splits/`) for comparison, per
   the dataset owner's request.
5. Updated `train_polarization_new.py` to train against `'training'` and evaluate `'validation'`
   each epoch (previously it evaluated on `'test'` every epoch, mislabeling the result
   `avg_val_loss` -- a pre-existing issue this fixes in passing); `'test'` is no longer read by
   this script at all, reserved for a single `eval.py` run on whichever checkpoint is chosen from
   the validation-loss curve.

**Results** (GT DoLP pixel statistics, pooled per split):

| seed | split | n_pixels | mean | median | std |
|---|---|---|---|---|---|
| 0 | training | 88,473,600 | 0.1159 | 0.1037 | 0.0680 |
| 0 | validation | 17,203,200 | 0.1030 | 0.0925 | 0.0578 |
| 0 | test | 17,203,200 | 0.1244 | 0.1072 | 0.0830 |
| 1 | training | 88,473,600 | 0.1165 | 0.1036 | 0.0701 |
| 1 | validation | 17,203,200 | 0.1133 | 0.0991 | 0.0696 |
| 1 | test | 17,203,200 | 0.1115 | 0.1011 | 0.0640 |

- Seed 0: validation's mean/std (0.1030/0.0578) and test's (0.1244/0.0830) bracket training's
  (0.1159/0.0680) on opposite sides, and the three overlaid histograms showed a visibly uneven
  mode height between validation and test.
- Seed 1: all three splits agree closely on mean, median, and std, and the histograms overlap
  almost everywhere.
- Both seeds satisfy the group-allocation and no-leakage constraints exactly by construction
  (verified: 288/56/56 files, 18A+18B/4A+3B/4A+3B, zero scene overlap between any two splits) --
  only the DoLP-distribution sanity check distinguished them.
- A 1-epoch training smoke run against the seed-1 split confirmed the `train_polarization_new.py`
  wiring (`Training scenes: 288  |  Val scenes: 56`, reading `'training'`/`'validation'`, not
  `'test'`) and that real batches process through the phase-voxel -> model -> loss pipeline
  correctly.

**Takeaways.**
- Group-stratified sampling alone does not guarantee similar GT DoLP distributions when the
  holdout splits are small (7 scenes each) -- scene-to-scene DoLP variation at that sample size can
  dominate. Checking the pooled distribution after the fact and re-seeding is a cheap, effective
  fix: because `split_indoor50_scenes.py`'s selection is entirely seed-driven (no other source of
  randomness, no manual curation), finding a better split costs one re-run, not new code.
- `--seed 1` is the adopted split as of this writing. The `--seed 0` manifest and DoLP check are
  kept (not deleted) specifically for this seed-to-seed comparison; they are not a second
  candidate dataset in active use.
- Fixing the pre-existing "evaluates on test every epoch" issue in `train_polarization_new.py` was
  incidental to building the validation split, not a separately-scoped bug fix -- it fell directly
  out of needing a real `'validation'` subset to put somewhere the old `'test'`-sourced loader was.

**Reproducible:** yes -- `split_indoor50_scenes.py --seed 1` deterministically reproduces the
chosen split from `data/indoor_50/indoor_50_events`/`indoor_50_events_aug`/`indoor_50_gt_aug`;
`check_split_dolp_distribution.py` reproduces the DoLP statistics/plot from the resulting
`data/indoor_50/splits/gt/`.

### E14. Data-loading speed of `build_phase_voxel()` (2026-11-03)

**Question.** One training epoch of the single-scene overfit run (E15; 50 samples, 6 workers, GPU) took about 32 minutes. Where
does the time go?

**Procedure.** On `scene_I65_cropL_rot0` (32,484,413 events), time the hdf5 read, the original
`build_phase_voxel()` (one pass over all events per bin, 180 passes), a one-pass version (each event
added to its two adjacent bins with `index_add_`), and one UNet_v2 forward and backward pass at
batch size 1. Run locally (Windows, CPU only) and on the remote machine. Compare the two voxels
element by element, also with a +90 degree phase shift, and on random inputs with `num_bins` of 1,
2, 7 and 180, including events exactly on bin edges and phases outside one period.

**Results.**

| Step | Local | Remote |
|---|---|---|
| hdf5 read | 0.85 s | 1.27 s |
| Original voxel, 1 thread | 47–52 s | 196 s |
| One-pass voxel, 1 thread | 0.9 s | 3.2 s |
| Forward and backward pass (GPU, after warm-up) | – | 0.16 s |

- DataLoader workers run 1 thread each, so the 1-thread times apply during training: about 196 s
  per sample across 6 workers matches the 32-minute epoch. With 60 threads the original took 710 s
  on the remote machine (16-CPU quota).
- The two versions agree to float32 precision for `num_bins >= 2` (largest difference 2e-5 relative
  to the element's value, identical nonzero elements). A +90 degree shift still equals a roll by 90
  bins. At `num_bins = 1` the original gives each event a weight of 0.5 to 1 and the one-pass
  version exactly 1.
- 35 hot pixels (OFF only, about 913,000 events each) hold 98.4% of the file's events.

**Takeaways.**
- `build_phase_voxel()` now uses the one-pass version. Data loading (about 4.5 s per sample per
  worker on the remote machine) still takes longer than the GPU step.
- Storing voxels on disk was not pursued: about 221 MB per sample at float32, and `num_bins`
  would be fixed.

**Reproducible:** the timing and comparison scripts were temporary. The original implementation
is in `utils/phase_voxel.py` at commit `ffcaf9f`.

### E15. Overfit one `indoor_50` scene, with LR-schedule and loss-weight follow-ups (2026-11-09 to 2026-11-13)

**Question.** Can UNet_v2 fit a single example almost exactly? This checks data loading, the voxel
grid, the loss, the AoP mask, the angle convention and GT alignment together. A low loss is
necessary but not sufficient: one scene can be memorized despite a small misalignment. The main
run's losses stopped at `loss_dolp` = 0.032 and `loss_aop` = 0.050 rad, so two follow-ups asked
whether this was caused by the LR schedule (FU1) or by a weak DoLP gradient (FU2).

**Procedure.**

*Data.* `scene_I65_cropL_rot0` from the training split: many events and a large share of GT DoLP
>= 0.07. It is the identity rotation variant, so this experiment does not exercise the rotation
augmentation. `EventsToPolDataset` needs non-empty `training/`, `validation/` and `test/` folders,
so all three hold the same scene. `training/` holds 50 symlinked copies under different names, so
one epoch is 50 samples (25 steps at batch size 2):
```
S=scene_I65_cropL_rot0
SRC=data/indoor_50/splits; OF=data/overfit/one
mkdir -p $OF/{events,gt}/{training,validation,test}
EV=$(realpath $SRC/events/training/$S.hdf5); GT=$(realpath $SRC/gt/training/$S.npy)
for i in $(seq -w 0 49); do
  ln -s "$EV" $OF/events/training/${S}_c$i.hdf5; ln -s "$GT" $OF/gt/training/${S}_c$i.npy
done
for sub in validation test; do
  ln -s "$EV" $OF/events/$sub/$S.hdf5; ln -s "$GT" $OF/gt/$sub/$S.npy
done
```

*Main run.* Epochs 1-100 at LR 1e-3 with `ReduceLROnPlateau` threshold 1e-2 (relative), factor
0.3, patience 5 (no LR cut occurred). Resumed from epoch 100 to 125 with threshold 6e-2 and
patience 3:
```
python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --output_dir checkpoints/overfit_one_11_9 --voxel_rms_path data/indoor_50/voxel_rms.json \
  --batch_size 2 --num_epochs 100 --lr 1e-3 --lr_threshold 1e-2 --save_every 5 --num_workers 4 \
  --tau_lo 0.03 --tau_hi 0.07 --debug_loss 2>&1 | tee overfit_one_11_9.log

python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --output_dir checkpoints/overfit_one_11_9 --voxel_rms_path data/indoor_50/voxel_rms.json \
  --batch_size 2 --num_epochs 125 --lr_threshold 6e-2 --lr_patience 3 --save_every 5 --num_workers 4 \
  --tau_lo 0.03 --tau_hi 0.07 --debug_loss \
  --resume checkpoints/overfit_one_11_9/e2p_unet_epoch100.pth 2>&1 | tee -a overfit_one_11_9.log
```

*Follow-ups.* Both resume from the main run's epoch-100 checkpoint (LR 1e-3) and run to epoch 200
with threshold 1e-4 (relative) and patience 5, passed explicitly. They differ only in
`--aop_loss_weight`: 1.0 (default) for FU1, 0.2 for FU2. FU1 was resumed once more from its own
epoch-190 checkpoint with the same schedule.
```
python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --output_dir checkpoints/overfit_one_11_9_FU1 --voxel_rms_path data/indoor_50/voxel_rms.json \
  --batch_size 2 --num_epochs 200 --lr_threshold 1e-4 --lr_patience 5 --lr_threshold_mode rel \
  --save_every 10 --num_workers 4 --tau_lo 0.03 --tau_hi 0.07 --debug_loss \
  --resume checkpoints/overfit_one_11_9/e2p_unet_epoch100.pth 2>&1 | tee overfit_one_11_9_FU1.log

python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --output_dir checkpoints/overfit_one_11_9_FU2 --voxel_rms_path data/indoor_50/voxel_rms.json \
  --batch_size 2 --num_epochs 200 --lr_threshold 1e-4 --lr_patience 5 --lr_threshold_mode rel \
  --aop_loss_weight 0.2 --save_every 10 --num_workers 4 --tau_lo 0.03 --tau_hi 0.07 --debug_loss \
  --resume checkpoints/overfit_one_11_9/e2p_unet_epoch100.pth 2>&1 | tee overfit_one_11_9_FU2.log
```
Loss components below are the validation-pass `--debug_loss` lines (the validation set is the
same single file).

*Error breakdown (temporary script, run locally on CPU).* For main-run checkpoints 50, 100, 105
and 125: load the model with `eval.load_model()` and the sample with `train.load_example()`
(checkpoint's `voxel_rms`). Per pixel, compute the DoLP error `sigmoid(pred[0]) - GT DoLP`, the
AoP circular error with the same `atan2(cross, dot)` formula as `compute_loss()`, the AoP weight
ramp (`tau_lo` 0.03, `tau_hi` 0.07) and the pre-normalization AoP vector norm. Report the DoLP MAE,
mean signed error and share of total `loss_dolp`, and the weighted AoP error, for these pixel
groups:
- GT DoLP bins with edges 0, 0.03, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50, 1.
- Event count per pixel (histogram of the event x/y columns): bins with edges 0, 1, 3, 10, 30,
  100, 300.
- Top 10% vs. the rest of the Sobel gradient magnitude of GT DoLP (edge proxy).
- Distance to the image border: < 4 px, 4-16 px, >= 16 px.
- Lowest 10% vs. the rest of the AoP vector norm.

Also, at epoch 125, compare the prediction with the GT after a 5x5 box blur
(`scipy.ndimage.uniform_filter`); split the DoLP error into a 5x5 low-pass part and the remaining
high-pass part; compute the lag-1 autocorrelation of the GT DoLP high-pass (GT minus its 9x9 box
blur); and measure how far GT AoP deviates from its own 5x5 local mean (circular mean of
`exp(2i*AoP)`, weighted as in the loss). Finally, `eval.py` on the epoch-125 checkpoint with the
scene in a `test/` folder.

**Results.**

Main run (validation loss components):

| epoch | LR | loss_dolp | loss_aop (rad) |
|---|---|---|---|
| 50 | 1e-3 | 0.0353 | 0.209 |
| 100 | 1e-3 | 0.0328 | 0.088 |
| 105 | 3e-4 | 0.0325 | 0.059 |
| 125 | 1e-6 | 0.0324 | 0.050 |

- At LR 1e-3 the loss had spikes (epochs 66 and 80-81) and was still falling about 1% per epoch at
  epoch 100.
- After the resume, the scheduler cut the LR 6 times in 23 epochs (epochs 101-123), down to
  `min_lr` 1e-6. Each cut produced an immediate step down in loss.

DoLP error by GT DoLP bin, epoch 125:

| GT DoLP | pixel share | MAE | mean signed error | share of loss_dolp | AoP error (deg) |
|---|---|---|---|---|---|
| [0, 0.03) | 0.3% | 0.080 | +0.080 | 1% | – |
| [0.03, 0.07) | 8.3% | 0.051 | +0.051 | 13% | 5.2 |
| [0.07, 0.10) | 18.3% | 0.029 | +0.028 | 17% | 3.1 |
| [0.10, 0.15) | 36.8% | 0.018 | +0.001 | 20% | 2.8 |
| [0.15, 0.20) | 21.0% | 0.036 | -0.029 | 23% | 2.7 |
| [0.20, 0.30) | 11.3% | 0.059 | -0.051 | 20% | 2.4 |
| [0.30, 0.50) | 3.3% | 0.051 | -0.038 | 5% | 1.7 |
| [0.50, 1] | 0.7% | 0.037 | -0.025 | 1% | 1.1 |

- The signed error goes from positive to negative around the scene mean (GT DoLP mean 0.145). Part
  of this pattern is expected from binning by a noisy GT even for an exact estimate of the true
  DoLP.
- From epoch 50 to 125 the per-bin DoLP errors changed little, while the AoP errors fell by a
  factor of 2-5 in every bin.
- Event count: 34% of pixels have 0 events over the sweep, 44% have 1-2, 22% have 3-9, 1% have
  10 or more. The DoLP MAE is 0.030-0.033 in the bins holding 99.98% of pixels (the
  remaining 66 pixels have 30 or more events).
- Edges: top 10% gradient 0.039 vs. 0.032 for the rest. Border: 0.033 (< 4 px) vs. 0.032
  (>= 16 px). Pixels with the lowest 10% AoP vector norm have a lower AoP error (1.0 deg) than the
  rest (3.1 deg).
- The DoLP error is mostly high-frequency: RMS 0.0147 after a 5x5 low-pass vs. 0.0398 for the
  high-pass part. MAE between GT and its own 5x5 box blur is 0.0323, the same as `loss_dolp`
  (0.0324); MAE between the prediction and the 5x5-blurred GT is 0.0150. The GT DoLP high-pass has
  a lag-1 autocorrelation of 0.55 in both x and y.
- GT AoP deviates from its own 5x5 local mean by 22 deg on average (weighted), while the model's
  AoP error is 2.8 deg.
- `eval.py`, epoch 125: `mae_dolp` 0.0324, `mce_aop_masked` 2.87 deg, `median_ce_aop_masked`
  0.44 deg. The DoLP difference image is pixel-level speckle with no structure along object edges;
  the AoP difference shows no uniform offset.

Follow-ups (validation loss components):

| run | LR cut (1e-3 to 3e-4) | epoch 125 | epoch 150 | epoch 200 |
|---|---|---|---|---|
| FU1, weight 1.0 | after epoch 117 | 0.0318 / 0.047 | 0.0314 / 0.042 | 0.0308 / 0.034 |
| FU2, weight 0.2 | after epoch 180 | 0.0295 / 0.059 | 0.0264 / 0.060 | 0.0199 / 0.042 |

Values are `loss_dolp` / `loss_aop` (rad). Neither run made a second LR cut before epoch 200, and
both losses were still falling at epoch 200.

DoLP change per epoch at the same LR (1e-3):

| run, epochs | loss_dolp | change per epoch |
|---|---|---|
| main run, 50-100 | 0.0353 to 0.0328 | 0.00005 |
| FU1, 101-117 | 0.0328 to 0.0321 | 0.00004 |
| FU2, 101-150 | 0.0328 to 0.0264 | 0.00013 |

- In FU2, `loss_aop` rose from 0.058 to 0.063 between epochs 110 and 180 (LR 1e-3) and fell to
  0.042 after the LR cut.

**Takeaways.**
- The pipeline check passes. The remaining DoLP error is pixel-level speckle, with no structure
  along edges (no sign of GT misalignment) and no AoP offset (no sign of an angle-convention
  error). The main run's DoLP prediction is close to a 5x5-smoothed GT.
- The main run's final `loss_aop` was set by the resume schedule: threshold 6e-2 with patience 3
  cut the LR to its minimum within 23 epochs. With threshold 1e-4 (FU1), `loss_aop` reached 0.034
  by epoch 200. The schedule had little effect on `loss_dolp`.
- `loss_dolp` stayed at about 0.032 because that is the error of a smoothed GT; going lower means
  memorizing the GT speckle, which has no counterpart in the input. The DoLP gradient is weak
  compared with AoP's: L1 through the sigmoid gives ±p(1-p), about ±0.12 at DoLP 0.14, vs. about
  1/(2·norm), about 0.9, for the AoP term, and both share the whole network. With
  `aop_loss_weight` 0.2 (FU2), `loss_dolp` fell about 3 times faster per epoch at the same LR and
  reached 0.0199, below the smoothed-GT level, at some cost to AoP while the LR was 1e-3.
- FU2's extra DoLP gain is memorized GT noise, so it is not a reason to use `aop_loss_weight` 0.2
  in full training. The DoLP/AoP gradient imbalance is relevant when tuning the weight on
  validation.
- Changing `aop_loss_weight` changes which term dominates the total validation loss that
  `ReduceLROnPlateau` watches, so FU1 and FU2 cut the LR at different epochs (117 vs. 180) despite
  identical schedule settings. Their epoch-200 values are confounded by this; the same-LR
  comparison is not.
- The plan's expectation of `loss_dolp` about 0.01 was not realistic for this GT. The GT DoLP
  high-pass RMS is 0.042 and is spatially correlated (lag-1 autocorrelation 0.55), consistent with
  sensor noise spread by demosaicing or registration interpolation.
- At these biases most pixels fire 0-2 events over the sweep, and the DoLP error does not depend
  on the event count. Per-pixel DoLP may not be recoverable from the events at DoLP around 0.1.

**Reproducible:** the training runs, yes, with the commands above and the current code. These runs
were made before `train.py` had `--seed`, so they were unseeded; a rerun now uses seed 0 by default
and gives similar, not identical, numbers. The error breakdown script was temporary. `eval.py`'s
percentile-based difference-image colour limits were added on 2026-11-13; the epoch-125 `eval.py`
run above used them.

### E16. Overfit five `indoor_50` crops, both rotation variants (2026-11-11 to 2026-11-13)

**Question.** Does fitting still succeed across different content? Per-scene angle or
normalization errors would show up as training loss that stops falling, or as scenes with much
worse metrics than the others. Unlike E15, this exercises the rotation augmentation (0/180 deg for
`cropL`, +/-90 deg for `cropA`/`cropB`), the AoP mask and batching across scenes.

**Procedure.** Five crops (`scene_I65_cropL`, `scene_I71_cropA`, `scene_I67_cropB`,
`scene_I68_cropL`, `scene_I73_cropA`), both rotation variants of each, 10 files in all.
`training/` holds 5 symlinked copies of each file (50 samples per epoch, as in E15);
`validation/` and `test/` hold one copy of each of the 10:
```
CROPS=(scene_I65_cropL scene_I71_cropA scene_I67_cropB scene_I68_cropL scene_I73_cropA)
AUG=data/indoor_50; OF=data/overfit/five
REPS=5
mkdir -p $OF/{events,gt}/{training,validation,test}
for C in "${CROPS[@]}"; do
  n=0
  for EV in $AUG/indoor_50_events_aug/${C}_rot*.hdf5; do
    [ -e "$EV" ] || break
    S=$(basename "$EV" .hdf5)
    GT=$AUG/indoor_50_gt_aug/$S.npy
    [ -e "$GT" ] || { echo "Missing GT for $S"; continue; }
    EV=$(realpath "$EV"); GT=$(realpath "$GT")
    for i in $(seq 1 $REPS); do
      ln -s "$EV" $OF/events/training/${S}_c$i.hdf5
      ln -s "$GT" $OF/gt/training/${S}_c$i.npy
    done
    for sub in validation test; do
      ln -s "$EV" $OF/events/$sub/$S.hdf5; ln -s "$GT" $OF/gt/$sub/$S.npy
    done
    n=$((n+1))
  done
  echo "$C: $n variants"   # expect 2 for each crop
done
```
Training, LR 1e-3, `ReduceLROnPlateau` factor 0.5, patience 8, threshold 1e-3 (relative):
```
python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --output_dir checkpoints/overfit_five_11_11 --voxel_rms_path data/indoor_50/voxel_rms.json \
  --batch_size 2 --num_epochs 120 --lr 1e-3 --lr_factor 0.5 --lr_patience 8 --lr_threshold 1e-3 \
  --save_every 5 --num_workers 4 --tau_lo 0.03 --tau_hi 0.07 --debug_loss \
  2>&1 | tee overfit_five_11_11.log
```
The run stopped during epoch 106. It was resumed from the epoch-105 checkpoint to epoch 250, and
then from epoch 250 to 400, each time with the checkpoint's saved schedule and no schedule
arguments:
```
python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --output_dir checkpoints/overfit_five_11_11 --voxel_rms_path data/indoor_50/voxel_rms.json \
  --batch_size 2 --num_epochs 400 --save_every 10 --num_workers 4 --tau_lo 0.03 --tau_hi 0.07 \
  --debug_loss --resume checkpoints/overfit_five_11_11/e2p_unet_epoch250.pth \
  2>&1 | tee -a overfit_five_11_11.log
```
The epoch-250 run stopped after epoch 327 and was resumed from the epoch-320 checkpoint to epoch
400 in the same way. Then `eval.py` on the epoch-400 checkpoint with `--data_dir $OF/events
--gt_dir $OF/gt`, output in `data/overfit/five_11_11_eval/`.

**Results.**

| epoch | LR | val_loss |
|---|---|---|
| 1-9 | 1e-3 | 0.78-0.83 (flat) |
| 100 | 1e-3 | 0.524 |
| 250 | 1e-3 | 0.342 |
| after 275 | cut to 5e-4 | |
| after 293 | cut to 2.5e-4 | |
| after 342 | cut to 1.25e-4 | |
| after 357 | cut to 6.25e-5 | |
| after 396 | cut to 3.13e-5 | |
| 400 | 3.13e-5 | 0.233 |

- At LR 1e-3 the validation loss had spikes (epochs 111, 260, 271-272, 311, 330) and epoch-to-epoch
  swings of about 0.005-0.02. Each LR cut produced an immediate drop (e.g. 0.321 to 0.299 at
  epoch 276). The loss was still falling at epoch 400.
- On the first validation file, `scene_I65_cropL_rot0` (the E15 scene), epoch 400 gives
  `loss_dolp` 0.036 and `loss_aop` 0.207 rad (11.9 deg), vs. 0.032 and 0.050 rad (2.9 deg) in
  E15's main run at epoch 125.

`eval.py`, epoch 400:

| file | mae_dolp | ssim_dolp | mce_aop_masked (deg) | median_ce_aop_masked (deg) |
|---|---|---|---|---|
| I65_cropL_rot0 | 0.0363 | 0.402 | 11.86 | 5.87 |
| I65_cropL_rot180 | 0.0364 | 0.401 | 11.87 | 5.84 |
| I67_cropB_rotn90 | 0.0222 | 0.599 | 12.75 | 7.32 |
| I67_cropB_rotp90 | 0.0222 | 0.599 | 12.66 | 7.24 |
| I68_cropL_rot0 | 0.0219 | 0.654 | 10.99 | 6.16 |
| I68_cropL_rot180 | 0.0220 | 0.652 | 11.01 | 6.17 |
| I71_cropA_rotn90 | 0.0356 | 0.388 | 12.75 | 6.53 |
| I71_cropA_rotp90 | 0.0356 | 0.388 | 12.73 | 6.48 |
| I73_cropA_rotn90 | 0.0260 | 0.560 | 10.38 | 5.63 |
| I73_cropA_rotp90 | 0.0261 | 0.559 | 10.36 | 5.60 |

- The two variants of each crop agree to within 0.1 deg AoP and 0.0001 DoLP MAE.
- `mce_aop_masked` is 10.4-12.8 deg for the +/-90 deg crops and 11.0-11.9 deg for the 0/180 deg
  crops.
- The AoP difference images show no uniform offset. The AoP error is pixel-level speckle in the
  low-DoLP background; on high-DoLP objects it is near zero.

**Takeaways.**
- No sign of a rotation-augmentation error. A wrong angle convention for one variant would make
  that variant worse than its pair; a wrong convention for both +/-90 deg variants would make the
  `cropA`/`cropB` crops tens of degrees worse than the `cropL` crops, with errors coherent across
  whole objects. Neither is seen.
- The fit did not converge: training loss (0.233) did not reach the E15 level (0.083). The
  remaining AoP error is unmemorized pixel-level GT noise in the low-DoLP background, as with
  DoLP in E15, so it does not indicate a pipeline error. No crop is far worse than the others, so
  the check passes.
- Schedule: LR 1e-3 was too high for most of the run (spikes, and an immediate drop at every cut).
  With a relative threshold of 1e-3 (about 0.0003 at loss 0.3) and validation swings of
  0.005-0.02, random dips kept resetting the patience count, so the first cut came only at epoch
  275. For noisy validation loss, a lower starting LR or a schedule that does not depend on the
  validation loss (step or cosine decay) would avoid this.

**Reproducible:** yes, with the setup script and commands above and the current code.
These runs were made before `train.py` had `--seed`, so they were unseeded; a rerun now uses
seed 0 by default and gives similar, not identical, numbers.

### E17. Noise of the `indoor_50` ground truth (2026-11-16)

**Question.** How much does the GT that `register.load_and_average_gt()` produces (25 raw mosaic
frames averaged, then demosaiced) change from one capture to the next, as a function of DoLP and
brightness? `aop_weight()` ramps the AoP loss from 0 at GT DoLP `tau_lo` to 1 at `tau_hi`
(0.03 and 0.07 in E15/E16, not based on a noise measurement); this measures what those values
mean and gives a basis for choosing new ones.

**Data.** The 50 `data/indoor_50/indoor_50_gt/scene_I<N>.h5` files: `camera/frames` (25, 2048,
2448, 1) uint16, integration time 25 us in every frame of every scene, 25 frames over 0.90 s
(38 ms apart). Gain is not recorded. Raw values come in steps of 8 with a minimum of 16. Frames
are treated as independent.

**Procedure.** `check_gt_noise.py` (src_overview.md), run locally (Windows, `.venv`, no Metavision
SDK), about 15 s per scene:
```
$env:PYTHONPATH="src"; .venv\Scripts\python.exe -m events2pol.check_gt_noise
```
Defaults: `--output-dir data/indoor_50/gt_noise`, `--floor-value 16`, `--bootstrap-pixels 200000`,
`--n-bootstrap 200`, `--seed 0`. Before the full run, its demosaic, Stokes, DoLP and AoP steps were
checked against `load_and_average_gt()` on scene_I65: maximum difference 0 for both DoLP and AoP.
Theory behind the method: **Ground-truth noise (FLIR camera)** in
[further_reading.md](further_reading.md).

**Results.**

*Noise model* (raw pixels with no frame at the floor):
- `g` 6.17-7.70 DN per electron (median 6.74, coefficient of variation 0.05), `R` -43 to 111 DN^2
  (median 36). The 50 binned variance-vs-mean curves lie on top of each other. `g` is lower and
  `R` higher in the brighter scenes (scene_I67-I74), whose fits cover higher means.
- Measured over model-predicted sigma of the averaged s1 and s2: 0.984-0.987 in every scene.
- The variance falls below the line at raw means below about 70 DN and lies slightly below it
  above about 300 DN.
- Fraction of raw values at the floor: 0.13-0.45 per scene. Fraction of superpixels with at least
  one sub-pixel at the floor in at least one frame: 0.38-0.93.
- Pooled s0 (all superpixels, all scenes): 10th/25th/50th/75th/90th percentiles 42/52/93/170/282.

*Noise of the GT against measured GT DoLP* (median over superpixels, all scenes; "share" is the
share of GT superpixels with DoLP at or above the row's value):

| GT DoLP | share >= | sigma_AoP analytic (deg) | sigma_AoP bootstrap (deg) | sigma_DoLP bootstrap |
|---|---|---|---|---|
| 0.03 | 92% | 34.7 | 33.7 | 0.032 |
| 0.05 | 80% | 23.9 | 26.2 | 0.037 |
| 0.07 | 67% | 19.2 | 21.7 | 0.043 |
| 0.08 | 60% | 17.5 | 19.8 | 0.045 |
| 0.10 | 48% | 16.4 | 16.9 | 0.048 |
| 0.12 | 37% | 14.5 | 14.5 | 0.051 |
| 0.15 | 24% | 12.4 | 11.6 | 0.054 |
| 0.19 | 13% | 10.0 | 9.4 | 0.055 |
| 0.25 | 5% | 7.8 | 7.1 | 0.057 |

- Measured GT DoLP above which the median bootstrap sigma_AoP stays below 15/10/5/3 deg:
  0.119/0.184/0.345/0.489 (analytic: 0.119/0.194/0.365/0.519).
- sigma_AoP depends strongly on brightness at a given DoLP: at DoLP 0.1, about 25 deg for s0
  below 64 and about 6 deg for s0 above 512.
- The analytic sigma_DoLP is 20-50% above the bootstrap value (the model ignores the floor).
  Analytic sigma_DoLP falls as about 1/sqrt(s0), from about 0.09 at s0 40 to 0.008 at s0 4000.

*Monte Carlo* (true DoLP; with quantization and clamping, the case closer to the camera):

| s0 (pooled percentile) | mean measured DoLP at true 0 | true DoLP for median AoP error < 15 / 10 / 5 deg |
|---|---|---|
| 42 (p10) | 0.070 | 0.115 / 0.177 / 0.347 |
| 52 (p25) | 0.075 | 0.101 / 0.153 / 0.300 |
| 93 (p50) | 0.068 | 0.074 / 0.112 / 0.222 |
| 170 (p75) | 0.052 | 0.054 / 0.080 / 0.157 |
| 282 (p90) | 0.040 | 0.041 / 0.062 / 0.123 |

- Without quantization and clamping, the mean measured DoLP at true 0 is 0.114/0.099/0.072/
  0.051/0.040, and the AoP thresholds are within 0.007 of the table.
- With clamping, measured DoLP is too low at higher true DoLP in dark pixels: at true DoLP 0.5,
  mean measured 0.31 at s0 42 and 0.37 at s0 52; at s0 93 and above, within 0.03.

**Takeaways.**
- The noise curves of all scenes coincide, consistent with the same gain in every scene (exposure
  was the same). One pooled noise model describes the dataset.
- With the earlier `tau_lo` 0.03 and `tau_hi` 0.07, pixels with GT AoP noise of about 22 deg got
  full AoP weight, and pixels up to about 34 deg some weight.
- Adopted as `train.py`'s defaults: `tau_lo` 0.08, `tau_hi` 0.12 (median GT AoP noise about 20 and
  15 deg; 60% and 37% of superpixels at or above them).
- E15's DoLP floor is GT noise. Its GT DoLP high-pass RMS (0.042) and 22 deg local AoP scatter in
  the low-DoLP background match the bootstrap sigma_DoLP (0.043-0.055 for DoLP 0.07-0.2) and
  sigma_AoP (about 20 deg at DoLP 0.07). E15 measured after registration resampling, which
  lowers per-pixel noise somewhat.
- Polarization bias: a truly unpolarized pixel reads 0.04-0.075 on average depending on
  brightness (0.04-0.11 without the floor). At median brightness, GT DoLP below about 0.07 cannot
  be told apart from 0.
- A DoLP-only ramp gives 4 times the AoP noise in the darkest brightness band as in the brightest
  at the same DoLP. A per-pixel inverse-variance weight would not; not implemented.
- The floor at 16 affects most superpixels. If it is a clamp, GT DoLP of dark, strongly polarized
  regions is too low. Clamp or black-level offset is unknown; ~25 lens-capped frames at the same
  settings would show which.

**Reproducible:** yes, with the command above (seeded). Output in `data/indoor_50/gt_noise/`.

### E18. Screening runs on the full `indoor_50` split: LR schedule and AoP loss weight (2026-11-17 to 2026-11-21)

**Question.** On the full seed-1 split (E13), starting at LR 5e-4: which `ReduceLROnPlateau`
settings keep validation-loss noise from resetting the patience count, how low does the
validation loss go, and do a longer patience or `--aop_loss_weight` 0.6 change the result?

**Procedure.** Remote machine, `OF=data/indoor_50/splits`, `train.py` defaults for everything not
listed (batch size 2, 4 workers, `tau_lo` 0.08, `tau_hi` 0.12, seed 0):
```
python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --voxel_rms_path data/indoor_50/voxel_rms.json --output_dir checkpoints/<run> --debug_loss \
  <settings below> [--resume checkpoints/<run>/e2p_unet_epochNNN.pth] 2>&1 | tee -a <run>.log
```
The initial LR of 5e-4 was chosen from earlier short runs at other learning rates, which are not
recorded. Epochs 1-10 of every run had no LR reduction.
- `screen_lr_5En4`: `--lr 5e-4`, epochs 1-10. Resumed from epoch 10 to 20 with `--lr_factor 0.5
  --lr_patience 20 --lr_threshold 1e-5` (no reduction possible in that span). Resumed from epoch
  20 to 50 with `--lr_factor 0.5 --lr_patience 5 --lr_threshold 5e-3` (relative).
- `screen_lr_5En4_FU1`: from `screen_lr_5En4`'s epoch-20 checkpoint, `--lr_factor 0.5
  --lr_patience 8 --lr_threshold 5e-3`; stopped after epoch 91.
- `screen_aop_0p6`: `--aop_loss_weight 0.6 --lr 5e-4`, epochs 1-10. Resumed from epoch 10 to 20
  with `--lr_factor 0.5 --lr_patience 6 --lr_threshold 5e-3`. Epoch 11 was run twice from the
  same checkpoint (the run was restarted).

Threshold choice (temporary scripts): over epochs 10-20 of `screen_lr_5En4`, validation loss fell
0.0027 per epoch (0.42%) with a scatter of 0.0033 (0.50%) around a linear trend. The scheduler's
rule applied to a simulated loss with independent 0.5% noise (4000 runs per setting) gave:

| threshold / patience | epochs to first cut on a flat loss: median [10th-90th pct.] | cut within 20 epochs at a true decrease of 0.42 / 0.2 / 0.1% per epoch |
|---|---|---|
| 5e-3 / 5 | 8 [7-12] | 0% / 52% / 96% |
| 5e-3 / 8 | 11 [10-17] | 0% / 4% / 54% |
| 1e-2 / 5 | 7 [7-10] | 6% / 93% / 100% |
| 2e-3 / 8 | 13 [10-20] | 0% / 1% / 25% |

**Results.**

Validation loss per LR stage, from epoch 21 (stage length in epochs, mean, minimum):

| LR | patience 5 | patience 8 |
|---|---|---|
| 5e-4 | 9, 0.6233, 0.6201 | 12, 0.6238, 0.6204 |
| 2.5e-4 | 6, 0.6194, 0.6181 | 10, 0.6179, 0.6161 |
| 1.25e-4 | 6, 0.6180, 0.6175 | 12, 0.6172, 0.6156 |
| 6.25e-5 | 6, 0.6183, 0.6180 | 9, 0.6183, 0.6176 |
| 3.13e-5 | 3 (run ended), 0.6190, 0.6187 | 9, 0.6194, 0.6186 |
| 1.56e-5 | - | 9, 0.6202, 0.6199 |
| 7.81e-6 | - | 9, 0.6206, 0.6204 |

- Lowest validation loss: 0.6175 at epoch 36 (patience 5), 0.6156 at epoch 45 (patience 8). After
  it, validation loss rose while training loss kept falling: 0.6193 at epoch 50 (patience 5);
  0.6209 at epoch 91 with training loss 0.556 to 0.545 (patience 8).
- First cut after epoch 29 (patience 5) and 32 (patience 8).
- Epoch-to-epoch scatter of validation loss (patience 5 run): about 0.0027 at 5e-4, 0.0011 at
  2.5e-4, 0.0002 at 6.25e-5.
- Same checkpoint, same LR and sampling order, separate runs: 0.6237 vs. 0.6269 at epoch 21
  (`screen_lr_5En4` vs. FU1); 0.40254 vs. 0.40243 at the repeated epoch 11 of `screen_aop_0p6`.
- `screen_aop_0p6` vs. `screen_lr_5En4` at epoch 20: `val_loss` 0.3959 vs. 0.6303, not comparable
  since `val_loss = loss_dolp + aop_loss_weight * loss_aop`. If both runs had the same component
  averages, these two values give `loss_aop` about 0.586 rad and `loss_dolp` about 0.044. The
  `--debug_loss` components of the first validation batch (the same 2 of 56 files every epoch):
  `loss_dolp` 0.0485 / 0.0475 and `loss_aop` 0.567 / 0.561 rad at epoch 20 (weight 0.6 / 1.0); the
  same batch's `loss_aop` varies by about 0.05 between epochs within a run. The weight-0.6 run's
  validation loss started falling at epoch 3, one epoch earlier than at weight 1.0.

**Takeaways.**
- Adopted: `--lr 5e-4 --lr_factor 0.5 --lr_patience 5 --lr_threshold 5e-3`. Patience 8 reached a
  0.0019 lower minimum, with 22 instead of 12 epochs at 2.5e-4 and 1.25e-4; stage means differ by
  at most 0.0015. Separate runs from the same checkpoint differed by up to 0.0032, so with one run
  each the gain is not distinguishable from run-to-run variation, and it took about 40 more
  epochs.
- Validation loss bottoms out at about 0.616-0.618 at LR 2.5e-4 to 1.25e-4; epochs below about
  6e-5 only raised it. A `--min_lr` of about 5e-5, or stopping by hand, avoids them. The checkpoint
  has to be chosen from the validation curve.
- After the first cut the validation scatter is below the threshold, so stages end close to
  patience + 1 epochs (exactly 6 at patience 5; 9-12 at patience 8).
- The AoP-weight comparison is inconclusive: `--debug_loss` shows one batch only, and `val_loss` is
  not comparable across weights. `train.py` now prints and stores epoch-averaged components
  (src_overview.md, `train.py`); P7 below uses them. A large effect is not expected: `loss_dolp`
  (about 0.044-0.048) is close to the L1 that GT noise alone gives (about 0.8 x sigma_DoLP, about
  0.035-0.04 from E17).

**Reproducible:** the training runs, with the settings above (seeded; GPU nondeterminism gives
similar, not identical, numbers). The trend and noise estimate and the scheduler simulation used
temporary scripts.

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

### P5. First training run on the full `indoor_50` split

**Question.** How well does UNet_v2 generalize when trained on the full seed-1 split (E13), as
measured by validation loss and, for the chosen checkpoint, `eval.py` on `test/`?

**Procedure.** `OF=data/indoor_50/splits`, with the same `train.py` command form as E15/E16
(`--data_dir $OF/events --gt_dir $OF/gt --voxel_rms_path data/indoor_50/voxel_rms.json --tau_lo
0.08 --tau_hi 0.12`, the defaults since E17) and an explicit `--seed`. The startup line should read `Training scenes: 288
|  Val scenes: 56`; other counts mean the remote machine's symlinks do not match E13's split.
Expected epoch time is about 6-7 minutes with 4 workers (344 files, about 4.5 s per sample per
worker from E14). Schedule from E18: `--lr 5e-4 --lr_factor 0.5 --lr_patience 5 --lr_threshold
5e-3`, optionally `--min_lr` about 5e-5. `--aop_loss_weight` stays at 1.0 unless P7 shows a reason
to change it. Choose the checkpoint from the validation curve, then run `eval.py` once on `test/`.

**Expected result.** Validation loss well above the overfit levels, since GT noise cannot be
memorized across scenes. A `mae_dolp` near the smoothed-GT level of E15 (about 0.03) would mean
the model recovers spatial DoLP structure but not per-pixel detail.

### P6. Overfit one scene against blurred GT DoLP (optional)

**Question.** Is E15's `loss_dolp` floor of about 0.032 caused by pixel-level GT noise? If so, the
same overfit run against a 5x5 box-blurred GT DoLP should reach a `loss_dolp` far below 0.032.
E17 found GT DoLP noise of the same size as E15's floor, which answers this indirectly; P6 would
confirm it directly.

**Procedure.** As E15's main run, with the GT `.npy` replaced by a copy whose DoLP channel is
`scipy.ndimage.uniform_filter(dolp, 5)` (AoP unchanged).

### P7. Loss components at AoP loss weights 1.0 and 0.6

**Question.** Does `--aop_loss_weight` 0.6 lower the epoch-averaged validation `loss_dolp` (or
change `loss_aop`) compared with 1.0? E18 could not tell, since it had only single-batch
components.

**Procedure.** With the current `train.py` (which prints a `components:` line per epoch), resume
`checkpoints/screen_lr_5En4/e2p_unet_epoch020.pth` with `--aop_loss_weight 1.0` and
`checkpoints/screen_aop_0p6/e2p_unet_epoch020.pth` with `--aop_loss_weight 0.6`, each with
`--num_epochs 21` and E18's other settings, and compare the validation `loss_dolp` and `loss_aop`
of epoch 21. A separate `--output_dir` per resume keeps the epoch-21 checkpoints apart from the
screening runs.

**Expected result.** A lower weight is worth pursuing only if `loss_dolp` at 0.6 is clearly lower
than at 1.0 and still well above about 0.04 (E17's GT-noise level). Differences of a few
thousandths are within E18's run-to-run variation.
