# Bias configuration analysis

Evaluation of EVK4 bias configurations from rotation sweeps, the threshold-ratio theory behind it,
and its open challenges.

Index of all files: [src_overview.md](src_overview.md).

---

## Bias configuration analysis

### `events2pol/eval_bias_configs.py` — Complete
Evaluates every configuration of a bias sweep for a set of patch sets and reports metrics per
(configuration, set).

Reads `.raw` recordings only, as written by `sweep_bias_configs.py`, so it needs the Metavision
SDK and the `events2pol` conda environment. The SDK import itself is kept function-local/lazy
inside `load_raw_events_in_boxes()`, though, so the rest of this module imports cleanly without
the SDK installed -- load-bearing for `phase_crop_and_augment.py`'s `augment` subcommand, which
imports `convert_positions()`/`find_config_dirs()`/`load_scene_metadata()` from here but must
stay importable with no SDK present. Each configuration directory must contain
`rotation.raw`, `static.raw`, `positions.npy`, `ts_samples.npy`, and `other_data.csv`, matched by
exact name. Other files in the directory, such as macOS `._*` files, are ignored.

Recordings are streamed, and only events inside the patch sets' bounding boxes are kept. A
full-sensor rotation recording held whole is 7–27 GB on `scene_b3`; the two 88x88 px boxes of the
current sets keep about 1.7% of that.

Analysis approach: each rotation event is assigned an LP angle by interpolating its timestamp
against the logged position series, and those angles are histogrammed per 180-degree period.
Events outside the angle range of interest are excluded by the histogram range, so the
recording's deliberate over-range at both ends is discarded without trimming the position
series.

Before analysis, both recordings are gated on event rate: if any `delta_t`-sized slice exceeds
`MAX_EVENT_RATE` (100 million events per second), the recording is treated as unusable and its
bias configuration is skipped. The rate is measured on each whole slice, before the slice is
filtered to the boxes.

Patches are grouped into named sets. Every patch in a set is meant to see the same polarization
state, all patches share one size, and sets are evaluated independently of one another. Each
patch's per-rotation histograms are reconstructed into a log-intensity waveform by running
summation, and each waveform's fundamental DFT coefficient `c1` is one single-shot measurement.
Within a set, every valid (patch, rotation) measurement is pooled and reduced to two scalars:
`Q` (shot-to-shot stability) and the median `SNR_single` (fundamental power over the noise
floor). Only the ratio of the ON and OFF contrast thresholds is needed, since a common scale
multiplies every DFT coefficient and both metrics are ratios.

`Q` divides each measurement by its own patch's coherent mean before pooling, so systematic
differences between the patches of a set, in AoP or in brightness, are not counted as scatter.
What it does assume is that the patches have comparable relative scatter, which means a
comparable DoLP range. The set's phase angle and each patch's deviation from it are still
reported, as a check on how uniform the selected region actually is.

Because the waveform is a running sum, its noise is shaped by the summation's `1 / (4 sin^2(pi k
/ B))` power response, so the noise floor is estimated on whitened harmonics and then referred
back to the fundamental. A flat median would otherwise measure the floor where the summation has
suppressed it most.

The threshold ratio is estimated by subtracting noise measured in the static recording. How
errors in that noise estimate propagate into the metrics is described in **Threshold ratio and the
static noise reference** below.

**Hot-pixel masking.** Before the patches are evaluated, `hot_pixel_masks()` counts each pixel's
ON and OFF rotation events over the analyzed periods. A pixel is masked when either count exceeds
`HOT_PIXEL_FACTOR` (20) times the median count of that polarity over all pixels of its set. The
median is taken per set because every patch of a set sees the same polarization state. Masked
pixels are removed from both the rotation and the static data of their patch, and the per-pixel
normalizations use the number of unmasked pixels. A patch with more than `MAX_MASKED_FRACTION`
(25%, 16 of 64) of its pixels masked is dropped: its threshold ratios are set to `NaN`, which
removes all of its samples from `Q` and SNR. Without masking, one hot pixel dominates its patch's
histograms, which gives that patch a `|c1|` many times larger than its neighbours and a phase
unrelated to the scene; see **Hot pixels** under **EVK4 Notes** in [src_recording.md](src_recording.md) for the measured behaviour and
why a factor of 20 is not critical.

**Running it.** `--input` is the sweep directory, `--patches` a patch-sets json file (schema
documented in the module's own docstring), `--configs` an optional glob
selecting configuration directories, and
`--output-dir` receives the outputs. Patch size is 8 and there are 360 bins per period, both set
in `main()`. Each configuration is evaluated inside a `try`: `EventRateExceeded` gives status
`rate_exceeded`, any other exception gives status `error`, and the run continues with the next
configuration. The terminal shows one line per set per configuration.

**Outputs.**
- `bias_metrics.csv`: one row per (configuration, set), written and flushed after each
  configuration, so an interrupted run keeps every finished configuration. Columns: `config`, the
  four biases, `set`, `status`, `message`, `num_patches`, `n_valid`, `n_samples`, `Q`, `q_dof`,
  `q_rel_uncertainty` (`1/sqrt(4*dof)`), `snr_median`, `set_phase_deg`, `max_abs_phase_dev_deg`,
  `threshold_ratio_median`, `on_noise_rate_median`, `off_noise_rate_median`,
  `closure_residual_norm_median`, `masked_pixels` and `dropped_patches` (totals over the set),
  `Q_raw_r`, `q_dof_raw_r`, `snr_median_raw_r`, and `n_valid_raw_r` (the same metrics with the
  uncorrected threshold ratio, from `raw_threshold_ratios()`), `rotation_events`,
  `static_events` (whole-recording counts), and `elapsed_s`. Rows of failed configurations have
  `NaN` metrics.
- `arrays/{config}.npz`: one file per configuration with status `ok`, written by
  `write_arrays()` with `np.savez_compressed`. Keys of each set are prefixed `{set}__`: `origins`
  `(P, 2)`, `c1` `(P, R)` complex, `snr_single`, `threshold_ratios`, `closure_residuals`,
  `closure_residuals_norm` (all `(P, R)`), `phase_histograms` `(P, R, 2, B)` `int32` (ON at index
  0), `on_noise_rate` and `off_noise_rate` `(P,)`, `pixel_counts` `(P, 2, S, S)` `int32`
  (per-pixel ON/OFF rotation counts over the analyzed periods), and `mask` `(P, S, S)` `bool`
  (masked pixels). Shared keys: `period_edges`, `period_durations`, `patch_size`, `num_bins`, and
  the four biases. `P` is patches, `R` rotations, `B` bins, `S` patch size; `NaN` marks skipped
  samples. Read with `np.load(path)['high_dolp__c1']`. The histograms are per patch, not per
  pixel, so a different masking threshold can be judged from `pixel_counts` but applying it
  requires re-running the evaluation.

- `EventRateExceeded`: exception carrying the measured rate and the offending file. Raised by
  `load_raw_events_in_boxes()` and caught in `main()`, so the choice to skip or stop belongs to
  the caller rather than to the reader.
- `find_config_dirs()`: subdirectories of the sweep directory that match a glob and contain
  `other_data.csv`. Also used by `register_sweep.py`.
- `find_scene_files()`: paths of the five per-configuration files, by exact name
  (`SCENE_FILES`). Raises if any is missing.
- `load_scene_metadata()`: reads start angle, period count, and the four biases from the
  single-row csv, as a dict. Also used by `register_sweep.py` and `phase_crop_and_augment.py`.
- `convert_positions()`: converts logged host times to the camera's timestamp domain in
  microseconds using the median offset from `ts_samples`, converts raw stepper counts to degrees
  (via `utils/motion_utils.stepper_counts_to_angle_deg()`), unwraps the angle at a 360-degree
  period, and removes duplicate angles.

  `ts_samples` timestamps come from the live decoder, which counts EVT3's 24-bit timestamp wraps
  from the moment the device starts streaming. A recording file holds the encoded bytes only from
  the point logging began, so a decoder reading it back starts that count at zero and reports
  every event a whole number of `2**24` microsecond periods earlier. That count is not stored in
  the file, so it is recovered from the rotation recording's first and last timestamps, which the
  function takes as an argument, and subtracted from the converted position times. The two
  recovered counts must agree or the function raises. The last timestamp may be `None`, for a
  caller that has read only the start of the file; the count then comes from the first
  timestamp alone, without the agreement check.
- `set_bounding_boxes()`: one box `(x0, y0, x1, y1)` per patch set, `x1`/`y1` exclusive.
- `load_raw_events_in_boxes()`: streams a `.raw` file with `EventsIterator`
  (`do_time_shifting=False`), applies the rate gate to each whole slice, and keeps only the
  events inside any box. Returns the kept events (a Metavision structured array with fields `t`,
  `x`, `y`, `p`) and the whole recording's first and last timestamps and event count, which the
  kept events cannot recover.
- `split_on_off()`, `patch_mask()` (defined in `utils/array_utils.py`, imported here):
  splits an event array by polarity, and a boolean mask selecting events inside a square patch,
  respectively.
- `hot_pixel_masks()`: per-pixel ON/OFF rotation counts over a time window for every patch of a
  set, and the hot-pixel mask derived from them (see **Hot-pixel masking** above).
- `noise_rates()`: per-pixel ON and OFF noise rates from the static recording.
- `estimate_threshold_ratio()`: subtracts noise-rate-scaled counts from ON and OFF totals and
  divides, estimating the contrast threshold ratio. Returns `NaN` when the noise-corrected ON
  count is non-positive. A non-positive noise-corrected OFF count is not rejected: it gives a
  ratio <= 0, and that sample counts as valid in `Q` and SNR. In `scene_b3_masked` (E6), 336 of
  9,558 finite ratios are <= 0, spread over 29 of 42 configurations and none in E6's table.
- `raw_threshold_ratios()`: per-period `OFF / ON` from a patch's histograms, without noise
  subtraction; `NaN` for a zero ON count or a dropped patch. It makes each period close exactly,
  and its error is bounded (see **Threshold ratio and the static noise reference**). `main()`
  runs `analyze_patch_set()` a second time with these ratios for the `_raw_r` csv columns.
- `compute_period_edges()`: period boundary angles, and the time spent in each period.
- `build_phase_histograms()`: per-period ON and OFF phase histograms, shape
  `(num_periods, 2, num_bins)`.
- `reconstruct_log_intensity()`: one rotation's log-intensity waveform, as the running sum of
  `threshold_ratio * ON - OFF` per bin, with a ramp subtracted so the waveform closes over the
  period. Also returns the non-closure measured before that subtraction, both raw and divided by
  the closed waveform's standard deviation. Returns `None` when the threshold ratio is `NaN`.
- `stability_q()`: standard deviation of a 1-D array of fundamental coefficients, divided by the
  magnitude of their coherent mean. `NaN` for fewer than two values. Used for a single patch.
- `pooled_relative_q()`: `Q` for a `(num_patches, num_periods)` grid. Each patch's measurements
  are divided by that patch's own coherent mean and reduced by 1, which removes the patch's
  magnitude and phase and leaves the fractional deviation of each shot from its own patch's
  mean. The squared deviations are pooled and divided by the sum over patches of
  `(valid measurements - 1)`, since one complex mean is estimated per patch. Equivalently, the
  square of the result is the mean of the per-patch squared `Q` values weighted by each patch's
  degrees of freedom. Returns `(Q, dof)`; `dof` is what the caller needs to state `Q`'s own
  uncertainty. Patches with fewer than two valid measurements, or a coherent mean of exactly
  zero, contribute to neither sum.
- `noise_floor()`: median harmonic power above `FLOOR_K_MIN`, whitened by the summation's power
  response before the median and referred back to the fundamental afterwards, with a `1 / ln 2`
  factor converting the median to a mean.
- `snr_single()`: fundamental power divided by `noise_floor()`.
- `evaluate_patch()`: all of the above for one patch, returning a metrics dict containing the
  per-period histograms, their sum across periods, per-period threshold ratios, noise rates, the
  number of masked pixels, and whether the patch was dropped. Takes the patch's mask, and the
  static recording's duration, since that is a property of the whole recording.
- `evaluate_scene()`: one bias configuration end to end. Loads both recordings restricted to the
  sets' boxes, trims the first second of the static recording (relative to its first event),
  converts the positions using the rotation recording's first and last timestamps, computes the
  hot-pixel masks over the span of the analyzed periods, and evaluates every patch. Returns the
  per-patch metrics per set, the metadata, the period edges and durations, the whole-recording
  event counts, and the per-pixel counts and masks.
- `phase_angle_deg()` (defined in `utils/array_utils.py`, imported here): `-angle(c1) / 2` in degrees over `[0, 180)`, the angle of a waveform
  `cos(2 * (theta - phi))` given numpy's DFT sign convention. It matches the AoP up to an offset
  and a direction convention that have not been calibrated against ground truth.
- `patch_spectra()`: reconstructs and transforms every rotation of one patch. Returns `c1`,
  `SNR_single`, and the closure residuals as arrays indexed by rotation, with `NaN` where the
  threshold ratio is undefined, so patches can be stacked. Each rotation uses its own threshold
  ratio.
- `analyze_patch_set()`: stacks the patches of one set into `(num_patches, num_periods)` arrays
  and pools every valid sample into `Q` (via `pooled_relative_q()`) and the median `SNR_single`.
  Also returns `Q`'s degrees of freedom, each patch's own `Q`, the list of skipped
  (patch, rotation) pairs, the set's phase angle, each patch's phase angle, and each patch's
  deviation from the set's phase angle.
- `finite_summary()` (defined in `utils/array_utils.py`, imported here), `csv_row()`,
  `write_arrays()`, `print_set_line()`: output helpers for `main()`, producing the csv rows, the
  npz files, and the terminal lines described above.

## Threshold ratio and the static noise reference

Theory behind `estimate_threshold_ratio()` and its known weaknesses. The code does only what that
function's entry describes. Tests of these ideas are recorded in [exp_bias_and_sensor.md](exp_bias_and_sensor.md):
E4, E7, and E8 have been run; P4 is planned.

### How the noise estimate enters `r`

Per pixel, over one period of duration `T`, the rotation counts are signal plus noise:

```
ON  = S_on  + N_on          true ratio:  r = S_off / S_on
OFF = S_off + N_off
```

The static recording gives `n_on * T = N_on + eps_on` (and likewise for OFF), where `eps` is the
error of the noise estimate. Substituting into the estimator:

```
r_hat = (OFF - n_off*T) / (ON - n_on*T)
      = (S_off - eps_off) / (S_on - eps_on)

r_hat / r = (1 - eps_off/S_off) / (1 - eps_on/S_on)
          ~ 1 - eps_off/S_off + eps_on/S_on        (valid only while eps << S)
```

The noise itself cancels exactly; only the error of its estimate remains, and it is subtracted
from the signal counts.

If both polarities' estimates are off by the same fraction `f` of their noise
(`eps_on = f * N_on`, `eps_off = f * N_off`), the first-order error is

```
r_hat / r - 1 ~ f * (N_on/S_on - N_off/S_off) = f * (N_on/S_on) * (1 - rho/r),    rho = N_off/N_on
```

- The error depends on the difference between the two polarities' noise-to-signal ratios, so
  the two terms partly cancel.
- The cancellation is complete, and exact rather than first-order, when the noise has the same
  OFF/ON balance as the signal (`rho = r`): then
  `r_hat = r * (S_on - f*N_on) / (S_on - f*N_on) = r` for any `f`. Equal noise in both
  polarities (`rho = 1`) cancels only if the signal is also balanced (`r = 1`).
- On `scene_b3` the static noise was OFF-heavy (`rho` about 1.1–1.3, E4 in
  [exp_bias_and_sensor.md](exp_bias_and_sensor.md)) while the median `r` of usable configurations ranged from
  about 0.85 to 1.5, so `(1 - rho/r)` ranges from about -0.5 to +0.3: the cancellation reduces
  the error by at least about 2 times, and by much more where `rho` and `r` happen to be close,
  but does not remove it in general.
- The error still scales with `N_on / S_on`, so the same `f` gives a negligible error where
  signal dominates and a large one where noise dominates. As `f * N_on` approaches `S_on`, the
  denominator approaches zero and `r_hat` becomes very large, negative, or undefined.
  `estimate_threshold_ratio()` returns `NaN` whenever the corrected ON count is not positive, and
  that sample is dropped; a negative ratio from a negative corrected OFF count is kept (see
  `estimate_threshold_ratio()` above). (It does so even in the exact-cancellation case, where numerator and
  denominator would both be negative with the correct ratio.)

Whether `eps` is proportional to `N` depends on the source of the error:

| Source | How `eps` scales | Notes |
|---|---|---|
| Intensity mismatch at the end angle (see below) | `eps = f * N`, proportional | Under the `k * I^beta` model, `f = I(theta_end)^beta / <I^beta> - 1`, set by `D`, `phi`, `beta` and the geometry. `f` is the same across configurations only if `beta` is. |
| Any intensity-independent difference between the two recordings | Additive, not proportional to `N` | For example, the static recording is made on a freshly reopened device. |
| Poisson counting error of the static recording | `sqrt(N)`, so `eps / N` falls as noise rises | About 2–3% per patch here (next paragraph). |

The same `f` for ON and OFF is roughly supported by E4 in [exp_bias_and_sensor.md](exp_bias_and_sensor.md), where
the static/rotation rate ratio was nearly the same for ON and OFF. That is two sets in three
configurations, so it is suggestive only.

The static recording is 5 s, of which 4 s are used. At the 4–9 ON events per pixel per second
observed in E4, a patch of 64 pixels collects roughly 1000–2300 static events, a Poisson error of
2–3% on the noise rate; quieter configurations have fewer events and a larger relative error. A systematic error of the size described in **Intensity at the end angle** below
is larger than that.

### The screening argument

The reasoning behind using a static recording as the noise reference:

> Stop the stage, record at matched illumination and biases, count ON and OFF events per unit
> time. Known limitation: stopping the stage freezes each pixel at whatever intensity it was at,
> and DVS noise is intensity-dependent, so this measures the noise rate at that intensity, not
> the intensity-weighted average over a sweep. For screening this is tolerable, because the
> estimate feeds only into `r`, and an error there produces a shape distortion that is similar
> across configurations and largely cancels when ranking.

Where it holds:
- The static recording is taken at the same end angle in every configuration (same start angle
  and period count), so each patch's intensity mismatch is the same geometric factor in every
  configuration.
- `Q` divides each patch by its own coherent mean. An error in `r` that is the same for every
  rotation of a patch distorts all of that patch's waveforms in the same way and largely cancels
  in `Q`.

Where it does not:
- The error in `r` scales with `N_on / S_on` times `(1 - rho/r)` (see above). Both factors can
  differ between configurations, and `N_on / S_on` is exactly what separates good from noisy
  configurations, so the error is not similar across configurations. It is small in configurations with
  a strong signal and large in noisy ones.
- In noise-dominated configurations samples become `NaN` and are dropped, so `Q` rests on fewer,
  and possibly selected, samples (`n_valid` in the csv).
- SNR is more sensitive than `Q`: the waveform distortion from a wrong `r` adds power at the
  harmonics that `noise_floor()` uses, which raises the estimated floor.
- The configurations most affected are those near the boundary between usable and
  noise-dominated, which is where a ranking is most sensitive.

E7 in [exp_bias_and_sensor.md](exp_bias_and_sensor.md) tested this on `scene_b3`: the best configurations were
the same under every estimate of `r`, while the middle and lower ranks, and which configurations
had enough valid samples, depended on it. `raw_threshold_ratios()` and the `_raw_r` csv columns
report the metrics with the uncorrected ratio alongside the noise-corrected ones.

### The uncorrected ratio

`raw_threshold_ratios()` uses `r_raw = OFF / ON` over each period, including noise events.

- Noise that is uniform in phase adds the same count to every bin. In the running sum that is a
  linear ramp, and the closure detrend in `reconstruct_log_intensity()` removes a linear ramp
  exactly. So the noise events themselves never change the waveform's shape; `r` matters only for
  how the ON and OFF signal events are weighted against each other.
- `r_raw = (S_off + N_off) / (S_on + N_on)` lies between the signal's ratio `S_off / S_on` and the
  noise's ratio `N_off / N_on`. Its error is therefore bounded, and it cannot become negative or
  undefined unless a period has no ON events at all.
- The noise-corrected estimate is unbiased only if the noise estimate is exact, and becomes
  unstable as the signal approaches the noise (see above). The two estimates trade bias for
  stability; which gives the more meaningful `Q` has not been established.
- With `r_raw`, the closure residual is zero by construction, so `closure_residuals` carries no
  information for these columns.

### Intensity at the end angle

`sweep_bias_configs.py` records `static.raw` right after the rotation, with the stage stopped at
the rotation's end angle `theta_end`. Light with DoLP `D` and AoP `phi` behind a polarizer at
angle `theta` has intensity

```
I(theta) = (I_0 / 2) * (1 + D * cos 2(theta - phi))
```

During the rotation a pixel sees every angle; in the static recording it sees only `theta_end`,
where its intensity is between `(1 - D)` and `(1 + D)` times its average over a period.

Model the noise rate as `k * I^beta`, where `k` collects everything independent of intensity.
`beta = 1` is proportional, `beta = 0` is independent of intensity, and `beta < 0` means noise
falls as intensity rises. The sign and size of `beta` for the EVK4 at these biases are not known:
DVS noise has more than one mechanism, and they do not all depend on intensity in the same
direction.

If the rotation events are nearly all noise, the model predicts

```
static   = k * I(theta_end)^beta
rotation = k * < I(theta)^beta >                 < > = average over theta from 0 to 180 deg

static / rotation = (1 + D * cos 2(theta_end - phi - offset))^beta / < (1 + D * cos 2 theta)^beta >
```

- `k` and `I_0 / 2` cancel in the ratio.
- `offset` is the unknown constant between the GT's AoP frame and the stage's angle frame; the
  direction of rotation may also be reversed relative to the GT's convention.
- The denominator does not depend on `phi`, since averaging over a whole period removes the
  phase; it depends only on `D` and `beta`, and equals 1 for `beta = 1`.
- For small `D`, `log(static / rotation) ~ beta * D * cos 2(theta_end - phi - offset)`.
- A constant term `c` added to the log would absorb any intensity-independent difference between
  the two recordings, such as the static recording being made on a freshly reopened device.

The observation that motivated this hypothesis is E4 in [exp_bias_and_sensor.md](exp_bias_and_sensor.md): in
noise-dominated `scene_b3` configurations the static rate exceeded the rotation-time rate by up
to 21%. Two sets give two data points per configuration, which any monotonic dependence on
intensity can fit, so this is a hypothesis, not a result; P4 in the same file would test it.

What `scene_b3` can identify: the sensor sees only the monitor screen, where GT AoP spans only
about 145–165 degrees while `D` spans about 0.25–0.75. With `phi` nearly constant, a fit mostly
sees `c + (beta * cos Delta) * D`, with `Delta = 2(theta_end - phi - offset)`. It can show
whether the static/rotation ratio depends on `D`, and whether that dependence is consistent
across configurations, but not `beta` and `offset` separately. Separating them needs a scene with
a wide range of AoP, or a known `offset`.

---

## Open challenges

Remaining work and known obstacles of the bias analysis. Items are derived from the current code unless marked otherwise.

- **Weak patches dominate a normalized `Q`.** Because `pooled_relative_q()` divides each patch by
  its own coherent mean, a patch with little signal has a small, noise-dominated mean and so a
  large relative scatter, and the pooled value is driven by it. This matters most for a low-DoLP set, which is exactly
  where the signal is smallest. Each patch's own `Q` can be computed from the `c1` array in the
  npz files to see when one patch is responsible, but there is no policy for excluding it.
  Hot pixels, the most extreme case of one patch dominating, are masked (see
  `eval_bias_configs.py`).
- **Uncertainty of `Q`.** Each complex degree of freedom contributes two real ones, so `Q`
  carries about `1/sqrt(4*dof)` of relative uncertainty on itself, where `dof` is the sum over
  patches of `(valid measurements - 1)`. For 6 rotations that is 22% with one patch and 7.9% with
  8 patches. The second figure assumes patches and rotations are independent samples. That held
  on the recording in `data/orig_events/`, but has not been checked on any other recording (P1 in
  [exp_bias_and_sensor.md](exp_bias_and_sensor.md)).
- **Undefined threshold ratios.** `estimate_threshold_ratio()` returns `NaN` when a patch's
  noise-corrected ON count is non-positive, which drops that (patch, rotation) sample from every
  metric. Patches that are dark, low-contrast, or recorded under a noisy bias configuration can
  lose enough samples to make `Q` unreliable. `analyze_patch_set()` reports `n_valid` and
  `skipped` so this is visible, but there is no policy for what to do about it. On `scene_b3`
  this affects mainly the `low_dolp` set and the noisiest configurations. Why noise-dominated
  configurations produce `NaN` is derived in **Threshold ratio and the static noise reference**.
- **Noise reference at a single polarizer angle.** The static recording is taken at the
  rotation's end angle, so each patch's noise rate is measured at one intensity rather than the
  average over a period. If noise depends on intensity, this biases the noise estimate by a
  factor that depends on each patch's DoLP and AoP. See **Intensity at the end angle**; untested.
- **Harmonics at very high DoLP.** The log-intensity behind a rotating polarizer is
  `log(1 + D * cos(x))`, which is not a pure sinusoid. Its harmonics have amplitude
  `2 * beta**n / n` with `beta = (1 - sqrt(1 - D**2)) / D`, so at high DoLP some of them rise
  above the noise floor that `noise_floor()` estimates. The median absorbs this: in a noise-free
  simulation, harmonics cap `SNR_single` at about 3000 for DoLP 0.999 and at more than 10^11 for
  DoLP 0.99. This only matters for DoLP very close to 1.
- **Recordings.** The `scene_b3` sweep (`I:\events2pol_data\orig_events\scene_b3`, external HDD,
  42 configurations, 5 periods each, `.raw`) uses the current layout; its ground truth is
  `I:\events2pol_data\gt_raw\scene_b3.h5`. The scene is an LCD monitor with its polarizing film
  removed, so GT intensity is nearly uniform and registration uses DoLP. Its evaluation with
  hot-pixel masking is written to `data/bias_eval/scene_b3_masked/`. The recording under
  `data/orig_events/` is named `*_events.raw` and has no static recording, so
  `find_scene_files()` rejects it.
