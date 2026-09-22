# `src` Directory Overview

Purpose and functionality of every file under `src/`. Describes the code as it currently exists.

Status values:
- **Complete** — runs and serves its stated purpose.
- **WIP** — incomplete or non-functional.

Background on the methods referenced here is in [further_reading.md](further_reading.md).

---

## Recording (hardware-facing)

These require the Metavision SDK, an EVK4 camera, and a Thorlabs BSC203 controller driving an
HDR50 rotation stage (via `bsl_universal`).

### `events2pol/record_sweep.py` — WIP
Records one event sweep for a single bias configuration.

- Applies biases from a `.bias` file and/or individual `--bias-*` arguments before recording.
- Runs the recording, the stage rotation, and a stage-status poller on separate threads.
  `monitor_motion()` timestamps when physical rotation starts and stops.
- Collects `(host_time, last_event_timestamp)` samples during the recording so host wall-clock
  time can be mapped onto the camera's timestamp domain.
- `trim_raw_recording()` writes a second `.raw` file containing only the events between the
  motion start and stop timestamps.
- `plot_event_rate()` produces an event-rate-over-time plot for the recording.

The module docstring is a `[Desc. here]` placeholder.

`main()` derives the trim window from the median host-to-event offset over `ts_samples`, which is
in the live decoder's clock, and `trim_raw_recording()` reads the file with
`do_time_shifting=False`, which is the fresh decoder's clock. The two differ by a whole number of
EVT3 timestamp wraps (see **EVK4 Notes**), so any recording where the device streamed for more
than one wrap period before logging began will seek past the end of the file and trim nothing.
`main()` keeps the untrimmed file when the trim returns no events, so the capture itself is not
lost. The same correction that `eval_bias_configs.convert_positions()` applies would fix this.

### `events2pol/sweep_bias_configs.py` — Complete
Records a grid of bias configurations in one run.

- Builds the configuration grid as the cross product of `bias_diff_off`, `bias_diff_on`,
  `bias_fo`, and `bias_hpf` ranges.
- Writes one subdirectory per configuration, named
  `{scene}_off_{v}_on_{v}_fo_{v}_hpf_{v}`, under `--output-dir`. One directory per
  configuration is what `eval_bias_configs.find_scene_files()` requires, since it expects exactly
  one file per suffix in the directory it is given.
- Inside each directory the five files are named by role alone: `rotation.raw` (the rotation
  recording, covering `num_periods` 180-degree periods), `static.raw` (an 8-second recording with
  the stage stationary, used as a noise reference), `positions.npy` (host time, raw stepper
  position), `ts_samples.npy` (host time, event timestamp), and `other_data.csv` (start angle,
  number of periods, and the four bias values).
- The bias values appear both in the directory name and in the csv, so a configuration can be
  identified without parsing a path.
- Each configuration's recording and saving is wrapped so that a failure skips only that
  configuration. `KeyboardInterrupt` is re-raised, so Ctrl-C ends the whole sweep.
- Progress is printed as `[n/total]` per configuration.

**Pause and resume.** `wait_while_paused()` blocks while a file named `PAUSE` exists in
`--output-dir`; creating it pauses the sweep and deleting it resumes. A file is used rather than a
keypress because the sweep spends nearly all its time inside Metavision's window loop, whose key
handler only runs during a recording, and because a file works with no interactive terminal
attached. A pause takes effect at the next configuration boundary, never inside a configuration,
since a rotation recording has to cover its periods continuously while the stage turns. The stage
is repositioned to the start angle at the beginning of every recording, so where it was left
standing while paused does not matter.

`--resume` skips configurations that already completed, for continuing a sweep that was
interrupted. Completion is judged by `config_is_complete()`, which tests only for `other_data.csv`;
that file is written last, so it cannot exist unless every preceding step finished. Without
`--resume`, an existing configuration is recorded again. In either case, once a configuration is
going to be recorded, `clear_stale_outputs()` deletes any files an earlier interrupted attempt
left in its directory, since `log_raw_data()` is not guaranteed to truncate an existing path and a
leftover `positions.npy` or `.raw.tmp_index` would otherwise be read as part of the new recording.
Only the filenames this script writes are removed.

`--name` is required. Pressing Q or Escape ends only the recording in progress; the sweep
continues to the next configuration.

**One device per recording (load-bearing, macOS).** `open_biased_device()` opens a fresh HAL
device (`initiate_device("")`) for every recording rather than sharing one device across the
sweep. `EventsIterator.from_device()` may only be constructed once per device for the life of the
process — a second call on an already-used device segfaults natively inside metavision_hal's live
decode path (reproduced and confirmed via the macOS crash report's backtrace: a dangling/null
pointer left behind by the first iterator's torn-down state; `far: 0x8`). Biases do not survive a
device close/reopen — confirmed to reset to the factory default of 0 — so `open_biased_device()`
re-applies them immediately after opening, rather than once per configuration as earlier versions
of this script did.

### `events2pol/temp_record.py` — Complete
Single manual recording with bias arguments and a duration argument. Also captures the
Metavision HAL bias register trace (factory default, current value, difference, valid offset
range) to a log file and prints it.

### `events2pol/utils/calib.py` — Complete
Module-level script with no functions. Moves the stage to a hardcoded angle, converts the raw
stepper position to degrees, and prints it. Used to determine the linear polarizer's zero angle
in the stage's frame.

---

## Event file conversion

### `events2pol/raw_to_cropped_events.py` — Complete
Converts trimmed `.raw` recordings to center-cropped `.hdf5` files.

- Reads `.raw` through `EventsIterator` in `delta_t`-sized slices to bound memory.
- Center-crops `(x, y)` to `TARGET_HW = (480, 640)` and rebases timestamps to start at 0.
- Writes the flat V2E schema: a single `events` dataset of shape `(N, 4)` `uint32` with columns
  `[t_us, x, y, p]`, gzip-compressed. Output basenames match the inputs.

This is the only file in the pipeline that reads `.raw` outside of the recording scripts.

### `events2pol/raw_to_hdf5_sweep.py` — Complete
Converts a bias sweep's `rotation.raw`/`static.raw` recordings (one pair per configuration
subdirectory, as written by `sweep_bias_configs.py`) to full-sensor, flat V2E-schema `.hdf5`
files — `eval_bias_configs.py`'s input format. The `raw_to_cropped_events.py`/`register.py`
relationship, but for the bias-sweep pipeline instead of training data.

- No spatial crop and no timestamp rebasing, unlike `raw_to_cropped_events.py`:
  `eval_bias_configs.py`'s patch coordinates are full-sensor, and `convert_positions()`'s EVT3
  wrap-count recovery depends on the recorded, unshifted timestamp domain (`do_time_shifting=
  False`), the same one the live recording used. Shares no code with `raw_to_cropped_events.py`
  or `register.py`.
- `raw_to_full_hdf5()` reads via `EventsIterator` in `delta_t`-sized slices (default 1s) and
  writes each slice straight into a resizable, gzip-compressed hdf5 dataset (chunked at
  `HDF5_CHUNK_ROWS` = ~1M rows), rather than accumulating slices into Python lists and
  concatenating at the end. An earlier accumulate-then-concatenate version — the same pattern
  `eval_bias_configs.py`'s own `.raw` reader still uses, safe there because its input is already
  cropped — held several full-size copies of a full-sensor recording in memory at once; on a
  ~1.5 billion event recording that exceeded 32 GB and was killed by the OS. Writing incrementally
  bounds peak memory to one slice regardless of total recording size.
- Recursively finds every `rotation.raw`/`static.raw` under `--input-dir` (a whole sweep directory
  or a single configuration subdirectory) and converts each independently: one bad recording, via
  `main()`'s per-file `try`/`except`, costs only itself.
- `--overwrite` (off by default) lets a `.hdf5` that already exists next to its source `.raw` be
  re-converted; otherwise it's skipped, so an interrupted run over a large sweep can be restarted
  without redoing completed conversions.
- `--delete-raw` removes the source `.raw` (and its `.raw.tmp_index`, if present) once
  `verify_hdf5()` confirms the output's event count matches what was written — to reclaim the disk
  a bias sweep's full-resolution recordings use. Off by default.
- Because conversion is per-file rather than per-configuration, a sweep can end up with some
  configurations fully converted, some fully `.raw`, and some mixed (e.g. `rotation.hdf5` next to
  `static.raw`) at any point mid-run. `eval_bias_configs.py`'s `find_scene_files()`/`load_events()`
  handle exactly this: `.hdf5` or `.raw` is decided per file, not per scene or per sweep.

---

## Ground-truth handling and registration

### `events2pol/register.py` — Complete
Registers FLIR polarization ground truth to the event data's field of view.

- `compute_event_heatmap()` accumulates a 2-D event-count histogram over `(y, x)`, ignoring
  polarity.
- `load_and_average_gt()` averages the FLIR frames and demosaics them into DoLP, AoP, and total
  intensity.
- Searches three parameters (crop height/scale, and the crop box's x/y center within the FLIR
  frame) by coarse grid search followed by a local continuous optimizer, maximizing mutual
  information between the GT intensity crop and the median-filtered event heatmap. Both images
  are `log1p`-compressed and max-normalized before scoring.
- Multiple bias variants of the same scene are registered independently, then reconciled to one
  per-scene registration by taking the median of each parameter.
- Outputs per scene: `{scene}.npy` (shape `(2, H, W)` `float32`, channel 0 DoLP, channel 1 AoP),
  `{scene}.png` visualization, and `registration_report.csv`. With `--plot_comparison`, also
  writes per-variant comparison images.

Has no Metavision SDK or torch dependency; reads event files with plain `h5py`.

### `events2pol/utils/FLIR_utils.py` — Complete
Functions for reading FLIR polarization captures.

- `load_linear_stokes()` reads a frame from an `.h5` file, demosaics the polarization filter
  array into the 0/45/90/135-degree components, and returns the linear Stokes parameters
  `(s0, s1, s2)`.
- `dolp_from_stokes()` returns DoLP clipped to `[0, 1]`.
- `aop_from_stokes()` returns AoP in degrees over `[0, 180)`.

### `events2pol/utils/read_aop.py` — Complete
Module-level script with no functions. Computes AoP for one hardcoded FLIR capture, prints the
mean AoP over a hardcoded ROI using double-angle averaging, saves the AoP array as `.npy`, and
plots it with the ROI marked.

### `events2pol/temp_find_lowest_dolp_region.py` — Complete
Sweeps an 8x8 window across the DoLP image of a hardcoded FLIR capture and prints the
coordinates of the window with the lowest mean DoLP. Used to select low-DoLP reference patches.

---

## Model, training, inference, evaluation

### `events2pol/events2pol_unet/model/model.py` — Complete
UNet architectures. Input shape `(1, num_bins, H, W)`; output has 3 channels, interpreted
downstream as DoLP, `sin(2*AoP)`, and `cos(2*AoP)`.

- `EncoderBlock` / `DecoderBlock`: two 3x3 convolutions, with max-pooling and transposed-
  convolution upsampling respectively.
- `EncoderBlockRes` / `DecoderBlockRes`: same, plus a 1x1 residual connection and optional
  `GroupNorm`.
- `UNet_v1`: four residual encoder stages (96/192/384/768 channels), 1536-channel bottleneck.
- `UNet_v2`: three residual encoder stages (64/128/256 channels), 512-channel bottleneck.

### `events2pol/train_polarization_new.py` — Complete
Trains `UNet_v2`.

- `PolarizationEventDataset` reads cropped V2E-schema `.hdf5` files, converts events to voxel
  grids with `events_to_voxel_torch`, and pairs each file with its scene's GT `.npy`. Files
  named `scene_{number}_{extra}_trimmed.hdf5` map to the GT file `scene_{number}`, so bias
  variants of a scene share one GT file while remaining separate training examples.
- `plot_grad_flow()` writes per-layer average-gradient plots during training.

### `events2pol/eval.py` — Complete
Evaluates a checkpoint against the test set. Reports RMSE, SSIM, and PSNR for DoLP and MAE for
AoP, and writes prediction-versus-ground-truth visualizations including difference images. AoP
is recovered as `0.5 * atan2(sin, cos)` for both prediction and GT, giving mod-pi symmetric
angular error.

### `events2pol/infer_and_visualize.py` — Complete
Runs a checkpoint on a single cropped V2E-schema `.hdf5` file and writes a DoLP/AoP
visualization. No GT comparison. Reuses `register.py`'s event reading and visualization
functions.

### `events2pol/utils/train_vs_val_loss.py` — Complete
Module-level script with no functions. Reads `avg_loss` and `avg_val_loss` from every checkpoint
in a hardcoded directory and plots both against epoch number.

### `events2pol/events2pol_unet/events_contrast_maximization/` — Complete
Vendored third-party contrast-maximization code (Stoffregen et al.).

- `utils/event_utils.py`: event-array helpers. `events_to_voxel_torch()` is the function the
  training and inference scripts use; the rest (voxel variants, timestamp images, flow warping,
  HDF5 readers, hot-pixel masking) is unused by this project.
- `utils/objectives.py`, `utils/warps.py`, `utils/events_cmax.py`: contrast-maximization
  objective functions, warp models, and optimization drivers. Not used by this project.

---

## Bias configuration analysis

### `events2pol/eval_bias_configs.py` — WIP
Evaluates bias sweep recordings and reports per-configuration metrics.

Reads each scene's rotation/static recordings from either format: `.hdf5` (as written by
`raw_to_hdf5_sweep.py`) or the original `.raw` (as written directly by `sweep_bias_configs.py`).
Format is resolved per file, not per scene or per sweep, so a sweep `raw_to_hdf5_sweep.py` is
still converting — even one configuration whose rotation file is `.hdf5` and static file is still
`.raw` — evaluates correctly as-is. The Metavision SDK is only imported when a `.raw` file is
actually encountered, so a scene whose files are both already `.hdf5` needs no SDK installed.

Analysis approach: each rotation event is assigned an LP angle by interpolating its timestamp
against the logged position series, and those angles are histogrammed per 180-degree period.
Events outside the angle range of interest are excluded by the histogram range, so the
recording's deliberate over-range at both ends is discarded without trimming the position
series.

Before analysis, both recordings are gated on event rate: if any `delta_t`-sized slice exceeds
`MAX_EVENT_RATE` (100 million events per second), the recording is treated as unusable and its
bias configuration is skipped. For a `.raw` file the check runs while the file is streamed, so a
recording that fails is rejected before its events are held in memory; a `.hdf5` file has no
comparable partial-read path (h5py would have to decompress a whole gzip chunk regardless), so
`load_hdf5_events()` reads the full array first and applies the same per-slice gate, over the same
absolute-`delta_t`-aligned windows, afterward.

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

Input loading, per-patch analysis, and the per-set metrics are complete. `main()` evaluates one
scene directory and prints, for each set, the pooled metrics and one line per patch. Still
outstanding: the loop over every bias configuration directory, real patch sets, and csv output to
`--output-dir`.

- `EventRateExceeded`: exception carrying the measured rate and the offending file. Raised by
  `load_hdf5_events()` and `load_raw_events()`, and caught in `main()`, so the choice to skip or
  stop belongs to the caller rather than to the reader.
- `find_scene_files()`: locates the five per-recording files in a scene directory. `rotation` and
  `static` each match either a `.hdf5` or a `.raw` suffix; the other three roles match one suffix
  each. Raises if a role is missing, if a suffix matches more than one file, or if both a `.raw`
  and a `.hdf5` candidate are present for the same role (ambiguous — which one is current is not
  decidable from the directory alone).
- `load_scene_metadata()`: reads start angle and period count from the single-row csv.
- `convert_positions()`: converts logged host times to the camera's timestamp domain in
  microseconds using the median offset from `ts_samples`, converts raw stepper counts to
  degrees, unwraps the angle at a 360-degree period, and removes duplicate angles.

  `ts_samples` timestamps come from the live decoder, which counts EVT3's 24-bit timestamp wraps
  from the moment the device starts streaming. A recording file holds the encoded bytes only from
  the point logging began, so a decoder reading it back starts that count at zero and reports
  every event a whole number of `2**24` microsecond periods earlier. That count is not stored in
  the file, so it is recovered from the rotation recording's first and last timestamps, which the
  function takes as an argument, and subtracted from the converted position times. The two
  recovered counts must agree or the function raises.
- `load_hdf5_events()`: reads a flat V2E-schema `.hdf5` file (as written by
  `raw_to_hdf5_sweep.py`) into a structured array with fields `t`, `x`, `y`, `p` — the same fields
  `load_raw_events()` produces, so every downstream function needs no change based on format.
- `load_raw_events()`: reads a `.raw` file, via `EventsIterator` with `do_time_shifting=False`,
  into one concatenated Metavision structured array with fields `t`, `x`, `y`, `p`. Imports the
  Metavision SDK locally rather than at module level, so it's only required when a `.raw` file is
  actually hit.
- `load_events()`: dispatches to `load_hdf5_events()` or `load_raw_events()` based on the given
  path's extension. What lets `evaluate_scene()` stay agnostic to which format a given
  configuration — or even a given file within one configuration — happens to be in.
- `split_on_off()`: splits an event array by polarity.
- `patch_mask()`: boolean mask selecting events inside a square patch.
- `noise_rates()`: per-pixel ON and OFF noise rates from the static recording.
- `estimate_threshold_ratio()`: subtracts noise-rate-scaled counts from ON and OFF totals and
  divides, estimating the contrast threshold ratio. Returns `NaN` when the noise-corrected ON
  count is non-positive.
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
  per-period histograms, their sum across periods, per-period threshold ratios, and noise rates.
- `evaluate_scene()`: one bias configuration end to end. Takes a dict of named patch sets and
  returns, for each set name, one metrics dict per patch.
- `phase_angle_deg()`: `-angle(c1) / 2` in degrees over `[0, 180)`, the angle of a waveform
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

### `events2pol/temp_bias_sweep_sanity_check.py` — Complete
Plots event rate and stage angular velocity for one bias sweep recording, to check for red
flags before further analysis. Takes one configuration directory, from which it reads
`rotation.raw` and `positions.npy`; it does not need the other three files.
Converts stepper positions to degrees, unwraps, removes duplicate
angles, smooths with a Gaussian filter whose width is specified in time and converted to samples
using the recording's median sample spacing, then differentiates with a centered finite
difference. Samples with zero time delta are returned as `NaN`.

### `events2pol/temp_bias_diagnostics.py` — Complete
Compares a set of cropped V2E-schema `.hdf5` files (one per condition, such as one per bias
value). Reports per file and per polarity:
- total event count, duration, and rate in events per second;
- coefficient of variation of the rate across time bins, as a flatness measure;
- spatial concentration statistics identifying pixels firing near a rate ceiling.

Outputs a table to stdout, optionally a CSV, and optionally a rate-over-time comparison plot.

### `events2pol/temp_heatmap.py` — Complete
Reads every `.hdf5` file in a directory, computes a median-filtered event-count heatmap for
each using `register.py`'s functions, and writes them side by side as one image.

---

## Package files

`events2pol/__init__.py`, `events2pol/utils/__init__.py`,
`events2pol/events2pol_unet/__init__.py`, `events2pol/events2pol_unet/model/__init__.py`,
`events2pol/events2pol_unet/events_contrast_maximization/__init__.py`, and
`events2pol/events2pol_unet/events_contrast_maximization/utils/__init__.py` are all empty. They
exist to make the directories importable packages.

---

## What's left

Remaining work and known obstacles. Items are derived from the current code unless marked
otherwise.

### `eval_bias_configs.py`

- **Bias configuration loop.** `main()` evaluates the single directory given by `--input`. The
  loop over every configuration directory is marked by a `TODO`; the `EventRateExceeded` handler
  is already written to `return` where it should `continue`. `sweep_bias_configs.py` writes one
  directory per configuration under a common parent, so the loop is over the subdirectories of
  `--input`, and each configuration's bias values come from its `other_data.csv` rather than from
  parsing the directory name.
- **Real patch sets.** `patch_sets` in `main()` holds one placeholder set, `'high_dolp':
  [(0, 0)]`. Real sets, including at least one low-DoLP set, need to be chosen from the
  registered ground truth. `temp_find_lowest_dolp_region.py` finds single low-DoLP windows; there
  is no tool yet for finding several windows that share one polarization state.
  Registered ground truth is in the 480x640 center crop, whose origin is at `(x=320, y=120)` on
  the 1280x720 sensor, while `eval_bias_configs.py` reads full-sensor recordings. Coordinates
  taken from ground truth must be offset by that amount.
- **Result output.** `--output-dir` is created but never written to. Results are printed only.

### `record_sweep.py`

- **Trim window wrap correction.** See the file's entry above.

### Open challenges

- **Weak patches dominate a normalized `Q`.** Because `pooled_relative_q()` divides each patch by
  its own coherent mean, a patch with little signal has a small, noise-dominated mean and so a
  large relative scatter, and the pooled value is driven by it. Raw pooling had the same problem
  once, at the level of the whole set. This matters most for a low-DoLP set, which is exactly
  where the signal is smallest. The per-patch `Q` column in `main()`'s output shows when one
  patch is responsible, but there is no policy for excluding it.
- **Uncertainty of `Q`.** Each complex degree of freedom contributes two real ones, so `Q`
  carries about `1/sqrt(4*dof)` of relative uncertainty on itself, where `dof` is the sum over
  patches of `(valid measurements - 1)`. For 6 rotations that is 22% with one patch and 7.9% with
  8 patches. The second figure assumes patches and rotations are independent samples. That held
  on the recording in `data/orig_events/` (see **Experiments to run**), but has not been checked
  on any other recording.
- **Undefined threshold ratios.** `estimate_threshold_ratio()` returns `NaN` when a patch's
  noise-corrected ON count is non-positive, which drops that (patch, rotation) sample from every
  metric. Patches that are dark, low-contrast, or recorded under a noisy bias configuration can
  lose enough samples to make `Q` unreliable. `analyze_patch_set()` reports `n_valid` and
  `skipped` so this is visible, but there is no policy for what to do about it.
- **Harmonics at very high DoLP.** The log-intensity behind a rotating polarizer is
  `log(1 + D * cos(x))`, which is not a pure sinusoid. Its harmonics have amplitude
  `2 * beta**n / n` with `beta = (1 - sqrt(1 - D**2)) / D`, so at high DoLP some of them rise
  above the noise floor that `noise_floor()` estimates. The median absorbs this: in a noise-free
  simulation, harmonics cap `SNR_single` at about 3000 for DoLP 0.999 and at more than 10^11 for
  DoLP 0.99. This only matters for DoLP very close to 1.
- **Existing recordings predate the current layout.** The recording under `data/orig_events/` is
  named `*_events.raw` and has no static recording, so `find_scene_files()` rejects it. Without a
  static recording there are no noise rates and therefore no threshold ratios. The bias sweep
  needs to be re-recorded with the current `sweep_bias_configs.py` before the evaluation can run
  end to end.
- **Stage speed, and the cost of a sweep.** The rotation stage runs below 50 degrees per second,
  so one 180-degree period takes roughly 9 seconds (measured: 8.8 to 8.9 seconds per period).
  This is accepted for the proof of concept, but it sets the cost of a full sweep. At
  `num_periods = 6` each configuration spends about 54 s rotating (1100 degrees, including the
  20 degrees of padding `record_angle_sweep()` adds), about another 54 s returning to the start
  angle, and 8 s on the static recording, so the 81-configuration grid takes roughly 2.6 hours.
  The return leg assumes `set_angle(precision=True)` is a direct move; if it forces a home-to-
  switch cycle first, add that. Disk is roughly 198 GB for the same grid, scaled from the 3.25 GB
  8-period recording in `data/orig_events/` — which is the grid's quietest corner, so the more
  sensitive configurations will run above that.

### Experiments to run

Planned once a full bias sweep has been recorded. Ground truth for the same scene comes from the
Sony polarization camera (FLIR capture).

1. **Record the bias sweep and ground truth.**
   - Run `sweep_bias_configs.py` so that every configuration has both a rotation recording and a
     static recording, then capture ground truth of the same scene. The run takes hours (see
     **Open challenges**); pause it with the `PAUSE` file and restart an interrupted one with
     `--resume`. A configuration that holds no `other_data.csv` did not finish.
   - Register the ground truth with `register.py`. It takes cropped `.hdf5` event files, so at
     least one configuration has to be converted with `raw_to_cropped_events.py` first.
   - When evaluating each configuration, check the wrap correction message printed by
     `convert_positions()`, and check the spread of the period durations for rotations whose
     stage rate differs from the rest.

2. **Choose patch sets from ground truth.** Select sets of same-size patches: at least one
   high-DoLP set and one low-DoLP set. A uniform DoLP within a set is what `Q` needs, since it
   pools relative scatter. A uniform AoP is not required by `Q`, but it is the basis on which a
   set is selected and it is what `patch_phase_deviation_deg` checks, so keep it uniform and use
   that column to confirm. Offset the coordinates from the crop frame to the sensor frame (see
   above).

3. **Re-run the patch/rotation independence test.** This tests whether scatter across patches
   and scatter across rotations are interchangeable, which is what pooling them into one `Q`
   assumes.
   - Method: compute `c1` for every (patch, rotation) pair, and divide each patch's values by
     that patch's own coherent mean, then subtract 1. The result is a dimensionless residual that
     is comparable between patches even when their AoP differs, and is the same quantity
     `pooled_relative_q()` sums. From it, compute:
     - the mean over patches of the scatter across rotations;
     - the mean over rotations of the scatter across patches;
     - the RMS of the residual averaged over patches for each rotation, divided by
       `RMS(all residuals) / sqrt(num_patches)`, which is the value expected if patches are
       independent;
     - the correlation of the residual series between every pair of patches.
   - Expected result if patches and rotations are independent: the two scatters are equal, the
     ratio is near 1, and the pairwise correlations are centered on 0. A ratio well above 1, or
     mostly positive correlations, means there is a per-rotation effect shared by all patches,
     such as a stage-rate change, which scatter across patches cannot detect.
   - Result on the recording in `data/orig_events/` (9 patches on a 3x3 grid, 8 rotations): the
     scatters were 0.0154 across rotations and 0.0152 across patches, the ratio was 0.86, and the
     36 pairwise correlations had a mean of -0.003 with 53% positive.
   - Run it on several configurations, including noisy ones, because a shared per-rotation
     effect may only appear under some bias settings.

4. **Calibrate the phase angle against ground truth.** Compare each patch's
   `phase_angle_deg()` with its ground-truth AoP, and fit the constant offset and the direction
   (whether the angle increases or decreases with AoP). `sweep_bias_configs.py` starts each
   period at 51.15 degrees, the same value as `LP_ANGLE_OFFSET`, which `convert_positions()`
   does not apply.

5. **Compare `|c1|` with ground-truth DoLP.** For a patch of `N` pixels over `B` bins,
   `|c1| = N * beta(D) * B / theta_OFF`, with `beta(D) = (1 - sqrt(1 - D**2)) / D` (this
   relation was checked numerically against the DFT of `log(1 + D * cos(x))`). `beta` is close to
   `D / 2` at low DoLP and approaches 1 as DoLP approaches 1. Plotting `|c1| / N` against
   `beta(D)` from ground truth should therefore give a line through the origin with slope
   `B / theta_OFF`, which would give an estimate of the OFF contrast threshold. Noise events and
   refractory losses are not included in this relation and may bend the line.

---

## EVK4 Notes

Non-obvious behaviour of the EVK4 and the Metavision SDK. Every item here was measured against
the recording in `data/orig_events/`, not taken from documentation.

### EVT3 timestamps wrap every 2^24 microseconds

EVT3 encodes event times in a 24-bit microsecond field, so the encoded value wraps every
`2**24 = 16_777_216` microseconds, or about 16.78 seconds. A decoder recovers absolute time by
counting those wraps as it goes.

**The wrap count is decoder state and is never written to the file.** A decoder opening a file
starts counting from zero, so it reports the true device time modulo `2**24`. This was confirmed
exactly: the recording's first event decodes as `14_677_480`, and its true device time of
`836_761_064` taken modulo `2**24` is `14_677_480`.

Consequences:

- Timestamps read back from a file cannot be compared against timestamps captured live unless the
  wrap count is restored. The two clocks differ by exactly `n * 2**24` microseconds, where `n` is
  the number of wraps that elapsed between the device starting to stream and `log_raw_data()`
  being called. For the recording in `data/orig_events/`, `n = 49`, or 822.08 seconds.
- Because the difference is always a whole multiple of `2**24`, `n` is recoverable by rounding,
  and any sub-wrap lag between the two reference instants rounds away. There is a margin of
  plus or minus 8.39 seconds before the rounding would pick the wrong wrap.
- Differences *within* a single file are unaffected. Only the absolute origin is lost, so
  durations, rates, and relative timing are correct without any correction.

### `do_time_shifting` does not resolve this

Both settings were measured on the same file:

| `do_time_shifting` | first event timestamp |
|---|---|
| `False` | `14_677_480` us — fresh-decode time, that is true device time modulo `2**24` |
| `True` | `9_704` us — the above minus the file's stored time-shift of `14_667_776` us |

`True` rebases the recording to start near zero; `False` keeps the wrapped absolute value.
Neither reproduces the live decoder's timestamps. `raw_to_cropped_events.py` uses `True` and
rebases to zero anyway, so it is unaffected. Everything that correlates events to host time uses
`False` and needs the wrap correction.

### Live and file timestamps come from different decoders

`EventsIterator.from_device()` decodes from the device and has been counting wraps since the
device started streaming. `device.get_i_events_stream().log_raw_data()` writes the encoded bytes
from the moment it is called. Both see the same events; only their wrap counters differ. This is
the origin of every issue above.

### Live iterator slices are aligned to absolute multiples of `delta_t`

Slice boundaries fall on absolute multiples of `delta_t`, not on offsets from when iteration
started. Every one of the 1449 `ts_samples` entries, each recording a slice's last event
timestamp, is congruent to `-1` modulo the default `delta_t` of 10000 microseconds.

A slice can also be empty, and the final slice of a file may be shorter than `delta_t`. Dividing
an event count by `delta_t` therefore understates the rate for that last slice, which is why
`eval_bias_configs.load_raw_events()`'s rate gate cannot produce a false positive.

### Event array layout

`EventsIterator` yields a structured array with fields `x` (`uint16`), `y` (`uint16`), `p`
(`int16`), and `t` (`int64`), with an itemsize of **16 bytes** including padding. Polarity is
`1` for ON and `0` for OFF.

The itemsize matters for memory: the 900 million event recording in `data/orig_events/` occupies
about 14 GB once held as one concatenated array. `eval_bias_configs.load_raw_events()` builds
exactly that (safe there because a sweep's rotation/static recordings are much smaller than a
full scene capture), which is why its rate gate checks each slice before appending rather than
after reading the whole file. `raw_to_hdf5_sweep.py`'s own `.raw` reader avoids this same
accumulate-then-concatenate pattern instead, because its input is a full-sensor recording an order
of magnitude larger — see its entry above.

Sensor geometry from `get_size()` is `(720, 1280)` as `(height, width)`. `raw_to_cropped_events.py`
center-crops this to `(480, 640)`.

### The SDK needs its own environment

The SDK is installed under `C:\Program Files\Prophesee` and is not importable from the base conda
environment: `import metavision_core` succeeds, but `metavision_core.event_io` fails on a missing
`metavision_sdk_base_paths_internal`. The `events2pol` conda environment
(`C:\Users\oddly\.conda\envs\events2pol`) imports it correctly. Scripts that do not need the SDK
(`register.py`, and the pure-analysis functions in `eval_bias_configs.py`) run anywhere.
