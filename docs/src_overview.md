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

### `events2pol/record_sweep.py` — WIP (not yet run on hardware)
Records events while the polarizer rotates through one 180-degree period, with one fixed bias
configuration.

- Biases are the module constant `BIASES`, -10/-10/-35/0 (OFF/ON/FO/HPF), the top-ranked
  configuration of E6 in [experiments.md](experiments.md). There are no bias arguments.
- The period starts at `utils.record_utils.START_ANGLE`. Recording, stage motion, and position
  logging are done by `utils.record_utils.record_angle_sweep()`, which pads the range by 10
  degrees on both sides, on a device from `utils.record_utils.open_biased_device()`.
- Output goes to `data/orig_events/<name>` (`ORIG_EVENTS_ROOT`, relative to the project root),
  with `--name` required. `ORIG_EVENTS_ROOT` and any missing parent directories are created
  automatically; the script raises `FileExistsError` if the `<name>` directory already exists,
  before the stage or camera is opened. A directory left by a failed recording has to be deleted
  by hand before the name can be reused.
- The directory holds `rotation.raw`, `positions.npy`, `ts_samples.npy`, and `other_data.csv`
  (`num_periods = 1`), written by `utils.record_utils.save_recording_data()`. This is a sweep
  configuration directory without `static.raw`, so `eval_bias_configs.py` cannot process it.
- `MAX_RECORD_DURATION` (30 s) is only a safety timeout; the recording stops when the stage stops.

### `events2pol/sweep_bias_configs.py` — Complete
Records a grid of bias configurations in one run.

- Builds the configuration grid as the cross product of `bias_diff_off`, `bias_diff_on`,
  `bias_fo`, and `bias_hpf` ranges.
- Writes one subdirectory per configuration, named
  `{scene}_off_{v}_on_{v}_fo_{v}_hpf_{v}`, under `--output-dir`. `eval_bias_configs.py` and
  `register_sweep.py` treat every subdirectory holding `other_data.csv` as one configuration.
- Inside each directory the five files are named by role alone: `rotation.raw` (the rotation
  recording, covering `num_periods` 180-degree periods), `static.raw` (a 5-second recording with
  the stage stationary at the rotation's end angle, used as a noise reference), `positions.npy` (host time, raw stepper
  position), `ts_samples.npy` (host time, event timestamp), and `other_data.csv` (start angle,
  number of periods, and the four bias values).
- The bias values appear both in the directory name and in the csv, so a configuration can be
  identified without parsing a path.
- The start angle, and the recording/saving machinery itself (`record_events()`,
  `record_angle_sweep()`, `open_biased_device()`, `save_recording_data()`), live in
  `utils/record_utils.py`, shared with `record_sweep.py`; this module only imports them. What
  stays here is sweep-specific: the configuration grid, the pause/resume mechanics, and the
  per-configuration directory bookkeeping below.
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

### `events2pol/utils/record_utils.py` — Complete
Recording machinery shared by `record_sweep.py` and `sweep_bias_configs.py`: event capture, stage
motion, position/timestamp logging, bias control, and saving the non-event recording outputs.

- `START_ANGLE` (51.15 degrees): the LP angle at the start of the first recorded period. Used by
  both callers.
- `record_angle_sweep()` runs one padded angle sweep: `angle_sweep()` drives the stage to the end
  angle on a background thread, `log_positions()` polls `stage.status['position']` on another,
  and `record_events()` runs on the calling thread (see below), all synchronized by two
  `threading.Event`s (`recording_started`, `stopped_moving`). Returns the logged positions and
  the `ts_samples` ((host_time, last_event_ts_us) pairs) `record_events()` filled in.
- `record_events()` opens an `MTWindow`/`PeriodicFrameGenerationAlgorithm` preview, logs raw data
  to `log_path`, and stops on a timeout, a window close, Q/Escape, or `stopped_moving` being set
  externally. **Must run on the real main thread on macOS** (load-bearing): `MTWindow` is a
  GLFW/Cocoa construct, and Cocoa GUI calls from a background thread hard-crash with `SIGTRAP`
  ("NSUpdateCycleInitialize() is called off the main thread"), not a catchable Python exception --
  callers invoke `record_events()` directly on the calling thread rather than via
  `threading.Thread`; only `angle_sweep()`/`log_positions()`/`monitor_motion()` (no GUI calls) run
  as background threads.
- `load_bias_file()` (parses a Prophesee `.bias` file via `I_LL_Biases`, reimplemented in Python
  since HAL's own `I_LL_Biases::load_from_file` isn't exposed through the Python bindings) and
  `print_bias_trace_summary()` (prints the HAL bias register trace log) -- moved here from the
  now-deleted `temp_record.py`. Library functions with no current caller; available for a future
  CLI flag.
- `set_biases()` applies any of the four bias values that aren't left `None`.
- `open_biased_device()` opens a fresh HAL device (`initiate_device("")`) and applies
  `set_biases()` to it. **One device per recording is load-bearing (macOS):**
  `EventsIterator.from_device()` may only be constructed once per device for the life of the
  process — a second call on an already-used device segfaults natively inside metavision_hal's
  live decode path (reproduced and confirmed via the macOS crash report's backtrace: a
  dangling/null pointer left behind by the first iterator's torn-down state; `far: 0x8`). Biases
  also do not survive a device close/reopen — confirmed to reset to the factory default of 0 — so
  `open_biased_device()` re-applies them immediately after opening.
- `save_recording_data()` writes `positions.npy`, `ts_samples.npy`, and then `other_data.csv`
  (given by the caller as a dict) into a configuration directory. `other_data.csv` being written
  last is what makes it usable as `sweep_bias_configs.py`'s completion marker.

### `events2pol/temp_record.py` — Removed
Deleted (duplicated `record_utils.py`'s recording machinery as a standalone CLI). Its two
functions not duplicated elsewhere -- `load_bias_file()` (parses a Prophesee `.bias` file via
`I_LL_Biases`) and `print_bias_trace_summary()` (prints the HAL bias register trace log) -- were
moved into `utils/record_utils.py` first, as library functions with no current caller.

### `events2pol/utils/calib.py` — Complete
Module-level script with no functions. Moves the stage to a hardcoded angle, converts the raw
stepper position to degrees, and prints it. Used to determine the linear polarizer's zero angle
in the stage's frame.

---

## Event file conversion

### `events2pol/raw_to_cropped_events.py` — Removed
Deleted. Fully superseded by the phase-cropping pipeline (`phase_crop_and_augment.py`'s
`phase-crop` subcommand), which produces phase-tagged crops directly from `.raw` instead of one
fixed, time-based center crop. `convert_scenes_04_to_11.sh` (its only caller) was deleted
alongside it.

### `events2pol/raw_to_hdf5_sweep.py` — Removed
Deleted (no remaining caller). Historical record of what it did: converted a bias sweep's
`rotation.raw`/`static.raw` recordings (one pair per configuration subdirectory, as written by
`sweep_bias_configs.py`) to full-sensor, flat V2E-schema `.hdf5` files. `eval_bias_configs.py`
reads `.raw` only, so these files were never an input to it.

- No spatial crop and no timestamp rebasing, unlike `raw_to_cropped_events.py`: the output keeps
  full-sensor coordinates and the recorded, unshifted timestamp domain (`do_time_shifting=
  False`), which `convert_positions()`'s EVT3 wrap-count recovery depends on. Shares no code with
  `raw_to_cropped_events.py` or `register.py`.
- `raw_to_full_hdf5()` reads via `EventsIterator` in `delta_t`-sized slices (default 1s) and
  writes each slice straight into a resizable, gzip-compressed hdf5 dataset (chunked at
  `HDF5_CHUNK_ROWS` = ~1M rows), rather than accumulating slices into Python lists and
  concatenating at the end. Accumulating would hold several full-size copies of a full-sensor
  recording in memory at once, which exceeds 32 GB on a ~1.5 billion event recording. Writing incrementally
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

---

## Ground-truth handling and registration

### `events2pol/register.py` — Complete
Function library (no standalone CLI/pipeline stage of its own anymore -- see below) for
registering FLIR polarization ground truth to an event-count heatmap's field of view. Consumed
directly by `check_registration.py`, `register_sweep.py`, `apply_shared_registration.py`, and
`phase_crop_and_augment.py`.

- `compute_event_heatmap()` accumulates a 2-D event-count histogram over `(y, x)`, ignoring
  polarity.
- `load_and_average_gt()` averages the FLIR frames and demosaics them into DoLP, AoP, and total
  intensity.
- Searches three parameters (crop height/scale, and the crop box's x/y center within the FLIR
  frame) by coarse grid search followed by a local continuous optimizer, maximizing mutual
  information (`utils/image_utils.mutual_information()`) between the GT reference crop and the
  **raw** event heatmap (denoising it before scoring was tried via a `denoise_heatmap` flag and
  found unnecessary -- that flag and its median-filter branch have been removed; scoring is always
  against the raw heatmap now). Both images are `log1p`-compressed and max-normalized before
  scoring.
- `register_crop()` takes optional `min_crop_h`, `max_crop_h` (search range in GT pixels) and
  `num_heights` (coarse-grid steps). Left at `None`, the range comes from `MIN_CROP_SCALE` and
  `MAX_CROP_SCALE`, which are tuned for `TARGET_HW`. `max_crop_h` is always clamped to the
  largest box that fits inside the GT frame. `save_comparison_plot()` takes a `reference_label`
  for its titles (default `"Intensity"`). Both are used by `register_sweep.py`.
- `register_crop()` also takes `num_positions` (default 16, the position-grid resolution per axis
  at each coarse-grid height -- previously hardcoded).
- `register_crop()` also takes `min_center_x`/`max_center_x`/`min_center_y`/`max_center_y` (all
  `None` by default, i.e. the full geometric range, same as before these existed) to narrow the
  center search below its default full-image range, and `powell_maxiter` (`None` by default, i.e.
  scipy's own default of `len(x0)*1000 = 3000`) to cap the Powell refinement stage's iterations
  (and 20x that in function evaluations). Narrowing the center range lets a fixed grid density
  resolve a known-good region more finely instead of wasting evaluations on ruled-out positions;
  capping Powell bounds its worst-case runtime, which matters because a coarse point sitting right
  at a tight center/scale bound can make uncapped Powell take far longer to decide it has
  converged than on a smooth objective (see E11 in experiments.md). When Powell's result scores
  higher than the coarse grid's, it's used regardless of whether scipy considers the run formally
  "successful" (i.e. fully converged) -- Powell tracks its best point throughout even when capped,
  so a capped/unconverged run still returns something better than discarding it back to the
  coarse-grid point.
- Multiple bias variants of the same scene are registered independently, then reconciled to one
  per-scene registration by taking the median of each parameter.
- `crop_and_resize()` and `mutual_information()`, this module's own generic image/MI primitives,
  now live in `utils/image_utils.py`, imported back here (and by every other consumer that needs
  them) by name.
- Its old `main()`/CLI and `group_scene_variants()` (which only existed to support it) have been
  removed: they expected input produced by the now-deleted `raw_to_cropped_events.py`, and nothing
  else called them. This file is now purely a function library.

Has no Metavision SDK or torch dependency; reads event files with plain `h5py`.

### `events2pol/register_sweep.py` — Complete
Registers one shared FLIR capture to every configuration of a bias sweep, and reduces the results
to a single GT-to-sensor mapping. Needs the Metavision SDK.

- The event heatmap for a configuration is the ON+OFF count image over the first 180-degree
  period of `rotation.raw`. `first_period_counts()` maps the logged positions into the file's
  timestamp domain with `convert_positions()`, taking the wrap count from the first event only,
  interpolates the period's time window, and stops reading once the window has passed.
- The heatmap is registered against GT **DoLP**, not intensity, with `register_crop()` at the
  full 720x1280 sensor size. The scale search range (`--min-scale`, `--max-scale`, in GT pixels
  per sensor pixel) is set by the caller.
- Configurations whose per-slice event rate in the window exceeds `MAX_EVENT_RATE` are left out
  of the median. `at_bound` flags a fitted scale within 1% of either search limit.
- Outputs: `registration_report.csv` (one row per configuration), `registration.json` (median
  `crop_height`, `center_x`, `center_y`, plus `scale`, `gx0`, `gy0` for the mapping
  `gx = gx0 + scale * (sx + 0.5)`, same for y, and the spread across configurations in sensor
  pixels), and with `--plot-comparison` one comparison image per configuration.
- `--configs` selects configuration directories by glob pattern.

Registration only succeeds where polarization signal stands out from noise in the heatmap; false
fits in noise-dominated configurations tend to land on the same few parameter values, and the
median over configurations is insensitive to them. The consistency check counts every included
configuration, so a false fit sets `consistent` to false even when the median is correct. The
`scene_b3` registration and its results are E1 in [experiments.md](experiments.md).

### `events2pol/select_patches.py` — Removed
Deleted. Historical record of what it did: an interactive matplotlib tool for choosing patch
origins in full-sensor coordinates, consumed by `eval_bias_configs.py` as a patch-sets JSON file.
An existing patch-sets file is still a valid input to `eval_bias_configs.py`; there is currently
no script to create a new one.

- Resamples GT DoLP and AoP onto the 1280x720 sensor grid with `apply_registration()`, using a
  `registration.json` from `register_sweep.py`. `apply_registration()` rounds the GT box to whole
  GT pixels, which can shift the layers by up to about 0.7 sensor pixels.
- Panels: full GT DoLP with the sensor's field of view outlined; DoLP and AoP in sensor
  coordinates; and, with `--config-dir`, that configuration's first-period heatmap. The three
  sensor-coordinate panels share axes.
- A left click (with zoom/pan off) places a grid of patches (`--grid`, default 6x6; `--gap`,
  default 8 px between patches; `--patch-size`, default 8) whose first origin is the pixel under
  the cursor. Clicking again moves it. Each placement prints the grid's patch mean DoLP range,
  mean within-patch DoLP std, and the patches' AoP deviation from the set's mean AoP
  (double-angle). A grid that would extend past the sensor is rejected.
- When the window is closed, the last grid placed is added to `--output` (default
  `patch_sets.json` next to the registration file) as a list of `[x, y]` origins, under the first
  unused key `set_1`, `set_2`, and so on. Existing keys are not changed. Closing without placing
  a grid writes nothing. One grid is saved per session.
- `--patches` takes a json file `{"set name": [[x, y], ...]}`, draws each set, and prints each
  patch's statistics plus, per set, the range of patch mean DoLP and the patches' AoP deviation
  from the set's mean AoP.

### `events2pol/utils/FLIR_utils.py` — Complete
Functions for reading FLIR polarization captures.

- `load_linear_stokes()` reads a frame from an `.h5` file, demosaics the polarization filter
  array into the 0/45/90/135-degree components, and returns the linear Stokes parameters
  `(s0, s1, s2)`.
- `dolp_from_stokes()` returns DoLP clipped to `[0, 1]`.
- `aop_from_stokes()` returns AoP in degrees over `[0, 180)`.

### `events2pol/utils/read_aop.py` — Complete
Module-level script with no functions. Computes AoP for one hardcoded FLIR capture, prints the
mean AoP over a square ROI using double-angle averaging, saves the AoP array as `.npy`, and plots
it with the ROI marked.

- The ROI is a square of side `roi_side` pixels (hardcoded, default 60). Its top-left origin is
  not hardcoded: a matplotlib window opens first, showing the AoP image, and the user picks the
  origin by clicking. Left-click places/moves a preview rectangle of side `roi_side` at the
  clicked point; right-click hides it (undo); pressing Enter (or middle-click) confirms the last
  left-click as the origin and closes the window. The final visualization (saved to
  `FLIR_images/`) draws the resulting ROI as a rectangle on the full AoP image.

### `events2pol/temp_find_lowest_dolp_region.py` — Removed
Deleted (one-off, no remaining use). Historical record: swept an 8x8 window across the DoLP image
of a hardcoded FLIR capture and printed the coordinates of the window with the lowest mean DoLP,
to select low-DoLP reference patches.

---

## Dataset quality checks (`indoor_50`)

Scripts written to assess a newly collected dataset before committing it to the training-data-prep
pipeline: an EVK4 and a FLIR polarization camera mounted 2-3 inches apart, imaging static indoor
scenes 6-7 ft away (the original 26 kept scenes) or 8-9 ft away (the 24 replacement scenes,
scene_I51-I74, shot farther out specifically to reduce parallax -- E11). Full investigation recorded
as E10/E11 in
[experiments.md](experiments.md); E11 concluded with `indoor_50` curated to its final layout:
```
data/indoor_50/
    indoor_50_events/, indoor_50_gt/              -- 50 kept scenes (scene_I<N>/, scene_I<N>.h5)
    indoor_50_events_unused/, indoor_50_gt_unused/ -- 24 scenes excluded for visible parallax
    registration/                                  -- scene_I<N>/ per scene, all 74 collected
```
`scene_I<N>/` holds raw, unconverted EVT3 recordings in `record_sweep.py`'s single-period layout
(`rotation.raw`, `positions.npy`, `ts_samples.npy`, `other_data.csv`), not yet in the flat V2E
`.hdf5` schema -- these scripts read `.raw` directly, so none of them perform or require a
`.raw`-to-`.hdf5` conversion. Scripts' CLI defaults point at this layout
(`data/indoor_50/indoor_50_events` etc.); `check_gt_duplicates.py`/`check_recording_health.py`
(both since removed -- see below) were last run to scratch locations, not the paths their
defaults now point at, so their default output dirs (`data/indoor_50/gt_duplicates`,
`data/indoor_50/recording_health`) never existed at those paths.

The training-data-prep pipeline these scenes feed into is documented in **Training data
preparation (`indoor_50`)** below.

**Settled registration recipe (E11):** GT **DoLP**, not intensity; explicit, narrow
`--min-scale`/`--max-scale`/`--min-center-x`/`--max-center-x`/
`--min-center-y`/`--max-center-y` bounds derived from a handful of visually-inspected reference
scenes (ideally including both clearly-good and clearly-bad examples); `--num-scales 8
--num-positions 20`; `--powell-maxiter 50`. This needs re-deriving (a broad, unrestricted search on
a few reference scenes, then a tight search on the rest) after any physical rig change -- the camera
mount was confirmed to have been physically reset once already between the two `indoor_50` batches.

### `events2pol/check_registration.py` — Complete
Registers each scene's own FLIR GT capture to its own raw EVT3 recording at full sensor resolution
(1280x720), independently per scene -- the opposite shape from `register_sweep.py` (one GT shared
across many bias configs of one scene, reduced via a cross-config median): here it's one scene, one
recording, one own GT, no variants. Reuses `register_sweep.py`'s `first_period_counts()` /
`heatmap_from_counts()` (first-period-only heatmap, correctly excluding the sweep's padding) and
`register.py`'s `load_and_average_gt()` / `register_crop()` / `save_comparison_plot()` directly;
`--min-scale`/`--max-scale` (GT px per sensor px) are required, same convention as
`register_sweep.py`, since `register.py`'s own default search range is tuned for its 480x640
training crop, not full sensor. Needs the Metavision SDK (`.venv-metavision` + OpenEB
`setup_env.sh`).

- `--reference-channel` (`intensity`, default, or `dolp`): which GT channel to register against.
  Intensity is `register.py`'s own documented default rationale (event-count structure correlates
  with intensity structure better than DoLP for ordinary scenes); DoLP is what `indoor_50`
  ultimately settled on, found to register noticeably better than intensity (E11). Scoring is
  always against the raw event heatmap now -- `register_crop()`'s former `denoise_heatmap` option
  (median-filtering the heatmap before scoring) was found unnecessary and has been removed, along
  with this script's `--denoise-heatmap`/`--no-denoise-heatmap` flags.
- `--num-positions`: position-grid density per axis in the coarse search (see `register.py`
  above). Raising it (along with `--num-scales`) fixed several scenes whose fit was landing
  exactly on the default 16x16 grid's own boundary rather than a real optimum -- but at a steep
  cost: dropping from the default (5 heights x 16 positions = 1,280 coarse evaluations/scene) to
  15x32 (15,360 evaluations/scene) took roughly 10x longer per scene, since each coarse evaluation
  resizes the full GT image and rescoring is the dominant per-scene cost, not reading the `.raw`
  file (confirmed by `apply_shared_registration.py` below, which skips the search entirely and
  runs in seconds per scene). `indoor_50` settled on 8x20 as a middle ground, paired with narrowed
  `--min-center-x`/etc. ranges so the same evaluation budget resolves a known-good region finely
  instead of searching the whole image.
- `--min-center-x`/`--max-center-x`/`--min-center-y`/`--max-center-y` (GT px; `register.py`): narrow
  the center search below its default full-image range. Unset (the default) searches the full
  range, same as before these existed.
- `--powell-maxiter` (`register.py`): caps Powell's refinement iterations/evaluations, bounding its
  worst-case runtime at some cost in precision -- a coarse point sitting right at a tight
  center/scale bound can otherwise make Powell's refinement pathologically slow (a broad,
  unrestricted search doesn't show this slowdown).
- Cross-scene consistency check: `--clean-range` names a scene-index range assumed to share one
  fixed mount configuration; its spread (reusing `register_sweep.py`'s `sensor_mapping()`/`np.ptp`
  formulas, aggregated across scenes rather than bias configs) calibrates the expected natural
  scatter, and `--tolerance-px` flags scenes/jumps that exceed it. In practice (E11) this undersold
  real cluster structure in the data and needed a human look at `cross_scene_params.png`; `indoor_50`
  was ultimately curated by direct visual review of every scene's `<scene>_comparison.png`
  (per-scene registration quality) rather than by this automated consistency check, which remains
  available but is not the deciding signal.
- Output: `registration_report.csv` (one row per scene), `<scene>_comparison.png` per scene (off
  via `--no-plot-comparison`), `cross_scene_params.png` (scale/center_x/center_y vs. scene index).

### `events2pol/apply_shared_registration.py` — Complete
Applies one fixed `(crop_height, center_x, center_y)` mapping -- typically a median computed from
several independently-registered scenes -- to every scene's own GT and event heatmap, with no
per-scene search at all, and saves a comparison plot for each. For visually checking whether scenes
can share one registration (justified when the mount doesn't change between them) rather than each
needing its own independent fit. Reuses the same functions `check_registration.py` does, minus
`register_crop()` itself. Needs the Metavision SDK. Used in E11 to test a dataset-wide and then a
two-group shared mapping for `indoor_50`; both were tried and abandoned in favor of per-scene
independent search with a tightly bounded range (see the settled recipe above) -- kept as a tool for
this kind of check, not because `indoor_50` ended up using a shared mapping.

### `events2pol/show_registration_images.py` — Removed
Deleted (one-off visual tool, no remaining use). Historical record: interactively displayed one
scene's full-size GT intensity and full-sensor event heatmap, one after the other (`plt.show()`,
real display required), so their pixel coordinates could be read off the matplotlib toolbar by
hovering -- for manually estimating the registration scale (GT px per sensor px) between two
corresponding features, to narrow `check_registration.py`'s search range before running it.

### `events2pol/check_gt_duplicates.py` — Removed
Deleted (no remaining use; the duplicate-GT-frame issue it was built to investigate has not
recurred). Historical record: checked each scene's FLIR GT capture for a frame-grab bug --
duplicate raw frames among the 25 captured per scene, duplicate/non-monotonic frame timestamps,
and clipped (saturated) frames.

- Duplicate detection: hashed each frame's bytes (cheap candidate match), then confirmed any hash
  match with `np.array_equal` (defensive against a hash collision). Verified against a deliberately
  planted duplicate before trusting a "zero found" result on the real data.
- Saturation check was self-referential (fraction of pixels sitting at a frame's own max value, a
  clipping signal regardless of the sensor's actual bit depth, which isn't documented anywhere in
  this repo) rather than a fixed absolute threshold -- informational only, no pass/fail cutoff.
- Zero Metavision SDK dependency, same as `register.py`'s own design -- plain h5py/numpy, ran in
  the system Python.
- Output: `gt_duplicate_report.csv`, one row per scene.

### `events2pol/check_recording_health.py` — Removed
Deleted (no remaining use). Historical record: a per-scene sanity check for the raw rotation
recordings -- did the stage sweep its intended angular range, and did the event rate stay sane
over the *whole* recording (not just the first-period window `check_registration.py`'s
registration uses)? Reused `temp_bias_sweep_sanity_check.py`'s `pos_to_vel()` and
stepper-count-to-angle constants directly, batched across scenes with plots saved to disk rather
than one interactive `plt.show()` run. That logic (positions -> deduped/unwrapped angle ->
Gaussian-smoothed -> finite-difference velocity) has since been consolidated into
`utils/motion_utils.load_and_smooth_positions()`, which has no current caller of its own but
preserves the capability.

- Flagged `rate_exceeded` (max event rate >= 1e8) and `range_short` (angular range covered fell
  short of `num_periods * 180` degrees, with slack for the sweep's padding).
- Output: `recording_health_report.csv`, one row per scene, plus `<scene>_ang_pos.png` /
  `<scene>_ang_vel.png` per scene.

### `events2pol/check_hot_pixels.py` — Complete

Checks whether `indoor_50`'s training events show the hot pixels described in **Hot pixels**
under **EVK4 Notes** below, since that section's "none in the patches at OFF = -10" was measured
on the `scene_b3` sweep, a different recording session, while `indoor_50` was recorded at the same
OFF = -10 (confirmed per-scene via `other_data.csv`'s `bias_diff_off`). Needs no Metavision SDK or
torch -- only h5py/numpy, plus `CROP_WINDOWS`/`ROTATION_VARIANTS`/`rotate_events_xy()` from
`phase_crop_and_augment.py`, importable without the SDK.

- **Method:** per-pixel ON/OFF event counts over the first `--window-fraction` (default 0.5) of
  each file by timestamp (events are stored in non-decreasing time order, so this is a contiguous
  prefix, read without loading the rest of the file), compared against an absolute `--min-count`
  (default 100,000). An earlier version instead mirrored `eval_bias_configs.py`'s
  `hot_pixel_masks()` -- flag a pixel when its count exceeds `HOT_PIXEL_FACTOR` (20) times the
  per-polarity median, floored at 1 -- but that ratio test degenerates on a full 640x480 frame: the
  median was measured at 1.0 (OFF) or 0 (ON) in every one of this dataset's 72
  `cropL_rot0`/`cropR_rot0` files (every training scene, not a sample), so it would need to exceed
  5,000 -- 3-4 orders of magnitude higher than ever observed -- to bind tighter than `--min-count`.
  It was dropped; `--min-count` alone does the real separating, since counts cluster tightly either
  in the low hundreds (scene content) or above ~110,000 (confirmed hot pixels), a two-order-of-
  magnitude gap with nothing in between. Scans every training scene's `cropL_rot0`/`cropR_rot0`
  files directly (together they tile the full sensor *width* at native resolution, though not its
  full height -- `CROP_WINDOWS` puts both at y in [120, 600) of the sensor's 720 rows -- with no
  coordinate remapping needed), then cross-checks `--cropab-scenes` (default 5) scenes' `cropA`/
  `cropB` `rotp90` files only -- checking `rotn90` too would add nothing, since `augment_window()`'s
  caller derives both rotation variants of one window from the same source file and the same raw
  events, so they always find the same physical sensor pixels (the same reasoning is why
  `cropL`/`cropR`'s `rot180` is skipped too). `rotp90`'s stored (post-rotation) coordinates are
  mapped back to pre-rotation local coordinates by inverting `rotate_events_xy()`: that function
  rotates a point by `k` steps of 90 degrees, and a +90/-90 rotation undoes itself, so the inverse
  of a call made with some `k` is the same function called again with `-k` -- but since a 90 degree
  rotation also swaps which axis is width and which is height, the inverse call must be given the
  *post*-rotation shape as its own "pre" shape. From there, each window's own `CROP_WINDOWS` offset
  gives full-sensor coordinates, so a hot pixel found via cropA/cropB lands in the same coordinate
  frame as one found via cropL/cropR and the two can be cross-checked in their region of sensor
  overlap. Detections are then merged by full-sensor `(x, y)`.
- **Finding (`--cropab-scenes 5`, the default):** 81 distinct full-sensor pixel locations,
  persisting at the same coordinates across nearly every scene scanned -- not scene content, since
  cropA/cropL and cropB/cropR each independently found the same sensor-space pixels in their
  overlapping region (31/40 and 19/23 respectively, on the default scene sample -- exact counts
  depend on which scenes `--cropab-scenes` happens to sample). All fire in the OFF polarity only, at a
  near-constant ~100,000-120,000 events/sec (inter-event-interval coefficient of variation around
  0.05 for the large majority) -- confirmed against a direct boolean recount, not just the
  vectorized one, for one pixel.
- Unlike `eval_bias_configs.py`'s bias-sweep path, `phase_crop_and_augment.py`/`train.py`'s
  training pipeline applies no hot-pixel masking: `build_phase_voxel()` sums raw polarity-weighted
  events per phase bin with no magnitude limit, so at a hot pixel's location every bin sits in the
  thousands (-3,034 to -8,298 measured on one pixel, one file) against a typical pixel's hundredths
  -- a fixed, scene-independent outlier baked into the same ~81 locations of every
  training/validation/test example.
- **Output (`--output`, default `data/indoor_50/hot_pixels.csv`):** one row per distinct
  full-sensor hot-pixel location --
  - `x_sensor`, `y_sensor`: full 1280x720 sensor coordinates (not crop-local), as mapped above.
  - `polarity`: always `OFF` -- no ON-polarity candidate survived the count threshold in practice.
  - `found_via_windows`: `;`-joined set of crop windows (`cropL`/`cropR`/`cropA`/`cropB`) this
    location was detected through, across all scenes and rotation variants scanned.
  - `n_scenes_detected`: number of distinct scenes in which this sensor location was flagged, via
    any window.
  - `scenes_scanned_for_this_pixel`: the scan's own denominator for `n_scenes_detected` -- the
    total number of training scenes if `found_via_windows` includes `cropL`/`cropR` (scanned for
    every scene), else `--cropab-scenes` (since a location found only via `cropA`/`cropB` was never
    checked against the other scenes).
  - `detection_rate`: `n_scenes_detected / scenes_scanned_for_this_pixel`.
  - `confidence`: `high` if `detection_rate >= 0.9` and the median interval CV (below) is `< 1.0`,
    `medium` if `detection_rate >= 0.4`, else `low`. A location detected in nearly every scanned
    instance at a near-constant rate is the clearest hot-pixel signature; a low detection rate
    and/or high CV is more likely a scene-content false positive from the coarse whole-frame median
    threshold (which, unlike `hot_pixel_masks()`'s small homogeneous patches, mixes in ordinary
    scene structure) than a genuine fixed defect. At the default `--cropab-scenes` (5): 68 rows
    `high`, 11 `medium` (detected in a majority but not all scanned instances, still low-CV where
    measurable), 2 `low` (each detected in just 1 of the scenes checked for its window, with a
    high CV -- more likely scene content than a genuine defect, though not ruled out).
  - `median_count_half_window`: median, across every (scene, window, rotation) instance this
    location was flagged in, of its raw event count over that instance's first-half time window.
  - `approx_rate_events_per_sec`: `median_count_half_window` divided by an approximate 4.4 s
    half-window (the training recordings run close to 8.85 s; not computed per-instance, so
    indicative rather than exact).
  - `median_interval_cv`: median, across the same instances, of the coefficient of variation of
    this pixel's inter-event interval (std / mean of consecutive event timestamp differences).

---

## Training data preparation (`indoor_50`)

Turns the curated, still-raw `indoor_50` scenes (`data/indoor_50/indoor_50_events/scene_I<N>/`:
`rotation.raw`, `positions.npy`, `ts_samples.npy`, `other_data.csv`, no `static.raw` -- the
`record_sweep.py` single-period layout) into the final, rotation-augmented, phase-voxel-ready
training set under `data/indoor_50/`, in three stages: an SDK-dependent phase/crop extraction
stage, an SDK-free rotation-augmentation stage, and an SDK-free train/validation/test split stage.

Unlike the old, now-removed `raw_to_cropped_events.py` -> `register.py` -> `train.py` pipeline,
which binned events by elapsed **time** (only a good phase proxy
because the rotation stage moves at roughly constant angular velocity), this pipeline computes
each event's true **phase** (interpolated LP angle) directly from the time-synced position log --
both more principled and the only representation for which "rolling the bins" to simulate an AoP
shift is exact (see `utils/phase_voxel.py` below).

### `events2pol/phase_crop_and_augment.py` — Complete (merged from raw_to_phase_cropped_events.py + augment_phase_cropped_events.py)
Two subcommands in one file, `phase-crop` then `augment`, run in order but kept as two separate
stages rather than fused into one in-memory pass -- `augment` is cheap/pure-numpy and meant to be
re-run independently (e.g. a different rotation scheme) without re-paying `phase-crop`'s expensive
`.raw` read. This narrows (without fully breaking) the project's usual discipline of keeping
Metavision-SDK code in its own file: `augment` still runs with no SDK installed only because
`eval_bias_configs.load_raw_events_in_boxes()`'s SDK import is function-local/lazy, not because of
a file boundary anymore (see the module's own docstring for the full note).

#### `phase-crop` subcommand (formerly raw_to_phase_cropped_events.py)
Expensive, SDK-dependent stage. Needs the Metavision SDK (reads `.raw`) -- run in
`.venv-metavision` with OpenEB's `setup_env.sh` sourced.

For one scene: time-syncs `positions.npy`/`ts_samples.npy` via `eval_bias_configs.convert_positions()`,
streams `rotation.raw` once across 4 native-sensor crop windows (`CROP_WINDOWS`) via
`eval_bias_configs.load_raw_events_in_boxes()`, interpolates each kept event's LP-angle phase
(`np.interp` against the synced position series, the same pattern `eval_bias_configs.evaluate_patch()`
uses), and **explicitly drops** (a real boolean mask, not just a histogram-range exclusion) every
event whose phase falls outside the scene's own 180 deg period of interest
`[start_angle, start_angle + 180)`.

- `CROP_WINDOWS`: `cropL` (native-sensor `x in [0,640), y in [120,600)`, 640(W)x480(H)), `cropR`
  (`x in [640,1280), y in [120,600)`, same shape), `cropA` (`x in [80,560), y in [40,680)`,
  480(W)x640(H), centered in the left half of the sensor width), `cropB` (`x in [720,1200),
  y in [40,680)`, same shape, centered in the right half). `cropL`/`cropR` keep their aspect ratio
  under rotation (feed the 0/180 deg augmentation pair downstream); `cropA`/`cropB` are
  pre-rotation (width/height swapped relative to `cropL`/`cropR`) since a 90 deg rotation swaps
  them back to the same final 640x480 shape (feed the +/-90 deg pair downstream). Geometry
  confirmed with the dataset owner via rendered rectangle previews from the since-removed
  `plot_phase_crop_windows.py` diagnostic tool (see below).
- Reuses the scene's own already-fitted **full-sensor** registration
  (`crop_height`/`center_x`/`center_y`, GT pixel units) from `check_registration.py`'s
  `registration_report.csv` (`load_scene_registration()`), rather than re-running a registration
  search per crop window: `register.apply_registration(..., target_hw=register_sweep.SENSOR_HW)`
  resamples GT once onto the full 1280x720 sensor grid, and each window's own GT is then a plain
  numpy slice of that grid (no second resize needed, since every window is an exact pixel
  sub-rectangle of the already-registered full-sensor array).
- `eval_bias_configs.find_scene_files()` cannot be reused here, since it requires `static.raw`,
  which `indoor_50` scenes don't have; files are located by name directly.
- Output per scene, in `data/indoor_50/indoor_50_phase_cropped/scene_I<N>/`: `<window>.hdf5` (for
  `window` in `cropL`/`cropR`/`cropA`/`cropB`) -- `'events'` dataset `(N,4)` uint32
  `[t_us, x, y, p]` (`t_us` left as **absolute** device-clock time, for debuggability; `x,y`
  crop-local 0-indexed) plus a sibling `'phase_deg'` dataset `(N,)` float32 (each kept event's
  interpolated LP angle), and file attrs `start_angle`, `window`, `scene`, `crop_box` -- and
  `<window>_gt.npy`, `(2, H_win, W_win)` float32 `[DoLP, AoP_rad]`, `AoP_rad in [0, pi)`.

#### `augment` subcommand (formerly augment_phase_cropped_events.py)
Cheap, pure-numpy stage (no Metavision SDK or torch import). Turns each scene's 4 per-window files
from the `phase-crop` subcommand into the 8 final rotation-augmented training variants (4
windows x 2 rotations each): `cropL`/`cropR` each produce a `rot0` (identity) and `rot180` (`k=2`)
variant, `cropA`/`cropB` each produce a `rotp90` (`k=1`, CCW) and `rotn90` (`k=-1`, CW) variant.

- `rotate_events_xy()` remaps crop-local event `(x, y)` under the exact transform `np.rot90(array,
  k)` applies to a `(height, width)` array (derived and verified against `np.rot90` directly),
  keeping events and the GT array pixel-registered.
- GT DoLP/AoP are rotated via `np.rot90(..., k)` directly on the raw radians array -- safe without
  `register.apply_registration()`'s sin/cos trick, since a rot90 only permutes already-sampled
  pixels and never interpolates across the 0/pi wrap the way a resize would.
- AoP additive shift: `0` for `rot0`/`rot180` (a 180 deg rotation is congruent to 0 mod pi), `+pi/2`
  for both `rotp90` and `rotn90` (+90 and -90 deg are congruent mod 180, so both directions give
  the same AoP shift even though their spatial rotation -- and hence pixel content -- differs).
- The same shift (in degrees) is added to every event's `phase_deg` -- this **is** the "roll the
  bins by `num_bins/2`" augmentation from `utils/phase_voxel.py`'s circular kernel, implemented as
  a cheap per-event addition rather than ever materializing and rolling a dense voxel array (see
  that module for the equivalence). `t_us` is rebased to start at 0.
- Output, flat, under `data/indoor_50/indoor_50_events_aug/` and `indoor_50_gt_aug/`:
  `scene_I<N>_<window>_<rotation>.{hdf5,npy}` (e.g. `scene_I4_cropA_rotp90.hdf5`) -- 400 files each
  for the 50-scene dataset. Filenames are deliberately **flat and never end in `_trimmed.hdf5`**:
  `register.py`'s old, now-removed scene-grouping convention treated a `_trimmed.hdf5` file as a
  bias-setting variant sharing one GT file with its siblings, which would be wrong here -- every
  one of these 8 variants has its own distinct GT, never a shared one.

### `events2pol/utils/phase_voxel.py` — Complete
`build_phase_voxel(x, y, phase_deg, p, start_angle, num_bins, sensor_size)`: turns phase-tagged
events into a `(num_bins, H, W)` voxel grid with a **circular** temporal-bilinear kernel, instead
of one clamped to `[0, num_bins-1]` as in `events_to_voxel_torch`. With `phase_norm =
(phase_deg - start_angle) / 180 * num_bins`, `b0 = floor(phase_norm)` and `f = phase_norm - b0`,
each event adds `p * (1 - f)` to bin `b0 mod num_bins` and `p * f` to bin `(b0 + 1) mod num_bins`,
so events near both ends of the 180 deg period contribute to bin 0 and bin `num_bins - 1`
together. Both contributions are scattered in one pass (two `index_add_` calls into a flat
`num_bins * H * W` array), so the cost scales with the number of events only, not with `num_bins`
times the number of events (about 1 s instead of about 50 s for a 32.5 M-event file, CPU, one
thread). For `num_bins >= 2` this matches a per-bin triangular kernel with circular distance to
float32 precision. This wraparound is exactly what makes `phase_crop_and_augment.py`'s
`augment` subcommand's "add a constant to `phase_deg`" trick equivalent to building the un-shifted voxel and rolling it
along its bin axis (verified numerically to float32 precision) -- the physical basis for the
rotation augmentation's AoP-shift simulation. `num_bins=180` is recommended (one bin per degree,
matching the sweep's own angular resolution; keeps the bin-roll-by-90-for-a-pi/2-shift identity
exact and integral).

### `events2pol/plot_phase_crop_windows.py` — Removed
Deleted (diagnostic tool, not part of the data path; no remaining use once the crop geometry was
confirmed). Historical record: saved one PNG per scene showing the 4
`CROP_WINDOWS` as colored, labeled rectangles over both the scene's registered GT DoLP and its
first-period event heatmap (full 1280x720 sensor frame), reusing
`register_sweep.first_period_counts()`/`heatmap_from_counts()` and
`register.load_and_average_gt()`/`apply_registration()`. Used for the dataset owner's own visual
review of the crop geometry and of whether `cropA`/`cropB`'s extra vertical margin captures
meaningfully different content from `cropL`/`cropR`, given their overlapping x-ranges.

### `events2pol/split_indoor50_scenes.py` — Complete
Splits the 50 kept scenes into training/validation/test, stratified by rig-mount group (Group A =
scene index <= 50, the closer-distance rig, 26 scenes, more parallax expected; Group B = index >
50, the farther, reset rig, 24 scenes -- see E11 in `experiments.md`), and materializes the
subset-directory layout `EventsToPolDataset` expects via **symlinks** to the existing augmented
files (no event/GT data duplicated on disk). Needs no Metavision SDK or torch.

- `SPLIT_COUNTS`: confirmed allocation is training 18A+18B (exactly balanced), validation 4A+3B,
  test 4A+3B (validation and test both lean slightly toward Group A, consistently, since 26 > 24).
  All 8 variants of a scene always land in the same split, since they're the same physical capture
  and splitting them would leak information.
- `classify_scene_groups()` reads group membership live from the scene directory names/indices
  (not hardcoded), so a changed scene count is caught (`stratified_split()` raises if the counts no
  longer match `SPLIT_COUNTS`) rather than silently mis-splitting.
- `stratified_split()` shuffles each group independently with a seeded `random.Random(seed)`
  before slicing (`--seed`, default 0) -- re-running with a different seed is the way to get a
  different candidate split; no code change needed.
- Output, in `--output_dir` (default `data/indoor_50/splits/`): `scene_split_manifest.csv` (one
  row per scene: `scene, group, split`), plus `events/{training,validation,test}/*.hdf5` and
  `gt/{training,validation,test}/*.npy` (symlinks into `indoor_50_events_aug`/`indoor_50_gt_aug`).
  `materialize_split()` clears each split subdirectory before repopulating, so re-running with a
  new seed doesn't leave stale symlinks from a previous split behind.
- **Chosen split** (`--seed 1`, as of this writing): training 288 files, validation 56, test 56.
  `--seed 0`'s manifest/stats were kept alongside for comparison (`*_seed0.csv`/`*_seed0.png`
  in `data/indoor_50/splits/`) -- see E12 in `experiments.md`.

### `events2pol/check_split_dolp_distribution.py` — Removed
Deleted (one-off sanity check, no remaining use). Historical record: checked (not a pass/fail
test) that GT DoLP looked similarly distributed across the three splits
`split_indoor50_scenes.py` produces, pooling DoLP (channel 0) pixels from every `.npy` file in a
split directory and plotting an overlaid, density-normalized histogram across splits.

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

### `events2pol/train.py` — Complete (renamed from train_polarization_new.py)
Trains `UNet_v2`.

- `EventsToPolDataset` (formerly `PolarizationEventDataset`, renamed when its voxelization was
  rewritten -- see below) reads phase-tagged, flat V2E-schema `.hdf5` files (as written by
  `phase_crop_and_augment.py`'s `augment` subcommand) and converts events to voxel grids with
  `utils/phase_voxel.build_phase_voxel()` -- binning by interpolated LP-angle **phase**, not
  elapsed time, since the events come from a controlled polarizer sweep and phase is both more
  principled and (via `build_phase_voxel()`'s circular wraparound) augmentation-compatible. Each
  `.hdf5`'s own basename (without extension) is both its scene/variant name and the GT filename it
  must match 1:1: unlike the older bias-variant convention, every rotation-augmented variant has
  its own distinct GT, never one shared across variants of the same physical scene, so discovery
  needs no scene-grouping regex.
- Loading one (events, GT) pair is done by the module-level `load_example()`, which
  `EventsToPolDataset.__getitem__` calls and which `visualize_prediction.py` also uses. It builds
  the phase voxel, divides it by `voxel_rms` if given, and converts the GT to
  `[DoLP, sin(2*AoP), cos(2*AoP)]`.
- Discovery itself is a flat glob (`glob.glob(os.path.join(events_root, '*.hdf5'))` under
  `data_dir/<subset>/`) paired by exact scene-name match against `gt_dir/<subset>/<scene_name>.npy`
  -- scenes with no matching GT file are silently skipped, not errored, and there is no legacy
  per-scene-subdirectory fallback. `self.scenes` entries are `(events_path, gt_path, scene_name)`
  3-tuples -- `eval.py`'s per-scene output naming reads that 3rd element
  (`test_dataset.scenes[idx][2]`) directly rather than deriving a name from
  `os.path.dirname(events_path)`, which would collapse to one name for every file under this flat
  layout and silently overwrite each other's output.
- `--num_bins` default is 180 (one phase bin per degree of the 180 deg sweep), down from the old
  600 time-bins default -- not comparable across the rewrite, since the binned quantity changed
  from elapsed time to phase.
- Trains against the `'training'` subset and evaluates `'validation'` every epoch (`val_loss` in
  the printed/saved-checkpoint metrics); **never reads `'test'`**, which is reserved for a single
  `eval.py` run on whichever checkpoint is chosen from the validation-loss curve (checkpoint
  selection itself is manual -- every epoch's checkpoint records its own `avg_val_loss`, and
  nothing here auto-picks a "best" one).
- `--save_every N` (default 1) saves a checkpoint every N epochs. The final epoch is always saved,
  whether or not `--num_epochs` is a multiple of N.
- Learning rate is scheduled with `ReduceLROnPlateau` on validation loss: when `avg_val_loss` has
  not improved for `--lr_patience` epochs (default 5), lr is multiplied by `--lr_factor` (default
  0.3), down to `--min_lr` (default 1e-6). An epoch counts as an improvement only if val loss
  beats the best so far by `--lr_threshold` (default 1e-4): relatively (`best * (1 - threshold)`)
  with `--lr_threshold_mode rel` (default), or absolutely (`best - threshold`) with `abs`. `--lr` is
  the starting value. Each epoch's printout
  includes the lr it used, and a line is printed when lr is reduced. Checkpoints store the
  scheduler state (`'scheduler'`) and the epoch's lr (`'lr'`).
- `--resume` restores the model weights, the Adam state (including its current lr), the scheduler
  state and the epoch counter, so the schedule continues where it stopped. `--lr` is ignored on
  resume; `--weight_decay` is reapplied. The scheduler arguments (`--lr_factor`, `--lr_patience`,
  `--min_lr`, `--lr_threshold`, `--lr_threshold_mode`) default to `None` in argparse and are
  filled from the module-level `SCHEDULER_DEFAULTS` dict; on resume, only the ones passed
  explicitly override the checkpoint's saved values, and the saved best loss and bad-epoch count
  are kept. `--lr_factor` is checked to lie strictly between 0 and 1. A checkpoint without
  scheduler state (saved before scheduling was added) gets a fresh scheduler starting from its lr,
  built from the passed arguments or the defaults, with a warning. The resume printout shows the
  effective schedule settings. A warning is also printed if `voxel_rms`, `tau_lo`, `tau_hi` or
  `aop_loss_weight` differ from the checkpoint's recorded values.
### `events2pol/eval.py` — Complete
Evaluates a checkpoint against the test set (the `'test'` subset of `EventsToPolDataset`, the only
script that reads it) and writes `eval_results.csv` (one row per scene) and
prediction-versus-ground-truth visualizations including difference images. AoP is recovered as
`0.5 * atan2(sin, cos)` for both prediction and GT, giving mod-pi symmetric angular error.

- DoLP metrics, over all pixels: RMSE, SSIM, PSNR, and MAE.
- AoP metrics, in degrees: mean circular error (`mce_aop_*`) and median circular error
  (`median_ce_aop_*`). `_raw` uses all pixels; `_masked` uses pixels where GT DoLP is greater
  than `--dolp_threshold` (default 0.05). A masked metric is `NaN` if no pixel passes.
- Visualization: with `--mask` (default; `--no-mask` disables), pixels at or below the threshold
  are fully transparent in the AoP images. GT AoP and the AoP difference image are masked by GT
  DoLP; predicted AoP is masked by predicted DoLP. The AoP images are plotted in radians.
- Metric functions are imported from `utils/eval_utils.py`.

### `events2pol/visualize_prediction.py` — Complete
Runs a checkpoint on one events file and saves a 2x2 figure of GT vs. predicted DoLP (top row,
`inferno`, 0-1) and AoP (bottom row, `hsv`, 0-pi), named `<checkpoint>_<scene>.png` in
`--output_dir` (default `viz/`). Takes `--checkpoint_path`, `--events_path` and `--gt_path`
directly instead of a dataset directory.

- Loads the model with `eval.load_model()` and the example with `train.load_example()`, using the
  checkpoint's own `voxel_rms`.
- DoLP and AoP are derived from the model output as in `eval.py`: `sigmoid` on channel 0, and
  `0.5 * atan2(sin, cos)` shifted to [0, pi) with `shift_aop_range()`.
- With `--mask` (default; `--no-mask` disables), AoP pixels with DoLP at or below the checkpoint's
  `tau_lo` are transparent: GT AoP is masked by GT DoLP, predicted AoP by predicted DoLP.
- `--device` takes a GPU index or `cpu`.

### `events2pol/utils/eval_utils.py` — Complete
Metric and display functions used by `eval.py`. Masks are boolean arrays; a masked metric with no
selected pixels returns `NaN`.

- `rmse()`, `psnr()` (`max_val` default 1.0), `mae()`: standard image metrics over all pixels.
- `mce()` and `median_ce()`: mean and median circular error between two AoP images in radians
  with period pi, with an optional mask. Per pixel the error is `min(|a - b|, pi - |a - b|)`
  (`_circular_diff()`), which assumes both inputs lie in the same interval of width pi. Returns
  radians.
- `shift_aop_range()`: maps AoP from `[-pi/2, pi/2]` to `[0, pi)` for display.

### `events2pol/infer_and_visualize.py` — Removed
Deleted (no remaining use). Historical record: ran a checkpoint on a single cropped V2E-schema
`.hdf5` file and wrote a DoLP/AoP visualization, no GT comparison, reusing `register.py`'s event
reading and visualization functions.

### `events2pol/utils/train_vs_val_loss.py` — Complete
Module-level script with no functions. Reads `avg_loss` and `avg_val_loss` from every checkpoint
in a hardcoded directory and plots both against epoch number.

### `events2pol/events2pol_unet/events_contrast_maximization/` — Complete
Vendored third-party contrast-maximization code (Stoffregen et al.).

- `utils/event_utils.py`: event-array helpers. `events_to_voxel_torch()` is a time-based
  voxelizer; `EventsToPolDataset` (`train.py`) voxelizes by phase instead, via
  `utils/phase_voxel.build_phase_voxel()`, which does not use this module. `events_to_voxel_torch()` itself has had no live caller
  since `infer_and_visualize.py` (its last consumer) was removed; kept as-is since removing
  vendored third-party code is out of scope. The rest of this module (voxel variants, timestamp
  images, flow warping, HDF5 readers, hot-pixel masking) is unused by this project.
  - **Device bug (fixed)**: `events_to_voxel_torch()`'s `zeros` tensor was originally created with
    no device, so it crashed (`RuntimeError: ... cuda:0 and cpu`) the first time inference
    actually ran on GPU rather than CPU -- nothing had exercised that path before. Fixed to take
    `t_norm`'s device (`torch.zeros(t_norm.size(), device=t_norm.device)`).
  - **Performance gotcha (not fixed -- inherent to this implementation)**: its temporal-bilinear
    path re-scans and scatters the *entire* event array once per bin, i.e. **O(num_bins x
    n_events)**, not windowed per bin. For a real recording (tens of millions of events) at
    `num_bins=600` that's tens of billions of scatter-add ops -- near-instant on GPU, but can hang
    for a very long time on CPU. No longer exercised by any current script (its last consumer,
    `infer_and_visualize.py`, is removed), but would bite again if this voxelizer is ever reused
    directly on a full recording.
- `utils/objectives.py`, `utils/warps.py`, `utils/events_cmax.py`: contrast-maximization
  objective functions, warp models, and optimization drivers. Not used by this project.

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
unrelated to the scene; see **Hot pixels** under **EVK4 Notes** for the measured behaviour and
why a factor of 20 is not critical.

**Running it.** `--input` is the sweep directory, `--patches` a patch-sets json file (schema
documented in the module's own docstring -- previously produced by the now-deleted interactive
tool `select_patches.py`; an existing file is still a valid input), `--configs` an optional glob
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
- `split_on_off()`, `patch_mask()` (now defined in `utils/array_utils.py`, imported back here):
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
- `phase_angle_deg()` (now defined in `utils/array_utils.py`, imported back here): `-angle(c1) / 2` in degrees over `[0, 180)`, the angle of a waveform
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
- `finite_summary()` (now defined in `utils/array_utils.py`, imported back here), `csv_row()`,
  `write_arrays()`, `print_set_line()`: output helpers for `main()`, producing the csv rows, the
  npz files, and the terminal lines described above.

### `events2pol/temp_bias_sweep_sanity_check.py` — Removed
Deleted (no remaining use). Historical record: plotted event rate and stage angular velocity for
one bias sweep recording, to check for red flags before further analysis. Converted stepper
positions to degrees, unwrapped, removed duplicate angles, smoothed with a Gaussian filter whose
width was specified in time and converted to samples using the recording's median sample spacing,
then differentiated with a centered finite difference (samples with zero time delta returned as
`NaN`). This logic has been consolidated into `utils/motion_utils.load_and_smooth_positions()`,
which has no current caller of its own but preserves the capability.

### `events2pol/temp_bias_diagnostics.py` — Removed
Deleted (no remaining use). Historical record: compared a set of cropped V2E-schema `.hdf5` files
(one per condition, such as one per bias value), reporting per file and per polarity total event
count/duration/rate, a flatness measure (coefficient of variation of rate across time bins), and
spatial concentration statistics identifying pixels firing near a rate ceiling. Its generic
sorting/table-formatting helpers (`natural_sort_key()`, `format_cell()`, `print_table()`) have
been moved into `utils/table_utils.py`, with no current caller of their own.

### `events2pol/temp_heatmap.py` — Removed
Deleted (no remaining use). Historical record: read every `.hdf5` file in a directory, computed a
median-filtered event-count heatmap for each using `register.py`'s functions, and wrote them
side by side as one image.

---

## Threshold ratio and the static noise reference

Theory behind `estimate_threshold_ratio()` and its known weaknesses. The code does only what that
function's entry describes. Tests of these ideas are recorded in [experiments.md](experiments.md):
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
  [experiments.md](experiments.md)) while the median `r` of usable configurations ranged from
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

The same `f` for ON and OFF is roughly supported by E4 in [experiments.md](experiments.md), where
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

E7 in [experiments.md](experiments.md) tested this on `scene_b3`: the best configurations were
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

The observation that motivated this hypothesis is E4 in [experiments.md](experiments.md): in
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

### Open challenges

- **Weak patches dominate a normalized `Q`.** Because `pooled_relative_q()` divides each patch by
  its own coherent mean, a patch with little signal has a small, noise-dominated mean and so a
  large relative scatter, and the pooled value is driven by it. Raw pooling had the same problem
  once, at the level of the whole set. This matters most for a low-DoLP set, which is exactly
  where the signal is smallest. Each patch's own `Q` can be computed from the `c1` array in the
  npz files to see when one patch is responsible, but there is no policy for excluding it.
  Hot pixels, the most extreme case of one patch dominating, are masked (see
  `eval_bias_configs.py`).
- **Uncertainty of `Q`.** Each complex degree of freedom contributes two real ones, so `Q`
  carries about `1/sqrt(4*dof)` of relative uncertainty on itself, where `dof` is the sum over
  patches of `(valid measurements - 1)`. For 6 rotations that is 22% with one patch and 7.9% with
  8 patches. The second figure assumes patches and rotations are independent samples. That held
  on the recording in `data/orig_events/`, but has not been checked on any other recording (P1 in
  [experiments.md](experiments.md)).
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
- **Stage speed, and the cost of a sweep.** The rotation stage runs below 50 degrees per second,
  so one 180-degree period takes roughly 9 seconds (measured: 8.8 to 8.9 seconds per period).
  This is accepted for the proof of concept, but it sets the cost of a full sweep. At
  `num_periods = 5` (the value in `sweep_bias_configs.py`) each configuration spends about 46 s
  rotating (920 degrees, including the 20 degrees of padding `record_angle_sweep()` adds), about
  another 46 s returning to the start angle, and 5 s on the static recording, so the current
  42-configuration grid takes roughly 70 minutes. The return leg assumes
  `set_angle(precision=True)` is a direct move; if it forces a home-to-switch cycle first, add
  that. Disk for `scene_b3`, measured: 114 GB of rotation recordings (1.7–4.2 GB each, larger at
  more sensitive biases) and 12 GB of static recordings.

### Experiments

Completed and planned experiments are recorded in [experiments.md](experiments.md).

---

## EVK4 Notes

Non-obvious behaviour of the EVK4 and the Metavision SDK. Every item here was measured, not taken
from documentation: **Hot pixels** on the `scene_b3` sweep, everything else on the recording in
`data/orig_events/`.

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
Neither reproduces the live decoder's timestamps. The now-removed `raw_to_cropped_events.py` used
`True` and rebased to zero anyway, so it was unaffected; `phase_crop_and_augment.py`'s `phase-crop`
subcommand needs the absolute device-clock domain instead, so it reads with `False` (via
`eval_bias_configs.load_raw_events_in_boxes()`) and relies on `convert_positions()`'s wrap
correction. Everything that correlates events to host time uses `False` and needs the wrap
correction.

With `do_time_shifting=False` and no explicit `start_ts`, `EventsIterator` iterates from
*absolute* device-clock zero, not the file's first event -- any file whose first event isn't near
`ts=0` produces empty leading slices until the iterator catches up to where the recording
actually starts. Code that reads `.t` off a slice (e.g. to get its first/last timestamp) must
skip zero-size slices first, or it will index into an empty array.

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
`eval_bias_configs.load_raw_events_in_boxes()`'s rate gate cannot produce a false positive.

### Event array layout

`EventsIterator` yields a structured array with fields `x` (`uint16`), `y` (`uint16`), `p`
(`int16`), and `t` (`int64`), with an itemsize of **16 bytes** including padding. Polarity is
`1` for ON and `0` for OFF.

The itemsize matters for memory: the 900 million event recording in `data/orig_events/` occupies
about 14 GB once held as one concatenated array. This is why
`eval_bias_configs.load_raw_events_in_boxes()` keeps only the events inside the patch boxes of
each slice, and why the now-removed `raw_to_hdf5_sweep.py` wrote each slice to disk as it was read.

Sensor geometry from `get_size()` is `(720, 1280)` as `(height, width)`. The now-removed
`raw_to_cropped_events.py` center-cropped this to `(480, 640)`;
`phase_crop_and_augment.py`'s `phase-crop` subcommand instead crops 4 native-sensor windows
(`CROP_WINDOWS`) directly out of the full `(720, 1280)` frame.

### Hot pixels

Measured on `scene_b3` rotation recordings, as per-pixel ON and OFF counts over the 5 analyzed
periods (about 44 s) within the 72 selected patches, each divided by its set's median for that
polarity (E5 in [experiments.md](experiments.md)).

- Hot pixels fired in the OFF polarity only.
- The strongest hot pixels produced 1,500–6,000 times the median count. Several pixels in the
  same configuration had exactly the same count (for example 521,634, about 11,800 events per
  second), which suggests they fire continuously at a maximum rate rather than being moderately
  noisy.
- The number of hot pixels depends on the OFF bias: none in the patches at OFF = -10, 3–5 per set
  at OFF = -20, and 11–16 per set at OFF = -30, largely independent of ON, FO, and HPF.
- The separation between normal and hot pixels depends on the configuration. Counting pixels
  between 10 and 20 times the median (above normal, but not masked):
  - OFF = -10: none in 10 of 12 configurations, one pixel in the other two (both FO = 35,
    HPF = 60, `low_dolp`). The masked pixels there were 100–350 times the median.
  - OFF = -20: at most two pixels per set; the weakest masked pixel per set ranged from about 36
    to about 6,000 times the median, below 100 times in several FO = 0 and 35 configurations.
  - OFF = -30: 1–7 pixels per set, and some masked pixels were only 20–30 times the median.

A single hot pixel in an 8x8 patch contributes far more events than the other 63 pixels
combined, so without masking it determines that patch's `c1`. `HOT_PIXEL_FACTOR = 20` in
`eval_bias_configs.py` lies in a wide gap for most OFF = -10 and -20 configurations; at OFF = -30
there is no gap, and the exact value changes which pixels are masked.

**This measurement doesn't transfer across sensor sessions.** `indoor_50`'s own training events,
captured at this same OFF = -10, in fact show 81 hot pixels -- hot pixels are a property of the
specific physical chip/session, not just the bias. See `events2pol/check_hot_pixels.py` under
**Dataset quality checks (`indoor_50`)** above, and `data/indoor_50/hot_pixels.csv`.

### The SDK needs its own environment

The SDK is installed under `C:\Program Files\Prophesee` and is not importable from the base conda
environment: `import metavision_core` succeeds, but `metavision_core.event_io` fails on a missing
`metavision_sdk_base_paths_internal`. The `events2pol` conda environment
(`C:\Users\oddly\.conda\envs\events2pol`) imports it correctly. `register.py` does not need the
SDK and runs anywhere; `eval_bias_configs.py` imports it only inside
`load_raw_events_in_boxes()`, so its analysis functions can be imported without it.
