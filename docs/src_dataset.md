# Ground truth, dataset checks, and training data preparation

Code that reads and registers FLIR ground truth, checks the `indoor_50` dataset, and turns it into
the training set.

Index of all files: [src_overview.md](src_overview.md).

---

## Ground-truth handling and registration

### `events2pol/register.py` — Complete
Function library (no CLI of its own) for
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
  **raw** (not denoised) event heatmap. Both images are `log1p`-compressed and max-normalized before
  scoring.
- `register_crop()` takes optional `min_crop_h`, `max_crop_h` (search range in GT pixels) and
  `num_heights` (coarse-grid steps). Left at `None`, the range comes from `MIN_CROP_SCALE` and
  `MAX_CROP_SCALE`, which are tuned for `TARGET_HW`. `max_crop_h` is always clamped to the
  largest box that fits inside the GT frame. `save_comparison_plot()` takes a `reference_label`
  for its titles (default `"Intensity"`). Both are used by `register_sweep.py`.
- `register_crop()` also takes `num_positions` (default 16, the position-grid resolution per axis
  at each coarse-grid height).
- `register_crop()` also takes `min_center_x`/`max_center_x`/`min_center_y`/`max_center_y` (all
  `None` by default, i.e. the full geometric range) to narrow the
  center search below its default full-image range, and `powell_maxiter` (`None` by default, i.e.
  scipy's own default of `len(x0)*1000 = 3000`) to cap the Powell refinement stage's iterations
  (and 20x that in function evaluations). Narrowing the center range lets a fixed grid density
  resolve a known-good region more finely instead of wasting evaluations on ruled-out positions;
  capping Powell bounds its worst-case runtime, which matters because a coarse point sitting right
  at a tight center/scale bound can make uncapped Powell take far longer to decide it has
  converged than on a smooth objective (see E11 in exp_dataset.md). When Powell's result scores
  higher than the coarse grid's, it's used regardless of whether scipy considers the run formally
  "successful" (i.e. fully converged) -- Powell tracks its best point throughout even when capped,
  so a capped/unconverged run still returns something better than discarding it back to the
  coarse-grid point.
- Multiple bias variants of the same scene are registered independently, then reconciled to one
  per-scene registration by taking the median of each parameter.
- `crop_and_resize()` and `mutual_information()` are defined in `utils/image_utils.py` and
  imported here (and by the other modules that use them).
- This file is a function library with no `main()`/CLI.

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
`scene_b3` registration and its results are E1 in [exp_bias_and_sensor.md](exp_bias_and_sensor.md).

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

## Dataset quality checks (`indoor_50`)

Scripts written to assess a newly collected dataset before committing it to the training-data-prep
pipeline: an EVK4 and a FLIR polarization camera mounted 2-3 inches apart, imaging static indoor
scenes 6-7 ft away (the original 26 kept scenes) or 8-9 ft away (the 24 replacement scenes,
scene_I51-I74, shot farther out specifically to reduce parallax -- E11). Full investigation recorded
as E10/E11 in
[exp_dataset.md](exp_dataset.md); E11 concluded with `indoor_50` curated to its final layout:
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
(`data/indoor_50/indoor_50_events` etc.).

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
  `indoor_50` uses `dolp`, which registered better than intensity (E11). Scoring is always against
  the raw event heatmap.
- `--num-scales` and `--num-positions`: coarse-grid heights and position-grid density per axis
  (see `register.py` above). A scene costs `num_scales * num_positions**2` coarse evaluations, each
  of which resizes the full GT image and scores it; these evaluations, not reading the `.raw` file,
  set the per-scene run time (about 0.085 s per evaluation, E11). A grid that is too coarse can
  leave the fit on the grid's own boundary instead of a real optimum. `indoor_50` uses 8x20 with
  narrowed center ranges, so the evaluations are spent on a known-good region.
- `--min-center-x`/`--max-center-x`/`--min-center-y`/`--max-center-y` (GT px; `register.py`): narrow
  the center search below its default full-image range. Unset (the default) searches the full
  range.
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
`register_crop()` itself. Needs the Metavision SDK. `indoor_50` does not use a shared mapping; each
scene has its own bounded search (see the settled recipe above and E11).

### `events2pol/check_hot_pixels.py` — Complete

Checks whether `indoor_50`'s training events show the hot pixels described in **Hot pixels**
under **EVK4 Notes** in [src_recording.md](src_recording.md), since that section's "none in the patches at OFF = -10" was measured
on the `scene_b3` sweep, a different recording session, while `indoor_50` was recorded at the same
OFF = -10 (confirmed per-scene via `other_data.csv`'s `bias_diff_off`). Needs no Metavision SDK or
torch -- only h5py/numpy, plus `CROP_WINDOWS`/`ROTATION_VARIANTS`/`rotate_events_xy()` from
`phase_crop_and_augment.py`, importable without the SDK.

- **Method:** per-pixel ON/OFF event counts over the first `--window-fraction` (default 0.5) of
  each file by timestamp (events are stored in non-decreasing time order, so this is a contiguous
  prefix, read without loading the rest of the file), compared against an absolute `--min-count`
  (default 100,000). `eval_bias_configs.py`'s ratio test (`hot_pixel_masks()`: count above
  `HOT_PIXEL_FACTOR` (20) times the per-polarity median) is not used, because it degenerates on a
  full 640x480 frame: the median is 1.0 (OFF) or 0 (ON) in every one of this dataset's 72
  `cropL_rot0`/`cropR_rot0` files (every training scene, not a sample), so it would need to exceed
  5,000 -- 3-4 orders of magnitude higher than observed -- to bind tighter than `--min-count`.
  `--min-count` alone separates the two groups, since counts cluster tightly either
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

### `events2pol/check_gt_noise.py` — Complete

Estimates the temporal noise of `indoor_50`'s FLIR ground truth as `register.load_and_average_gt()`
produces it (the 25 raw mosaic frames averaged, then demosaiced into DoLP and AoP), to choose
`tau_lo`/`tau_hi` for `aop_weight()`. Frames are treated as independent. Needs only
h5py/numpy/matplotlib. Results are E17 in [exp_gt_quality.md](exp_gt_quality.md); the theory is under
**Ground-truth noise (FLIR camera)** in [further_reading.md](further_reading.md).

- `demosaic()`, `stokes()`, `dolp_aop()`: the demosaic layout, Stokes, DoLP (clipped to [0, 1]) and
  AoP ([0, pi)) steps of `load_and_average_gt()`, written to work on arrays with any leading shape.
  On scene_I65 they reproduce `load_and_average_gt()`'s DoLP and AoP exactly.
- `fit_noise_model()`: per raw pixel, mean and ddof=1 variance over the frames. Pixels with any
  frame at or below `--floor-value` (default 16, the lowest raw value in the data) are excluded,
  since the floor cuts off their noise. The rest are binned by mean (6 log bins per factor of 2,
  bins with at least 1000 pixels kept) and `var = g * mean + R` is fitted by weighted least squares
  over the bins.
- `analytic_sigmas()`: per superpixel, sigma_DoLP and sigma_AoP of the averaged GT from the fitted
  model (`(g*i + R) / n_frames` per sub-pixel), by first-order propagation with s0 noise ignored.
  It does not include the floor, so it overstates the noise of pixels that reach it.
- `bootstrap_sigmas()`: for `--bootstrap-pixels` random superpixels per scene (default 200,000),
  `--n-bootstrap` (default 200) multinomial resamples of the frames, each averaged and converted
  to DoLP and AoP; std of DoLP and circular std of AoP over resamples. Includes the floor's effect.
- `monte_carlo()`: simulated captures with known true DoLP (0-0.5), AoP (4 values) and s0 (10th,
  25th, 50th, 75th, 90th percentile of the pooled s0), with the median `g` and `R` over scenes, 2000
  trials per point; run once without and once with quantization to steps of `QUANT_STEP` = 8 (the
  raw data's step is 16, see E20 in `exp_gt_quality.md`) and clamping at the floor. Reports the mean measured DoLP minus true DoLP and the median and 90th percentile of the
  absolute AoP error.
- Model check, per scene: measured sigma of the averaged s1 and s2 (std of the per-frame values
  divided by sqrt(n_frames)) over the model's prediction, median over superpixels with no
  sub-pixel at the floor.
- Everything is at native FLIR superpixel resolution (1024x1224), before registration resampling.
- Outputs (`--output-dir`, default `data/indoor_50/gt_noise/`): `noise_model.csv` (per scene: `g`,
  `R`, fit residual, fraction of raw values at the floor, fraction of superpixels with any
  sub-pixel at the floor, mean and median s0, median analytic sigma_DoLP, the two model-check
  ratios), `monte_carlo.csv`, `histograms.npz` (pooled histograms and bin edges, for re-plotting),
  `var_vs_mean.png`, `sigma_vs_s0.png`, `sigma_aop_vs_dolp.png`, `monte_carlo.png`, and
  `summary.txt` (pooled numbers and the DoLP above which the median AoP noise stays below 15, 10,
  5, 3 and 2 degrees).

---

## Training data preparation (`indoor_50`)

Turns the curated, still-raw `indoor_50` scenes (`data/indoor_50/indoor_50_events/scene_I<N>/`:
`rotation.raw`, `positions.npy`, `ts_samples.npy`, `other_data.csv`, no `static.raw` -- the
`record_sweep.py` single-period layout) into the final, rotation-augmented, phase-voxel-ready
training set under `data/indoor_50/`, in three stages: an SDK-dependent phase/crop extraction
stage, an SDK-free rotation-augmentation stage, and an SDK-free train/validation/test split stage.

Rather than binning events by elapsed **time** (a good phase proxy only when the rotation stage
moves at constant angular velocity), this pipeline computes
each event's true **phase** (interpolated LP angle) directly from the time-synced position log --
both more principled and the only representation for which "rolling the bins" to simulate an AoP
shift is exact (see `utils/phase_voxel.py` below).

### `events2pol/phase_crop_and_augment.py` — Complete
Two subcommands in one file, `phase-crop` then `augment`, run in order as two separate stages
rather than one in-memory pass: `augment` is cheap/pure-numpy and can be re-run independently
(e.g. a different rotation scheme) without repeating `phase-crop`'s expensive `.raw` read.
`augment` runs with no SDK installed because `eval_bias_configs.load_raw_events_in_boxes()`
imports the SDK inside the function (see the module's own docstring).

#### `phase-crop` subcommand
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
  them back to the same final 640x480 shape (feed the +/-90 deg pair downstream).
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

#### `augment` subcommand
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
  for the 50-scene dataset. Each of the 8 variants of a scene has its own GT file; no GT file is
  shared between variants.

### `events2pol/utils/phase_voxel.py` — Complete
`build_phase_voxel(x, y, phase_deg, p, start_angle, num_bins, sensor_size)`: turns phase-tagged
events into a `(num_bins, H, W)` voxel grid with a **circular** temporal-bilinear kernel, instead
of one clamped to `[0, num_bins-1]` as in `events_to_voxel_torch`. With `phase_norm =
(phase_deg - start_angle) / 180 * num_bins`, `b0 = floor(phase_norm)` and `f = phase_norm - b0`,
each event adds `p * (1 - f)` to bin `b0 mod num_bins` and `p * f` to bin `(b0 + 1) mod num_bins`,
so events near both ends of the 180 deg period contribute to bin 0 and bin `num_bins - 1`
together. Both contributions are scattered in one pass (two `index_add_` calls into a flat
`num_bins * H * W` array), so the cost scales with the number of events only, not with `num_bins`
times the number of events (about 1 s for a 32.5 M-event file, CPU, one thread). For `num_bins >= 2` this matches a per-bin triangular kernel with circular distance to
float32 precision. This wraparound is exactly what makes `phase_crop_and_augment.py`'s
`augment` subcommand's "add a constant to `phase_deg`" trick equivalent to building the un-shifted voxel and rolling it
along its bin axis (verified numerically to float32 precision) -- the physical basis for the
rotation augmentation's AoP-shift simulation. `num_bins=180` is recommended (one bin per degree,
matching the sweep's own angular resolution; keeps the bin-roll-by-90-for-a-pi/2-shift identity
exact and integral).

### `events2pol/split_indoor50_scenes.py` — Complete
Splits the 50 kept scenes into training/validation/test, stratified by rig-mount group (Group A =
scene index <= 50, the closer-distance rig, 26 scenes, more parallax expected; Group B = index >
50, the farther, reset rig, 24 scenes -- see E11 in `exp_dataset.md`), and materializes the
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
  in `data/indoor_50/splits/`) -- see E13 in `exp_dataset.md`.
