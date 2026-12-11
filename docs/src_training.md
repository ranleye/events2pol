# Model, training, inference, evaluation

The network, its training and evaluation scripts, and their utilities.

Index of all files: [src_overview.md](src_overview.md).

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
- `UNet_v2`: three residual encoder stages (64/128/256 channels), 512-channel bottleneck at 1/8
  resolution. 8.89 M parameters at `num_bins` 180.
- `UNet_v3`: `UNet_v2` with a fourth residual encoder stage (64/128/256/512 channels) and a
  matching decoder stage; 512-channel bottleneck at 1/16 resolution (30x40 for a 480x640 input).
  The theoretical receptive field is about twice that of `UNet_v2`. 23.45 M parameters at
  `num_bins` 180.
- `MODEL_ARCHS`: dict from architecture name to class (`'UNet_v2'`, `'UNet_v3'`), used by
  `train.py`'s `--model` and `eval.load_model()`.

### `events2pol/train.py` — Complete
Trains the architecture chosen with `--model` (default `UNet_v2`).

- `--model` takes a name from `MODEL_ARCHS`. Checkpoints store it as `'model'`. On `--resume`, a
  `--model` that differs from the checkpoint's raises `ValueError`; a checkpoint without the key
  is treated as `UNet_v2`.

- `EventsToPolDataset` reads phase-tagged, flat V2E-schema `.hdf5` files (as written by
  `phase_crop_and_augment.py`'s `augment` subcommand) and converts events to voxel grids with
  `utils/phase_voxel.build_phase_voxel()` -- binning by interpolated LP-angle **phase**, not
  elapsed time, since the events come from a controlled polarizer sweep and phase is both more
  principled and (via `build_phase_voxel()`'s circular wraparound) augmentation-compatible. Each
  `.hdf5`'s own basename (without extension) is both its scene/variant name and the GT filename it
  must match 1:1: every rotation-augmented variant has its own GT file, never one shared across
  variants of the same physical scene, so discovery needs no scene-grouping regex.
- Loading one (events, GT) pair is done by the module-level `load_example()`, which
  `EventsToPolDataset.__getitem__` calls and which `visualize_prediction.py` also uses. It builds
  the phase voxel, divides it by `voxel_rms` if given, and converts the GT to
  `[DoLP, sin(2*AoP), cos(2*AoP)]`.
- Discovery itself is a flat glob (`glob.glob(os.path.join(events_root, '*.hdf5'))` under
  `data_dir/<subset>/`) paired by exact scene-name match against `gt_dir/<subset>/<scene_name>.npy`
  -- scenes with no matching GT file are silently skipped, not errored. `self.scenes` entries are `(events_path, gt_path, scene_name)`
  3-tuples -- `eval.py`'s per-scene output naming reads that 3rd element
  (`test_dataset.scenes[idx][2]`) directly rather than deriving a name from
  `os.path.dirname(events_path)`, which would collapse to one name for every file under this flat
  layout and silently overwrite each other's output.
- `--num_bins` default is 180 (one phase bin per degree of the 180 deg sweep).
- Trains against the `'training'` subset and evaluates `'validation'` every epoch (`val_loss` in
  the printed/saved-checkpoint metrics); **never reads `'test'`**, which is reserved for a single
  `eval.py` run on whichever checkpoint is chosen from the validation-loss curve (checkpoint
  selection itself is manual -- every epoch's checkpoint records its own `avg_val_loss`, and
  nothing here auto-picks a "best" one).
- `compute_loss()` returns `(loss, loss_dolp, loss_aop)`; the two components are detached and
  only logged. Each epoch prints, after the `Epoch N: train_loss=... val_loss=... lr=...` line, a
  `components:` line with the epoch averages of `loss_dolp` and `loss_aop` (radians) over all
  training and all validation batches. They are averaged per batch like the totals, so
  `val_loss = val loss_dolp + aop_loss_weight * val loss_aop` exactly. Checkpoints store them as
  `avg_loss_dolp`, `avg_loss_aop`, `avg_val_loss_dolp`, `avg_val_loss_aop`. `--debug_loss` still
  prints the components of the first training and first validation batch only.
- `--save_every N` (default 1) saves a checkpoint every N epochs. The final epoch is always saved,
  whether or not `--num_epochs` is a multiple of N.
- The AoP loss weight is a linear ramp in GT DoLP from 0 at `--tau_lo` (default 0.08) to 1 at
  `--tau_hi` (default 0.12). The defaults come from the GT noise measurement (E17 in
  [exp_gt_quality.md](exp_gt_quality.md)): the median AoP noise of the GT is about 20 deg at DoLP 0.08 and
  about 15 deg at 0.12; 60% and 37% of GT pixels lie at or above them.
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
  scheduler state gets a fresh scheduler starting from its lr,
  built from the passed arguments or the defaults, with a warning. The resume printout shows the
  effective schedule settings. A warning is also printed if `voxel_rms`, `tau_lo`, `tau_hi`,
  `aop_loss_weight` or `seed` differ from the checkpoint's recorded values.
- `--seed` (default 0) seeds Python's `random`, NumPy and torch (including CUDA) before the model
  is built, which fixes weight initialization. The training `DataLoader` takes its shuffle order
  from its own `torch.Generator`, reseeded with `seed + epoch` at the start of every epoch, so the
  order of an epoch depends only on the seed and the epoch number and is the same after a resume.
  The seed is saved in each checkpoint (`'seed'`). GPU kernels that are not deterministic (for
  example the backward pass of the decoder's bilinear `F.interpolate`) are not controlled, so
  two runs with the same seed are not bit-identical.

### `events2pol/eval.py` — Complete
Evaluates a checkpoint against the test set (the `'test'` subset of `EventsToPolDataset`, the only
script that reads it). Writes `eval_results.csv` (one row per scene) to `--output_dir` and one
2x3 figure per scene to `<output_dir>/eval_images/<checkpoint>_<scene>.png`.

- `voxel_rms`, `tau_lo` and `tau_hi` are read from the checkpoint; a checkpoint without these
  keys raises `KeyError`.
- DoLP metrics, over all pixels: SSIM, PSNR and MAE.
- AoP metrics, in degrees, from the raw (sin, cos) outputs via `circular_error_from_vectors()`
  (the same formula as the training loss): mean (`mce_aop_*`) and median (`median_ce_aop_*`)
  circular error. `_raw` uses all pixels. `mce_aop_masked` is weighted by `aop_weight()` (the
  training loss's GT DoLP ramp from `tau_lo` to `tau_hi`); `median_ce_aop_masked` uses pixels with
  GT DoLP above `tau_lo`, and is `NaN` if there are none.
- Figure: GT DoLP, predicted DoLP and DoLP difference (top row); GT AoP, predicted AoP and AoP
  difference in radians (bottom row). AoP is displayed as `0.5 * atan2(sin, cos)` shifted to
  [0, pi). With `--mask` (default; `--no-mask` disables), AoP pixels with DoLP at or below
  `tau_lo` are transparent: GT AoP and the AoP difference are masked by GT DoLP, predicted AoP by
  predicted DoLP.
- Difference images (prediction minus GT; AoP wrapped to [-pi/2, pi/2)) use symmetric colour
  limits at the `DIFF_PERCENTILE`-th percentile (99) of the absolute difference, computed by
  `diff_display_scale()`; pixels beyond it saturate. The DoLP scale uses all pixels. The AoP scale
  uses the GT-masked pixels when `--mask` is on, all pixels otherwise. Each panel title states its
  scale (AoP in radians and degrees). If no pixel is selected or the percentile is 0, the limits
  fall back to +/-1 (DoLP) and +/-pi/2 (AoP).
- `--device` takes a GPU index or `cpu`. `load_model()` builds the class named by the
  checkpoint's `'model'` key (`UNet_v2` if the key is missing) and is also used by
  `visualize_prediction.py`.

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
Metric and display functions used by `eval.py` (`shift_aop_range()` is also used by
`visualize_prediction.py`).

- `rmse()`, `psnr()` (`max_val` default 1.0), `mae()`: standard image metrics over all pixels.
- `aop_weight()`: the training loss's AoP weight, a linear ramp in GT DoLP from 0 at `tau_lo` to
  1 at `tau_hi`.
- `circular_error_from_vectors()`: per-pixel circular AoP error in radians from raw
  (sin(2*AoP), cos(2*AoP)) pairs. The predicted pair is normalized to unit length; the error is
  `|0.5 * atan2(cross, dot)|`, as in the training loss.
- `shift_aop_range()`: maps AoP from `[-pi/2, pi/2]` to `[0, pi)` for display.
- `diff_display_scale()`: symmetric colour limit for a signed difference image, the given
  percentile (default 99) of the absolute difference over an optional boolean mask. Returns
  `fallback` if no pixel is selected or the percentile is 0.

### `events2pol/utils/train_vs_val_loss.py` — Complete
Module-level script with no functions. Reads `avg_loss` and `avg_val_loss` from every checkpoint
in a hardcoded directory and plots both against epoch number.

### `events2pol/events2pol_unet/events_contrast_maximization/` — Complete
Vendored third-party contrast-maximization code (Stoffregen et al.).

- `utils/event_utils.py`: event-array helpers. `events_to_voxel_torch()` is a time-based
  voxelizer; `EventsToPolDataset` (`train.py`) voxelizes by phase instead, via
  `utils/phase_voxel.build_phase_voxel()`, which does not use this module. `events_to_voxel_torch()` itself has no caller in this
  project; kept as-is since removing vendored third-party code is out of scope. The rest of this module (voxel variants, timestamp
  images, flow warping, HDF5 readers, hot-pixel masking) is unused by this project.
  - `events_to_voxel_torch()` creates its `zeros` tensor on `t_norm`'s device
    (`torch.zeros(t_norm.size(), device=t_norm.device)`), so it runs on GPU as well as CPU.
  - **Performance gotcha (not fixed -- inherent to this implementation)**: its temporal-bilinear
    path re-scans and scatters the *entire* event array once per bin, i.e. **O(num_bins x
    n_events)**, not windowed per bin. For a real recording (tens of millions of events) at
    `num_bins=600` that's tens of billions of scatter-add ops -- near-instant on GPU, but can hang
    for a very long time on CPU. No script in this project calls it; the cost applies if it is used
    on a full recording.
- `utils/objectives.py`, `utils/warps.py`, `utils/events_cmax.py`: contrast-maximization
  objective functions, warp models, and optimization drivers. Not used by this project.

### `events2pol/compute_voxel_rms.py` — Complete
Computes the voxel-normalization constant: the RMS over every element (bins x H x W, zeros
included) of every voxel in the training subset, with hot pixels zeroed first so that they do not
set the scale. `train.py` reads the result through its required `--voxel_rms_path`, divides the
training and validation voxels by it, and stores it in the checkpoint, from which `eval.py` reads
it for the test voxels. Validation and test data therefore do not affect the normalization.
Needs torch, not the Metavision SDK.

- `load_hot_pixels()` reads `--hot_pixels_csv` (default `data/indoor_50/hot_pixels.csv`, written by
  `check_hot_pixels.py`) and keeps the rows whose `confidence` is in `--confidence_tiers` (default
  `high` and `medium`).
- `to_local_coords()` maps one sensor coordinate to its stored (x, y) in one (window, rotation)
  training file, with the transform `phase_crop_and_augment.py`'s `augment_window()` applies:
  subtract the window's `CROP_WINDOWS` offset, return `None` if the pixel is outside the window,
  then apply `rotate_events_xy()` with that variant's `k`. `precompute_hot_pixel_locals()` does
  this for all 8 (window, rotation) combinations in `ROTATION_VARIANTS` and stores the results as
  index tensors.
- `HotPixelMaskedDataset` subclasses `train.py`'s `EventsToPolDataset` with `voxel_rms` left at
  `None`. For each sample it reads the window and rotation from the scene name
  (`parse_window_rotation()`, e.g. `scene_I16_cropL_rot0`) and sets the voxel to 0 at that
  variant's hot-pixel locations.
- `main()` iterates the training subset in a DataLoader, accumulates `sum(voxel**2)` and the
  element count in float64, and writes `rms = sqrt(sum_sq / count)` to `--output` (default
  `data/indoor_50/voxel_rms.json`), together with the settings and counts used and the UTC time.
- Hot pixels are masked only for this computation; the voxels `train.py` and `eval.py` give the
  model are not masked.
- `--num_bins` (default 180) must match `train.py`'s `--num_bins`. Default input directories:
  `data/indoor_50/splits/events` and `data/indoor_50/splits/gt`.
