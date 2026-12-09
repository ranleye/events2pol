# `src` Directory Overview

Index of every file under `src/`: status, one-sentence purpose, and the detail file that describes
it. Describes the code as it currently exists.

Status values:
- **Complete** — runs and serves its stated purpose.
- **WIP** — incomplete or non-functional.

Background on the methods referenced here is in [further_reading.md](further_reading.md).
Experiments are indexed in [experiments.md](experiments.md).

| Detail file | Contents |
|---|---|
| [src_recording.md](src_recording.md) | EVK4 and rotation-stage recording code, cost of a sweep, EVK4 notes, FLIR camera notes |
| [src_bias.md](src_bias.md) | Bias-configuration evaluation, threshold-ratio theory, open challenges of the bias analysis |
| [src_dataset.md](src_dataset.md) | FLIR GT reading and registration, `indoor_50` quality checks, training-data preparation |
| [src_training.md](src_training.md) | Model, training, inference, evaluation |

---

## [src_recording.md](src_recording.md)

- `events2pol/record_sweep.py` — Complete. Records events while the polarizer rotates through one
  180-degree period, with one fixed bias configuration.
- `events2pol/sweep_bias_configs.py` — Complete. Records a grid of bias configurations in one run.
- `events2pol/utils/record_utils.py` — Complete. Recording machinery shared by `record_sweep.py`
  and `sweep_bias_configs.py`.
- `events2pol/utils/calib.py` — Complete. Script that moves the stage to a hardcoded angle and
  prints its position in degrees, used to find the polarizer's zero angle.

## [src_bias.md](src_bias.md)

- `events2pol/eval_bias_configs.py` — Complete. Evaluates every configuration of a bias sweep for a
  set of patch sets and reports metrics per (configuration, set).
- `events2pol/utils/array_utils.py` — Complete. ON/OFF split, patch mask, phase angle and summary
  helpers; no entry of its own, its functions are described in the `eval_bias_configs.py` entry.
- `events2pol/utils/motion_utils.py` — Complete. Stepper-count-to-angle conversion, position
  smoothing and velocity; no entry of its own, mentioned in the `eval_bias_configs.py` entry.

## [src_dataset.md](src_dataset.md)

- `events2pol/register.py` — Complete. Function library for registering FLIR GT to an event-count
  heatmap's field of view.
- `events2pol/register_sweep.py` — Complete. Registers one shared FLIR capture to every
  configuration of a bias sweep and reduces the results to one mapping.
- `events2pol/utils/FLIR_utils.py` — Complete. Reads FLIR captures into linear Stokes parameters,
  DoLP and AoP.
- `events2pol/utils/image_utils.py` — Complete. `crop_and_resize()` and `mutual_information()`;
  no entry of its own, its functions are described in the `register.py` entry.
- `events2pol/utils/read_aop.py` — Complete. Script that computes and plots AoP for one hardcoded
  FLIR capture.
- `events2pol/check_registration.py` — Complete. Registers each `indoor_50` scene's own GT to its
  own recording, independently per scene.
- `events2pol/apply_shared_registration.py` — Complete. Applies one fixed registration to every
  scene, without a search, for visual checks.
- `events2pol/check_hot_pixels.py` — Complete. Checks whether the `indoor_50` training events show
  EVK4 hot pixels.
- `events2pol/check_gt_noise.py` — Complete. Estimates the temporal noise of the `indoor_50` GT.
- `events2pol/phase_crop_and_augment.py` — Complete. Extracts phase-tagged crops (`phase-crop`)
  and writes the rotation-augmented training files (`augment`).
- `events2pol/utils/phase_voxel.py` — Complete. Builds the phase-binned voxel grid with a circular
  temporal kernel.
- `events2pol/split_indoor50_scenes.py` — Complete. Splits the 50 kept scenes into
  training/validation/test, stratified by rig-mount group.
- `events2pol/utils/table_utils.py` — Natural sort and table printing helpers; not imported by any
  file in `src/`. No detail entry; status not assessed.

## [src_training.md](src_training.md)

- `events2pol/events2pol_unet/model/model.py` — Complete. UNet architectures; `train.py` trains
  `UNet_v2`.
- `events2pol/train.py` — Complete. Trains `UNet_v2`.
- `events2pol/eval.py` — Complete. Evaluates a checkpoint on the test set.
- `events2pol/visualize_prediction.py` — Complete. Plots GT against predicted DoLP and AoP for one
  events file.
- `events2pol/utils/eval_utils.py` — Complete. Metric and display functions used by `eval.py` and
  `visualize_prediction.py`.
- `events2pol/utils/train_vs_val_loss.py` — Complete. Script that plots training and validation
  loss from checkpoints in a hardcoded directory.
- `events2pol/events2pol_unet/events_contrast_maximization/` — Complete. Vendored third-party
  contrast-maximization code (Stoffregen et al.).
- `events2pol/compute_voxel_rms.py` — Computes the voxel-normalization constant `voxel_rms` over
  the training split, with hot pixels masked. No detail entry; status not assessed.

---

## Package files

`events2pol/__init__.py`, `events2pol/utils/__init__.py`,
`events2pol/events2pol_unet/__init__.py`, `events2pol/events2pol_unet/model/__init__.py`,
`events2pol/events2pol_unet/events_contrast_maximization/__init__.py`, and
`events2pol/events2pol_unet/events_contrast_maximization/utils/__init__.py` are all empty. They
exist to make the directories importable packages.
