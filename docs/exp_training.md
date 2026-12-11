# Experiments: training

Overfit tests, screening runs, and planned training runs on `indoor_50`.

Index of all files: [experiments.md](experiments.md).

**Conventions** (in addition to those in [experiments.md](experiments.md)).
- Training and evaluation run on a remote Linux machine (shared cluster, 4 CPUs
  guaranteed, with a GPU), in bash from the repository root with the project's `.venv` activated
  (`pip install -e .`, which installs `opencv-python-headless`; the GUI build fails there for lack
  of `libGL.so.1`). DataLoaders use `--num_workers 4`.
- `indoor_50` is a 50-scene dataset (`data/indoor_50/indoor_50_events/scene_I<N>/`,
  `data/indoor_50/indoor_50_gt/scene_I<N>.h5`, as curated at the end of E11 -- see
  `src_dataset.md`'s "Dataset quality checks" section for the full layout) of static indoor
  scenes, EVK4 and FLIR mounted 2-3 inches apart, about 6-7 ft from the scene.

---

## Completed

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
`scene_I68_cropL`, `scene_I73_cropA`), both rotation variants of each, 10 files in all. They were
chosen from the training split as two crops with mostly high GT DoLP, two with mostly low GT DoLP,
and the crop with the fewest events.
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
  (src_training.md, `train.py`); E19 uses them. A large effect is not expected: `loss_dolp`
  (about 0.044-0.048) is close to the L1 that GT noise alone gives (about 0.8 x sigma_DoLP, about
  0.035-0.04 from E17).

**Reproducible:** the training runs, with the settings above (seeded; GPU nondeterminism gives
similar, not identical, numbers). The trend and noise estimate and the scheduler simulation used
temporary scripts.

### E19. Loss components at AoP loss weights 1.0 and 0.6 (2026-12-04)

**Question.** Does `--aop_loss_weight` 0.6 lower the epoch-averaged validation `loss_dolp`, or
change `loss_aop`, compared with 1.0? E18 had only single-batch components and could not tell.

**Procedure.** Remote machine, `OF=data/indoor_50/splits`, current `train.py` (prints a
`components:` line per epoch). Each E18 run's epoch-20 checkpoint was resumed for one epoch at its
own weight, with a separate output directory:
```
python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --voxel_rms_path data/indoor_50/voxel_rms.json --output_dir checkpoints/screen_lr_5En4_temp1 \
  --num_epochs 21 --lr_factor 0.5 --lr_patience 6 --lr_threshold 5e-3 --debug_loss \
  --resume checkpoints/screen_lr_5En4/e2p_unet_epoch020.pth 2>&1 | tee screen_lr_5En4_temp1.log

python -m events2pol.train --data_dir $OF/events --gt_dir $OF/gt \
  --voxel_rms_path data/indoor_50/voxel_rms.json --output_dir checkpoints/screen_aop_0p6_temp1 \
  --num_epochs 21 --aop_loss_weight 0.6 --debug_loss \
  --resume checkpoints/screen_aop_0p6/e2p_unet_epoch020.pth 2>&1 | tee screen_aop_0p6_temp1.log
```
Both logs report the schedule factor 0.5, patience 6, threshold 5e-3 (relative); epoch 21 ran at
the resumed LR of 5e-4 in both, so the schedule settings did not affect the result. Seed 0,
other settings `train.py` defaults.

**Results** (epoch 21, epoch-averaged components; `loss_aop` in radians):

| weight | train loss_dolp | train loss_aop | val loss_dolp | val loss_aop | val_loss |
|---|---|---|---|---|---|
| 1.0 | 0.03916 | 0.55022 | 0.03896 | 0.58411 | 0.62307 |
| 0.6 | 0.03761 | 0.54987 | 0.03808 | 0.59281 | 0.39377 |

- Weight 0.6 vs. 1.0: validation `loss_dolp` 0.00088 lower (2.3%), validation `loss_aop` 0.0087
  rad higher (1.5%, about 0.5 deg).
- Both differences are smaller than the run-to-run variation of E18 (up to 0.0032 in `val_loss`
  between separate runs from the same checkpoint).

**Takeaways.**
- Weight 0.6 gives no measurable benefit. `--aop_loss_weight` stays at 1.0 for P5.
- Validation `loss_dolp` is 0.038-0.039 at both weights, within the 0.035-0.04 that GT noise alone
  gives (E17, E18), so there is little DoLP loss left for any weight change to remove.
- The two checkpoints come from separate 20-epoch histories, so this compares the two runs' states
  after one more epoch each, not the effect of the weight within one epoch.

**Reproducible:** yes, with the commands above, from the E18 epoch-20 checkpoints (GPU
nondeterminism gives similar, not identical, numbers).

---

## Planned

### P5. First training run on the full `indoor_50` split

**Question.** How well does UNet_v2 generalize when trained on the full seed-1 split (E13), as
measured by validation loss and, for the chosen checkpoint, `eval.py` on `test/`?

**Procedure.** `OF=data/indoor_50/splits`, with the same `train.py` command form as E15/E16
(`--data_dir $OF/events --gt_dir $OF/gt --voxel_rms_path data/indoor_50/voxel_rms.json --tau_lo
0.08 --tau_hi 0.12`, the defaults since E17) and an explicit `--seed`. The startup line should read `Training scenes: 288
|  Val scenes: 56`; other counts mean the remote machine's symlinks do not match E13's split.
Expected epoch time is about 6-7 minutes with 4 workers (344 files, about 4.5 s per sample per
worker from E14). Schedule from E18: `--lr 5e-4 --lr_factor 0.5 --lr_patience 5 --lr_threshold
5e-3`, optionally `--min_lr` about 5e-5. `--aop_loss_weight` stays at 1.0 (E19). Choose the checkpoint from the validation curve, then run `eval.py` once on `test/`.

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

### P8. Deeper UNet (`UNet_v3`) on the full `indoor_50` split

**Question.** Does `UNet_v3` reach a lower validation loss than `UNet_v2` on the full seed-1 split
(E13), by more than the spread between seeds?

`UNet_v3` is `UNet_v2` with a fourth encoder/decoder level at the same widths (src_training.md,
`model.py`): 23.45 M parameters against 8.89 M, and about twice the theoretical receptive field
(about 230 px against 110 px). The motivation is the sparse input: at these biases most pixels
fire 0-2 events over the sweep (E15), so the polarization of a pixel has to be estimated from its
neighbours, and a larger receptive field gives the network more of them. Kernel size was not
increased instead: 5x5 convolutions cost about 2.8 times as much per layer, mostly at full
resolution, and increase the receptive field less than an extra level. Against the change: in the
P5 runs, validation loss rises after its minimum while training loss keeps falling, so more
parameters may widen the gap between them instead of lowering validation loss.

**Procedure.** As P5, with `--model UNet_v3`, at the same seeds as the P5 runs (0, 42, 196), for
about 50 epochs:
```
python -m events2pol.train --model UNet_v3 --data_dir $OF/events --gt_dir $OF/gt \
  --voxel_rms_path data/indoor_50/voxel_rms.json --output_dir checkpoints/<run> \
  --lr 5e-4 --lr_factor 0.5 --lr_patience 5 --lr_threshold 5e-3 --seed <seed> \
  2>&1 | tee <run>.log
```
The startup lines should read `Model: UNet_v3` and `Total parameters: 23,449,219`. Compare, per
seed and across seeds, the lowest validation loss, its epoch, and the epoch-averaged components
(`loss_dolp`, `loss_aop`) at that epoch, with those of the P5 run with the same seed. Also compare
the training loss at the same epochs, to see whether the extra capacity lowers training loss,
validation loss, or both.

**Expected result.** If the receptive field limits the AoP estimate, validation `loss_aop` falls
by more than the seed-to-seed spread of P5; `loss_dolp` is expected to stay near the GT-noise level
(E19). If training loss falls and validation loss does not, capacity is not the limit.
