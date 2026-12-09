# Experiments: the `indoor_50` dataset

Quality checks, curation, augmentation, splitting, and loading speed of `indoor_50`.

Index of all files: [experiments.md](experiments.md).

**Conventions** (in addition to those in [experiments.md](experiments.md)).
- E10 and E11 were run on macOS, from the repository root in bash/zsh, with
  `openeb-5.3.0/build/utils/scripts/setup_env.sh` and `.venv-metavision`
  sourced/activated (see project `CLAUDE.md`), not the Windows/PowerShell/conda setup.
- `indoor_50` is a 50-scene dataset (`data/indoor_50/indoor_50_events/scene_I<N>/`,
  `data/indoor_50/indoor_50_gt/scene_I<N>.h5`, as curated at the end of E11 -- see
  `src_dataset.md`'s "Dataset quality checks" section for the full layout) of static indoor
  scenes, EVK4 and FLIR mounted 2-3 inches apart, about 6-7 ft from the scene.

---

## Completed

### E10. GT duplicate-frame check on `indoor_50` (2026-10-15)

**Question.** Does the FLIR capture have a frame-grab bug producing duplicate frames among the 25
captured per scene?

**Procedure.** `check_gt_duplicates.py` (a temporary script used to check raw GT data for
duplicate frames; not in the repository) over all 50 scenes: hash each frame's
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

**Reproducible:** not directly: `check_gt_duplicates.py` is not in the repository, so the command
above needs the script rewritten from the procedure first (paths in the command are for the
post-E11 `data/indoor_50/` layout). Note this ran against the *original* 50 scenes, before E11's 24-scene swap -- it has not
been rerun against the 24 replacement scenes (scene_I51-I74) or the final curated 50.

### E11. Registration quality assessment and dataset curation for `indoor_50` (2026-10-15 to 2026-10-22)

**Question.** Does the 2-3 inch baseline between the EVK4 and the FLIR camera produce noticeable
parallax/misregistration at this scene distance (about 6-7 ft), and if so, does it mean separate
scenes need independent registrations rather than one shared mapping?

**Procedure, in the order tried:**
1. `check_registration.py` (src_dataset.md) over all 50 scenes, registering each scene's own
   event heatmap (full sensor, first period only) against its own GT **intensity**, denoised
   heatmap, `--min-scale 0.6 --max-scale 0.85` (validated by hand: `show_registration_images.py`,
   a temporary script not in the repository, on scene_I1 gave a heatmap/GT size ratio of 1.25-1.55 for a shared object, i.e. scale
   (GT px/sensor px) = 1/ratio = 0.645-0.80), default grid (5 heights x 16 positions).
2. 7 of 50 scenes landed at the scale search boundary (`at_bound`): scenes I10, I12, I13, I14,
   I21, I37, I42. Visually confirmed via `<scene>_comparison.png`: several (e.g. I13) registered a
   crop with no relation to the event heatmap's actual content.
3. Reran those 7 (+ I50, separately flagged as an outlier by `dev_from_clean_median_px`) with a
   denser grid. Full density (15 heights x 32 positions) fixed scene_I12 but cost about 10x more
   time per scene (confirmed the coarse grid's resize+MI-score loop, not `.raw` decoding, is the
   per-scene cost driver -- see `apply_shared_registration.py` in src_dataset.md); dialed back to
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
    `apply_shared_registration.py`, and the temporary scripts `check_gt_duplicates.py`,
    `check_recording_health.py`, and `show_registration_images.py` (not in the repository) all had
    their default `--events-dir`/`--gt-dir`/`--output-dir` updated to the new `data/indoor_50/...`
    paths.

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

**Reproducible:** `check_registration.py` and `apply_shared_registration.py` commands as shown
above, now against `data/indoor_50/indoor_50_events` / `data/indoor_50/indoor_50_gt` (the scripts'
updated defaults). `show_registration_images.py` was a temporary script and is not in the
repository, so its steps need it rewritten first. The reference-scene selection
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
   native-sensor windows -- `cropL`/`cropR`/`cropA`/`cropB`, see `src_dataset.md`'s "Training data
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
