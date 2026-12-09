# Experiments: ground-truth quality

Noise and zero-light level of the FLIR ground truth.

Index of all files: [experiments.md](experiments.md).

**Conventions** (in addition to those in [experiments.md](experiments.md)).
- `indoor_50` is a 50-scene dataset (`data/indoor_50/indoor_50_events/scene_I<N>/`,
  `data/indoor_50/indoor_50_gt/scene_I<N>.h5`, as curated at the end of E11 -- see
  `src_dataset.md`'s "Dataset quality checks" section for the full layout) of static indoor
  scenes, EVK4 and FLIR mounted 2-3 inches apart, about 6-7 ft from the scene.

---

## Completed

### E17. Noise of the `indoor_50` ground truth (2026-11-16)

**Question.** How much does the GT that `register.load_and_average_gt()` produces (25 raw mosaic
frames averaged, then demosaiced) change from one capture to the next, as a function of DoLP and
brightness? `aop_weight()` ramps the AoP loss from 0 at GT DoLP `tau_lo` to 1 at `tau_hi`
(0.03 and 0.07 in E15/E16, not based on a noise measurement); this measures what those values
mean and gives a basis for choosing new ones.

**Data.** The 50 `data/indoor_50/indoor_50_gt/scene_I<N>.h5` files: `camera/frames` (25, 2048,
2448, 1) uint16, integration time 25 us in every frame of every scene, 25 frames over 0.90 s
(38 ms apart). Gain is not recorded. Raw values come in steps of 16 with a minimum of 16 (E20).
Frames are treated as independent.

**Procedure.** `check_gt_noise.py` (src_dataset.md), run locally (Windows, `.venv`, no Metavision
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
  regions is too low. Clamp or black-level offset: see E20.

**Reproducible:** yes, with the command above (seeded). Output in `data/indoor_50/gt_noise/`.

### E20. Zero-light level of the FLIR camera (dark frames and exposure series) (2026-12-04 to 2026-12-08)

**Question.** Every raw FLIR value is at least 16 (E17). Where is the zero-light level `b`, the raw
value a pixel would read with no light, before the floor? `load_and_average_gt()` uses `b` = 0.
- If `b` > 0 (a black-level offset above 0 DN), each raw value contains `b` DN that is not light.
  This adds `2b` to `s0` but nothing to `s1` or `s2` (it cancels in the differences), so GT DoLP is
  too low.
- If `b` < 0, raw values read `|b|` DN low, `s0` is too small by `2|b|`, and GT DoLP is too high.
- In both cases the error grows in dark pixels, and AoP does not change.

Supporting questions: is the zero-light level the same for every pixel, and how large is the
temporal read noise.

**Data.**
- *Dark frames* (2026-12-04): three lens-capped captures,
  `data/gt_raw/FLIR Mono Polarization/dark_frame_{0,1,2}.h5`, 25 frames each (75 in all), same
  layout as the `indoor_50` GT files. Integration time 24.998 us in every frame, the same as
  `indoor_50`. The camera was not warmed up before these captures.
- *Exposure series* (2026-12-07): `data/gt_raw/FLIR Mono Polarization/exposure_series/`, 25 frames
  per file.
  - Light source: Thorlabs IS200-4 integrating sphere (uniform, unpolarized output), driven by a
    Thorlabs DC2200 LED controller (DC). The sphere port faced the lens about one inch away, with
    the room lights on.
  - Captures `lv1_*`, `lv2_*` and `lv3_*`, at controller brightness 0.6%, 0.4% and 0.2%.
    - Exposures were 25, 400, 50, 200, 100 and 25 us, in that order. The second 25 us capture is
      `*_25_2`.
  - Lens-capped darks `lvD_*` at 25, 50, 100, 200 and 400 us.
  - The camera was warmed up first.
- Camera settings for all captures: Mono16, ADC gain 0, no automatic settings. The capture GUI does
  not expose a black-level setting, and the files do not record gain or black level.

**Procedure.** Temporary scripts, run locally with the project `.venv` (no Metavision SDK).

1. *Effect of a hypothetical offset* (`offset_effect.py`). For every `indoor_50` scene, average
   the 25 raw frames as `load_and_average_gt()` does. Subtract `b` (results clipped at 0.5 DN),
   demosaic, and recompute DoLP. Report:
   - the median over scenes of each scene's median DoLP;
   - the share of superpixels with DoLP >= 0.08 and >= 0.12;
   - for superpixels with DoLP(b=0) > 0.02, the median of DoLP(b) / DoLP(0) in bands of measured
     `s0` with edges 0, 52, 93, 170 (the pooled 25th/50th/75th percentiles from E17).

   Run for `b` = 4, 8, 14, 16, -8 and -17. The same pass counts raw values that are not multiples
   of 16 or of 8.
2. *First look* (`dark_meta.py`): file layout, integration time, share of values at each level.
3. *Model-free checks and a Gaussian model* (`dark_analysis.py`):
   - Share of values not a multiple of 16.
   - Per pixel, the number of frames (of 75) at each level: 16, 32, 48, >= 64.
   - Hot pixels: 75-frame mean >= 64 DN; also per capture, to check they persist. Hot pixels are
     excluded from everything below.
   - Fixed pattern. Per pixel, `k` = frames at 32 or above. Three statistics:
     - the variance of `k` across pixels divided by the binomial variance `75 p (1 - p)`, which is 1
       if every pixel has the same zero level;
     - the Pearson correlation of per-pixel `k` between captures, which is 0 if the differences
       between pixels are only noise;
     - the variance of row means and column means divided by the per-pixel variance of `k` over the
       number of pixels averaged, which is 1 if pixels are independent.
   - A model `x = b + o + n`:
     - The reported value `x` is rounded to the nearest multiple of 16 and clamped at 16, so the
       levels are `x < 24`, `24-40`, `40-56` and `>= 56`.
     - `o` is a fixed per-pixel offset, Gaussian with width `sigma_fp`. `n` is Gaussian temporal
       noise with width `sigma_t`.
     - Fitted by maximum likelihood on each pixel's four counts: pixels with the same counts
       grouped, `o` integrated with 60-point Gauss-Hermite quadrature, Nelder-Mead from three
       starting points.
     - Also a pooled fit of `b` and one total width to the pooled level shares. Repeated for each
       polarizer sub-pixel position.
     - This script groups pixels with the same int16 overflow as step 4 (see there), so its fitted
       numbers are affected. It was not rerun, because the model was rejected anyway. The
       fixed-pattern statistics and the pooled fit do not use that grouping.
   - Rounding convention: with floor rounding instead, the fitted `b` would be 8 DN higher and
     averaging would bias scene values 8 DN low. So the `b` to subtract from averaged scene values
     is the same under either convention.
4. *Free offset distribution* (`dark_npmle.py`). Same model, but the distribution of `o` over pixels
   is not assumed Gaussian: weights on a 1-DN grid from -20 to 70 DN, fitted by EM (nonparametric
   maximum likelihood).
   - Temporal noise is Student-t with `df` in {1, 1.5, 2, 3, 5, 10, 30, inf (Gaussian)} and scale
     3 to 12 DN in steps of 0.5.
   - EM stops when the log-likelihood gains less than 0.01 per iteration (maximum 3000 iterations),
     each fit starting from the previous scale's result. The best `df`'s scale is then refined in
     steps of 0.1.
   - Run for all pixels, then for even rows (0 and 45 degree sub-pixels) and odd rows (135 and 90
     degree) at the best `df`.
   - Model checks: predicted vs. observed level shares, and histograms of per-pixel frames at 32 or
     above and at 48 or above.
   - Cross-check with E17: with an offset, E17's fitted `R` should equal
     `noise variance + 16^2/12 - g*b`, with `g` = 6.74.
   - Pixels with the same four counts are grouped by encoding the counts as one integer. The counts
     are stored as int16, and in an earlier version of the script NumPy kept the term
     `76^2 * count(>= 64)` in int16. It overflowed for the 12,488 non-hot pixels with 6 or more
     frames at >= 64, which then decoded to negative counts and inflated the likelihood of
     thin-tailed noise. All results below are from the corrected script, which casts the counts to
     int64.
5. *Contaminated Gaussian noise* (`dark_contam.py`, reuses step 4).
   - The temporal noise is `(1 - eps) * N(0, s) + eps * N(0, s_wide)`.
   - Grid: `eps` in {0, 0.002, 0.005, 0.01, 0.02}, `s_wide` in {12, 16, 20} DN, `s` 6.0 to 7.0 DN in
     steps of 0.25.
   - Run for all pixels, then for even and odd rows with the best shape from all pixels.
6. *Exposure series, first look* (`expo_look.py`). Per capture:
   - set and actual integration time and capture duration;
   - per-frame mean and its standard deviation over the 25 frames;
   - percentiles of the per-pixel 25-frame mean, share of values at 16, and maximum value.

   The per-pixel means are cached for steps 7 and 8.
7. *Per-pixel lines against exposure time* (`expo_fit.py`).
   - Drift correction: each light level's captures are divided by a brightness factor, linear in
     time, set by the two 25 us captures.
   - Per pixel and level, a weighted line fit (weights 1/mean) of the mean against exposure time
     over 25 (average of both captures), 50, 100, 200 and 400 us. Points with mean > 30000 DN are
     skipped. A pixel is used if at least 3 points remain, its 25 us mean is >= 100 DN, and it is
     not hot (25 us lens-capped mean > 32 DN).
   - The intercepts `a` are binned by slope `k`, and a line `a = b + c*k` is fitted through the bin
     medians. `c` collects an exposure-time offset and residual drift.
8. *Light-level pairs at fixed exposure* (`expo_ratio.py`).
   - For two levels A and B at the same exposure, each pixel has `v_A = b + s*I_A` and
     `v_B = b + s*I_B`, where `s` is the pixel's share of the light. So `v_A = b*(1 - r) + r*v_B`,
     with `r = I_A / I_B` the same for every pixel, and `b = intercept / (1 - r)`.
   - The sphere's falloff toward the edge of its port provides pixels over a wide range of `s`.
   - Pixels are binned by `v_B` (log-spaced bins), with `v_B` >= 64 DN, `v_A` < 30000 DN and hot
     pixels excluded. A line is fitted through the bin medians, weighted by sqrt(pixels per bin).
   - Fitted over the full range of `v_B` and over `v_B` 64-600 DN, close to GT values. The 25 us
     value of each level is the average of its two captures.
   - Run for pairs lv1/lv3, lv2/lv3 and lv1/lv2 at 25, 50, 100 and 200 us, for all pixels, each
     sub-pixel position, and even and odd rows.

**Results.**

*Raw data (dark frames).*
- Values not a multiple of 16: about 1.5e-6 in the dark captures, 5.5e-6 over all 50 scenes; all
  of them are multiples of 8. The raw step is 16, not 8 as E17 stated (corrected there).
- Share of dark values at 16 / 32 / 48 / >= 64: 93.6% / 6.0% / 0.32% / 0.066%, the same to within
  0.1 percentage point in all three captures (scene_I65 for comparison: 43.4% / 22.0% / 12.2% /
  22.4%). Mean 17.1 DN in each capture.
- Hot pixels: 130 (2.6e-5 of the sensor), 117 of them hot in all three captures; median mean
  95 DN, maximum 5,448 DN.

*Fixed pattern* (hot pixels excluded).
- Variance of per-pixel `k` / binomial variance: 2.87.
- Correlation of per-pixel `k` between captures: 0.393-0.394 for all three pairs.
- Row means and column means vary 19.7 and 32.1 times more than independent pixels would.
- Level shares are identical for the two odd-row sub-pixels (135 and 90 degree: 93.86% at 16,
  5.76% at 32) and nearly so for the two even-row ones (0 and 45 degree: 93.3%, 6.3%). The
  difference between sub-pixel positions is an even/odd row difference.

*Gaussian fixed-pattern model* (step 3, affected by the overflow):
- Fit: `b` = 15.3, `sigma_t` = 5.4, `sigma_fp` = 2.6 DN. It predicts 0.00% of values at 48
  (observed 0.32%) and does not reproduce the histogram of `k` (e.g. 11.4% vs. 6.3% of pixels at
  `k` = 0). Rejected.
- The pooled single-Gaussian fit, which is not affected, gives `b` = 1.3 DN with width 14.9 DN. That
  width mixes fixed pattern, noise and outliers.

*Free offset distribution with different noise shapes* (steps 4 and 5, all pixels):

| noise model | best scale (DN) | log-likelihood minus best | mean offset (DN) |
|---|---|---|---|
| Student-t, `df` = 30 | 12.4 | 0 | 3.54 |
| Student-t, `df` = 10 | 10.0 | -78,208 | 6.30 |
| Gaussian (`df` = inf) | 12.0 (grid edge) | -166,519 | 4.90 |
| Student-t, `df` = 5 | 6.5 | -197,112 | 10.89 |
| Student-t, `df` = 3 | 4.0 | -350,439 | 14.18 |
| Gaussian core + 2% at 20 DN (step 5) | 7.0 (grid edge) | not comparable* | 12.05 |

\* Step 5 used a different scale grid. Within step 5 it beats the Gaussian (scales 6-7 DN) by
4.23e6. All three of its parameters are at the edge of their grid.

- `df` = 30 fit:
  - Mean offset 3.54, median 4, 10-90% -2 to 8, sd 4.48 DN; 16% of the weight below 0 DN.
  - Level shares 16 / 32 / 48 / >= 64: observed 0.9357 / 0.0604 / 0.0032 / 0.0006, model 0.9356 /
    0.0599 / 0.0043 / 0.0002.
  - Even rows 4.31, odd rows 2.94 (even minus odd 1.37 DN).
  - E17 cross-check 162 DN^2 (E17 median `R` 36).
- Contaminated fit:
  - Level shares: model 0.9364 / 0.0618 / 0.0015 / 0.0003.
  - Even rows 12.42, odd rows 11.69 (even minus odd 0.73 DN).
  - E17 cross-check -3.9 DN^2.
- Neither fits the histogram of per-pixel frames at 48 or above:

  | frames at >= 48 | 0 | 1 | 2 | >= 3 |
  |---|---|---|---|---|
  | observed | 0.818 | 0.142 | 0.025 | 0.016 |
  | `df` = 30 | 0.749 | 0.198 | 0.041 | 0.013 |
  | contaminated | 0.875 | 0.116 | 0.008 | 0.0006 |

- Per-frame statistics are the same in all 75 frames (share at >= 48 is 0.0038-0.0041 in every
  frame), so the readings at 48 are not tied to particular frames.

*Exposure series, first look* (step 6):
- Median per-pixel mean at 25 us: 3853 / 2408 / 1054 DN for lv1 / lv2 / lv3. The 10th percentile is
  about a quarter of the median (port edge), and about 1% of pixels are unlit.
- The maximum raw value is 65504. `lv1_400` is partly saturated (90th percentile of pixel means
  65490).
- Drift between the two 25 us captures: lv1 -0.56% over 158 s, lv2 -0.10% over 121 s, lv3 -0.15%
  over 115 s. Within a capture, the per-frame mean varies by at most 0.02% (SD) at 25 us.
- Lens-capped darks:

  | exposure (us) | 25 | 50 | 100 | 200 | 400 |
  |---|---|---|---|---|---|
  | share of values at 16 | 0.992 | 0.987 | 0.967 | 0.890 | 0.950 |
  | mean (DN) | 16.16 | 16.28 | 16.69 | 18.39 | 17.49 |

  At 25 us this differs from the 2026-12-04 darks (93.6% at 16, mean 17.1).

*Per-pixel lines* (step 7):
- Fitted `b` (all pixels) is -25.1 / -19.2 / -13.3 DN for lv1 / lv2 / lv3. The slope `c` is -0.36 /
  -0.44 / -0.49 us.
- The median relative residual per exposure has a pattern: +32 to +53 e-4 at 25 us, -20 to -39 e-4
  at 50 us. The response is not linear in exposure time to the precision needed, and the three
  levels disagree, so this method gives no usable `b`.

*Light-level pairs* (step 8), `b` in DN from the fit over `v_B` 64-600 DN, all pixels:

| exposure (us) | lv1/lv3 (`r` ~ 3.61) | lv2/lv3 (`r` ~ 2.27) | lv1/lv2 (`r` ~ 1.59) |
|---|---|---|---|
| 25 | -15.0 | -11.9 | -26.2 |
| 50 | -5.6 | -5.9 | -6.7 |
| 100 | +4.7 | +4.8 | +3.9 |
| 200 | +26.7 | +27.4 | +24.4 |

- Agreement between pairs:
  - At 50, 100 and 200 us the three pairs agree within about 1 DN, although their `r` differ by a
    factor of 2.3.
  - At 25 us, the pairs that include lv1 scatter. lv1 drifted most, and lv1/lv2 divides by a small
    `1 - r`.
- Full-range fits leave residuals up to 22 DN at 100 us and 31 DN at 200 us, so the low-signal fits
  are used.
- The estimate rises linearly with exposure. A line through the means of the three pairs at 50,
  100 and 200 us gives `b_est(t)` = -16.95 + 0.215 * t DN (residuals <= 0.2 DN). It predicts
  -11.6 DN at 25 us; lv2/lv3, the pair with the least drift, gives -11.9 DN.
- What cancels and what does not:
  - The pair method removes any signal proportional to the sphere's light. That includes
    exposure-time offsets, light collected outside the exposure window, and uniform glare from the
    sphere.
  - It cannot separate `b` from a signal that is the same for every pixel and does not depend on
    the LED setting. The `0.215 * t` term is such a signal.
  - The most likely source is room light entering through the gap between sphere and lens. Dark
    current of that size (about 215,000 DN/s) is implausible, and the lens-capped darks rise by only
    about 2 DN at 200 us.
  - A capture with the gap covered, which would confirm this, was not taken.
- Sub-pixel positions differ by up to about 1.5 DN at 50 us (0 and 45 degree slightly higher than
  135 and 90). This is not resolved further.

*Effect of an offset on GT DoLP* (step 1):

| b (DN) | median GT DoLP | share >= 0.08 / >= 0.12 | DoLP(b)/DoLP(0), s0 < 52 / 52-93 / 93-170 / > 170 |
|---|---|---|---|
| 0 | 0.096 | 0.60 / 0.37 | - |
| 4 | 0.108 | 0.65 / 0.44 | 1.23 / 1.14 / 1.06 / 1.03 |
| 8 | 0.123 | 0.70 / 0.51 | 1.59 / 1.32 / 1.14 / 1.07 |
| 14 | 0.158 | 0.76 / 0.61 | 2.86 / 1.73 / 1.27 / 1.13 |
| 16 | 0.174 | 0.77 / 0.64 | 3.90 / 1.93 / 1.32 / 1.15 |
| -8 | 0.079 | 0.50 / 0.26 | 0.73 / 0.81 / 0.89 / 0.94 |
| -17 | 0.067 | 0.40 / 0.17 | 0.56 / 0.66 / 0.80 / 0.88 |

In the lowest `s0` band, many sub-pixels lie at the floor, where the true value is unknown. For
positive `b` the ratios there are upper bounds; for negative `b`, adding `|b|` to a clamped value is
not a correct correction.

**Takeaways.**
- The dark frames alone cannot determine the zero level.
  - Everything below 24 DN reads 16, so only the upper tail of the noise is observed.
  - Narrow noise with an offset just below the floor and wide noise with an offset far below it
    produce nearly the same tail. The fitted mean offset ranges from 3.5 to 12 DN depending on the
    assumed noise shape, and no shape reproduces the per-pixel counts at 48 or above.
- The exposure series, with the camera warmed up, gives `b` of about -17 DN at 25 us: about one
  12-bit code below 0 DN, with the floor of 16 a clamp far above it.
  - This rests on the light-level-pair method and on attributing the `0.215 * t` term to room light.
  - The same session's lens-capped darks agree: 99.2% of values at 16 at 25 us.
- The 2026-12-04 dark frames do not agree with `b` = -17 DN: 6.4% of values at 32 or above at the
  same exposure.
  - The only difference identified between the two sessions is that the camera was not warmed up
    for the 2026-12-04 captures.
  - Whether the zero level depends on camera temperature is not determined, and neither is the
    warm-up state during the `indoor_50` GT captures.
- If `b` = -17 DN applies to the GT, the current GT DoLP is too high:
  - The median falls from 0.096 to 0.067, and the share >= 0.12 from 37% to 17%.
  - In the 52-93 `s0` band DoLP is multiplied by 0.66.
  - The `tau_lo`/`tau_hi` values in `train.py` (0.08 / 0.12) were chosen on the uncorrected scale.
- GT warm-up state: the 50 `indoor_50` scenes were captured in six blocks (2026-10-08, two on
  10-13, 10-14, two on 10-21). The camera was plugged in fresh for each block, and scenes within a
  block are 2-30 minutes apart. The first scene of each block (I1, I16, I20, I36, I51, I67) may
  have been captured before the camera warmed up. The warm-up time needed is not known.
- Decision (2026-12-08): the GT is not corrected and keeps `b` = 0. The reasons are the open
  questions above (temperature dependence, room-light attribution) and the proof-of-concept scope.
  Absolute GT DoLP, and the `tau_lo`/`tau_hi` scale, should therefore be read as possibly too high
  by the factors in the table above. AoP is not affected.
- The zero-light level differs between pixels, with row and column structure (capture-to-capture
  correlation of `k` 0.39). Differences between sub-pixel positions are about 1-1.5 DN in both
  methods, and their sign is not consistent across the dark-frame models.
- FLIR hot pixels are few (130) and need no special treatment at the GT resolution.

**Reproducible:** both data sets are kept; the scripts were temporary. `dark_npmle.py` takes about
15 minutes. The exposure-series steps take a few minutes each after the means are cached.
