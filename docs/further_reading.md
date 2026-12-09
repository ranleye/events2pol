# Further Reading

Background for the methods used in this project. Each entry says why it matters here, where in
the repository it applies, and what to search for.

Two conventions, worth keeping if this document is extended:

- **A source is named only where it is certain.** Entries that name one give author and title.
  Entries that do not give search terms instead, either because the topic is standard and covered
  in many places rather than in one canonical reference, or because the exact source could not be
  confirmed. Identifiers that look precise but are not verified, such as arXiv numbers, editions
  and chapter numbers, are left out on purpose: a citation that appears exact but is wrong costs
  more time than a search term.
- **Entries point at the code rather than re-explain it.** Each one names the functions and the
  sections of the `src_*.md` docs it concerns, and the explanation lives there. This keeps a single
  place to update when the code changes.

---

## Spectral analysis behind the bias metrics

These all concern `eval_bias_configs.py`, which reconstructs a log-intensity waveform by running
summation and then measures its fundamental DFT coefficient.

### The discrete accumulator as a filter

**Why it matters here:** the reconstruction is `np.cumsum`, which is the filter
`H(z) = 1 / (1 - 1/z)`. Its squared magnitude response is `4 * sin(pi*k/B)**2`. That expression is
the whitening weight in `noise_floor()`, and it is the reason the noise floor in the
reconstructed waveform is not flat.

**Where:** `noise_floor()`, and the **EVK4 Notes** section of `src_recording.md` and the
**Open challenges** section of `src_bias.md`.

**Look up:** Oppenheim and Schafer, *Discrete-Time Signal Processing*, the chapter on LTI systems
and frequency response. Search terms: `accumulator transfer function`,
`discrete-time integrator frequency response`.

### Random-walk noise and its 1/f^2 spectrum

**Why it matters here:** the per-bin counting noise entering the running sum is close to white.
Integrating white noise produces a random walk, whose power spectrum falls as `1/f**2`. This is
why a flat median over high harmonics would measure the noise floor where the summation has
suppressed it most, roughly a factor of 13000 below the fundamental at `B = 360`.

**Where:** the same places as above.

**Look up:** search terms: `random walk power spectral density`, `Brownian noise`, `red noise`,
`1/f^2 noise`. Any stochastic-processes or electronic-noise text covers it.

### Pre-whitening before periodogram estimation

**Why it matters here:** `noise_floor()` multiplies each harmonic's power by the filter's
response before taking the median, then refers the result back to the fundamental. This makes the
median estimate one well-defined quantity instead of a mixture, and makes the estimate insensitive
to which harmonics are included.

**Where:** `noise_floor()`.

**Look up:** Percival and Walden, *Spectral Analysis for Physical Applications*. Search terms:
`prewhitening spectral estimation`.

### Periodogram statistics and median-based noise floors

**Why it matters here:** for a coefficient whose real and imaginary parts are independent
zero-mean Gaussians, the squared magnitude is exponentially distributed, and an exponential's
median is `ln(2)` times its mean. That is the `1 / ln(2)` factor in `noise_floor()`. The identity
requires the values being medianed to be identically distributed, which they only are after
whitening, so this topic and the previous one are connected rather than independent.

**Where:** `noise_floor()`.

**Look up:** Percival and Walden, as above. Also VanderPlas, *Understanding the Lomb-Scargle
Periodogram*, Astrophysical Journal Supplement Series, 2018, which works through the
median-over-`ln(2)` estimator concretely in the context of false-alarm levels. Search terms:
`periodogram exponential distribution`, `robust noise floor estimation`.

### Allan variance

**Why it matters here:** an alternative, time-domain view of the same phenomenon as the random
walk entry above, namely how noise accumulates in an integrated quantity over increasing
intervals. It appears in the event-camera literature, so it is worth recognizing.

**Where:** conceptual; not implemented.

**Look up:** search terms: `Allan variance`, `Allan deviation`. Originates with D. W. Allan's
1966 work on the statistics of atomic frequency standards.

---

## Pooling and uncertainty

### Pooled variance and random-effects models

**Why it matters here:** `pooled_relative_q()` divides each patch's measurements by that patch's
own coherent mean, pools the squared deviations, and divides by the sum over patches of
`(valid measurements - 1)`. This is the pooled standard deviation of analysis of variance, and
the square of the result is the mean of the per-patch squared values weighted by each patch's
degrees of freedom.

**Where:** `pooled_relative_q()`.

**Look up:** search terms: `pooled standard deviation`, `pooled variance`,
`one-way random effects model`, `variance components`. Any applied statistics text.

### Degrees of freedom of a variance estimate

**Why it matters here:** `Q` is a sample standard deviation and carries uncertainty of its own.
Because `c1` is complex, each complex degree of freedom contributes two real ones, so the relative
uncertainty on `Q` is about `1 / sqrt(4 * dof)`. This is what `main()` prints alongside `Q`, so
that small differences between bias configurations are not over-read.

**Where:** `main()`, and the **Open challenges** section of `src_bias.md`.

**Look up:** search terms: `sampling distribution of the sample variance`,
`chi-squared distribution degrees of freedom`, `relative standard error of a standard deviation`.

---

## Polarization

### Stokes parameters and a rotating linear polarizer

**Why it matters here:** the intensity transmitted through a rotating linear polarizer follows
`1 + DoLP * cos(2 * (theta - AoP))`, with a period of 180 degrees in `theta`. That law is the
reason one period is one cycle of the fundamental, and therefore why `c1` is the coefficient of
interest. Taking its logarithm gives `log(1 + D * cos(x))`, whose Fourier series produces both
the `beta(D)` relation planned for comparing `|c1|` with ground-truth DoLP and the harmonics that
can contaminate the noise floor at very high DoLP.

**Where:** the whole analysis approach in `eval_bias_configs.py`; **Open challenges** in
`src_bias.md`, and P3 in `exp_bias_and_sensor.md`.

**Look up:** search terms: `Stokes parameters`, `Mueller matrix linear polarizer`,
`degree of linear polarization`, `angle of polarization`.

### Division-of-focal-plane polarimetry

**Why it matters here:** the Sony/FLIR ground-truth camera has a polarization filter array over
the sensor, so its raw frames need demosaicing into 0, 45, 90 and 135 degree components before
Stokes parameters can be computed.

**Where:** `utils/FLIR_utils.py`, `register.py`, `check_gt_noise.py`.

**Look up:** search terms: `division of focal plane polarimeter`,
`polarization filter array demosaicing`, `micropolarizer array`.

---

## Ground-truth noise (FLIR camera)

These concern `check_gt_noise.py` and E17 in `exp_gt_quality.md`, which measure how much the
ground truth from `register.load_and_average_gt()` would change on a re-capture, in order to
choose `tau_lo`/`tau_hi`. That function averages 25 raw mosaic frames, then computes Stokes
parameters, DoLP and AoP from the average. Unlike the rest of this file, these entries explain
the theory, since the `src_*.md` docs describe only the code.

### Averaging independent frames

**Why it matters here:** the GT is an average of 25 frames. If the frames are independent and
each pixel's value scatters with standard deviation `sigma` from frame to frame, the average
scatters with `sigma / sqrt(25) = sigma / 5`. So the noise of the GT can be measured from the
scatter within the 25 frames already captured; capturing the scene again is not needed. This
holds exactly for quantities that are sums or differences of raw values: the averaged mosaic, and
`s1 = i0 - i90` and `s2 = i45 - i135`, whose value from the averaged frame equals the average of
the per-frame values. It does not hold directly for DoLP and AoP, which are nonlinear in the raw
values (see the propagation entry below). Fixed errors that are the same in every frame, such as
pixel-to-pixel gain differences, are invisible to this method.

**Where:** `analytic_sigmas()` (the `/ n_frames` on each variance), the model check in `main()`.

**Look up:** search terms: `standard error of the mean`, `variance of a sample mean`,
`temporal noise vs fixed pattern noise`.

### Shot noise, read noise and the photon transfer curve

**Why it matters here:** a pixel's value in digital numbers (DN) is `g` times the number of
electrons collected, plus an offset. The number of photoelectrons is Poisson-distributed, so its
variance equals its mean ("shot noise"); converted to DN, the variance is `g` times the mean
signal. The readout adds noise that does not depend on the signal ("read noise"). Together:
`var = g * mean + R`. Plotting variance against mean over many pixels gives a straight line whose
slope is the conversion gain `g` (DN per electron); this plot is the photon transfer curve. Since
`g` depends on the camera's gain setting, scenes recorded at the same gain give the same line, which
is how E17 checks the unrecorded gain. Two effects bend the curve:
- Near the floor value (16), values that would fall below it are set to it, which removes part of
  the noise. The fit therefore excludes pixels that reach the floor in any frame; that exclusion
  also preferentially removes the noisier pixels at a given mean, so the curve still sags at the
  low end.
- Values come in steps of 16 DN (E20). Rounding to a step `q` adds a variance of `q**2 / 12` (about
  21 DN^2 here), absorbed into `R`.

Because `R` is the intercept of a line fitted over a limited range of means, it correlates with `g`
from scene to scene and can come out negative; it is a fit parameter, not a measured read noise.
The fit weights each bin by the uncertainty of its average variance, which uses the result in
**Degrees of freedom of a variance estimate** above.

**Where:** `fit_noise_model()`, `var_vs_mean.png`.

**Look up:** James R. Janesick, *Photon Transfer*. The EMVA 1288 standard (European Machine Vision
Association) defines the same measurement for industrial cameras. Search terms:
`photon transfer curve`, `conversion gain`, `shot noise read noise`, `quantization noise q^2/12`.

### Carrying noise into Stokes parameters, DoLP and AoP

**Why it matters here:** the four sub-pixels of a superpixel are independent, so
`var(s1) = var(i0) + var(i90)` and `var(s2) = var(i45) + var(i135)`. DoLP and AoP are then read off
the point `(s1, s2)`: DoLP is its distance from the origin divided by `s0`, and AoP is half its
angle. Noise spreads that point into a small cloud of radius about `sigma_s`:
- spread along the radius changes DoLP: `sigma_DoLP ~ sigma_s / s0`;
- spread around the circle changes the angle by `sigma_s / distance`, so
  `sigma_AoP ~ sigma_s / (2 * sqrt(s1**2 + s2**2)) = sigma_DoLP / (2 * DoLP)` radians.

The second formula is why AoP is unreliable at low DoLP: the same cloud near the origin covers a
wide range of angles. With shot noise, `sigma_s` grows as `sqrt(s0)`, so `sigma_DoLP` falls as
`1 / sqrt(s0)`: at the same DoLP, darker pixels have noisier DoLP and AoP. This is why a threshold
on DoLP alone cannot give the same AoP noise everywhere; a per-pixel weight such as `1 /
sigma_AoP**2` ("inverse-variance weighting") would. These formulas are first-order: they assume
the cloud is small compared with its distance from the origin, which fails at low DoLP, exactly
where the thresholds sit. The bootstrap and the Monte Carlo below do not need that assumption.

**Where:** `analytic_sigmas()`, `sigma_vs_s0.png`, the left panel of `sigma_aop_vs_dolp.png`.

**Look up:** search terms: `propagation of uncertainty`, `delta method`,
`error propagation degree of polarization`, `polarization angle uncertainty`,
`inverse-variance weighting`.

### Polarization bias

**Why it matters here:** DoLP is a distance, so it cannot be negative. For a truly unpolarized
pixel, noise moves `(s1, s2)` off the origin in a random direction, and every direction increases
DoLP. If `s1` and `s2` each have Gaussian noise of standard deviation `sigma`, the distance follows
a Rayleigh distribution with mean `sigma * sqrt(pi / 2)`, about `1.25 * sigma`. For a true DoLP
`d > 0` the distance follows a Rice distribution, and its mean is roughly `sqrt(d**2 + 2 *
sigma**2)` (in DoLP units): the bias is large when `d` is comparable to `sigma` and negligible when
`d` is several times `sigma`. Averaging more frames shrinks `sigma` and so the bias; averaging
DoLP values instead of the underlying Stokes values would not. This is why GT DoLP below about
`2-3 * sigma_DoLP` cannot be told apart from an unpolarized pixel, and why such pixels' AoP is close
to random. The same problem is long known in astronomical polarimetry.

**Where:** the mean measured DoLP at true DoLP 0 in `monte_carlo.csv` and `summary.txt`.

**Look up:** search terms: `polarization bias`, `Rice distribution`, `Rayleigh distribution`,
`debiasing degree of polarization`, `polarization bias low signal-to-noise`.

### The bootstrap

**Why it matters here:** to see how a statistic would vary over repeated captures without making
them, draw 25 frames from the 25 captured, with replacement (some repeat, some are left out), run
the exact pipeline on that set, and repeat many times. The spread of the results estimates the
spread over real re-captures. It needs no small-noise approximation and includes every step of
the pipeline, including the floor, the clipping of DoLP to [0, 1] and the AoP wrap at pi. Each
resample is stored as a vector of 25 frame weights (how many times each frame was drawn, divided by
25), so the weighted average of the frames is that resample's averaged frame. It slightly
underestimates the spread, by a factor of about `sqrt((n - 1) / n)` (0.98 for 25 frames). It is
centred on the measured value, which is already biased at low DoLP, so it shows the noise around
the GT, not the error of the GT.

**Where:** `bootstrap_sigmas()`, the middle and right panels of `sigma_aop_vs_dolp.png`.

**Look up:** Bradley Efron and Robert J. Tibshirani, *An Introduction to the Bootstrap*. Search
terms: `nonparametric bootstrap`, `bootstrap standard error`, `resampling with replacement`.

### Circular statistics for AoP

**Why it matters here:** AoP is an angle defined modulo 180 degrees, so 1 and 179 degrees are 2
degrees apart and an ordinary standard deviation of AoP values is wrong near the wrap. Doubling the
angle maps the 180-degree range onto a full circle; each value becomes the unit vector
`exp(2i * AoP)`. The length `R` of the mean of these vectors is 1 when all angles agree and near 0
when they are spread uniformly. The circular standard deviation of the doubled angle is
`sqrt(-2 * ln(R))`; halving it gives the AoP spread. The training loss's AoP term uses the same
doubled-angle idea through its `(sin 2*AoP, cos 2*AoP)` target. AoP errors in the Monte Carlo are
wrapped to [-90, 90) degrees for the same reason.

**Where:** `bootstrap_sigmas()`, `monte_carlo()`.

**Look up:** K. V. Mardia and P. E. Jupp, *Directional Statistics*. Search terms:
`circular standard deviation`, `mean resultant length`, `axial data`, `doubled angle`.

### Monte Carlo simulation, quantization and clipping

**Why it matters here:** the bootstrap measures noise around the measured GT, but the question for
`tau_lo`/`tau_hi` is how far the GT can be from the truth. A simulation answers it: choose a true
DoLP, AoP and brightness, compute the four sub-pixel intensities `s0 / 2 * (1 + DoLP * cos 2(theta -
AoP))`, add noise drawn from the fitted model, apply the camera's rounding and floor if wanted,
average 25 such frames, run the pipeline, and repeat thousands of times. The result shows the
measured DoLP's bias and the AoP error as a function of the true values. The floor matters most in
dark pixels: when the dimmest sub-pixel's true value is below 16, it is recorded as 16, which
shrinks the difference between sub-pixels and so lowers DoLP. This is clipping (in statistics,
censoring). Whether it happens depends on whether 16 is a clamp on real signal or an offset added
to all values (a black level). The next section covers how this was measured, and why a capture
with the lens covered was not enough.

**Where:** `monte_carlo()`, `monte_carlo.png`, `monte_carlo.csv`.

**Look up:** search terms: `Monte Carlo error propagation`, `censored data`, `clipping bias`,
`black level offset camera`, `dark frame`.

---

## Zero-light level of the FLIR camera

These concern E20 in `exp_gt_quality.md`, which asks where the raw value of a pixel with no light
(the zero-light level `b`) lies relative to the floor of 16, and so whether
`register.load_and_average_gt()` should subtract an offset before computing Stokes parameters. The
analysis used temporary scripts, so the entries point at E20's procedure steps instead of code.
Like the previous section, they explain the theory.

### Black level, clamping and censoring

**Why it matters here:** a camera reports `x = b + signal + noise`, rounded to its output step
and limited to a minimum value. `b` is set by the sensor's offset and the camera's black-level
processing and need not be 0. An error in `b` changes `s0` but not `s1` or `s2` (see E20's
question), so it scales GT DoLP, most strongly in dark pixels.

The FLIR output step is 16 DN and its minimum is 16. Every value that would be below 24 DN is
reported as 16, and the size of the shortfall is lost. In statistics this is censoring: the
observation tells you only that the value is below a limit. Models for censored data treat such
readings as "below 24" rather than as "equal to 16".

**Where:** the level boundaries (`x < 24`, `24-40`, `40-56`, `>= 56`) in E20 steps 3-5.

**Look up:** James Tobin, *Estimation of Relationships for Limited Dependent Variables*,
Econometrica, 1958 (the censored-regression or "Tobit" model). Search terms: `censored data`,
`left-censored normal`, `Tobit model`, `camera black level`, `optical black clamp`.

### Why dark frames alone could not determine the zero level

**Why it matters here:** with no light, most readings are 16 and a few are 32 or 48. What the data
show is how often a pixel's noise carries it above 24 or 40 DN, which depends on both the offset
and the width of the noise. A narrow noise distribution centred just below 24 and a wide one
centred far below can produce the same share of readings above 24. Telling them apart needs the
shape of the tail to be known. When two different parameter values give the same distribution of
observations, the parameters are not identifiable from those data. In E20 the fitted offset moved
from 3.5 to 12 DN when only the assumed noise shape changed, with neither shape fitting the data
well. The exposure series avoids the problem by measuring well above the floor, where nothing is
censored.

**Where:** E20 steps 4 and 5, and the first takeaway.

**Look up:** search terms: `statistical identifiability`, `censored data identifiability`,
`location scale confounding censoring`.

### Mixture models, EM and the nonparametric maximum likelihood estimate

**Why it matters here:** each pixel has its own fixed offset `o`, so the dark data are a mixture:
the distribution of readings over all pixels is a weighted sum of the distributions for each
possible `o`. Instead of assuming that the offsets are Gaussian (E20 step 3, which did not fit),
E20 step 4 lets the weights on a 1-DN grid of offsets take any values and finds the weights with
the highest likelihood. This is the nonparametric maximum likelihood estimate (NPMLE) of a mixing
distribution.

The weights are found with the EM algorithm, which alternates two steps:
- E step: for each pixel, the probability of each grid offset given its counts.
- M step: the new weight of each offset is the average of those probabilities over all pixels.

The likelihood never decreases from one iteration to the next. For a fixed noise model the problem
is concave in the weights, so EM converges to the global maximum, but it can be slow. That is why
the script stops on a likelihood tolerance and starts each fit from the previous one.

Pixels with the same four counts have the same likelihood terms. The ~5 million pixels have only
about 4,900 distinct count patterns, so the fit runs on patterns, each weighted by how many pixels
share it.

**Where:** E20 step 4.

**Look up:** A. P. Dempster, N. M. Laird and D. B. Rubin, *Maximum Likelihood from Incomplete Data
via the EM Algorithm*, Journal of the Royal Statistical Society, Series B, 1977. Nan Laird,
*Nonparametric Maximum Likelihood Estimation of a Mixing Distribution*, Journal of the American
Statistical Association, 1978. Search terms: `NPMLE mixing distribution`, `Kiefer-Wolfowitz
estimator`, `finite mixture model EM`.

### Profile likelihood

**Why it matters here:** the model has a few noise parameters (scale, and `df` or the
contamination fraction) and many offset weights. For each value of the noise parameters, the
weights are fitted by EM, and the resulting best likelihood is recorded. The noise parameters with
the highest recorded value are the overall fit. The curve of best likelihood against a parameter is
its profile likelihood. Its width usually gives an uncertainty, but only when the model fits;
in E20 it did not, so no uncertainty is quoted.

**Where:** the scale and `df` scans in E20 steps 4 and 5.

**Look up:** search terms: `profile likelihood`, `profile likelihood confidence interval`,
`nuisance parameters`.

### Heavy-tailed noise: Student-t and contaminated normal

**Why it matters here:** the Gaussian fit predicted too few readings at 48, so two models with more
probability far from the centre were tried.
- The Student-t distribution has one extra parameter, the degrees of freedom `df`. Small `df` means
  heavy tails, and `df` -> infinity gives the Gaussian. Its tail and its core are tied together:
  to put more probability at 48 it must also change the shape near the centre, which is what
  decides the split between 16 and 32.
- The contaminated normal is a Gaussian core plus a small fraction `eps` drawn from a wider
  Gaussian. Tail and core are set separately.

Rare large excursions in single pixels are known in CMOS sensors, for example as random telegraph
noise, where a pixel switches between two output levels.

**Where:** E20 steps 4 and 5.

**Look up:** search terms: `Student t distribution degrees of freedom`, `contaminated normal
distribution`, `Tukey contaminated normal`, `random telegraph noise CMOS image sensor`.

### Integer overflow from NumPy type promotion

**Why it matters here:** to group pixels, the scripts encoded each pixel's counts as one integer,
`n32 + 76 * n48 + 76**2 * n64`. The counts were stored as int16, whose largest value is 32767.
In NumPy, a Python integer multiplied by an int16 array gives an int16 array, so `5776 * n64`
wrapped around to negative values once `n64` >= 6. The decoded counts were then negative, and a
negative count times the logarithm of a near-zero probability adds a large positive amount to the
log-likelihood. The fit was thereby rewarded for thin tails. Casting each count to int64 before
encoding fixed it. Two checks would have caught it: decoded counts must be >= 0, and two models that
should be nearly the same (Student-t with `df` = 30 and the Gaussian) must give nearly the same
likelihood.

**Where:** E20 steps 3 and 4.

**Look up:** search terms: `NumPy type promotion`, `NEP 50`, `numpy integer overflow silent`.

### Measuring the zero level with an exposure series

**Why it matters here:** under constant light a pixel's mean reading is `b + k * t`, where `t` is
the exposure time and `k` the pixel's brightness. Fitting a line and reading off the value at
`t = 0` gives `b` with no noise model, provided the readings are well above the floor. This is the
standard linearity and offset measurement for industrial cameras.

It relies on the true exposure being proportional to the set exposure. Sensors can integrate for a
fixed amount longer or shorter than the set value, and global-shutter sensors also collect some
light while the image is being read out. Both make the line's intercept `b + k * t0` instead of
`b`. Drift of the light source between captures bends the line further. In E20 step 7 these effects
were of the same size as `b`, and the residuals showed the response was not linear in `t` to the
precision needed.

**Where:** E20 steps 6 and 7.

**Look up:** the EMVA 1288 standard (European Machine Vision Association), on linearity and on the
dark signal. Search terms: `camera linearity measurement exposure series`, `exposure time offset
CMOS`, `global shutter parasitic light sensitivity`.

### The light-level-pair method

**Why it matters here:** at one fixed exposure, compare each pixel under two light levels A and B.
Every pixel receives a fixed share `s` of the light, so `v_A = b + s * I_A` and
`v_B = b + s * I_B`. Eliminating `s` gives `v_A = b * (1 - r) + r * v_B` with `r = I_A / I_B`, the
same for every pixel. Plotting `v_A` against `v_B` over many pixels with different `s` gives a
straight line, whose slope is `r` and whose intercept gives `b`. The integrating sphere's falloff
toward its port edge provides pixels over a wide range of `s`.

Any extra signal proportional to the source's light at each pixel cancels, because it only rescales
`s`. That covers an exposure-time offset, light collected during readout, and uniform glare from
the sphere. What does not cancel is a signal that is the same for every pixel and the same for both
light levels. It is indistinguishable from `b`. In E20 such a term grew with exposure time
(about 0.2 DN per us), consistent with room light, so `b` was taken as the value of the estimate
extrapolated to zero exposure. Using three light levels gives three pairs with different `r`,
which test the model: an additive offset gives the same `b` from every pair, while a nonlinear
response generally would not.

Fitting a line through medians of `v_A` in bins of `v_B` reduces the effect of noise in `v_B`,
which would otherwise flatten the fitted slope.

**Where:** E20 step 8.

**Look up:** search terms: `regression dilution`, `errors-in-variables`, `veiling glare`,
`stray light camera calibration`, `integrating sphere uniform source`.

### Drift correction by bracketing

**Why it matters here:** the LED output fell by up to 0.56% during a series, which is about 18 DN
at the brightest level, comparable to `b`. Repeating the first capture at the end measures the
total drift. Assuming it is linear in time, each capture can be corrected by its time stamp.
Capturing exposures in mixed order instead of increasing order keeps drift from looking like a
trend with exposure time.

**Where:** E20 steps 6 to 8.

**Look up:** search terms: `bracketing calibration drift correction`, `instrument drift linear
interpolation`, `randomized measurement order`.

### Temperature dependence of the dark level

**Why it matters here:** the 2026-12-04 dark frames, taken without warming up the camera, have
far more readings above the floor than the 2026-12-07 darks taken after warm-up at the same
exposure. A sensor's dark offset and dark noise can change with temperature, so the zero level that
applies to the GT may depend on the camera's state during the GT captures. E20 does not determine
whether this is the cause.

**Where:** E20 takeaways.

**Look up:** the EMVA 1288 standard, on temperature dependence of the dark signal. Search terms:
`dark offset temperature dependence CMOS`, `camera warm-up black level drift`.

---

## Event cameras

### Event generation, contrast thresholds and noise

**Why it matters here:** each event means the log intensity changed by a contrast threshold, which
is what makes the running-sum reconstruction valid. The ON and OFF thresholds differ, and only
their ratio is needed because a common scale cancels in both metrics. Per-pixel threshold
variation and background activity are the noise sources that `noise_rates()` and
`estimate_threshold_ratio()` try to account for.

**Where:** `reconstruct_log_intensity()`, `estimate_threshold_ratio()`, `noise_rates()`.

**Look up:** Gallego et al., *Event-based Vision: A Survey*, IEEE Transactions on Pattern Analysis
and Machine Intelligence, 2020. Search terms: `event camera contrast threshold`,
`background activity noise event camera`, `DVS fixed pattern noise`.

### EVT3 encoding and the Metavision SDK

**Why it matters here:** EVT3 encodes timestamps in a 24-bit microsecond field, so the encoded
value wraps about every 16.78 seconds and the wrap count exists only in the decoder's state. This
is the cause of the clock mismatch that `convert_positions()` corrects.

**Where:** `convert_positions()`, and the **EVK4 Notes** section of `src_recording.md`, which
records what was measured directly rather than what the documentation states.

**Look up:** Prophesee's Metavision SDK documentation, on the EVT3 event format and on
`EventsIterator`'s `do_time_shifting` argument.

### Contrast maximization

**Why it matters here:** the vendored code under
`events2pol_unet/events_contrast_maximization/` comes from this line of work. Only
`events_to_voxel_torch()` is used by this project; the objective functions, warp models and
optimization drivers are not.

**Where:** `events2pol_unet/events_contrast_maximization/`.

**Look up:** the work of Stoffregen et al. on event-camera contrast maximization, credited in the
vendored directory. Search terms: `contrast maximization event camera`, `event alignment motion
compensation`.
