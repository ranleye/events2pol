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
  `src_overview.md` sections it concerns, and the explanation lives there. This keeps a single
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

**Where:** `noise_floor()`, and the **EVK4 Notes** and **Open challenges** sections of
`src_overview.md`.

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

**Where:** `main()`, and the **Open challenges** section of `src_overview.md`.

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
`src_overview.md`, and P3 in `experiments.md`.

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

These concern `check_gt_noise.py` and E17 in `experiments.md`, which measure how much the
ground truth from `register.load_and_average_gt()` would change on a re-capture, in order to
choose `tau_lo`/`tau_hi`. That function averages 25 raw mosaic frames, then computes Stokes
parameters, DoLP and AoP from the average. Unlike the rest of this file, these entries explain
the theory, since `src_overview.md` describes only the code.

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
- Values come in steps of 8 DN. Rounding to a step `q` adds a variance of `q**2 / 12` (about 5
  DN^2 here), absorbed into `R`.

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
to all values (a black level); a capture with the lens covered shows which.

**Where:** `monte_carlo()`, `monte_carlo.png`, `monte_carlo.csv`.

**Look up:** search terms: `Monte Carlo error propagation`, `censored data`, `clipping bias`,
`black level offset camera`, `dark frame`.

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

**Where:** `convert_positions()`, and the **EVK4 Notes** section of `src_overview.md`, which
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
