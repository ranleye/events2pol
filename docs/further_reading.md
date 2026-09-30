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

**Where:** `utils/FLIR_utils.py`, `register.py`.

**Look up:** search terms: `division of focal plane polarimeter`,
`polarization filter array demosaicing`, `micropolarizer array`.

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
