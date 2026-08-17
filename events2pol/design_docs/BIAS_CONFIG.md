# Bias screening pipeline

## Setup

- **Sensor:** Prophesee EVK4, rotating linear polarizer, 50°/s → 3.6 s per 180° period
- **Recording:** N = 10 rotations per bias config
- **Calibration scene:** include a spread of DoLP (strongly polarizing surface + diffuse surface), with regions large enough to support uniform-polarization patches
- **Rotation rate:** choose incommensurate with 60 Hz to avoid mains flicker landing on your harmonics
- **Discard the first rotation** of each recording by rule (mechanical settling, post-bias-change event burst)

## Grid reduction

Sweep only the filter biases $(l, h)$ = (`bias_fo`, `bias_hpf`). At each $(l,h)$, set $(p, n)$ = (`bias_diff_on`, `bias_diff_off`) via a feedback loop enforcing your balance criterion. `bias_refr` held at default.

**Balance criterion options:**

- **Signal-rate balance (recommended):** fit the $k{=}1$ fundamental to ON and OFF phase histograms separately; balance the phase-locked amplitudes $S_P, S_N$. Filter on $|S_P - S_N|/(S_P + S_N) < \text{tol}$.
- **Total-rate balance:** Ben-Ezra et al.'s criterion, $R_P = R_N$. Simpler to implement in a live loop, but conflates signal with polarity-asymmetric noise.

Hard-exclude any config approaching EVK4 readout limits.

## Threshold ratio

$\theta_P/\theta_N$ is needed for reconstruction; absolute values are not (common scale cancels downstream).

**Options:**

- **Closure minimization:** choose the ratio minimizing residual drift in $\hat L$ over a full period. Can be done per-pixel or per-patch.
- **DC count ratio:** $\theta_P/\theta_N \approx S_N/S_P$ from pooled phase-locked counts over the full recording.

Use one as primary, the other as cross-check.

## Per rotation, per patch

**1. Phase histograms.** Bin events by phase into $h_P[i]$, $h_N[i]$, $i = 0 \ldots B{-}1$.

- $B$ = 64 or 128. Bin by encoder count if available; otherwise recover period from the data.
- Patch size ~8×8 or 16×16 px; regions of uniform polarization only.
- Mask or clip hot pixels (identify from a static recording).

**2. Reconstruct.**

```python
L_hat = np.cumsum(theta_P * h_P - theta_N * h_N)
L_hat -= np.linspace(0, L_hat[-1], B)      # enforce closure
c = np.fft.rfft(L_hat)                      # indices 0..B/2
```

**3. Extract.** Signal is $c_1$ (complex; $|c_1| \to$ DoLP, $\arg c_1 \to$ AoLP).

**4. Noise floor.**
$$\hat S_\text{floor} = \frac{\mathrm{median}_{k \in \mathcal{K}} |c_k|^2}{\ln 2}, \qquad \mathcal{K} \approx \{4 \ldots 12\}$$
Verify flatness of $|c_k|^2$ vs $k$ over $\mathcal{K}$ before trusting it — the cumulative sum imposes a $1/f^2$ tilt, and log-distortion puts real signal at $k = 2,3$ at high DoLP.

- **Options if not flat:** shift the band, or fit the tilt and extrapolate to $k{=}1$.

## Metrics

**$\text{SNR}_\text{single}$** (single-shot, matches deployment):
$$\text{SNR}_\text{single} = \frac{|c_1|^2}{\hat S_\text{floor}}$$
Collapse over rotations — **mean** (or median if guarding against a bad rotation).

**$Q$** (shot-to-shot stability), per patch over the N rotations:
$$Q = \frac{\mathrm{std}(c_1)}{|\overline{c_1}|}, \qquad \mathrm{std}(c_1) = \sqrt{\tfrac{1}{N-1}\textstyle\sum_i |c_1^{(i)} - \overline{c_1}|^2}$$
Both $\overline{c_1}$ and the deviation sum are **means** over rotations. Lower is better.

- With N = 10, keep the combined complex form. Split into $\mathrm{std}(|c_1|)$ and $\mathrm{std}(\arg c_1)$ only for final candidates.

Compute both metrics; strong disagreement flags a broken floor-band assumption for that config.

## Aggregation

1. Bin patches by measured DoLP.
2. **Median** across patches within each bin.
3. Result: $Q$ and $\text{SNR}_\text{single}$ as a function of DoLP, per config.

**Ranking options:**

- Low-DoLP bins only (binding constraint)
- Full curve — check for crossings between configs
- Weighted by application-relevant DoLP range

**Then smooth the $(l,h)$ grid** — local regression or a quadratic near the apparent optimum — rather than trusting individual cells. At N = 10 each cell carries ~24% uncertainty on $Q$.

## Diagnostics (once or twice, not per-config)

**Long-time-series DFT over all N rotations:**

- On $\hat L$ over an ROI: confirm harmonic locations, check for mains contamination, inspect noise floor shape.
- On ON and OFF streams separately: polarity noise asymmetry, leakage (elevated low-frequency ON floor), phase offset between ON and OFF fundamentals (→ AoLP bias).
- Cross-check: long-DFT peak amplitude should match $|\overline{c_1}|$ from per-rotation fits. Disagreement → rotation-rate drift.

**Global transient detection:** mean $c_1$ across patches, per rotation. An outlier rotation indicates stage wobble, flicker, or event burst.

**`bias_hpf` phase bias:** HPF phase shift maps directly onto AoLP error. Invisible to $Q$ and $\text{SNR}$. Measure against a known-polarization reference per config; calibrate out or constrain HPF range.

**Harmonic spectrum inspection** at high DoLP: large $k{=}2,3$ indicates log-distortion (expected) or refractory truncation / saturation (not).

## Confirmation

Take the top few configs and confirm with actual CNN training runs. The pipeline is a per-patch harmonic-fit proxy; the network may exploit spatial correlation and sub-threshold timing structure the proxy discards.
