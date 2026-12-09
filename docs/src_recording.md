# Recording

Recording code for the EVK4 and rotation stage, the cost of a sweep, and hardware notes for the EVK4
and the FLIR polarization camera.

Index of all files: [src_overview.md](src_overview.md).

---

## Recording (hardware-facing)

These require the Metavision SDK, an EVK4 camera, and a Thorlabs BSC203 controller driving an
HDR50 rotation stage (via `bsl_universal`).

### `events2pol/record_sweep.py` — Complete
Records events while the polarizer rotates through one 180-degree period, with one fixed bias
configuration.

- Biases are the module constant `BIASES`, -10/-10/-35/0 (OFF/ON/FO/HPF), the top-ranked
  configuration of E6 in [exp_bias_and_sensor.md](exp_bias_and_sensor.md). There are no bias arguments.
- The period starts at `utils.record_utils.START_ANGLE`. Recording, stage motion, and position
  logging are done by `utils.record_utils.record_angle_sweep()`, which pads the range by 10
  degrees on both sides, on a device from `utils.record_utils.open_biased_device()`.
- Output goes to `data/orig_events/<name>` (`ORIG_EVENTS_ROOT`, relative to the project root),
  with `--name` required. `ORIG_EVENTS_ROOT` and any missing parent directories are created
  automatically; the script raises `FileExistsError` if the `<name>` directory already exists,
  before the stage or camera is opened. A directory left by a failed recording has to be deleted
  by hand before the name can be reused.
- The directory holds `rotation.raw`, `positions.npy`, `ts_samples.npy`, and `other_data.csv`
  (`num_periods = 1`), written by `utils.record_utils.save_recording_data()`. This is a sweep
  configuration directory without `static.raw`, so `eval_bias_configs.py` cannot process it.
- `MAX_RECORD_DURATION` (30 s) is only a safety timeout; the recording stops when the stage stops.

### `events2pol/sweep_bias_configs.py` — Complete
Records a grid of bias configurations in one run.

- Builds the configuration grid as the cross product of `bias_diff_off`, `bias_diff_on`,
  `bias_fo`, and `bias_hpf` ranges.
- Writes one subdirectory per configuration, named
  `{scene}_off_{v}_on_{v}_fo_{v}_hpf_{v}`, under `--output-dir`. `eval_bias_configs.py` and
  `register_sweep.py` treat every subdirectory holding `other_data.csv` as one configuration.
- Inside each directory the five files are named by role alone: `rotation.raw` (the rotation
  recording, covering `num_periods` 180-degree periods), `static.raw` (a 5-second recording with
  the stage stationary at the rotation's end angle, used as a noise reference), `positions.npy` (host time, raw stepper
  position), `ts_samples.npy` (host time, event timestamp), and `other_data.csv` (start angle,
  number of periods, and the four bias values).
- The bias values appear both in the directory name and in the csv, so a configuration can be
  identified without parsing a path.
- The start angle, and the recording/saving machinery itself (`record_events()`,
  `record_angle_sweep()`, `open_biased_device()`, `save_recording_data()`), live in
  `utils/record_utils.py`, shared with `record_sweep.py`; this module only imports them. What
  stays here is sweep-specific: the configuration grid, the pause/resume mechanics, and the
  per-configuration directory bookkeeping below.
- Each configuration's recording and saving is wrapped so that a failure skips only that
  configuration. `KeyboardInterrupt` is re-raised, so Ctrl-C ends the whole sweep.
- Progress is printed as `[n/total]` per configuration.

**Pause and resume.** `wait_while_paused()` blocks while a file named `PAUSE` exists in
`--output-dir`; creating it pauses the sweep and deleting it resumes. A file is used rather than a
keypress because the sweep spends nearly all its time inside Metavision's window loop, whose key
handler only runs during a recording, and because a file works with no interactive terminal
attached. A pause takes effect at the next configuration boundary, never inside a configuration,
since a rotation recording has to cover its periods continuously while the stage turns. The stage
is repositioned to the start angle at the beginning of every recording, so where it was left
standing while paused does not matter.

`--resume` skips configurations that already completed, for continuing a sweep that was
interrupted. Completion is judged by `config_is_complete()`, which tests only for `other_data.csv`;
that file is written last, so it cannot exist unless every preceding step finished. Without
`--resume`, an existing configuration is recorded again. In either case, once a configuration is
going to be recorded, `clear_stale_outputs()` deletes any files an earlier interrupted attempt
left in its directory, since `log_raw_data()` is not guaranteed to truncate an existing path and a
leftover `positions.npy` or `.raw.tmp_index` would otherwise be read as part of the new recording.
Only the filenames this script writes are removed.

`--name` is required. Pressing Q or Escape ends only the recording in progress; the sweep
continues to the next configuration.

### `events2pol/utils/record_utils.py` — Complete
Recording machinery shared by `record_sweep.py` and `sweep_bias_configs.py`: event capture, stage
motion, position/timestamp logging, bias control, and saving the non-event recording outputs.

- `START_ANGLE` (51.15 degrees): the LP angle at the start of the first recorded period. Used by
  both callers.
- `record_angle_sweep()` runs one padded angle sweep: `angle_sweep()` drives the stage to the end
  angle on a background thread, `log_positions()` polls `stage.status['position']` on another,
  and `record_events()` runs on the calling thread (see below), all synchronized by two
  `threading.Event`s (`recording_started`, `stopped_moving`). Returns the logged positions and
  the `ts_samples` ((host_time, last_event_ts_us) pairs) `record_events()` filled in.
- `record_events()` opens an `MTWindow`/`PeriodicFrameGenerationAlgorithm` preview, logs raw data
  to `log_path`, and stops on a timeout, a window close, Q/Escape, or `stopped_moving` being set
  externally. **Must run on the real main thread on macOS** (load-bearing): `MTWindow` is a
  GLFW/Cocoa construct, and Cocoa GUI calls from a background thread hard-crash with `SIGTRAP`
  ("NSUpdateCycleInitialize() is called off the main thread"), not a catchable Python exception --
  callers invoke `record_events()` directly on the calling thread rather than via
  `threading.Thread`; only `angle_sweep()`/`log_positions()`/`monitor_motion()` (no GUI calls) run
  as background threads.
- `load_bias_file()` (parses a Prophesee `.bias` file via `I_LL_Biases`, reimplemented in Python
  since HAL's own `I_LL_Biases::load_from_file` isn't exposed through the Python bindings) and
  `print_bias_trace_summary()` (prints the HAL bias register trace log). Library functions with no current caller; available
  for a future CLI flag.
- `set_biases()` applies any of the four bias values that aren't left `None`.
- `open_biased_device()` opens a fresh HAL device (`initiate_device("")`) and applies
  `set_biases()` to it. **One device per recording is load-bearing (macOS):**
  `EventsIterator.from_device()` may only be constructed once per device for the life of the
  process — a second call on an already-used device segfaults natively inside metavision_hal's
  live decode path (reproduced and confirmed via the macOS crash report's backtrace: a
  dangling/null pointer left behind by the first iterator's torn-down state; `far: 0x8`). Biases
  also do not survive a device close/reopen — confirmed to reset to the factory default of 0 — so
  `open_biased_device()` re-applies them immediately after opening.
- `save_recording_data()` writes `positions.npy`, `ts_samples.npy`, and then `other_data.csv`
  (given by the caller as a dict) into a configuration directory. `other_data.csv` being written
  last is what makes it usable as `sweep_bias_configs.py`'s completion marker.

### `events2pol/utils/calib.py` — Complete
Module-level script with no functions. Moves the stage to a hardcoded angle, converts the raw
stepper position to degrees, and prints it. Used to determine the linear polarizer's zero angle
in the stage's frame.

---

## Stage speed, and the cost of a sweep

The rotation stage runs below 50 degrees per second, so one 180-degree period takes roughly 9
seconds (measured: 8.8 to 8.9 seconds per period). This is accepted for the proof of concept, but it
sets the cost of a full sweep. At `num_periods = 5` (the value in `sweep_bias_configs.py`) each
configuration spends about 46 s rotating (920 degrees, including the 20 degrees of padding
`record_angle_sweep()` adds), about another 46 s returning to the start angle, and 5 s on the static
recording, so the current 42-configuration grid takes roughly 70 minutes. The return leg assumes
`set_angle(precision=True)` is a direct move; if it forces a home-to-switch cycle first, add that.
Disk for `scene_b3`, measured: 114 GB of rotation recordings (1.7–4.2 GB each, larger at more
sensitive biases) and 12 GB of static recordings.

---

## EVK4 Notes

Non-obvious behaviour of the EVK4 and the Metavision SDK. Every item here was measured, not taken
from documentation: **Hot pixels** on the `scene_b3` sweep, everything else on the recording in
`data/orig_events/`.

### EVT3 timestamps wrap every 2^24 microseconds

EVT3 encodes event times in a 24-bit microsecond field, so the encoded value wraps every
`2**24 = 16_777_216` microseconds, or about 16.78 seconds. A decoder recovers absolute time by
counting those wraps as it goes.

**The wrap count is decoder state and is never written to the file.** A decoder opening a file
starts counting from zero, so it reports the true device time modulo `2**24`. This was confirmed
exactly: the recording's first event decodes as `14_677_480`, and its true device time of
`836_761_064` taken modulo `2**24` is `14_677_480`.

Consequences:

- Timestamps read back from a file cannot be compared against timestamps captured live unless the
  wrap count is restored. The two clocks differ by exactly `n * 2**24` microseconds, where `n` is
  the number of wraps that elapsed between the device starting to stream and `log_raw_data()`
  being called. For the recording in `data/orig_events/`, `n = 49`, or 822.08 seconds.
- Because the difference is always a whole multiple of `2**24`, `n` is recoverable by rounding,
  and any sub-wrap lag between the two reference instants rounds away. There is a margin of
  plus or minus 8.39 seconds before the rounding would pick the wrong wrap.
- Differences *within* a single file are unaffected. Only the absolute origin is lost, so
  durations, rates, and relative timing are correct without any correction.

### `do_time_shifting` does not resolve this

Both settings were measured on the same file:

| `do_time_shifting` | first event timestamp |
|---|---|
| `False` | `14_677_480` us — fresh-decode time, that is true device time modulo `2**24` |
| `True` | `9_704` us — the above minus the file's stored time-shift of `14_667_776` us |

`True` rebases the recording to start near zero; `False` keeps the wrapped absolute value.
Neither reproduces the live decoder's timestamps. `phase_crop_and_augment.py`'s `phase-crop`
subcommand needs the absolute device-clock domain instead, so it reads with `False` (via
`eval_bias_configs.load_raw_events_in_boxes()`) and relies on `convert_positions()`'s wrap
correction. Everything that correlates events to host time uses `False` and needs the wrap
correction.

With `do_time_shifting=False` and no explicit `start_ts`, `EventsIterator` iterates from
*absolute* device-clock zero, not the file's first event -- any file whose first event isn't near
`ts=0` produces empty leading slices until the iterator catches up to where the recording
actually starts. Code that reads `.t` off a slice (e.g. to get its first/last timestamp) must
skip zero-size slices first, or it will index into an empty array.

### Live and file timestamps come from different decoders

`EventsIterator.from_device()` decodes from the device and has been counting wraps since the
device started streaming. `device.get_i_events_stream().log_raw_data()` writes the encoded bytes
from the moment it is called. Both see the same events; only their wrap counters differ. This is
the origin of every issue above.

### Live iterator slices are aligned to absolute multiples of `delta_t`

Slice boundaries fall on absolute multiples of `delta_t`, not on offsets from when iteration
started. Every one of the 1449 `ts_samples` entries, each recording a slice's last event
timestamp, is congruent to `-1` modulo the default `delta_t` of 10000 microseconds.

A slice can also be empty, and the final slice of a file may be shorter than `delta_t`. Dividing
an event count by `delta_t` therefore understates the rate for that last slice, which is why
`eval_bias_configs.load_raw_events_in_boxes()`'s rate gate cannot produce a false positive.

### Event array layout

`EventsIterator` yields a structured array with fields `x` (`uint16`), `y` (`uint16`), `p`
(`int16`), and `t` (`int64`), with an itemsize of **16 bytes** including padding. Polarity is
`1` for ON and `0` for OFF.

The itemsize matters for memory: the 900 million event recording in `data/orig_events/` occupies
about 14 GB once held as one concatenated array. This is why
`eval_bias_configs.load_raw_events_in_boxes()` keeps only the events inside the patch boxes of
each slice.

Sensor geometry from `get_size()` is `(720, 1280)` as `(height, width)`. `phase_crop_and_augment.py`'s `phase-crop` subcommand crops 4 native-sensor windows
(`CROP_WINDOWS`) directly out of the full `(720, 1280)` frame.

### Hot pixels

Measured on `scene_b3` rotation recordings, as per-pixel ON and OFF counts over the 5 analyzed
periods (about 44 s) within the 72 selected patches, each divided by its set's median for that
polarity (E5 in [exp_bias_and_sensor.md](exp_bias_and_sensor.md)).

- Hot pixels fired in the OFF polarity only.
- The strongest hot pixels produced 1,500–6,000 times the median count. Several pixels in the
  same configuration had exactly the same count (for example 521,634, about 11,800 events per
  second), which suggests they fire continuously at a maximum rate rather than being moderately
  noisy.
- The number of hot pixels depends on the OFF bias: none in the patches at OFF = -10, 3–5 per set
  at OFF = -20, and 11–16 per set at OFF = -30, largely independent of ON, FO, and HPF.
- The separation between normal and hot pixels depends on the configuration. Counting pixels
  between 10 and 20 times the median (above normal, but not masked):
  - OFF = -10: none in 10 of 12 configurations, one pixel in the other two (both FO = 35,
    HPF = 60, `low_dolp`). The masked pixels there were 100–350 times the median.
  - OFF = -20: at most two pixels per set; the weakest masked pixel per set ranged from about 36
    to about 6,000 times the median, below 100 times in several FO = 0 and 35 configurations.
  - OFF = -30: 1–7 pixels per set, and some masked pixels were only 20–30 times the median.

A single hot pixel in an 8x8 patch contributes far more events than the other 63 pixels
combined, so without masking it determines that patch's `c1`. `HOT_PIXEL_FACTOR = 20` in
`eval_bias_configs.py` lies in a wide gap for most OFF = -10 and -20 configurations; at OFF = -30
there is no gap, and the exact value changes which pixels are masked.

**This measurement doesn't transfer across sensor sessions.** `indoor_50`'s own training events,
captured at this same OFF = -10, in fact show 81 hot pixels -- hot pixels are a property of the
specific physical chip/session, not just the bias. See `events2pol/check_hot_pixels.py` under
**Dataset quality checks (`indoor_50`)** in [src_dataset.md](src_dataset.md), and `data/indoor_50/hot_pixels.csv`.

### The SDK needs its own environment

The SDK is installed under `C:\Program Files\Prophesee` and is not importable from the base conda
environment: `import metavision_core` succeeds, but `metavision_core.event_io` fails on a missing
`metavision_sdk_base_paths_internal`. The `events2pol` conda environment
(`C:\Users\oddly\.conda\envs\events2pol`) imports it correctly. `register.py` does not need the
SDK and runs anywhere; `eval_bias_configs.py` imports it only inside
`load_raw_events_in_boxes()`, so its analysis functions can be imported without it.

---

## FLIR camera notes

FLIR polarization captures are taken with the camera's capture GUI; there is no FLIR recording code
in `src/`. Code that reads captures (`FLIR_utils.py`, `register.py`) is in
[src_dataset.md](src_dataset.md). Every item here is recorded in an experiment, not taken from
documentation.

- **File layout.** `.h5` files with `camera/frames` of shape (frames, 2048, 2448, 1), uint16. The
  `indoor_50` GT captures and the E20 captures have 25 frames each (E17, E20).
- **`indoor_50` GT captures.** Integration time 25 us in every frame of every scene; 25 frames over
  0.90 s (38 ms apart). The files do not record gain (E17).
- **Raw values** come in steps of 16 with a minimum of 16 (E17, E20).
- **Settings of the E20 captures.** Mono16, ADC gain 0, no automatic settings (E20). The files do
  not record whether the `indoor_50` captures used the same settings.
- **Black level.** The capture GUI does not expose a black-level setting, and the files do not
  record gain or black level (E20). E20 measures the zero-light level; see
  [exp_gt_quality.md](exp_gt_quality.md).
