# DMD wavelength selection

A prism spreads the spectrum across the DMD. A line of mirrors picks a narrow band, and a
second prism recombines what the line passes. The light then goes through the sample to the
spectrometer.

```
source → prism → spectrum on the DMD (lines pick bands) → prism (recombine) → [sample] → CCT10
```

| file | what |
|---|---|
| `calibrate_wavelength.py` + `settings/calibrate_wavelength.json` | steps one line across the DMD, finds each peak's centre wavelength → `dmd_calibration.csv` |
| `dmd_measure.py` + `settings/dmd_measure.json` | single measurements (1–3 wavelengths) and scans, sample in / out, analysis |
| `lib/dmd_live.py` | the live view of `dmd_measure.py` (menu 3): the spectrum in real time, in nW/nm or counts, lines 1–3 switched on and off, their power set (0 to 1), and equal in pixel width, in nm or in power; Save spectrum for the one on screen ([Live view](#live-view)) |
| `lib/dmd_common.py` | hardware, simulator, peak finder, calibration file |
| `lib/power_conversion.py` + `settings/WM-AC3_conversion/` | counts → nW, picking the power calibration, and the built-in WM‑AC3 one ([Power units](#power-units)) |
| `lib/check_thinning.py` | checks the live view's line power (0 to 1) with the power meter ([how](#check-the-line-power-check_thinningpy)) |
| `lib/dmd_diagnose.py` | troubleshooting: why IN ≠ OUT with nothing in the beam, and where the time goes |

Hardware: [`dlp6500-hid`](https://github.com/shentevski/dlp6500-hid) (`import dlpc900_hid`), the
same library as `toggle_dmd_patterns.py`, and
[`thorlabs_spectrometer`](https://github.com/shentevski/thorlabs_spectrometer) (Windows only).
Close the TI LightCrafter GUI first. `--simulate` runs anywhere and rehearses every prompt,
file and figure.

Line positions are **offsets in mirror rows from the chip centre**, drawn with the `*_rows`
patterns (exactly `width` rows at every offset), as in `toggle_dmd_patterns.py`.

## Order of work

1. **Check `calibrate_wavelength.json`.** `orientation` (90 = vertical lines, like the toggle
   script), `line_on`, and the offset range. `line_on: false` means the lines are OFF mirrors
   on an ON field, as in the toggle script. If that's the wrong way round, the calibration
   stops and tells you to flip it.
2. **Rehearse:** `python calibrate_wavelength.py --simulate`, then `python dmd_measure.py --simulate`.
3. **Calibrate:** `python calibrate_wavelength.py`. Look at `calibration.png`: the residuals
   should be small and without structure.
4. **Measure:** `python dmd_measure.py`. It takes the newest calibration automatically.

Recalibrate after anything moves: the prisms, the DMD, or the fibre.

## Calibration

1. The DMD passes everything (the whole spectrum). The script compares this with blocking
   everything. If blocking is brighter, `line_on` is the wrong way round and the script stops.
2. You type an exposure and see how full the brightest pixel gets. Pass‑everything is the
   brightest any line can be, so nothing clips during the scan. Aim for 50–70 %.
3. The line steps from `offset_start` to `offset_stop`, `offset_step` rows at a time. A
   background is taken before and after (interpolated in time) and subtracted.
4. For each position it finds the peak in `wl_min_nm`–`wl_max_nm`: its centre
   (`peak_method`), FWHM and height. A position isn't used if the peak is dimmer than
   `min_peak_counts`, clipped, or at the band edge. A clipped line's half maximum is
   unknown, so its FWHM comes from its unclipped flanks instead: a band blurred by a
   Gaussian is fitted to them, the clipped pixels counting only as "at least this"
   (`fwhm_method` says which; within ~5 % when the top 10 % of the line is clipped).
5. It fits a polynomial wavelength(offset) of `fit_order`. A prism's dispersion is smooth but
   not linear: in the simulation it goes from 0.08 to 0.18 nm per row across the chip.
   Positions more than `max_residual_nm` off the fit are dropped one at a time and the fit is
   redone. The fit must be monotonic, or the measurement script refuses it.

Output in `<data_dir>/calibrations/<date>_<time>/`:

| file | contents |
|---|---|
| `dmd_calibration.csv` | `offset_rows`, `wavelength_nm` (the fit, blank outside the measured range), `measured_nm`, `fwhm_nm`, `fwhm_method`, `peak_counts`, `residual_nm`, `used`, `status` |
| `calibration_spectra.csv` | every background‑subtracted spectrum, one column per offset |
| `background.csv` | the backgrounds before and after |
| `calibration_run.json` | settings, fit coefficients, summary; the measurement checks the geometry against it |
| `calibration.png` | spectra, fit, residuals, FWHM of every position (used, outlier, clipped) |

`python calibrate_wavelength.py --reanalyse <calibration folder>` redoes the peaks, widths, fit and
figure from a saved scan, without hardware, with the analysis settings now in
`calibrate_wavelength.json`. It writes into `<folder>/reanalysis_<date>_<time>/`, which the
measurement scripts never pick up by themselves.

`dmd_measure.py` only reads `offset_rows` and `wavelength_nm`, and interpolates linearly
between rows. A wavelength goes to the nearest whole mirror row; the script prints the
wavelength at that row.

## Measurement

`python dmd_measure.py` opens a menu that stays connected between measurements (`q` quits;
Ctrl‑C during a measurement returns to the menu).

After the exposure, every measurement also asks for the **number of frames**. Each frame is
a separate spectrum (`hw_average` × exposure). Results are the mean over the frames, and the
spread of the frames gives the error bars (see [Error bars](#error-bars)). Enter keeps the
last exposure and number of frames.

**1 = single measurement.** Choose 1, 2 or 3 wavelengths, the exposure and the frames. Then
**sample IN** → Enter → frames, and **sample OUT** → Enter → frames. If anything clipped, it
offers to measure again with a shorter exposure. Lines that would overlap on the DMD are
refused. Files go in `<data_dir>/single/` as `<date>_<time>_<n>wl_*`:
- `sample_in.csv`, `sample_out.csv`: `wavelength_nm`, `net_counts` (mean of the frames −
  background), `net_std` (standard deviation of the frames, per pixel), `raw_counts`,
  `background_counts`;
- `frames.npz`: every frame and every background frame, raw (what the analysis reads);
- `meta.json`.

**2 = scan.** Choose start, stop and step (nm), the exposure and the frames. The whole scan
runs with the sample IN, then the whole scan with it OUT, so the sample is moved only once.
- **1 = one peak:** one line steps across the range.
- **2 = scanning + stationary peak:** tests whether the two wavelengths together do
  something that each alone doesn't. At every step the DMD shows three patterns, each for
  the full number of frames:
  1. the scanning line alone;
  2. both lines;
  3. the stationary line alone.

  A step takes about 3× as long as in scan 1. Steps where the two lines would overlap on
  the DMD (closer than `line_width_rows`, ~3 nm) are skipped. That is the only gap: each
  peak's own transmission comes from the spectra where it is alone, so overlapping peaks
  in the spectrometer don't matter. See [Two wavelengths together](#two-wavelengths-together).

Files go in `<data_dir>/scan/<date>_<time>_1peak/` (or `_2peak/`), all prefixed with the
date and time:
- `sample_in.csv`, `sample_out.csv`: mean of the frames − background, one column per step.
  In scan 2 there is one file per pattern: `sample_in_scan.csv`, `sample_in_both.csv`,
  `sample_in_stat.csv`, and the same for `out`;
- the same with `_std`: the per‑pixel standard deviation of the frames;
- `steps.csv`, `background.csv`, `frames.npz` (every frame, raw) and `meta.json`.

The scan prints how far the measured peak centres are from the calibration, as a running
check of it. In scan 2, it also prints how steady the stationary peak's in/out ratio is over
the scan (alone): a spread there is source drift.

### Analysis

After every measurement it asks which analysis to run (one or more, e.g. `1,3`; `a` = all;
Enter = none):

| | | |
|---|---|---|
| 1 | subtract | in − out |
| 2 | divide | in / out (the transmission) |
| 3 | absorbance | −log10(in / out), positive when the sample absorbs |

"in" and "out" are the background‑subtracted sample‑in and sample‑out spectra. The ratios are
left out (NaN) where the sample‑out signal is below `min_signal_counts`.

- **Single:** on the counts integrated over each peak, which are the results
  (`<…>_peaks.csv`, printed as `value +- error`). The same formulas are also applied pixel by
  pixel across the spectrum, for looking at only (`<…>_subtract.csv`, …). Plus
  `<…>_analysis.png`.
- **Scan:** on the counts integrated over the peak at every step (`<…>_results.csv`), against
  the wavelength, plus `<…>_analysis.png`.

A peak is integrated over its centre ± `band_halfwidth_nm`, or, when that is null, over its
centre ± `window_fwhm` × its FWHM (default 1.5, the window the power conversion was made
with). The centre and the FWHM are found in the sample‑OUT spectrum within `search_nm` of the
calibrated wavelength. With a power conversion (the default) in, out and in − out are also
given in nW: see [Power units](#power-units).

### Power units

With a power conversion (the default), the analysis also gives the light in **nanowatts**
(nW, 10⁻⁹ W). Every counts column is still written, and in / out and absorbance (ratios)
don't change. The conversion is applied when the data are analysed, so `--analyze` redraws
old measurements in nW too; the raw files and `meta.json` are never changed.

**A line.** Its power is

```
P = F(λ) · A / t
```

| symbol | meaning |
|---|---|
| P | power of the line, in W (printed and plotted in nW) |
| A | the line's counts: background‑subtracted counts summed over its window |
| window | centre ± `window_fwhm` × FWHM, where FWHM is the line's full width at half maximum in the sample‑OUT spectrum |
| t | exposure, in ms |
| λ | the line's centre as the spectrometer measures it (not the calibrated wavelength) |
| F(λ) | conversion factor, in W per (count/ms), from a power calibration |

**Which power calibration.** With `"power_conversion": "auto"` (the default), F comes from
`<data_dir>/calibrations/<date>_<time>_power/`, where `calibrate_power.py` saves. The script takes
the newest one made before the measurement, and with the same wavelength calibration if there is
one. A new measurement therefore gets the newest one, and data analysed again later keep the
conversion of their own time. Runs that were not finished or not analysed are skipped. The console
and `_power_conversion.json` say which one was used and why. If a run needs `reanalyse_power.py`
(a step that one smooth curve can't follow), put its `…_reanalysis_summary.json` in the run's
`_power` folder: it goes before the run's own conversion.

**WM‑AC3** is the built-in one, used until there is a power calibration in `calibrations/`. The
numbers below are for it. In that run (20261124_190405), every line was measured with the
spectrometer and with a power meter. ln F is fitted with two 4th‑order polynomials in λ, one
for below and one for above 505.6 nm, blended into each other over about 2.6 nm
(`reanalyse_power.py --join`). It matches the power meter to 1.31 % rms over WM‑AC3's 37
used lines, and to about 3 % at 498–508 nm, where the two join. It covers 422.0–602.7 nm.
A copy of it is in `settings/WM-AC3_conversion/`: the reanalysis summary and the
run's meta (what WM‑AC3 was measured with), so nW work without the SSD.
Check: WM‑AC3's own spectra, put through this script's window and conversion, give the
power‑meter readings with the same 1.31 % rms (mean +0.01 %).

**A pixel** (the spectra in the figures), in nW/nm:

```
p = F(λ_F) · c / t / Δλ
```

| symbol | meaning |
|---|---|
| c | the pixel's background‑subtracted counts |
| Δλ | the pixel's width, in nm |
| λ_F | where F is taken: the line's centre for a pixel inside a line's window, else the pixel's own wavelength |

So p × Δλ summed over a line's window is that line's P.

**In nW:**
- single: the sample‑in and sample‑out spectra and in − out per pixel (nW/nm); the
  integrated in, out and in − out (nW), printed with the counts they come from;
- scan: in, out and in − out against the scanning wavelength (nW), in scan 2 for the
  stationary peak too, and the map both − scan − stat (nW/nm);
- [live view](#live-view): the spectrum (nW/nm) and each line's power (nW);
- not in nW: in / out, absorbance, excess light, extra absorbance (ratios), the calibration
  and `dmd_diagnose.py`.

Added files and columns (errors end in `_std` or `_sem`, as `error`):

| file | added |
|---|---|
| `_peaks.csv` (single) | `factor_W_per_count_per_ms` (F at the line's centre), `in_nW`, `out_nW`, `subtract_nW`, with errors |
| `_spectra_nW.csv` (single) | per pixel: `wavelength_nm`, `pixel_width_nm` (Δλ), `factor_at_nm` (λ_F), `factor_W_per_count_per_ms`, `in_nW_per_nm`, `out_nW_per_nm`, with errors |
| `_subtract.csv` (single) | `subtract_nW_per_nm`, with its error |
| `_results.csv` (scan) | `factor_W_per_count_per_ms`, `in_nW`, `out_nW`, `subtract_nW`, with errors; in scan 2 the same with `stat_` for the stationary peak |
| `_interaction_in_nW_per_nm.csv`, `_interaction_out_nW_per_nm.csv` (scan 2) | both − scan − stat per pixel, in nW/nm |
| `_power_conversion.json` | which conversion was used, its summary, the exposure, the window and the warnings |

**Errors.** The nW error bars are the frames' scatter, scaled by the same factor as the
values. F's own error is not in them: it is a **scale error**, the same for every value at
one wavelength (sample in and out alike, so it cancels in in / out). The figure titles and
the console state it instead.

**Outside 422.0–602.7 nm** there is no conversion: the nW columns are NaN, the figures hatch
that range ("no power conversion"; grey in the scan‑2 map), and the console gives those lines
in counts.

**When it holds.** F holds for the setup its power calibration measured. The script still
converts, but warns (on the console, in the figure title as "differs from WM‑AC3: …", and in
`_power_conversion.json`) when a measurement
differs from it. For WM‑AC3 that is:
- `line_width_rows` other than 20, or `hw_average` other than 5;
- `background` other than `dmd`: the shutter background leaves the DMD scatter and the room
  light in the counts;
- another window than centre ± 1.5 × FWHM (`window_fwhm`, or `band_halfwidth_nm` set). With
  ± 1 × FWHM, WM‑AC3's own lines come out 5 % low on average (8.7 % rms);
- a DMD calibration other than 20261124_185930 (WM‑AC3's). If the setup was realigned since
  WM‑AC3, the conversion is no longer valid: run `calibrate_power.py`.

Another exposure gives no warning. F is per count/ms, so it assumes the counts grow in
proportion to the exposure; WM‑AC3 was measured at 150 ms only, so that is untested, and the
console notes it.

**Back to counts:** set `"power_conversion": null` in `dmd_measure.json`, or add
`--power-conversion null` for one run. With `"window_fwhm": 1` as well, the output is byte for
byte what the script gave before the power units were added (checked on 20 single
measurements and both kinds of scan), except 4 figures where value labels used to overlap and
are now placed apart.

**A conversion of your choice:** set `power_conversion` to a `…_reanalysis_summary.json` from
`reanalyse_power.py`, or to a `…_conversion.json` from `calibrate_power.py`, as a path relative
to the main folder or an absolute one.

### Two wavelengths together

Scan 2 only. If the wavelengths don't act on each other, the light with both lines on is
the sum of each alone, pixel by pixel:

```
both = scan + stat        →   excess light  = Σ both / Σ (scan + stat) − 1
```

Σ runs over the two peaks' windows. It is computed for every step with the sample IN, and
with the sample OUT as the **control**. With nothing in the beam, the control must be zero;
whatever is left is the instrument (detector nonlinearity where the peaks overlap, scatter
that depends on the pattern, drift between the three patterns). The result corrected by
the control is

```
extra absorbance = −log10[ (1 + excess_in) / (1 + excess_out) ]
```

It is positive if the sample absorbs more when both wavelengths are on.

Output:
- **Printed:**
  - the excess light for the control and the sample, each with a chi2 per step. Near 1
    means noise only. A control well above 1 means the instrument or drift adds noise, and
    the significance below is overstated;
  - the extra absorbance, with the steps beyond 3 standard errors listed, or "no effect
    beyond the noise". Significance always uses the standard error of the mean, whatever
    `error` is set to.
- **`<…>_results.csv`:** `excess_in_pct`, `excess_out_pct`, `extra_absorbance` (each with
  its error), `extra_absorbance_z` (value / standard error), and `other_in_counts` /
  `other_out_counts`: excess light **outside** the two peaks, which is where new light such
  as emission would appear.
- **`<…>_interaction_in.csv`, `<…>_interaction_out.csv`:** both − scan − stat per pixel, one
  column per step.
- **`<…>_interaction.png`:**
  - the excess light (IN and control);
  - the extra absorbance;
  - a map of both − scan − stat per pixel (sample IN; in nW/nm with a power conversion)
    against the scanning wavelength. With no effect it is noise everywhere. An effect
    shows up as a feature on the scanning peak's diagonal or on the stationary peak's
    horizontal line.

Checked in simulation:
- **No effect:** all steps within 3 standard errors (largest 2.3), chi2 per step 0.83.
- **Injected effect** (1 % extra absorption when both are on, around a scanning wavelength
  of 650 nm, i.e. extra absorbance 0.0044): found at 640–660 nm, 0.0047 ± 0.0009 at 650 nm.
  The residual from the injected curve had chi2 per step 0.81.

### Error bars

1. Every frame has the background subtracted, and the peak is integrated frame by frame.
2. The mean of the N integrals is I. Their spread gives the error e:
   - `error: "std"` (default): e = standard deviation of the N frames;
   - `error: "sem"`: e = standard error of the mean, √(std²/N + e_bg²), where e_bg is the
     error of the averaged background.
3. The error is propagated, with sample in and sample out independent:

| | value | error |
|---|---|---|
| subtract | I_in − I_out | √(e_in² + e_out²) |
| divide | T = I_in / I_out | T · √((e_in/I_in)² + (e_out/I_out)²) |
| absorbance | A = −log10 T | √((e_in/I_in)² + (e_out/I_out)²) / ln 10 |

The CSV columns carry the type in their name, e.g. `absorbance_std` or `absorbance_sem`.
`--analyze` with the other `error` setting recomputes them from the saved frames. In the
figures, the values are labelled `value ± error` and the title states which error it is. The
scan legends give the median error bar, because the bars are often smaller than the markers.

**What the error bars don't include:** source drift and sample repositioning between the IN and
OUT measurements. The frames are taken back to back, so they can't see either. In simulation
the frame errors match the real scatter of repeated measurements once drift is switched off;
with the simulator's 0.3 % drift the scatter was about 20 % larger. To include drift, repeat
the whole in/out measurement a few times, or run the empty test (air for both), and use the
spread of the results.

To analyse saved data again, with another analysis or other settings, and no hardware:

```
python dmd_measure.py --analyze <path to …_meta.json, or a scan folder>
```

## Settings

`calibrate_wavelength.json`. The first block is **shared**: the measurement reads it from this
file too, so the DMD geometry is set in one place (putting these keys in `dmd_measure.json`
is refused).

| key | meaning |
|---|---|
| `dmd_width`, `dmd_height` | 1920 × 1080 (DLP6500) |
| `orientation` | 0, 90, 45 or −45 degrees (90 = vertical lines) |
| `line_on` | `false`: lines are OFF mirrors on an ON field (as in the toggle script) |
| `dmd_settle_s` | wait after a pattern change before a spectrum |
| `spectrometer_id` | `null` = the first one found |
| `hw_average` | frames the spectrometer averages per spectrum |
| `full_scale_counts` | raw counts at saturation |
| `background` | `dmd`: spectrum with the DMD blocking everything (removes dark, ambient light and DMD scatter); `shutter`: spectrometer shutter (dark only) |
| `background_frames` | spectra averaged per background |
| `data_dir` | `null` = `Desktop/DMD_data` (simulated runs: `…/simulated`) |
| `offset_start`, `offset_stop`, `offset_step` | the calibration scan, in mirror rows from the centre |
| `line_width_rows` | line width for the calibration |
| `exposure_ms` | offered at the exposure prompt (Enter takes it) |
| `wl_min_nm`, `wl_max_nm` | where peaks are looked for |
| `min_peak_counts` | dimmer peaks are not used |
| `peak_method` | `centroid` (weights: counts − threshold), `gaussian` (parabola through ln counts), `max` (brightest pixel, refined) |
| `peak_threshold_rel` | pixels above this fraction of the peak give its centre |
| `fit_order` | polynomial order; `null` = no fit, straight lines between the measured centres |
| `max_residual_nm` | positions further than this from the fit are dropped |

`dmd_measure.json`:

| key | meaning |
|---|---|
| `calibration_file` | `null` = the newest in `<data_dir>/calibrations/`; or a CSV (or its folder) |
| `line_width_rows` | line width for measurements (narrower = narrower band, less light) |
| `exposure_ms` | offered at the first exposure prompt; after that, the last one you used |
| `frames` | offered at the first frames prompt; after that, the last one you used |
| `error` | `std`: error bars = standard deviation of the frames; `sem`: standard error of the mean (+ background) |
| `scan_start_nm`, `scan_stop_nm`, `scan_step_nm` | offered at the scan prompts (`null` = the calibrated range) |
| `band_halfwidth_nm` | peaks are integrated over centre ± this (nm); `null` = ± `window_fwhm` × the FWHM. Set with a power conversion, it gives a warning |
| `window_fwhm` | the window in FWHMs when `band_halfwidth_nm` is null; 1.5 = the window the power conversion was made with |
| `search_nm` | how far from the calibrated wavelength a peak is looked for |
| `min_signal_counts` | in/out and absorbance only where sample‑out has at least this |
| `power_conversion` | counts → nW: `"auto"` = the newest power calibration in `<data_dir>/calibrations/`, WM‑AC3 until there is one; or a `…_conversion.json` or `…_reanalysis_summary.json`, relative to the main folder or absolute; `null` = counts only. See [Power units](#power-units) |

Any key can be overridden for one run on the command line, e.g. `--line-width-rows 10`.
A misspelled key in a JSON is rejected with the list of valid keys.

## Live view

`python dmd_measure.py` → **3 = live view** shows the spectrometer spectrum in real time
while you switch up to three DMD lines on and off. Use it for aligning and checking the
setup; **Save spectrum** keeps the spectrum on screen (see below). The code is in
`dmd_live.py`.

1. Type the exposure in the terminal (Enter keeps the last one). The window opens and takes
   a background (see below).
2. Type a wavelength in a line's box and press Enter (or click anywhere else).
3. For less than the full power, type a number from 0 to 1 in its power box
   ([Line power](#line-power-0-to-1)).
4. Choose what the lines have in common: **Equal pixel width**, **Equal width** (in nm) or
   **Equal power** ([Equal lines](#equal-lines-pixel-width-width-or-power)).
5. Click the line's **OFF** button: it turns blue and says **ON**. The DMD shows exactly the lines
   that are on; with none, it blocks everything.

What the window shows, from top to bottom:
- **The brightest pixel** as % of full scale: the raw counts, before the background is subtracted.
  It turns red and says CLIPPED when the detector saturates. Under it, the exposure, the averages
  (`hw_average`) and the spectra per second.
- **Spectrum:** power per nm (nW/nm, background subtracted) against wavelength, over the
  calibrated range ± 20 nm. It is hatched where there is no power calibration. Each line on the
  DMD is marked at its calibrated wavelength, with its number.
- **Show counts** switches to the raw counts (no background subtracted), and **Show power**
  back. In counts, the dashed grey line is `full_scale_counts`, where the detector saturates.
  Without a power calibration (`power_conversion: null`) there are only counts.
- **The lines,** a table with a row for each:
  - *set:* ON / OFF, the wavelength and the power. The small print above the boxes says what they
    accept: the calibrated range, rounded inwards to 0.1 nm (with equal power, only where the
    power calibration holds), and 0 to 1.
  - *measured:* the peak near the line: its centre, FWHM (full width at half maximum) and power
    in nW (with **Show counts**, its brightest pixel). A peak with less than `min_signal_counts`
    above the background shows as "no peak here".
  - *made with:* how many mirror rows the line has, and how many of the mirrors in each column.
- **The box at the bottom:** what the DMD shows at this moment ("changing …" while a new pattern goes
  on), and messages. Under it, the calibrations in use and when the background was taken.

**Power:** the same as in the other modes ([Power units](#power-units)): the same power
calibration, and the same window around each peak. So a line's nW is what a single
measurement gives, from one spectrum instead of the mean of many. The window names the power
calibration, and warns in red if it was made with another setup. A line's row says when its nW
can't be trusted:
- "no power calibration here": the line's centre is outside the calibrated range;
- "CLIPPED: the power reads too low": the detector is saturated there, so use a shorter exposure;
- "overlaps a neighbour: the power reads too high": the windows of two lines overlap (lines
  closer than about 3 × their FWHM), so each one also counts some of the other's light.

**Background:** taken when the window opens, as in the other modes (`background`, averaged over
`background_frames`). The exposure can't change while the window is open, so the background always
fits it. **New background** takes it again, for when the room light or the detector's dark level
has changed; the lines go off for that moment. The window shows when it was taken.

**Colours:** blue is what is in use (a line that is on, the option chosen, the box you are typing
in), yellow an entry that is not applied yet, red what was refused or is wrong. The square with a
line's number has the approximate colour of light of its wavelength (Dan Bruton's approximation;
outside 380–780 nm, the colour at the nearer end); it is grey while the line has no wavelength.

**Refused entries:** a wavelength outside the allowed range is refused. So is one whose line
would share mirror rows with another line that is on. The line stays where it was, the box turns
red, and the message at the bottom says why. Switching on a line that has no wavelength yet is
refused too, and so is a power below 0 or above 1, or a width or option with which the lines
that are on would overlap.

**Save spectrum:** saves the spectrum on screen in `<data_dir>/live/`, next to `single/` and
`scan/`, as `<date>_<time>_live_*`:
- `spectrum.csv`: `wavelength_nm`, `raw_counts` (every pixel, nothing subtracted), and with a
  power calibration `background_counts`, `net_counts` (raw − background) and `power_nW_per_nm`;
- `meta.json`: the settings, as in the other modes (exposure, `hw_average`, calibration,
  hardware), the time the spectrum was taken, what the lines had in common (`lines_equal`:
  `rows`, `width` or `power`, with `equal_width_nm` or `equal_power_nW`), and the three lines:
  on or off (`checked`), wavelength, offset (mirror rows), calibrated wavelength, whether it was
  on the DMD, the peak measured there (centre, FWHM, brightest pixel, power and its window;
  `null` when there is none), and how it was made: the power typed (`power_fraction`), its
  `rows`, `share_of_full_power` (and `share_measured`) and the mirrors in each column;
- `power_conversion.json`: which power calibration made the nW;
- `window.png`: a picture of the window.

The file always holds a spectrum taken with the lines that are on. If you click while the DMD is
still changing, the message says so and the first spectrum with those lines is saved; if you
close the window before that, nothing is saved (the terminal says so). With all lines off, you
save the spectrum with the DMD blocking everything, i.e. the background. A
second save in the same second gets `_2`. `--analyze` does not read these files: it is for
single measurements and scans.

**Zoom:** the y axis follows the data. Zooming or panning with the toolbar holds it still;
Home (the house button) makes it follow again.

**Ending:** Close, `q`, or closing the window returns to the menu; so does Ctrl+C in the
terminal. The lines, their wavelengths and powers and what they have in common come back the
next time you open the live view, until you quit the menu.

**Speed:** at most 10 spectra per second. One spectrum takes the exposure × `hw_average`
plus the spectrometer's own overhead; a pattern change adds the DMD upload and
`dmd_settle_s`. While the window is open, one worker thread makes every hardware call
(DMD and spectrometer). The window only sends it requests, so it keeps responding while a
spectrum is being taken. The newest request wins: clicks made while one spectrum is being
taken become one pattern change.

The live view needs a plot window: with `show_plots: false`, or where matplotlib cannot open
a window, it says so and goes back to the menu.

### Equal lines: pixel width, width or power

Three buttons say what the lines have in common. The blue one is in use, and the text next to
them says what it gives.

| button | equal | what limits it |
|---|---|---|
| **Equal pixel width** | mirror rows: `line_width_rows` for every line | nothing; the width in nm differs, as the prism spreads the blue more than the red |
| **Equal width** | the width in nm on the spectrometer (FWHM): the number in the box | narrow: the blur of the optics; wide: the next line |
| **Equal power** | the nW at power 1 | the dimmest line; only where the power calibration holds |

**Equal width** gives every line as many rows as its width takes.
- **The number in the box** starts at the widest line in the wavelength calibration, rounded up
  to 0.1 nm: then no line needs fewer rows than it had there. Type another width and press
  Enter to change it.
- **Narrower** works too: the wide lines then get fewer rows than `line_width_rows`, and less
  light. Below a certain width only the light goes down, because the optics blur every line.
  Its row then says "its narrowest", and the message says how wide it is.
- **The number of rows is measured:** the wavelength calibration gives a first estimate, then the
  line alone on the DMD shows how wide it is, until the width is right within half a row
  (0.04–0.09 nm in the simulation).
- "uneven spectrum": the light changes so much across the line that part of it is below half
  its maximum, so its FWHM is smaller than what its rows span. It gets no more rows then.

**Equal power** gives every line the full power of the dimmest one, by leaving out mirrors of the
others ([Line power](#line-power-0-to-1)). The lines have `line_width_rows` rows.
- **Choose it without a sample in the beam.** The spectrometer measures the power, so what a
  sample absorbs would count. Then the mirrors are held, and the sample can go in.
- **Lines that are off count too**, if they have a wavelength. So a line keeps its power while you
  switch others on and off. To leave a line out, switch it off and empty its wavelength box.
- The power boxes still work: 0.5 is half of the common power.
- It is as right as the power calibration, plus about 1 % for each line's mirrors.

Neither needs a calibration of its own. Each line is alone on the DMD while it is measured, about
15 s for three lines at 150 ms × 5, and what was found is then held. Clicking the button in use
again (or typing the same width again) measures all lines again.

### Line power (0 to 1)

1 is the complete line, 0.5 half its power, 0 none. Each line has its own. (With equal power, 1
is the common power, i.e. the full power of the dimmest line.)

- **How:** fewer mirrors. Every column of the line keeps the same number of mirrors, spread
  evenly along it, so the line keeps its wavelength and width. With 1080 mirrors in a column,
  one mirror is about 0.1 % of the full power.
- **The number of mirrors is measured.** Half the mirrors give roughly between a half and a
  quarter of the power, because the gaps diffract light to the sides and the optics may miss
  it. So when you type a power, the line is alone on the DMD for a few seconds: complete, then
  with fewer mirrors, until its counts are the fraction you asked for, within 1 %. That takes
  three or four patterns with two spectra each, e.g. 6–8 s at 150 ms × 5. If the complete line
  would clip, all of it is done at a shorter exposure.
- **Then it is held.** The number of mirrors doesn't change any more, so the line's power
  follows the lamp's. Switching the line off and on keeps it. A new wavelength is measured by
  itself. To measure it again, type the power again (the same number will do).
- **A sample in the beam** doesn't change it: every one of these spectra goes through the sample.
- **The line's row** says for example "20 rows · 664 of 1080 mirrors" and under it "0.499 of full
  power": what was measured, with a ± when the noise is more than 2 % of it. "not corrected"
  means the line was too dim to measure: it then has that fraction of its *mirrors*, and
  usually less power than you asked for. A longer exposure helps.
- It is a fraction of the counts at the spectrometer. To see whether the light at the sample
  goes down by the same fraction, run [`check_thinning.py`](#check-the-line-power-check_thinningpy)
  once.
- Single measurements and scans (menu 1 and 2) always use complete lines. The lines must be
  vertical or horizontal (`orientation` 90 or 0).

## Check the line power: `check_thinning.py`

When the live view gives a line half its power, does the power meter also see half? The
spectrometer may miss more (or less) of the light the mirror gaps diffract than your sample
does. Run this once, and again when the optics after the DMD change:

```
python lib/check_thinning.py
```

1. Choose the wavelengths (Enter takes five across the calibrated range).
2. Choose where the power meter goes:
   - **1, at the sample's place:** is a line's 0 to 1 also the fraction of its power there?
   - **2, in the spectrometer's place**, as in `calibrate_power.py`: are the nW of a line with
     fewer mirrors right?
3. **Pass 1, spectrometer:** every line complete, with 0.75, 0.5, 0.3 and 0.15 of its mirrors
   (`--parts`), and complete again. Choose the exposure as for the power calibration.
4. **Pass 2, power meter:** the same lines.

It prints every line's power relative to the complete line, from both instruments, and their
ratio. `<<` marks a difference of more than 3 % and 3 standard errors. "What it means" says
whether they agree. If they don't, `thinning.png` shows how far off the live view is, for each
wavelength. "(noisy)" marks a power too weak to tell: more `--pm-readings` help.

The settings of the power meter and the number of frames come from `calibrate_power.json`.
Results are saved in `<data_dir>/diagnostics/<date>_<time>_thinning/`: `thinning.csv`,
`thinning.png`, `raw.npz` (every spectrum and reading) and `thinning.json` (the settings).

## Troubleshooting: `dmd_diagnose.py`

If an air‑vs‑air test does not give in/out ≈ 1, or a measurement is slow, run

```
python lib/dmd_diagnose.py
```

Choose a bright wavelength and the exposure of the failing test, then leave everything alone
for 1–3 minutes. It shows one line and, without anything moving, repeats what the measurement
does, one step at a time:

| test | what changes | what it would reveal |
|---|---|---|
| A | nothing (spectra back to back) | the noise of one spectrum |
| D | the DMD blocks everything, then the line comes back (the DMD background) | the DMD not showing the same line again |
| B | a pause (you typing or moving the sample) | a wrong first spectrum after a pause |
| C1, C2 | the exposure set again, or changed and set back | a wrong first spectrum after an exposure change |
| E | the single measurement itself, IN and OUT | the OUT/IN of the sequence with nothing moved |
| A′ | nothing, at the end | drift over the run |

`<<` marks a number that is more than 3 noise widths (and 1 %) away from 1. "What it
means" names the cause. If nothing is marked, the sequence is fine and the difference came
from the bench, for example an empty holder clipping the beam.

It also times every step (one spectrum, a DMD pattern change, the background) and works out
what one IN + OUT takes. At short exposures most of the time is the spectrometer's
per‑spectrum overhead and the two DMD pattern changes of the DMD background. Results are saved
in `<data_dir>/diagnostics/<date>_<time>/`.

## Rehearsal

`--simulate` uses a white‑LED‑like source, a non‑linear prism, 0.2 % DMD scatter, a sample
with absorption bands at 560 and 650 nm, and a noisy 2048‑pixel spectrometer that clips at
full scale. It models OFF mirrors as the ones that pass light, so `line_on: true` is caught.
A line with a fraction f of its mirrors passes f (1 + f) / 2 of its light.
In simulation the calibration matches the true line centres to about 0.015 nm. The measured
transmissions match the sample's, e.g. 0.684 vs 0.685 at 620 nm.
