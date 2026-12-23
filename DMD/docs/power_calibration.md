# DMD power characterization

How many watts is a spectrometer reading? One DMD line is stepped across the spectrum
twice: first with the spectrometer at the output, then with a power meter in its place.
The analysis compares the power with the **area** and with the **peak** of the line at
every wavelength. The result is a conversion factor against wavelength. With it, any
later line on the spectrometer can be turned into watts.

```
source → prism → DMD (one line = one band) → prism (recombine) → spectrometer   (pass 1)
                                                                → power meter    (pass 2)
```

| file | what |
|---|---|
| `calibrate_power.py` + `settings/calibrate_power.json` | the two passes: spectrometer, then (after you swap) power meter |
| `lib/analyze_power.py` + `settings/calibrate_power_analysis.json` | power against area and peak, the conversion factors, figures |
| `lib/power_common.py` | the power meter (real and simulated), area and peak of a line, `Conversion` |

The DMD, the spectrometer, the simulator, the calibration and the peak finder come from
`lib/dmd_common.py`. The shared hardware settings (DMD geometry,
`line_on`, `hw_average`, `background`, `data_dir`, …) are read from
`calibrate_wavelength.json`, so they are set in one place. The power meter uses
`thorlabs_powermeter`, as in the other general-lab scripts. Close the TI LightCrafter GUI and
the Thorlabs Optical Power Monitor first.

## Terms used

| term | meaning |
|---|---|
| line | a band of the spectrum picked by `line_width_rows` mirror rows on the DMD |
| step | one line position; both passes visit the same steps in the same order |
| area | the line's counts summed over its window, background subtracted (counts) |
| peak | the line's brightest pixel, refined with a parabola through it and its two neighbours (counts) |
| window | where the area is summed: centre ± `band_halfwidth_nm`, or ± `window_fwhm` × the line's FWHM |
| FWHM | full width at half maximum of the line on the spectrometer (nm) |
| exposure | spectrometer exposure per spectrum (ms); `hw_average` spectra are averaged inside the spectrometer |
| power | power meter reading with the line on, minus the reading with the DMD blocking everything (W) |
| factor | power / (counts / exposure), in W per (count/ms); one for the area, one for the peak |
| reference point | the DMD blocks everything, then passes everything; before the scan, every `reference_every` steps, after |
| monitor | the reading with the DMD passing everything, at the reference points; it follows the source's drift |
| rms | root mean square of the steps' deviations from the smooth curve, in % |
| chi2 per degree of freedom | mean of (deviation / its standard error)², corrected for the fitted parameters; about 1 when the scatter is noise only |

## Order of work

1. **Calibrate the DMD** if anything moved: `python calibrate_wavelength.py`. The scan
   takes the newest calibration.
2. **Rehearse:** `python calibrate_power.py --simulate`, and answer every prompt.
3. **Measure:** `python calibrate_power.py`.
4. **Analysis:** runs by itself at the end of the scan. `dmd_measure.py` then finds the result by
   itself. To repeat it: `python calibrate_power.py --analyze` (the
   newest run) or `python calibrate_power.py --analyze <run folder>`.

## The scan: `calibrate_power.py`

1. You choose the scan's start, stop and step (nm). Enter takes the calibrated range.
2. **Pass 1, spectrometer.** The DMD passes the whole spectrum and you type an exposure.
   This is the brightest any line can be at any pixel, so no line clips at an exposure that
   doesn't clip here. Aim for 50–70 %. Then the number of frames: spectra per step, which
   give the mean and its error.
3. At every step the line goes on and the frames are taken. At the reference points the DMD
   blocks everything (the spectrometer's background, interpolated in time between them),
   then passes everything (the monitor). Pass 1 is saved as soon as it is done.
4. **The swap.** The script asks you to put the power meter where the spectrometer's input
   was, with the whole beam on the sensor, and to leave the source, prisms and DMD alone.
   With `zero_pm` it asks you to block the beam (light-tight), zeroes the meter, and asks you
   to unblock. It then prints what the meter reads with the DMD blocking and passing
   everything, and warns if passing gives no more power than blocking.
5. **Pass 2, power meter.** At every step the meter is set to the line's calibrated
   wavelength. It is read with the DMD blocking everything, then with the line on.
   `pm_readings` readings each, after `pm_settle_s` and `pm_discard` thrown-away readings.

The background is read **at every step** in pass 2 because of how the meter works. It
divides its photocurrent by the sensor's responsivity at the wavelength set on it. So the
same broadband scatter reads differently at every setting, and a background read at
another wavelength would not cancel it. In simulation, a background read once at 597 nm
would have put the power 20 % too high at 482 nm and 4 % too low at 712 nm.

Output in `<data_dir>/calibrations/<date>_<time>_power/` (`data_dir` null =
`Desktop/DMD_data`, simulated runs under `…/simulated`), all prefixed with the date and time:

| file | contents |
|---|---|
| `_steps.csv` | per step: `offset_rows`, `cal_nm`, `line_band_nm`, times, `clipped`, `pm_wavelength_nm`, `power_w` (quick: line − background), `power_w_std`, the raw readings |
| `_spectra.csv` | background‑subtracted mean spectrum of every step, one column per step (to look at) |
| `_spectrometer.npz` | every frame, every reference background and monitor spectrum, their times (what the analysis reads) |
| `_power_meter.npz` | every power reading (line, background, reference points), their times |
| `_meta.json` | settings, calibration, exposure, hardware, `passes_done` |

A run where pass 2 did not finish keeps pass 1. The analysis refuses it.

Time: in simulation, 47 steps at 10 ms took about 0.7 min for pass 1 and 2 min for pass 2
(`pm_average_count` 100, 5 readings). The script prints its estimate before it starts.

## The analysis: `analyze_power.py`

At every step:
- **area** and **peak** from the background‑subtracted frames, frame by frame, so the
  frames' spread gives the error. Both are divided by the exposure (counts per ms).
- **power** = mean of the line readings − mean of the background readings.
- **drift:** with `drift_correction`, each pass is divided by its monitor, taken relative to
  its value at the swap. That is the last reference point of pass 1 and the first of pass 2.
  Drift during a pass is removed. Drift during the swap itself is not (see
  [Limits](#limits)).
- **factor** = power / (counts / exposure), for the area and for the peak.

Steps are left out when there is no clear line (peak below `min_signal_counts`), when the
spectrum clipped, or when the power is below `min_power_snr` × its reading noise.

Through each factor it fits a smooth curve: ln(factor) = a polynomial in the wavelength of
`fit_order`, weighted by the standard errors. It prints:
- how much each factor changes over the range, and how far off **one factor for all
  wavelengths** would be;
- the rms and the worst deviation of the steps from the smooth curve, and the chi2 per degree
  of freedom. This is how well each reading predicts the power;
- which reading follows the power more closely;
- the line's FWHM and area / peak (an effective width in nm).

**Area or peak?** The area counts all the light in the line. The peak counts only its
brightest pixel, so it also depends on how wide the line looks on the spectrometer. The
prism's dispersion changes along the DMD, so a 20‑row line is about 2.5 nm wide in the blue
and 4 nm in the red (simulation). The peak factor therefore changes more with the wavelength.
It also holds only for this `line_width_rows`. The area factor doesn't depend on the line
width, as long as the window holds the whole line.

Output, next to the data:

| file | contents |
|---|---|
| `_results.csv` | every step: `centre_nm`, `fwhm_nm`, window, `area_counts`, `peak_counts`, `power_w` (each with its error), `drift_spec`, `drift_pm`, both factors with their errors, fits and residuals (`_resid_pct`), `photons_per_s`, `counts_per_photon`, `status`, `used` |
| `_conversion.csv` | both fitted factors on a 1 nm grid |
| `_conversion.json` | the fits (coefficients, range, rms, chi2) and what they are valid for |
| `_readings.png` | power, area and peak against the wavelength, each / its maximum |
| `_power_vs_area.png`, `_power_vs_peak.png` | power against counts per ms, coloured by wavelength, with the best single factor |
| `_factor_area.png`, `_factor_peak.png` | the factor against the wavelength, with the smooth curve (and the truth, in simulation) |
| `_residuals.png` | factor / smooth curve − 1 (%) for both |
| `_line_width.png` | FWHM and area / peak against the wavelength |
| `_monitor.png` | the source monitor of both passes against time, 1 at the swap |

`counts_per_photon` is the area count rate (counts/s) divided by the photon rate of the
power (power × wavelength / (Planck constant × speed of light)). It is the spectrometer's
detection efficiency for this beam: the fibre coupling and the detector's quantum
efficiency, divided by its gain.

### Using the result

```python
from power_common import Conversion
conv = Conversion(".../20261124_165232_conversion.json")
p_w = conv.power_w(633.0, area_counts, exposure_ms)            # from the area
p_w = conv.power_w(633.0, peak_counts, exposure_ms, "peak")    # from the peak
```

`area_counts` must be summed the same way as here: background subtracted, over the same
window rule (`area_and_peak` in `power_common.py` does it). Outside the measured wavelength
range `power_w` raises an error rather than extrapolate.

## Limits

- **Drift during the swap.** The two passes use different detectors, so a change of the
  source between the end of pass 1 and the start of pass 2 can't be told apart from the
  conversion itself. It scales the whole curve by one number. In simulation, anchoring at
  the swap left 0.08 % from the truth, against 0.18 % when each pass was normalised to its
  own mean. To measure it, repeat the whole run and compare.
- **Fibre and position.** The factor includes how much of the beam enters the spectrometer.
  It holds only while the spectrometer, its fibre and the beam stay where they were in pass 1.
- **One exposure, one line width.** The factor assumes the counts grow in proportion to the
  exposure, and to the power at a fixed wavelength. This scan doesn't test that (every step
  uses one exposure). Check it by repeating at another exposure or line width. The live view's
  *Equal width* relies on it: its lines have other numbers of rows. The peak factor also
  changes with `line_width_rows`.
- **Complete lines.** The factor is measured with complete lines. A line with a power below 1
  in the live view has fewer mirrors, and the spectrometer may catch a different part of its
  light. `python lib/check_thinning.py`, with the power meter in the spectrometer's place, tells
  whether its nW are still right
  ([how](measurement_and_wavelength.md#check-the-line-power-check_thinningpy)).
- **Thermal power sensors** respond in seconds: raise `pm_settle_s` (e.g. 3–5 s) and
  `pm_discard`.

## Settings

`calibrate_power.json`:

| key | meaning |
|---|---|
| `calibration_file` | `null` = the newest in `<data_dir>/calibrations/`; a relative path is taken from the main folder |
| `line_width_rows` | line width (narrower = narrower band, less light) |
| `exposure_ms` | offered at the exposure prompt |
| `frames` | spectra per step, offered at the prompt |
| `scan_start_nm`, `scan_stop_nm`, `scan_step_nm` | offered at the prompts (`null` = the calibrated range) |
| `reference_every` | a reference point every this many steps (and before and after); `0` = before and after only |
| `pm_serial` | power meter serial; `null` = the first found |
| `pm_average_count` | samples the meter averages per reading |
| `pm_readings` | readings per line and per background |
| `pm_discard` | readings thrown away after every pattern change (range switch, sensor settling) |
| `pm_settle_s` | extra wait after a pattern change before the meter is read |
| `pm_range_w` | fixed range (W); `null` = auto range |
| `zero_pm` | zero the meter with the beam blocked before pass 2 |

`calibrate_power_analysis.json`:

| key | meaning |
|---|---|
| `band_halfwidth_nm` | area window = centre ± this; `null` = ± `window_fwhm` × FWHM |
| `window_fwhm` | window half‑width in FWHMs (1.5 holds the whole line) |
| `search_nm` | the line is looked for this far from its calibrated wavelength |
| `min_signal_counts` | steps with a dimmer line peak are left out |
| `min_power_snr` | steps whose power is below this × its reading noise are left out |
| `error` | error bars in the CSV and figures: `sem` = standard error of the mean (spectrometer: + the background's), `std` = standard deviation of the frames / readings. The fits always use the standard error |
| `drift_correction` | divide each pass by its monitor |
| `fit_order` | polynomial order of ln(factor) against the wavelength |

Any key can be overridden for one run on the command line, e.g. `--fit-order 3`. A
misspelled key in a JSON is rejected with the list of valid keys.

## Rehearsal

`--simulate` uses the DMD simulator (white‑LED‑like source, non‑linear prism, 0.2 % DMD
scatter, 0.3 % slow source drift) with two additions:
- the spectrometer's response depends on the wavelength, exp(−0.5 ((λ − 580 nm) / 200 nm)²),
  where λ is the wavelength, as a real grating, detector and fibre make it;
- a silicon power meter that catches the whole beam, with 40 nW of room light, a drifting
  dark current and 0.5 nW noise per reading.

The true area factor is then known. On a 47‑step rehearsal (482–712 nm, 5 frames and 5
readings per step):
- **area:** the factor recovered the truth to 0.08 % (median), 0.08 % rms; chi2 per degree of
  freedom 1.04, so the scatter around the smooth curve is noise only;
- **peak:** the factor changed 1.78× over the range, against 1.24× for the area; chi2 1.86, so
  the polynomial does not quite follow how the line width changes;
- **one factor for all wavelengths** would be off by up to 17 % (area) and 39 % (peak).
