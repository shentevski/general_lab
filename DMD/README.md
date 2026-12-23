# DMD wavelength mixer

Close the TI LightCrafter GUI and the Thorlabs Optical Power Monitor first.
Add `--simulate` to any of the three scripts to rehearse without hardware.

| run this | when | settings (in `settings/`) |
|---|---|---|
| `python dmd_measure.py` | every day: single measurements, scans, live view | `dmd_measure.json` |
| `python calibrate_wavelength.py` | after the lamp input, prisms or DMD moved | `calibrate_wavelength.json` (also the DMD and spectrometer settings all scripts share) |
| `python calibrate_power.py` | after a wavelength calibration, or when the spectrometer or its fibre moved | `calibrate_power.json`, `calibrate_power_analysis.json` |

## After a calibration: nothing to set

Both kinds are saved in `Desktop/DMD_data/calibrations/`, and `dmd_measure.py` finds them:

| folder | what |
|---|---|
| `<date>_<time>/` | a wavelength calibration |
| `<date>_<time>_power/` | a power calibration |

- **Used:** the newest wavelength calibration, and the newest power calibration (one made with
  that wavelength calibration, if there is one). `dmd_measure.py` prints both when it starts, and
  warns if they don't belong together.
- **No power calibration there yet:** WM-AC3 is used (`settings/WM-AC3_conversion/`).
- **Old data analysed again** use the power calibration of their own time, not today's.
- **To choose one yourself:** `calibration_file` and `power_conversion` in
  `settings/dmd_measure.json`.

## Analyse saved data again

```
python dmd_measure.py --analyze <a *_meta.json or a scan folder>
python calibrate_wavelength.py --reanalyse <calibration folder>
python calibrate_power.py --analyze <run folder>
```

## Everything else

- Data is saved in `Desktop/DMD_data`, not here (`data_dir` in `calibrate_wavelength.json`).
- `lib/` is code the three scripts use. Two files in it are to run yourself:
  - `python lib/dmd_diagnose.py`, for when sample in and out differ with nothing in the beam;
  - `python lib/check_thinning.py`, which checks the line powers of the live view (0 to 1) with
    the power meter. Do it once, and again when the optics after the DMD change.
- `docs/` has the full details: [measurement and wavelength calibration](docs/measurement_and_wavelength.md),
  [power calibration](docs/power_calibration.md).
