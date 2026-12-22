# DMD wavelength mixer

Close the TI LightCrafter GUI and the Thorlabs Optical Power Monitor first.
Add `--simulate` to any of the three scripts to rehearse without hardware.

| run this | when | settings (in `settings/`) |
|---|---|---|
| `python dmd_measure.py` | every day: single measurements, scans, live view | `dmd_measure.json` |
| `python calibrate_wavelength.py` | after the lamp input, prisms or DMD moved | `calibrate_wavelength.json` (also the DMD and spectrometer settings all scripts share) |
| `python calibrate_power.py` | after a wavelength calibration, or when the spectrometer or its fibre moved | `calibrate_power.json`, `calibrate_power_analysis.json` |

## After a calibration

- **Wavelength:** nothing to do. The newest calibration is used automatically.
- **Power:** set `"power_conversion"` in `settings/dmd_measure.json` to the new
  `<stamp>_conversion.json`, with forward slashes in the path. If you copy that file somewhere
  else, copy `<stamp>_meta.json` with it.

## Analyse saved data again

```
python dmd_measure.py --analyze <a *_meta.json or a scan folder>
python calibrate_wavelength.py --reanalyse <calibration folder>
python calibrate_power.py --analyze <run folder>
```

## Everything else

- Data is saved in `Desktop/DMD_data`, not here (`data_dir` in `calibrate_wavelength.json`).
- `lib/` is code the three scripts use. The one file in it to run yourself is
  `python lib/dmd_diagnose.py`, for when sample in and out differ with nothing in the beam.
- `docs/` has the full details: [measurement and wavelength calibration](docs/measurement_and_wavelength.md),
  [power calibration](docs/power_calibration.md).
