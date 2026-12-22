"""Spectrometer counts -> optical power of a line, for dmd_measure.py's
results in nW, and which power calibration to take (choose). It reads the
conversion curves the power scans fit
(wavelength_mixer_measurements: analyze_power.py writes <stamp>_conversion.json,
reanalyse_power.py writes <stamp>_reanalysis_summary.json).

    P = F(lambda) x A / t        (Conversion says what each symbol is)
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PureWindowsPath

import numpy as np


def switch(x, x0, w):
    """0 well below x0, 1 well above: a smooth step of width w (a logistic)."""
    return 0.5 * (1 + np.tanh((np.atleast_1d(np.asarray(x, float)) - x0) / (2 * w)))


def joined_design(x, c, h, order, x0, w):
    """The columns of the joined curve at the wavelengths x (nm): the powers
    0..order of u = (x - c) / h, times (1 - S) and times S, S = switch(x, x0, w)."""
    V = np.vander((np.atleast_1d(np.asarray(x, float)) - c) / h, order + 1, increasing=True)
    s = switch(x, x0, w)[:, None]
    return np.hstack([(1 - s) * V, s * V])


def eval_fit(F, x):
    """The factor (W per count/ms) of a fit, as analyze_power.py and
    reanalyse_power.py save it, at the wavelengths x (nm):
      one polynomial  ln F = sum(coef_ln[i] u**i),  u = (x - centre_nm) / halfwidth_nm
      model "joined"  ln F = (1 - S) sum(coef_ln_below[i] u**i) + S sum(coef_ln_above[i] u**i),
                      S = (1 + tanh((x - switch_nm) / (2 switch_width_nm))) / 2"""
    x = np.asarray(x, float)
    if F.get("model") == "joined":
        A = joined_design(x, F["centre_nm"], F["halfwidth_nm"], F["order"],
                          F["switch_nm"], F["switch_width_nm"])
        return np.exp(A @ np.r_[F["coef_ln_below"], F["coef_ln_above"]])
    return np.exp(np.polynomial.polynomial.polyval((x - F["centre_nm"]) / F["halfwidth_nm"],
                                                   F["coef_ln"]))


def calibration_id(path) -> str:
    """The DMD calibration a dmd_calibration.csv belongs to: its folder under
    calibrations/ (e.g. 20261124_185930, or 20261124_185930/reanalysis_...).
    Works for Windows and POSIX paths alike."""
    parts = PureWindowsPath(str(path)).parts             # splits on / and on \
    if "calibrations" in parts:
        i = len(parts) - 1 - parts[::-1].index("calibrations")
        return "/".join(parts[i + 1:-1]) or parts[-1]
    return parts[-2] if len(parts) > 1 else str(path)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


RUN_SUFFIX = "_power"      # <data_dir>/calibrations/<date>_<time>_power/: a power calibration


def power_runs(calibrations) -> list:
    """(folder, its conversion file) of every power calibration in the
    calibrations folder, oldest first; None for a run without a result (not
    finished, or not analysed). A reanalyse_power.py summary put in the run's
    folder goes before the conversion calibrate_power.py made."""
    runs = []
    for folder in sorted(Path(calibrations).glob(f"*{RUN_SUFFIX}*")):
        if folder.is_dir():
            found = [p for end in ("conversion", "reanalysis_summary")
                     for p in sorted(folder.glob(f"*_{end}.json"))
                     if not p.name.startswith("._")]            # macOS files on the SSD
            runs.append((folder, found[-1] if found else None))
    return runs


def choose(calibrations, builtin, calibration_file, measured=None):
    """The conversion for a measurement: (Conversion or None, notes to print).
    Its .chosen says why it was taken.

    The newest power calibration made before the measurement (measured: its
    date_time stamp; None = now), and with the same wavelength calibration if
    there is one. So data analysed again later keep the conversion of their own
    time. builtin (WM-AC3) counts as one more power calibration."""
    good, notes = [], []
    runs = power_runs(calibrations)
    for path in [Path(builtin)] + [f for _, f in runs if f]:
        try:
            c = Conversion(path)
            if not (c.lo < c.hi and np.all(np.isfinite(c.factor([c.lo, c.hi])))):
                raise ValueError("no valid curve in it")
            good.append(c)
        except (OSError, ValueError, KeyError, TypeError) as e:
            notes.append(f"WARNING: power calibration skipped, {path}: {e}")
    good.sort(key=lambda c: c.stamp)
    if not good:
        return None, notes
    cal = calibration_id(calibration_file).split("/")[0]
    same = [c for c in good if (c.valid_for["dmd_calibration"] or "").split("/")[0] == cal]

    def before(cs):
        return [c for c in cs if measured is None or c.stamp <= measured]

    if before(same):
        best, why = before(same)[-1], "the newest one with this wavelength calibration"
    elif same:
        best, why = same[0], "the first one with this wavelength calibration"
    elif before(good):
        best = before(good)[-1]
        why = "the newest one" + (" before the measurement" if measured else "")
    else:
        best, why = good[0], "the oldest one: none was made before the measurement"
    if not any(f for _, f in runs):
        why = f"the built-in one: no finished power calibration in {calibrations}"
    best.chosen = why
    if measured is None and runs and runs[-1][1] is None and runs[-1][0].name > best.stamp:
        notes.append(f"note: the newest power calibration, {runs[-1][0].name}, has no result "
                     f"(not finished or not analysed): not used")
    return best, notes


class Conversion:
    """Spectrometer reading -> optical power of a line:

        P = F(lambda) x A / t

      P       the power of the line (W)
      A       its area: counts summed over the line's window (centre +- 1.5 FWHM
              in WM-AC3), background subtracted (line_window, area_and_peak);
              or its peak, the brightest pixel (analyze_power.py only)
      t       the spectrometer exposure (ms)
      F       the factor, W per (count/ms), at lambda = the line centre the
              spectrometer measures (not the DMD-calibrated wavelength)

    Reads analyze_power.py's <stamp>_conversion.json (ln F one polynomial, for
    the area and the peak) or reanalyse_power.py's <stamp>_reanalysis_summary.json
    (the area only: the joined curve if it has one, else one polynomial over
    the whole range).

        conv = Conversion(".../20261124_190405_reanalysis_summary.json")
        conv.power_w(500.0, area_counts, exposure_ms)        # raises outside the range
        conv.power_w_nan(wl_nm, area_counts, exposure_ms)    # NaN outside (for plots)
        conv.describe(), conv.uncertainty()                  # run, model, rms; its error

    lo, hi        the wavelength range (nm); nothing is extrapolated
    rms_pct       scatter of the measured factors around the curve (%)
    gap_nm        joined curve: the range it switches in (else None), and
    gap_err_pct   the worst left-one-out prediction there (%)
    valid_for     what the run was made with: line_width_rows, hw_average,
                  window_fwhm or band_halfwidth_nm, background, dmd_calibration,
                  exposure_ms (from this file, the run's conversion.json and its
                  raw meta, whichever are found; valid_from lists them).
                  check() compares a measurement with it.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.chosen = "set by power_conversion"              # why this one; see choose()
        self.d = json.loads(self.path.read_text())
        fits = self.d.get("fits", {})
        if "wavelength_range_nm" in self.d:                  # analyze_power.py
            self.fits = {k: fits[k] for k in ("area", "peak") if k in fits}
            self.lo, self.hi = self.d["wavelength_range_nm"]
        else:                                                # reanalyse_power.py
            name = next((k for k in ("joined", "all") if k in fits), None)
            if name is None:
                raise ValueError(f"{self.path}: no curve over the whole range in it (fits: "
                                 f"{sorted(fits)}) -- use reanalyse_power.py --gap LO HI --join")
            self.fits = {"area": fits[name]}
            self.lo, self.hi = fits[name]["range_nm"]
        if "area" not in self.fits:
            raise ValueError(f"{self.path}: no area conversion in it")
        area = self.fits["area"]
        self.model = "joined" if area.get("model") == "joined" else "polynomial"
        self.rms_pct = float(area.get("rms_pct", np.nan))
        joined = self.model == "joined" and self.d.get("gap_nm")
        self.gap_nm = tuple(self.d["gap_nm"]) if joined else None
        loo = (area.get("leave_one_out_pct") or {}) if joined else {}
        self.gap_err_pct = max((abs(v) for v in loo.values()), default=None)
        m = re.match(r"\d{8}_\d{6}", self.path.name)
        self.stamp = self.d.get("stamp") or (m.group(0) if m else "")
        self.run = self._run_name()
        self.valid_for, self.valid_from = self._validity()

    # -- where it comes from ---------------------------------------------------
    def _run_name(self):
        if self.d.get("run_id"):
            return str(self.d["run_id"])
        for p in self.path.parents:                          # <run>/analysis/...
            if p.name == "analysis":
                return p.parent.name
        return re.split(r"[\\/]", str(self.d.get("run", "")).rstrip("\\/"))[-1] or self.stamp

    def _near(self, name):
        """name in this file's folder, the one above it, or the run's raw/."""
        folders = [self.path.parent, self.path.parent.parent]
        folders += [p.parent / "raw" for p in self.path.parents if p.name == "analysis"][:1]
        return next((f / name for f in folders if (f / name).is_file()), None)

    def _validity(self):
        own = "wavelength_range_nm" in self.d
        conv_json = self.path if own else self._near(f"{self.stamp}_conversion.json")
        meta_path = self._near(f"{self.stamp}_meta.json") if self.stamp else None
        vf = (self.d if own else _read_json(conv_json) if conv_json else {}).get("valid_for", {})
        meta = _read_json(meta_path) if meta_path else {}
        v = {k: meta.get(k, vf.get(k)) for k in ("line_width_rows", "hw_average")}
        v["background"] = meta.get("background")
        v["dmd_calibration"] = (calibration_id(meta["calibration_file"])
                                if meta.get("calibration_file") else None)
        v["exposure_ms"] = meta.get("exposure_ms", vf.get("exposure_ms_measured"))
        s = self.d.get("settings") or {}
        if "window_fwhm" in s:                               # reanalyse_power.py
            v["window_fwhm"], v["band_halfwidth_nm"] = s["window_fwhm"], s.get("band_halfwidth_nm")
        else:                                  # "centre +- 1.5 x FWHM" or "centre +- 3 nm"
            w = str(vf.get("window", ""))
            k, nm = re.search(r"([\d.]+)\s*x\s*FWHM", w), re.search(r"([\d.]+)\s*nm", w)
            v["window_fwhm"] = float(k.group(1)) if k else None
            v["band_halfwidth_nm"] = float(nm.group(1)) if nm and not k else None
        used = [str(p) for p in (conv_json, meta_path) if p is not None and p != self.path]
        return v, used

    def describe(self):
        """'WM-AC3 (20261124_190405), joined curve, 1.31 % rms, 422.0-602.7 nm'"""
        model = "joined curve" if self.model == "joined" else "one polynomial"
        return (f"{self.run} ({self.stamp}), {model}, {self.rms_pct:.2f} % rms, "
                f"{self.lo:.1f}-{self.hi:.1f} nm")

    def uncertainty(self, plot=False):
        """'1.3 % rms (~3 % at 498-508 nm)': the conversion's own error. It is a
        scale error, the same for every value converted at one wavelength."""
        txt = f"{self.rms_pct:.1f} % rms"
        if self.gap_nm and self.gap_err_pct is not None:
            lo, hi = self.gap_nm
            txt += (f" (≈{self.gap_err_pct:.0f} % at {lo:g}–{hi:g} nm)" if plot else
                    f" (~{self.gap_err_pct:.0f} % at {lo:g}-{hi:g} nm)")
        return txt

    def summary(self) -> dict:
        """What to record next to results converted with it."""
        return {"file": str(self.path), "description": self.describe(),
                "chosen": self.chosen,
                "formula": "P_W = F(lambda) x A_counts / t_ms; F in W per (count/ms) at "
                           "lambda = the line centre the spectrometer measures",
                "model": self.model, "range_nm": [self.lo, self.hi], "rms_pct": self.rms_pct,
                "gap_nm": list(self.gap_nm) if self.gap_nm else None,
                "gap_err_pct": self.gap_err_pct, "valid_for": self.valid_for,
                "valid_for_from": self.valid_from}

    def check(self, line_width_rows=None, hw_average=None, background=None,
              calibration_file=None, window_fwhm=None, band_halfwidth_nm=None) -> list:
        """What differs between a measurement and what the conversion was made
        with: a list of warnings (empty when nothing does, or nothing is known)."""
        v, out = self.valid_for, []
        if None not in (v["line_width_rows"], line_width_rows) and \
                int(line_width_rows) != int(v["line_width_rows"]):
            out.append(f"lines of {line_width_rows} rows; the conversion was made with "
                       f"{v['line_width_rows']}-row lines")
        if None not in (v["hw_average"], hw_average) and int(hw_average) != int(v["hw_average"]):
            out.append(f"hw_average {hw_average}; the conversion was made with "
                       f"{v['hw_average']}")
        if v["background"] and background and background != v["background"]:
            out.append(f"background '{background}'; the conversion was made with "
                       f"'{v['background']}'" + (" (the DMD blocking everything, which also "
                                                 "takes out the DMD scatter and room light)"
                                                 if v["background"] == "dmd" else ""))
        want_nm, want_k = v["band_halfwidth_nm"], v["window_fwhm"]
        if want_nm or want_k:
            want = f"centre +- {want_nm:g} nm" if want_nm else f"centre +- {want_k:g} x FWHM"
            got = (f"centre +- {band_halfwidth_nm:g} nm" if band_halfwidth_nm else
                   f"centre +- {window_fwhm:g} x FWHM" if window_fwhm else None)
            if got and got != want:
                out.append(f"window {got}; the conversion assumes {want}")
        if v["dmd_calibration"] and calibration_file:
            got = calibration_id(calibration_file)
            if got.split("/")[0] != v["dmd_calibration"].split("/")[0]:
                out.append(f"DMD calibration {got}; the conversion was made with "
                           f"{v['dmd_calibration']}: if the setup was realigned since "
                           f"{self.run}, the conversion is no longer valid -- run "
                           f"calibrate_power.py")
        return out

    # -- numbers ---------------------------------------------------------------
    def _fit(self, kind):
        if kind not in self.fits:
            raise ValueError(f"{self.path.name}: no '{kind}' conversion in it "
                             f"(it has: {', '.join(self.fits)})")
        return self.fits[kind]

    def factor(self, wl_nm, kind="area"):
        """W per (count/ms) at wl_nm (array or number), range not checked."""
        wl = np.asarray(wl_nm, float)
        f = np.reshape(eval_fit(self._fit(kind), wl.ravel()), wl.shape)
        return f[()] if f.ndim == 0 else f

    def inside(self, wl_nm):
        """True where wl_nm is inside the range (False for NaN)."""
        wl = np.asarray(wl_nm, float)
        return (wl >= self.lo - 1e-9) & (wl <= self.hi + 1e-9)

    def factor_nan(self, wl_nm, kind="area"):
        """factor(), NaN outside the range (where the curve is not evaluated)."""
        wl = np.asarray(wl_nm, float)
        ok = self.inside(wl)
        f = np.full(wl.shape, np.nan)
        f[ok] = self.factor(wl[ok], kind)
        return f[()] if f.ndim == 0 else f

    def power_w(self, wl_nm, counts, exposure_ms, kind="area"):
        wl = np.asarray(wl_nm, float)
        if np.any((wl < self.lo - 1e-9) | (wl > self.hi + 1e-9)):
            raise ValueError(f"{wl_nm} nm is outside the measured {self.lo:.1f}-"
                             f"{self.hi:.1f} nm")
        return self.factor(wl, kind) * np.asarray(counts, float) / float(exposure_ms)

    def power_w_nan(self, wl_nm, counts, exposure_ms, kind="area"):
        """power_w(), NaN outside the range instead of an error (for plots)."""
        return self.factor_nan(wl_nm, kind) * np.asarray(counts, float) / float(exposure_ms)
