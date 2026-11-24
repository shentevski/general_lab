"""Shared pieces of the DMD power characterization.

    source -> prism -> DMD (one line = one band) -> prism -> spectrometer  (pass 1)
                                                           -> power meter   (pass 2)

The DMD, the spectrometer, the simulator, the calibration and the peak finder
come from the DMD scripts (../DMD/dmd_common.py), so the DMD geometry is set
in one place: ../DMD/dmd_calibration.json. This file adds the power meter
(thorlabs_powermeter), the simulated power meter, and the numbers both
power_scan.py and analyze_power.py need: the area and the peak of a line.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DMD_DIR = HERE.parent / "DMD"
if str(DMD_DIR) not in sys.path:
    sys.path.insert(0, str(DMD_DIR))

import dmd_common as dc                                    # noqa: E402
from dmd_common import find_peak, read_csv, write_csv      # noqa: E402,F401

HARDWARE_JSON = DMD_DIR / "dmd_calibration.json"
RUNS = "power_characterization"           # <data_dir>/power_characterization/<date>_<time>/
H_PLANCK, C_LIGHT = 6.62607015e-34, 299792458.0


def runs_root(a) -> Path:
    return dc.data_root(a) / RUNS


# --------------------------------------------------------------------------- #
# hardware: DMD + spectrometer (dmd_common.Rig) + power meter
# --------------------------------------------------------------------------- #


class PowerRig(dc.Rig):
    """dmd_common.Rig (DMD + CCT10) with a Thorlabs power meter. All three are
    opened at the start, so a missing power meter stops the run before the
    spectrometer pass, not after it."""

    def __init__(self, a):
        super().__init__(a)
        self.pm = None

    def __enter__(self):
        super().__enter__()
        try:
            self._open_pm()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        if self.pm is not None:
            try:
                self.pm.close()
            except Exception:
                pass
            self.pm = None
        return super().__exit__(*exc)

    def _open_pm(self):
        from thorlabs_powermeter import PowerMeter, list_power_meters

        want = self.a.pm_serial
        found = list_power_meters()
        hits = [d for d in found if not want or d.serial_number == str(want)
                or str(want) in d.resource_name]
        if not hits:
            listing = "\n".join(f"    {d.serial_number:12s} {d.model:10s} {d.resource_name}"
                                for d in found) or "    (none)"
            raise SystemExit(f"power meter {want or ''} not found. Found:\n{listing}")
        self.pm = PowerMeter(hits[0].resource_name)
        self.pm.power_unit = "W"
        self.pm.average_count = int(self.a.pm_average_count)
        if self.a.pm_range_w:
            self.pm.auto_range = False
            self.pm.power_range_w = float(self.a.pm_range_w)
        else:
            self.pm.auto_range = True
        ident = self.pm.identity
        print(f"power meter  : {ident.model} {ident.serial_number}, sensor {self.pm.sensor}")

    def pm_wavelength_range(self):
        return tuple(float(x) for x in self.pm.wavelength_range_nm)

    def pm_wavelength(self, nm):
        """The wavelength the meter corrects its sensor's response for."""
        self.pm.wavelength_nm = float(nm)

    def read_power_w(self, n):
        """n readings in a row (W), each an average of pm_average_count samples."""
        return np.asarray(self.pm.read_powers(max(int(n), 1)), float)

    def zero_pm(self):
        self.pm.zero()

    def sleep(self, s):
        if s and s > 0:
            time.sleep(float(s))

    def describe(self):
        d = super().describe()
        i = self.pm.identity
        d.update(power_meter=f"{i.model} S/N {i.serial_number}, firmware {i.firmware}",
                 pm_sensor=str(self.pm.sensor), pm_average_count=int(self.a.pm_average_count),
                 pm_range_w=self.a.pm_range_w or "auto")
        return d


class SimPowerRig(dc.SimRig):
    """dmd_common.SimRig (source, prism, DMD, spectrometer) plus:

    * a spectrometer whose response depends on the wavelength, as a real one
      does (grating, detector, fibre coupling): exp(-0.5 ((wl - 580 nm) / 200 nm)^2),
      1 at 580 nm, 0.85 at 470 nm, 0.68 at 750 nm. It is folded into the
      source the spectrometer sees, so SimRig's noise model is used unchanged;
    * a power meter: silicon photodiode (responsivity wl / 1000 A/W, i.e. it
      grows with the wavelength) corrected for the wavelength set on it; it
      catches the whole beam, including the DMD's 0.2 % scatter; 40 nW of room
      light; a dark current that drifts; 0.5 nW noise per reading; the zero
      takes the dark current (the beam blocked, as the prompt asks).
    One unit of the simulator's light in one spectrometer pixel = WATT_PER_UNIT W.
    The true conversion, power / (area / exposure), is then
    WATT_PER_UNIT / (COUNTS_PER_MS x response(wl)); describe() lists it so
    the analysis can draw it.
    """

    WATT_PER_UNIT = 1.5e-6
    PM_ROOM_W = 4e-8

    def __init__(self, a):
        super().__init__(a)
        self.true_source = self.source.copy()
        self.spec_response = self.response(self.wl)
        self.source = self.true_source * self.spec_response      # what the spectrometer sees
        self.pm_wl, self.pm_zero_a = 550.0, 0.0

    @staticmethod
    def response(wl):
        return np.exp(-0.5 * ((np.asarray(wl, float) - 580.0) / 200.0) ** 2)

    @staticmethod
    def _si(nm):
        return np.clip(np.asarray(nm, float) / 1000.0, 0.05, None)      # A/W

    def __enter__(self):
        super().__enter__()
        print("power meter  : simulated (silicon photodiode, 400-1100 nm)")
        return self

    def sleep(self, s):
        if s and s > 0:
            self.clock += float(s)

    def pm_wavelength_range(self):
        return 400.0, 1100.0

    def pm_wavelength(self, nm):
        self.pm_wl = float(nm)
        self.clock += 0.02

    def _dark_a(self):
        return 2e-10 + 5e-11 * math.sin(2 * math.pi * self.clock / 900)

    def _current_a(self):
        """Photocurrent of the sensor now: the light reaching it (same drift
        and flicker as SimRig.snap), room light and dark current."""
        drift = ((1 + 0.003 * math.sin(2 * math.pi * self.clock / 600))
                 * (1 + 0.001 * self.rng.normal()))
        light = drift * self.true_source * (self.T + self.STRAY)
        photo = self.WATT_PER_UNIT * float(np.sum(light * self._si(self.wl)))
        return photo + self.PM_ROOM_W * float(self._si(600.0)) + self._dark_a()

    def read_power_w(self, n):
        vals = []
        for _ in range(max(int(n), 1)):
            self.clock += self.a.pm_average_count * 1e-3 + 0.01
            w = (self._current_a() - self.pm_zero_a) / float(self._si(self.pm_wl))
            vals.append(w + 5e-10 * self.rng.normal())
        return np.array(vals)

    def zero_pm(self):
        self.clock += 3.0
        self.pm_zero_a = self._dark_a()

    def describe(self):
        d = super().describe()
        grid = np.arange(400.0, 901.0, 5.0)
        d.update(spectrometer_response="exp(-0.5 ((wl - 580) / 200)^2)",
                 power_meter="simulated silicon photodiode",
                 truth={"wavelength_nm": grid.tolist(),
                        "w_per_count_per_ms": (self.WATT_PER_UNIT / self.COUNTS_PER_MS
                                               / self.response(grid)).tolist()})
        return d


def make_rig(a):
    return SimPowerRig(a) if a.simulate else PowerRig(a)


# --------------------------------------------------------------------------- #
# spectra: background, area and peak of a line
# --------------------------------------------------------------------------- #


def interp_rows(t, t_ref, rows):
    """rows (J, ...) taken at the times t_ref (J,), linear in time at t (K,);
    held constant before the first and after the last."""
    t = np.atleast_1d(np.asarray(t, float))
    t_ref, rows = np.asarray(t_ref, float), np.asarray(rows, float)
    if t_ref.size == 1:
        return np.repeat(rows[:1], t.size, axis=0), np.zeros(t.size, int), np.zeros(t.size)
    j = np.clip(np.searchsorted(t_ref, t) - 1, 0, t_ref.size - 2)
    f = np.clip((t - t_ref[j]) / (t_ref[j + 1] - t_ref[j]), 0, 1)
    shape = (-1,) + (1,) * (rows.ndim - 1)
    return (1 - f).reshape(shape) * rows[j] + f.reshape(shape) * rows[j + 1], j, f


def line_window(wl, mean_net, target, a):
    """The line near target in a background-subtracted spectrum: its centre
    and FWHM (find_peak, within search_nm), and the window it is summed over,
    centre +- band_halfwidth_nm, or +- window_fwhm x its FWHM. found is False
    when there is no clear peak (dimmer than min_signal_counts)."""
    p = find_peak(wl, mean_net, target - a.search_nm, target + a.search_nm)
    found = bool(p is not None and np.isfinite(p["fwhm_nm"]) and p["fwhm_nm"] > 0
                 and p["peak"] >= a.min_signal_counts)
    centre = p["centre_nm"] if found else float(target)
    fwhm = p["fwhm_nm"] if found else np.nan
    hw = a.band_halfwidth_nm if a.band_halfwidth_nm else a.window_fwhm * fwhm
    return {"found": found, "centre_nm": centre, "fwhm_nm": fwhm,
            "lo_nm": centre - hw, "hi_nm": centre + hw}


def area_and_peak(wl, net, win):
    """Frame by frame (net: (n, pixels), background subtracted):
      area  counts summed over the window's pixels;
      peak  the brightest pixel of the mean spectrum in the window, refined with
            a parabola through it and its two neighbours (its vertex height).
    Also the peak pixel and the window mask."""
    m = (wl >= win["lo_nm"]) & (wl <= win["hi_nm"])
    n = net.shape[0]
    if m.sum() < 1:
        return np.full(n, np.nan), np.full(n, np.nan), None, m
    area = net[:, m].sum(axis=1)
    idx = np.flatnonzero(m)
    k = int(idx[np.argmax(net.mean(axis=0)[idx])])
    if 0 < k < wl.size - 1:
        y0, y1, y2 = net[:, k - 1], net[:, k], net[:, k + 1]
        d = y0 - 2 * y1 + y2
        with np.errstate(all="ignore"):
            peak = np.where(d < 0, y1 - (y0 - y2) ** 2 / (8 * d), y1)
    else:
        peak = net[:, k].copy()
    return area, peak, k, m


# --------------------------------------------------------------------------- #
# the result: spectrometer reading -> power
# --------------------------------------------------------------------------- #


class Conversion:
    """The conversion analyze_power.py saves (<run>_conversion.json):

        power (W) = factor(wavelength) x counts / exposure_ms

    counts = the line's area (counts summed over the line, background
    subtracted), or its peak (the brightest pixel); factor in W per (count/ms).
    Valid for the same line width, spectrometer, fibre position and hw_average
    as the run, and only inside its wavelength range.

        conv = Conversion("…_conversion.json")
        conv.power_w(633.0, area_counts, exposure_ms)            # from the area
        conv.power_w(633.0, peak_counts, exposure_ms, "peak")    # from the peak
    """

    def __init__(self, path):
        self.path = Path(path)
        self.d = json.loads(self.path.read_text())
        self.lo, self.hi = self.d["wavelength_range_nm"]

    def factor(self, wl_nm, kind="area"):
        """W per (count/ms) at wl_nm (array or number)."""
        f = self.d["fits"][kind]
        x = (np.asarray(wl_nm, float) - f["centre_nm"]) / f["halfwidth_nm"]
        return np.exp(np.polynomial.polynomial.polyval(x, f["coef_ln"]))

    def power_w(self, wl_nm, counts, exposure_ms, kind="area"):
        wl = np.asarray(wl_nm, float)
        if np.any((wl < self.lo - 1e-9) | (wl > self.hi + 1e-9)):
            raise ValueError(f"{wl_nm} nm is outside the measured {self.lo:.1f}-"
                             f"{self.hi:.1f} nm")
        return self.factor(wl, kind) * np.asarray(counts, float) / float(exposure_ms)


def photons_per_s(power_w, wl_nm):
    """Photon rate of a beam of power_w at wl_nm."""
    return np.asarray(power_w, float) * np.asarray(wl_nm, float) * 1e-9 / (H_PLANCK * C_LIGHT)
