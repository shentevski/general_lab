#!/usr/bin/env python3
"""Connect the spectrometer reading to the optical power: the power meter's
power against the AREA and against the PEAK of the line, step by step.

    python calibrate_power.py --analyze               # the newest run in
                                                      # <data_dir>/calibrations/*_power
    python calibrate_power.py --analyze <run folder>  # (or its *_meta.json)
    python calibrate_power.py --analyze --simulate    # the newest simulated run

For every step of calibrate_power.py:
  area   the line's counts summed over its window (centre +- band_halfwidth_nm,
         or +- window_fwhm x its FWHM), background subtracted
  peak   the line's brightest pixel, refined with a parabola through it and
         its two neighbours
  power  the power meter with the line on, minus with the DMD blocking
         everything (at the same wavelength setting)
Area and peak are divided by the exposure (counts per ms). With
drift_correction, each pass is divided by its source monitor (the DMD
passing everything, at the reference points), taken relative to its value
at the swap: the last reference point of the spectrometer pass, the first of
the power meter pass. Drift during the swap itself can't be seen.

The conversion factor at a step is

    factor = power / (counts / exposure_ms)        W per (count/ms)

for the area and for the peak. A smooth curve, ln(factor) = polynomial in the
wavelength of fit_order, is fitted through each. How far the steps scatter
around their curve says how well that reading predicts the power.

Saved in the run folder, as <stamp>_*:
  results.csv       every step: centre, FWHM, area, peak, power, both factors,
                    the fits and the residuals (errors: the `error` setting)
  conversion.csv    both fitted factors on a 1 nm grid
  conversion.json   the fits; power_common.Conversion reads it:
                    power_W = factor(wl) x counts / exposure_ms
  *.png             one figure each (see the README)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from power_conversion import RUN_SUFFIX
from power_common import (HARDWARE_JSON, area_and_peak, dc, interp_rows,
                          line_window, photons_per_s, read_csv, runs_root, write_csv)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    dc.hardware_args(ap)
    ap.add_argument("run", nargs="?", default=None,
                    help="run folder (or its *_meta.json); default: the newest")
    g = ap.add_argument_group("analysis")
    g.add_argument("--band-halfwidth-nm", type=dc.float_or_none, default=None,
                   dest="band_halfwidth_nm",
                   help="area = counts within centre +- this; null = +- window_fwhm x FWHM")
    g.add_argument("--window-fwhm", type=float, default=1.5, dest="window_fwhm",
                   help="half-width of the area window in FWHMs (when band_halfwidth_nm "
                        "is null)")
    g.add_argument("--search-nm", type=float, default=5.0, dest="search_nm",
                   help="the line is looked for this far from its calibrated wavelength")
    g.add_argument("--min-signal-counts", type=float, default=300.0, dest="min_signal_counts",
                   help="steps whose line peak is dimmer are left out")
    g.add_argument("--min-power-snr", type=float, default=10.0, dest="min_power_snr",
                   help="steps whose power is below this x its reading noise are left out")
    g.add_argument("--error", choices=("std", "sem"), default="sem",
                   help="sem: standard error of the mean (spectrometer: + the background's); "
                        "std: standard deviation of the frames / readings")
    g.add_argument("--drift-correction", type=dc.str2bool, default=True,
                   dest="drift_correction",
                   help="divide each pass by its source monitor (DMD passing everything)")
    g.add_argument("--fit-order", type=int, default=4, dest="fit_order",
                   help="polynomial order of ln(factor) against the wavelength")
    g.add_argument("--show-plots", type=dc.str2bool, default=True, dest="show_plots")
    return ap


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #


def find_run(a):
    if a.run:
        p = Path(a.run).expanduser()
        folder = p.parent if p.is_file() else p
        found = sorted(folder.glob("*_meta.json"))
        if len(found) != 1:
            raise SystemExit(f"{folder}: expected one *_meta.json, found {len(found)}")
        meta_path = found[0]
    else:
        root = runs_root(a)
        found = sorted(p for p in root.glob(f"*{RUN_SUFFIX}*/*_meta.json")
                       if not p.name.startswith("._"))
        if not found:
            raise SystemExit(f"no power run in {root} -- run calibrate_power.py first")
        meta_path = found[-1]
    meta = json.loads(meta_path.read_text())
    if meta.get("kind") != "dmd_power_characterization":
        raise SystemExit(f"{meta_path}: not a calibrate_power.py run")
    if "power_meter" not in meta.get("passes_done", []):
        raise SystemExit(f"{meta_path.parent}: only the spectrometer pass is in this run "
                         f"(the power meter pass did not finish)")
    return meta_path.parent, meta


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #


def mean_err(x, e_bg):
    """Mean of the frames (axis 0), their standard deviation, and the standard
    error of the mean with the background's error added. NaN errors with one."""
    x = np.asarray(x, float)
    if x.shape[0] < 2:
        return float(x.mean()), np.nan, np.nan
    sd = float(x.std(ddof=1))
    return float(x.mean()), sd, float(np.hypot(sd / np.sqrt(x.shape[0]), e_bg))


def ratio_err(r, x, ex, y, ey):
    """Error of r = x / y."""
    with np.errstate(all="ignore"):
        return np.abs(r) * np.hypot(ex / x, ey / y)


def fit_ln(wl, factor, err, used, order):
    """ln(factor) = polynomial in x = (wl - centre) / halfwidth, weighted by the
    relative errors. Returns the fit dict (None with too few steps)."""
    m = used & np.isfinite(factor) & (factor > 0)
    if m.sum() < 3:
        return None
    lo, hi = float(wl[m].min()), float(wl[m].max())
    c, h = 0.5 * (lo + hi), max(0.5 * (hi - lo), 1e-9)
    order = int(min(order, m.sum() - 2))
    rel = err[m] / factor[m]
    w = 1 / rel if np.isfinite(rel).all() and (rel > 0).all() else None
    x = (wl - c) / h
    coef = np.polynomial.polynomial.polyfit(x[m], np.log(factor[m]), order, w=w)
    fitted = np.exp(np.polynomial.polynomial.polyval(x, coef))
    resid = factor / fitted - 1
    out = {"order": order, "centre_nm": c, "halfwidth_nm": h, "coef_ln": coef.tolist(),
           "range_nm": [lo, hi], "fitted": fitted, "resid": resid,
           "rms_pct": float(100 * np.sqrt(np.mean(resid[m] ** 2))),
           "max_pct": float(100 * np.max(np.abs(resid[m])))}
    if w is not None and m.sum() > order + 1:
        z = (np.log(factor[m]) - np.log(fitted[m])) / rel
        out["chi2_dof"] = float(np.sum(z ** 2) / (m.sum() - order - 1))
    return out


# --------------------------------------------------------------------------- #
# analysis
# --------------------------------------------------------------------------- #


def monitor(t_all, values, t, enabled, anchor):
    """Source level at the times t, from the pass-everything monitor, relative
    to its reference point number anchor (-1: the last, 0: the first)."""
    values = np.asarray(values, float)
    if not enabled or values.size < 2 or not np.all(values > 0):
        return np.ones(np.size(t))
    return np.interp(t, t_all, values) / values[anchor]


def analyse(folder, meta, a):
    files, suf = meta["files"], a.error
    S = dict(np.load(folder / files["spectrometer"]))
    PM = dict(np.load(folder / files["power_meter"]))
    steps = read_csv(folder / files["steps"])
    wl = S["wavelength_nm"].astype(float)
    frames = S["frames"].astype(float)                       # (steps, frames, pixels)
    K, n = frames.shape[:2]
    exp_ms = float(meta["exposure_ms"])
    cal_nm = steps["cal_nm"]
    clipped = steps["clipped"].astype(bool)
    st = meta["stamp"]

    # ---- spectrometer: background between the reference points ------------ #
    ref_bg = S["ref_bg"].astype(float)                       # (refs, bg frames, pixels)
    nb = ref_bg.shape[1]
    bg_k, j, f = interp_rows(S["t"], S["ref_t_bg"], ref_bg.mean(axis=1))
    net = frames - bg_k[:, None, :]
    j1 = np.minimum(j + 1, ref_bg.shape[0] - 1)

    def bg_err(k, take):
        """Error of the interpolated background of step k, for the quantity take()."""
        if nb < 2:
            return 0.0
        e = [float(np.std(take(ref_bg[i]), ddof=1)) / np.sqrt(nb) for i in (j[k], j1[k])]
        return float(np.hypot((1 - f[k]) * e[0], f[k] * e[1]))

    lo_v, hi_v = meta["view_nm"]
    view = (wl >= lo_v) & (wl <= hi_v)
    all_raw = S["ref_all"].astype(float)
    spec_mon = (all_raw.mean(axis=1) - ref_bg.mean(axis=1))[:, view].sum(axis=1)
    spec_mon_ok = not dc.clipped(all_raw[..., view].reshape(-1, view.sum()),
                                 meta["settings"]["full_scale_counts"]).any()

    res = {k: np.full(K, np.nan) for k in (
        "centre_nm", "fwhm_nm", "window_lo_nm", "window_hi_nm", "area_counts",
        f"area_counts_{suf}", "peak_counts", f"peak_counts_{suf}", "effective_width_nm")}
    sem = {q: np.full(K, np.nan) for q in ("area_counts", "peak_counts")}   # for the fits
    for k in range(K):
        win = line_window(wl, net[k].mean(axis=0), cal_nm[k], a)
        area, peak, kp, m = area_and_peak(wl, net[k], win)
        res["centre_nm"][k], res["fwhm_nm"][k] = win["centre_nm"], win["fwhm_nm"]
        res["window_lo_nm"][k], res["window_hi_nm"][k] = win["lo_nm"], win["hi_nm"]
        if not win["found"] or kp is None:
            continue
        for q, v, take in (("area_counts", area, lambda b: b[:, m].sum(axis=1)),
                           ("peak_counts", peak, lambda b: b[:, kp])):
            mu, sd, se = mean_err(v, bg_err(k, take))
            res[q][k], res[f"{q}_{suf}"][k], sem[q][k] = mu, (sd if suf == "std" else se), se
        res["effective_width_nm"][k] = (res["area_counts"][k] / res["peak_counts"][k]
                                        * float(np.gradient(wl)[kp]))

    # ---- power meter: line - DMD blocking, at the same wavelength setting -- #
    L, B = PM["line"].astype(float), PM["bg"].astype(float)          # (steps, readings)
    mr = L.shape[1]
    power = L.mean(axis=1) - B.mean(axis=1)
    noise = (np.sqrt(L.var(axis=1, ddof=1) + B.var(axis=1, ddof=1)) if mr > 1
             else np.full(K, np.nan))
    sem["power_w"] = noise / np.sqrt(mr)
    pm_mon = PM["ref_all"].mean(axis=1) - PM["ref_bg"].mean(axis=1)

    # ---- drift: each pass divided by its own source monitor, anchored at the
    # swap (the spectrometer pass at its last reference point, the power meter
    # pass at its first), so only the drift during the swap is left
    use_spec = a.drift_correction and spec_mon_ok
    d_spec = monitor(S["ref_t_all"], spec_mon, S["t"], use_spec, -1)
    d_pm = monitor(PM["ref_t_all"], pm_mon, PM["t_line"], a.drift_correction, 0)
    res["drift_spec"], res["drift_pm"] = d_spec, d_pm
    for q in ("area_counts", "peak_counts"):
        res[q], res[f"{q}_{suf}"], sem[q] = (res[q] / d_spec, res[f"{q}_{suf}"] / d_spec,
                                             sem[q] / d_spec)
    res["power_w"] = power / d_pm
    res[f"power_w_{suf}"] = (noise if suf == "std" else sem["power_w"]) / d_pm
    sem["power_w"] = sem["power_w"] / d_pm
    res["power_snr"] = power / noise

    # ---- which steps count -------------------------------------------------- #
    status = np.array(["ok"] * K, dtype=object)
    status[~np.isfinite(res["area_counts"])] = "no peak"
    status[clipped] = "clipped"
    weak = (status == "ok") & (res["power_snr"] < a.min_power_snr)   # NaN (1 reading): kept
    status[weak] = "weak power"
    status[(status == "ok") & ~((res["area_counts"] > 0) & (res["peak_counts"] > 0))] = "no peak"
    used = status == "ok"
    res["status"], res["used"] = status.astype(str), used.astype(int)

    # ---- the conversion factors -------------------------------------------- #
    fits = {}
    with np.errstate(all="ignore"):
        for q in ("area", "peak"):
            rate = res[f"{q}_counts"] / exp_ms
            e_rate = res[f"{q}_counts_{suf}"] / exp_ms
            res[f"{q}_rate_counts_per_ms"] = rate
            fac = res["power_w"] / rate
            e_fac = ratio_err(fac, res["power_w"], res[f"power_w_{suf}"], rate, e_rate)
            res[f"factor_{q}_w_per_count_per_ms"] = fac
            res[f"factor_{q}_w_per_count_per_ms_{suf}"] = e_fac
            # the fit is weighted, and its chi2 computed, with standard errors
            e_fit = ratio_err(fac, res["power_w"], sem["power_w"], rate,
                              sem[f"{q}_counts"] / exp_ms)
            fits[q] = fit_ln(res["centre_nm"], fac, e_fit, used, a.fit_order)
            if fits[q] is not None:
                res[f"factor_{q}_fit"] = fits[q]["fitted"]
                res[f"factor_{q}_resid_pct"] = 100 * fits[q]["resid"]
        res["photons_per_s"] = photons_per_s(res["power_w"], res["centre_nm"])
        res["counts_per_photon"] = (res["area_rate_counts_per_ms"] * 1e3
                                    / res["photons_per_s"])
    if fits["area"] is None or fits["peak"] is None:
        raise SystemExit(f"only {used.sum()} usable steps -- too few to fit "
                         f"(statuses: {dict(zip(*np.unique(status, return_counts=True)))})")

    truth = (meta.get("hardware") or {}).get("truth")
    report(a, meta, res, fits, used, status, cal_nm, n, mr, use_spec, spec_mon_ok,
           spec_mon, pm_mon, truth)
    save(folder, st, a, meta, res, steps, fits)
    figures(folder, st, a, meta, res, fits, used, S, PM, spec_mon, pm_mon, truth, n, mr)


# --------------------------------------------------------------------------- #
# report and files
# --------------------------------------------------------------------------- #


def report(a, meta, res, fits, used, status, cal_nm, n, mr, use_spec, spec_mon_ok,
           spec_mon, pm_mon, truth):
    suf = a.error
    print(f"\n{meta['stamp']}: {len(cal_nm)} steps, {meta['exposure_ms']:g} ms x "
          f"{meta['hw_average']}, line {meta['line_width_rows']} rows; per step: spectra "
          f"{n}, power readings {mr}")
    print(f"  errors: {'standard error of the mean' if suf == 'sem' else 'standard deviation'}"
          f" (the fits always use the standard error)")
    for s in ("no peak", "clipped", "weak power"):
        if (status == s).any():
            print(f"  {int((status == s).sum())} steps left out: {s}")
    shift = (res["centre_nm"] - cal_nm)[used]
    print(f"  line centres vs calibration: mean {shift.mean():+.2f} nm, worst "
          f"{shift[np.argmax(np.abs(shift))]:+.2f} nm")
    for name, mon, on in (("spectrometer", spec_mon, use_spec),
                          ("power meter", pm_mon, a.drift_correction)):
        spread = 100 * (mon.max() - mon.min()) / mon.mean() if mon.size > 1 else 0.0
        how = "corrected" if on and mon.size > 1 else "NOT corrected"
        extra = "" if name != "spectrometer" or spec_mon_ok else " (its monitor clipped)"
        print(f"  source monitor, {name} pass: {spread:.2f} % peak to peak -> {how}{extra}")

    print("\n  wavelength   area/ms    peak/ms     power      factor area      factor peak")
    print("     (nm)     (counts)   (counts)     (uW)     (W per count/ms) (W per count/ms)")
    for k in np.flatnonzero(used):
        print(f"   {res['centre_nm'][k]:7.2f}  {res['area_rate_counts_per_ms'][k]:9.6g}  "
              f"{res['peak_rate_counts_per_ms'][k]:9.6g}  {1e6 * res['power_w'][k]:9.4g}  "
              f"{res['factor_area_w_per_count_per_ms'][k]:12.4e}     "
              f"{res['factor_peak_w_per_count_per_ms'][k]:12.4e}")

    print("\n  power = factor(wavelength) x counts / exposure_ms:")
    for q in ("area", "peak"):
        F = fits[q]
        fac = res[f"factor_{q}_w_per_count_per_ms"][used]
        rate = res[f"{q}_rate_counts_per_ms"][used]
        p = res["power_w"][used]
        one = np.sum(p * rate) / np.sum(rate ** 2)           # one factor for all
        off = 100 * np.max(np.abs(p / (one * rate) - 1))
        chi = f", chi2 per degree of freedom {F['chi2_dof']:.2f}" if "chi2_dof" in F else ""
        print(f"    {q:4s}: the factor changes {fac.max() / fac.min():.2f}x over "
              f"{F['range_nm'][0]:.0f}-{F['range_nm'][1]:.0f} nm; one factor for all "
              f"would be off by up to {off:.0f} %")
        print(f"          around the smooth curve (order {F['order']}): {F['rms_pct']:.2f} % rms, "
              f"worst {F['max_pct']:.2f} %{chi}")
    better = min(("area", "peak"), key=lambda q: fits[q]["rms_pct"])
    other = "peak" if better == "area" else "area"
    print(f"  -> the {better} follows the power more closely ({fits[better]['rms_pct']:.2f} % "
          f"vs {fits[other]['rms_pct']:.2f} % rms around its curve)")
    print("     (chi2 near 1: the scatter is the measurement noise; well above 1: the "
          "curve misses structure, or something drifted)")
    ew, fw = res["effective_width_nm"][used], res["fwhm_nm"][used]
    print(f"  line FWHM {fw.min():.2f}-{fw.max():.2f} nm; area / peak = "
          f"{ew.min():.2f}-{ew.max():.2f} nm: the peak changes with the line width, "
          f"the area doesn't")
    if truth:
        t = np.interp(res["centre_nm"][used], truth["wavelength_nm"],
                      truth["w_per_count_per_ms"])
        r = res["factor_area_w_per_count_per_ms"][used] / t
        print(f"  [sim] area factor / true factor: median {np.median(r):.4f}, spread "
              f"{100 * np.std(r):.2f} % rms")


def save(folder, st, a, meta, res, steps, fits):
    suf = a.error
    cols = {"step": steps["step"], "offset_rows": steps["offset_rows"],
            "cal_nm": steps["cal_nm"]}
    cols.update(res)
    write_csv(folder / f"{st}_results.csv", cols)

    lo = max(fits["area"]["range_nm"][0], fits["peak"]["range_nm"][0])
    hi = min(fits["area"]["range_nm"][1], fits["peak"]["range_nm"][1])
    grid = np.arange(np.ceil(lo), np.floor(hi) + 1e-9, 1.0)
    conv = {"wavelength_nm": grid}
    for q in ("area", "peak"):
        F = fits[q]
        x = (grid - F["centre_nm"]) / F["halfwidth_nm"]
        conv[f"factor_{q}_w_per_count_per_ms"] = np.exp(
            np.polynomial.polynomial.polyval(x, F["coef_ln"]))
    write_csv(folder / f"{st}_conversion.csv", conv)

    out = {"what": "power_W = factor(wavelength_nm) x counts / exposure_ms",
           "counts": {"area": "line counts summed over the window, background subtracted",
                      "peak": "brightest pixel of the line, parabola-refined, background "
                              "subtracted"},
           "factor": "exp(sum(coef_ln[i] * x**i)), x = (wavelength_nm - centre_nm) / "
                     "halfwidth_nm",
           "wavelength_range_nm": [lo, hi],
           "valid_for": {"line_width_rows": meta["line_width_rows"],
                         "hw_average": meta["hw_average"],
                         "exposure_ms_measured": meta["exposure_ms"],
                         "window": (f"centre +- {a.band_halfwidth_nm} nm" if a.band_halfwidth_nm
                                    else f"centre +- {a.window_fwhm} x FWHM"),
                         "drift_correction": a.drift_correction},
           "fits": {q: {k: v for k, v in fits[q].items() if k not in ("fitted", "resid")}
                    for q in ("area", "peak")},
           "error": suf, "run": str(folder), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (folder / f"{st}_conversion.json").write_text(json.dumps(out, indent=2))
    print(f"\n  saved: {st}_results.csv, {st}_conversion.csv, {st}_conversion.json")
    if folder.parent.name == "calibrations" and RUN_SUFFIX in folder.name:
        print("  dmd_measure.py takes the newest power calibration automatically")


# --------------------------------------------------------------------------- #
# figures (one per file)
# --------------------------------------------------------------------------- #


def si(values, unit):
    """(scale, label) so values / scale reads in p, n, u or m of unit."""
    v = np.nanmax(np.abs(np.asarray(values, float)))
    for s, p in ((1e-15, "f"), (1e-12, "p"), (1e-9, "n"), (1e-6, "µ"), (1e-3, "m")):
        if v < 1000 * s:
            return s, p + unit
    return 1.0, unit


def figures(folder, st, a, meta, res, fits, used, S, PM, spec_mon, pm_mon, truth, n, mr):
    plt = dc.get_plt(a.show_plots)
    if plt is None:
        return
    suf, u = a.error, used
    x = res["centre_nm"]
    note = f"{st}: {meta['exposure_ms']:g} ms, line {meta['line_width_rows']} rows"
    err_txt = "error bars: standard error of the mean" if suf == "sem" else \
        "error bars: standard deviation"
    bars = dict(ms=5, capsize=3, elinewidth=1)
    saved = []

    def done(fig, name):
        fig.tight_layout()
        path = folder / f"{st}_{name}.png"
        fig.savefig(path, dpi=130)
        saved.append(path.name)
        if not a.show_plots:
            plt.close(fig)

    # 1. the three readings against the wavelength, each / its maximum
    fig, ax = plt.subplots(figsize=(10, 6))
    for q, label in (("power_w", "power meter"), ("area_counts", "spectrometer: area"),
                     ("peak_counts", "spectrometer: peak")):
        top = np.nanmax(res[q][u])
        ax.errorbar(x[u], res[q][u] / top, yerr=res[f"{q}_{suf}"][u] / top, fmt="o-",
                    label=label, **bars)
    ax.set(xlabel="wavelength (nm)", ylabel="reading / its maximum", ylim=(0, None),
           title=f"power and spectrometer reading\n{note}")
    ax.legend()
    done(fig, "readings")

    # 2, 3. power against area, power against peak
    ps, pl = si(res["power_w"][u], "W")
    for q, label in (("area", "area"), ("peak", "peak")):
        rate = res[f"{q}_rate_counts_per_ms"]
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.errorbar(rate[u], res["power_w"][u] / ps, xerr=res[f"{q}_counts_{suf}"][u]
                    / meta["exposure_ms"], yerr=res[f"power_w_{suf}"][u] / ps, fmt="none",
                    ecolor="0.6", elinewidth=1, zorder=1)
        sc = ax.scatter(rate[u], res["power_w"][u] / ps, c=x[u], cmap="viridis", s=45,
                        zorder=2)
        one = np.sum(res["power_w"][u] * rate[u]) / np.sum(rate[u] ** 2)
        xx = np.array([0, np.nanmax(rate[u]) * 1.05])
        ax.plot(xx, one * xx / ps, color="0.3", lw=1.5,
                label=f"one factor for all wavelengths: {one:.3e} W per count/ms")
        fig.colorbar(sc, ax=ax, label="wavelength (nm)")
        ax.set(xlabel=f"spectrometer {label} / exposure (counts per ms)",
               ylabel=f"power ({pl})", xlim=(0, None), ylim=(0, None),
               title=f"power against the line's {label}\n{note}")
        ax.legend(loc="upper left")
        done(fig, f"power_vs_{q}")

    # 4, 5. the conversion factor and its smooth curve
    for q in ("area", "peak"):
        fac = res[f"factor_{q}_w_per_count_per_ms"]
        fs, fl = si(fac[u], "W")
        F = fits[q]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.errorbar(x[u], fac[u] / fs, yerr=res[f"factor_{q}_w_per_count_per_ms_{suf}"][u] / fs,
                    fmt="o", label="measured", **bars)
        xx = np.linspace(*F["range_nm"], 400)
        ax.plot(xx, np.exp(np.polynomial.polynomial.polyval(
            (xx - F["centre_nm"]) / F["halfwidth_nm"], F["coef_ln"])) / fs, color="C1", lw=2,
            label=f"smooth curve (order {F['order']}): {F['rms_pct']:.2f} % rms")
        if truth and q == "area":
            tw = np.asarray(truth["wavelength_nm"])
            m = (tw >= F["range_nm"][0]) & (tw <= F["range_nm"][1])
            ax.plot(tw[m], np.asarray(truth["w_per_count_per_ms"])[m] / fs, color="C2",
                    lw=2, label="simulation truth")
        ax.set(xlabel="wavelength (nm)", ylabel=f"factor ({fl} per count/ms)",
               title=f"power = factor x {q} / exposure\n{note}; {err_txt}")
        ax.legend()
        done(fig, f"factor_{q}")

    # 6. residuals around the smooth curves
    fig, ax = plt.subplots(figsize=(10, 6))
    for q in ("area", "peak"):
        fac = res[f"factor_{q}_w_per_count_per_ms"]
        rel = 100 * res[f"factor_{q}_w_per_count_per_ms_{suf}"] / fac
        ax.errorbar(x[u], 100 * fits[q]["resid"][u], yerr=rel[u], fmt="o-",
                    label=f"{q}: {fits[q]['rms_pct']:.2f} % rms", **bars)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="wavelength (nm)", ylabel="factor / smooth curve - 1 (%)",
           title=f"how well each reading predicts the power\n{note}; {err_txt}")
    ax.legend()
    done(fig, "residuals")

    # 7. line width: FWHM and area / peak
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x[u], res["fwhm_nm"][u], "o-", label="FWHM")
    ax.plot(x[u], res["effective_width_nm"][u], "s-", label="area / peak")
    ax.set(xlabel="wavelength (nm)", ylabel="width (nm)", ylim=(0, None),
           title=f"line width on the spectrometer: the peak scales as 1 / width\n{note}")
    ax.legend()
    done(fig, "line_width")

    # 8. source monitors
    fig, ax = plt.subplots(figsize=(10, 6))
    for t, mon, anchor, label in ((S["ref_t_all"], spec_mon, -1, "spectrometer pass"),
                                  (PM["ref_t_all"], pm_mon, 0, "power meter pass")):
        ax.plot(np.asarray(t) / 60, mon / mon[anchor], "o-", label=label)
    ax.set(xlabel="time (min)", ylabel="DMD passing everything (1 = at the swap)",
           title=f"source monitor, each pass relative to its value at the swap\n{note}")
    ax.legend()
    done(fig, "monitor")

    print(f"  figures: {', '.join(saved)}")
    if a.show_plots:
        print("  (close the figure windows to finish)")
        plt.show()


# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    a = dc.parse_config(build_parser(), argv, dc.SETTINGS / "calibrate_power_analysis.json",
                        HARDWARE_JSON)
    folder, meta = find_run(a)
    print(f"run     : {folder}")
    analyse(folder, meta, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
