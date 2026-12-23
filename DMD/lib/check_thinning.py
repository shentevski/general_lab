"""
check_thinning.py -- when the live view gives a line half its power, does the
power meter also see half?

The live view makes a line weaker by leaving out some of its mirrors, and finds
the right number from the spectrometer's counts (Line power in dmd_live.py). The
gaps between the mirrors diffract part of the light to the sides. If the
spectrometer catches less (or more) of that part than what you use the light for,
its fraction is not yours. Nor are the nW of such a line then right, because the
power calibration was made with complete lines.

So a few lines are measured complete and with only part of their mirrors, first
with the spectrometer, then with the power meter:

  1  the power meter at the sample's place: is a line's 0 to 1 also the fraction
     of its power there?
  2  the power meter in the spectrometer's place, as in calibrate_power.py: are
     the nW of a line with fewer mirrors right?

Every line goes complete, with each part of its mirrors (--parts), and complete
again. Its powers are relative to the complete line's, interpolated in time, so
a slow drift of the source drops out. The DMD blocks everything before the lines
of each wavelength (the spectrometer's background) and before every reading of
the power meter.

    python lib/check_thinning.py
    python lib/check_thinning.py --simulate      (rehearsal: no hardware)

Settings: the power meter's and the frames from calibrate_power.json, the window
around a peak from dmd_measure.json, the DMD and spectrometer from
calibrate_wavelength.json. Saved in <data_dir>/diagnostics/<date>_<time>_thinning/:
thinning.csv (the table it prints), thinning.png, raw.npz (every spectrum and
reading) and thinning.json (settings). The spectra are saved before the power
meter is asked for.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # calibrate_power.py

import calibrate_power as cp
import dmd_measure as dm
from power_common import HARDWARE_JSON, area_and_peak, dc, line_window, make_rig

WINDOW = ("band_halfwidth_nm", "window_fwhm", "search_nm", "min_signal_counts")
AGREE = 0.03                 # closer than this counts as the same


def numbers(txt):
    return [float(x) for x in str(txt).replace(",", " ").split()]


def build_parser():
    ap = cp.build_parser()
    ap.description = __doc__
    g = ap.add_argument_group("check")
    g.add_argument("--parts", type=numbers, default=[0.75, 0.5, 0.3, 0.15],
                   help="parts of the line's mirrors to try, e.g. \"0.75 0.5 0.3 0.15\"")
    return ap


def ask_wavelengths(cal):
    """Five across the calibrated range, away from its (dim) ends, or yours."""
    default = np.round(cal.lo + (cal.hi - cal.lo) * np.linspace(0.15, 0.85, 5))
    while True:
        txt = input("\nWavelengths (nm, with spaces between) [Enter = "
                    + " ".join(f"{w:g}" for w in default) + "]: ")
        try:
            nms = numbers(txt) or list(default)
        except ValueError:
            print("  numbers, please")
            continue
        if all(cal.lo <= w <= cal.hi for w in nms):
            return nms
        print(f"  between {cal.lo:.1f} and {cal.hi:.1f}, please")


# --------------------------------------------------------------------------- #
# measuring
# --------------------------------------------------------------------------- #


def spectrometer_pass(r, a, cal, offsets, mirrors):
    """Spectra (wavelength, line, frame, pixel), the background of each wavelength
    (wavelength, frame, pixel), and the lines' times."""
    n = max(int(a.frames), 2)
    raw, bg, t = [], [], np.empty((len(offsets), len(mirrors)))
    for i, off in enumerate(offsets):
        r.show_all(False)
        bg.append(r.frames(n))
        raw.append([])
        for j, m in enumerate(mirrors):
            r.show_lines([off], a.line_width_rows, [m])
            t[i, j] = r.now()
            raw[i].append(r.frames(n))
            cp.progress(i * len(mirrors) + j + 1, t.size, f"{cal.wl_at(off):6.1f} nm")
    return np.array(raw), np.array(bg), t


def power_meter_pass(r, a, cal, offsets, mirrors):
    """Readings (wavelength, line, reading) of the lines and of the background
    before each, and the lines' times."""
    line, bg, t = [], [], np.empty((len(offsets), len(mirrors)))
    for i, off in enumerate(offsets):
        r.pm_wavelength(np.clip(cal.wl_at(off), *r.pm_wavelength_range()))
        for j, m in enumerate(mirrors):
            r.show_all(False)
            bg.append(cp.pm_read(r, a)[1])
            r.show_lines([off], a.line_width_rows, [m])
            t[i, j], v = cp.pm_read(r, a)
            line.append(v)
            cp.progress(i * len(mirrors) + j + 1, t.size,
                        f"{cal.wl_at(off):6.1f} nm  {1e9 * (v.mean() - bg[-1].mean()):9.4g} nW")
    shape = (*t.shape, -1)
    return np.reshape(line, shape), np.reshape(bg, shape), t


# --------------------------------------------------------------------------- #
# the numbers
# --------------------------------------------------------------------------- #


def mean_and_error(line, bg):
    """Mean of line - bg over the last axis, and its standard error."""
    n, k = line.shape[-1], bg.shape[-1]
    return (line.mean(axis=-1) - bg.mean(axis=-1),
            np.sqrt(line.var(axis=-1, ddof=1) / n + bg.var(axis=-1, ddof=1) / k))


def relative(v, e, t):
    """The lines between the first and the last (the complete ones), relative to
    those two, interpolated to their time; and the standard error."""
    out, err = np.empty((len(v), v.shape[1] - 2)), np.empty((len(v), v.shape[1] - 2))
    for i in range(len(v)):
        w = (t[i, 1:-1] - t[i, 0]) / (t[i, -1] - t[i, 0])
        full = (1 - w) * v[i, 0] + w * v[i, -1]
        e_full = np.hypot((1 - w) * e[i, 0], w * e[i, -1])
        with np.errstate(all="ignore"):              # a wavelength without light
            out[i] = v[i, 1:-1] / full
            err[i] = np.hypot(e[i, 1:-1] / full, out[i] * e_full / full)
    return out, err


def counts(raw, bg, wl, cal, offsets, a):
    """Each line's counts and their standard error, in the window of its complete
    line, and what is wrong with a wavelength ("" = nothing)."""
    v, e, wrong = np.empty(raw.shape[:2]), np.empty(raw.shape[:2]), []
    for i, off in enumerate(offsets):
        net = raw[i, 0].mean(axis=0) - bg[i].mean(axis=0)
        win = line_window(wl, net, cal.wl_at(off), a)
        m = area_and_peak(wl, net[None], win)[3]
        near = np.abs(wl - cal.wl_at(off)) <= a.search_nm
        wrong.append("no peak" if not win["found"] else
                     "clipped" if dc.clipped(raw[i, 0][:, near], a.full_scale_counts).any() else "")
        v[i], e[i] = mean_and_error(raw[i][:, :, m].sum(axis=-1), bg[i][:, m].sum(axis=-1))
    return v, e, wrong


def report(nm, parts, s, es, p, ep, wrong, at_sample):
    """The table and what it means. Returns the table's columns."""
    with np.errstate(all="ignore"):                  # a wavelength without light
        ratio = p / s
        err = np.abs(ratio) * np.hypot(ep / p, es / s)
    ok = np.array([not w for w in wrong])
    off = ok[:, None] & (np.abs(ratio - 1) > np.maximum(AGREE, 3 * err))
    blurred = ok[:, None] & ~off & (3 * err > 2 * AGREE)
    print("\nPower relative to the complete line:\n"
          "     nm    mirrors    spectrometer      power meter       meter / spectrometer")
    for i, w in enumerate(nm):
        if wrong[i]:
            continue
        for j, f in enumerate(parts):
            print(f"  {w:6.1f}   {f:6.3f}   {s[i, j]:7.4f} ± {es[i, j]:.4f}  "
                  f"{p[i, j]:7.4f} ± {ep[i, j]:.4f}   {ratio[i, j]:6.3f} ± {err[i, j]:.3f}"
                  + (" <<" if off[i, j] else "  (noisy)" if blurred[i, j] else ""))
    print("\nWhat it means:")
    if off.any():
        i, j = np.unravel_index(np.argmax(np.where(off, np.abs(ratio - 1), -1)), off.shape)
        print(f"  * The two differ (<< = by more than {100 * AGREE:g} % and 3 standard errors), "
              f"most at {nm[i]:.1f} nm\n    with {parts[j]:.2g} of the mirrors: the spectrometer "
              f"says {s[i, j]:.3f} of the complete line, the\n    power meter {p[i, j]:.3f}. "
              + ("So a power set in the live view is not that fraction of the\n    light at the "
                 "sample." if at_sample else
                 "So the nW of a line with fewer mirrors are off by\n    that much.")
              + " thinning.png shows by how much, for each wavelength.")
    else:
        worst = 100 * np.max(np.abs(ratio - 1)[ok])
        print("  * They agree: "
              + ("a power set in the live view is also that fraction of the light at the sample"
                 if at_sample else "the nW of a line with fewer mirrors are right")
              + f",\n    within {worst:.1f} % (the largest difference, noise included).")
    if blurred.any():
        print(f"  * (noisy): {int(blurred.sum())} of the {off.size} are too weak to tell a "
              f"{200 * AGREE:g} % difference. More --pm-readings or\n    --frames, a longer "
              f"exposure, or brighter wavelengths would.")
    n = parts.size
    return {"cal_nm": np.repeat(nm, n), "part_of_mirrors": np.tile(parts, nm.size),
            "spectrometer": s.ravel(), "spectrometer_sem": es.ravel(), "power_meter": p.ravel(),
            "power_meter_sem": ep.ravel(), "meter_over_spectrometer": ratio.ravel(),
            "meter_over_spectrometer_sem": err.ravel(),
            "left_out": np.repeat([w or "" for w in wrong], n)}


def figure(path, table, at_sample, show):
    plt = dc.get_plt(show)
    if plt is None:
        return
    from dmd_live import wavelength_colour

    c = {k: np.asarray(v) for k, v in table.items()}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained")
    f = np.linspace(0, 1, 101)
    ax.plot(f, f, color="0.6", lw=1, label="all diffracted light caught")
    ax.plot(f, f ** 2, color="0.6", lw=1, ls="--", label="none of it caught")
    for nm in dict.fromkeys(c["cal_nm"]):
        m = (c["cal_nm"] == nm) & (c["left_out"] == "")
        if not m.any():
            continue                                 # left out
        col = dict(color=wavelength_colour(nm), mec="0.25", capsize=3, ecolor="0.4")
        ax.errorbar(c["part_of_mirrors"][m], c["spectrometer"][m], c["spectrometer_sem"][m],
                    fmt="o", ms=8, **col)
        ax.errorbar(c["part_of_mirrors"][m], c["power_meter"][m], c["power_meter_sem"][m],
                    fmt="^", ms=8, **col)
        bx.errorbar(c["spectrometer"][m], c["meter_over_spectrometer"][m],
                    c["meter_over_spectrometer_sem"][m], fmt="o-", ms=8, lw=1,
                    label=f"{nm:.1f} nm", **col)
    ax.plot([], [], "o", color="0.8", mec="0.25", ms=8, label="spectrometer")
    ax.plot([], [], "^", color="0.8", mec="0.25", ms=8,
            label="power meter, " + ("at the sample" if at_sample else
                                     "in the spectrometer's place"))
    ax.set(xlabel="part of the line's mirrors", ylabel="power (1 = the complete line)",
           xlim=(0, 1), ylim=(0, 1), title="Power with fewer mirrors")
    ax.legend(loc="upper left")
    bx.axhspan(1 - AGREE, 1 + AGREE, color="0.92", zorder=0)
    bx.axhline(1, color="0.6", lw=1, zorder=0)
    bx.set(xlabel="power by the spectrometer (as in the live view)",
           ylabel="power meter / spectrometer", xlim=(0, 1),
           title=f"Do they agree? (grey: within {100 * AGREE:g} %)")
    if bx.get_legend_handles_labels()[0]:
        bx.legend()
    dc.finish_figure(plt, fig, path, show)


# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    ap = build_parser()
    ap.add_argument("--show-plots", type=dc.str2bool, default=True, dest="show_plots")
    a = dc.parse_config(ap, argv, dc.SETTINGS / "calibrate_power.json", HARDWARE_JSON)
    own, usual = dc._read_json(dc.SETTINGS / "dmd_measure.json"), dm.build_parser()
    for k in WINDOW:                                 # the window the live view uses
        setattr(a, k, own.get(k, usual.get_default(k)))
    cal = dc.Calibration(dc.find_calibration(a, a.calibration_file))
    cal.check(a)
    n_all = dc.line_length(a)
    if n_all is None:
        raise SystemExit("lines can only be thinned with orientation 0 or 90")
    print(f"\ncalibration: {cal.describe()}")
    offsets = list(dict.fromkeys(cal.offset_for(w) for w in ask_wavelengths(cal)))
    nm = np.array([cal.wl_at(o) for o in offsets])
    at_sample = dc.ask_choice("Power meter: 1 = at the sample's place, 2 = in the spectrometer's "
                              "place: ", ("1", "2")) == "1"
    some = [int(np.clip(round(f * n_all), 1, n_all - 1)) for f in a.parts]
    mirrors, parts = [n_all, *some, n_all], np.array(some) / n_all

    with make_rig(a) as r:
        r.set_exposure(a.exposure_ms or 10.0)
        r.show_all(True)
        r.snap()                                           # the wavelength axis
        input("\nPASS 1 -- light into the SPECTROMETER, nothing at the sample's place, then "
              "press Enter...")
        cp.choose_exposure(r, a, (r.wl >= cal.lo - 20) & (r.wl <= cal.hi + 20))
        folder = dc.new_folder(dc.data_root(a) / "diagnostics", dc.stamp() + "_thinning")
        raw, bg, t = spectrometer_pass(r, a, cal, offsets, mirrors)
        data = {"wavelength_nm": r.wl, "spectra": raw.astype(np.float32),
                "spectra_background": bg.astype(np.float32), "spectra_t": t, "cal_nm": nm,
                "offset_rows": offsets, "mirrors": mirrors}
        np.savez_compressed(folder / "raw.npz", **data)
        s, es, wrong = counts(raw, bg, r.wl, cal, offsets, a)
        for w, why in zip(nm, wrong):
            if why:
                print(f"  {w:.1f} nm is left out: {why} with the complete line")
        if all(wrong):
            raise SystemExit("no line can be used: run it again with another exposure or other "
                             "wavelengths")

        place = "at the sample's place" if at_sample else "in the spectrometer's place"
        input(f"\nPASS 2 -- the POWER METER {place}, the whole beam on it. Leave the source, "
              f"prisms\n  and DMD alone. Then press Enter...")
        if a.zero_pm:
            input("  Block the beam at the power meter (light-tight), then press Enter to zero "
                  "it...")
            r.zero_pm()
            input("  zeroed. Unblock the beam, then press Enter...")
        line, back, tp = power_meter_pass(r, a, cal, offsets, mirrors)
        data.update(power_w=line, power_background_w=back, power_t=tp)
        np.savez_compressed(folder / "raw.npz", **data)
        meta = {"kind": "dmd_thinning_check", "calibration_file": str(cal.path),
                "power_meter_at": "sample" if at_sample else "spectrometer",
                "exposure_ms": r.exposure_ms, "hw_average": r.hw_average,
                "mirrors_per_column": n_all, "settings": vars(a), "hardware": r.describe()}

    p, ep = mean_and_error(line, back)
    table = report(nm, parts, *relative(s, es, t), *relative(p, ep, tp), wrong, at_sample)
    dc.write_csv(folder / "thinning.csv", table)
    (folder / "thinning.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"\nsaved: {folder}")
    figure(folder / "thinning.png", table, at_sample, a.show_plots)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n  stopped")
        sys.exit(1)
