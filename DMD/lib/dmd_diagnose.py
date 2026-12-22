"""
dmd_diagnose.py -- why does sample OUT differ from sample IN with nothing in
the beam, and where does the time of a measurement go?

One line is shown (a wavelength you choose). Nothing is moved: the script
repeats what dmd_measure.py does, one ingredient at a time.

  A   steady: spectra back to back on the line's first display (as sample IN)
  D   the DMD blocks everything, then the line comes back. This is the DMD
      background, taken between sample IN and sample OUT
  B   after idle_s seconds doing nothing (you typing / moving the sample)
  C1  after the exposure is set again to the same value
  C2  after the exposure is changed and set back. dmd_measure.py sets the
      exposure right before sample IN (10 ms -> yours the first time), so
      the IN spectrum is always the first one after it
  E   the single measurement itself (3 frames), IN and OUT with nothing moved
  A'  steady again at the end (the source drift over the run)

Every spectrum is reduced to its counts integrated over the peak (centre
+- window_fwhm x FWHM, background subtracted, as in the measurement). For each test two
numbers:
  first / next     the first spectrum after the action, over the ones after
                   it (a spectrometer that gets the first spectrum wrong)
  level / before   the light after the action, over the light just before
                   it (a change that stays)
A number marked '<<' differs from 1 by more than 3 noise widths and more
than 1 %. Every step is timed. Everything is saved in
<data_dir>/diagnostics/<date>_<time>/.

    python lib/dmd_diagnose.py
    python lib/dmd_diagnose.py --simulate        (rehearsal: no hardware)

Settings come from dmd_measure.json and calibrate_wavelength.json, as in the
measurement, plus --repeats (3) and --idle-s (5).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # dmd_measure.py

from dmd_common import (SETTINGS, Calibration, ask_exposure, ask_float, data_root,
                        fill_report, find_calibration, make_rig, new_folder,
                        parse_config, stamp)
from dmd_measure import band_window, build_parser, measure_lines

AFTER = 3          # spectra after the first one in D, B and C
STEADY = 15        # spectra in A and A'
E_FRAMES = 3       # frames per side in E
E_PAUSE_S = 2.0    # between IN and OUT in E (you pressing Enter)


class Timer:
    """Wall-clock duration of every call, by name."""

    def __init__(self):
        self.t = {}

    def __call__(self, name, f, *args):
        t0 = time.perf_counter()
        out = f(*args)
        self.t.setdefault(name, []).append(time.perf_counter() - t0)
        return out

    def mean(self, name):
        v = self.t.get(name)
        return float(np.mean(v)) if v else float("nan")


def significant(x, sigma):
    return abs(x - 1) > max(3 * sigma, 0.01)


def mark(x, sigma):
    return " <<" if significant(x, sigma) else "   "


def main(argv=None) -> int:
    ap = build_parser(__doc__)
    g = ap.add_argument_group("diagnose")
    g.add_argument("--repeats", type=int, default=3, help="times D, B, C and E are done")
    g.add_argument("--idle-s", type=float, default=5.0, dest="idle_s",
                   help="the pause in B")
    a = parse_config(ap, argv, SETTINGS / "dmd_measure.json",
                     SETTINGS / "calibrate_wavelength.json")
    cal = Calibration(find_calibration(a, a.calibration_file))
    cal.check(a)
    print(f"\ncalibration: {cal.describe()}")

    wl0 = ask_float("wavelength of the test line (nm)", round(0.5 * (cal.lo + cal.hi)),
                    cal.lo, cal.hi)
    ms = ask_exposure(a.exposure_ms)
    off = cal.offset_for(wl0)
    other = 10.0 if abs(ms - 10.0) > 0.5 else 20.0
    R, w, nbg = max(int(a.repeats), 1), a.line_width_rows, a.background_frames
    tm = Timer()
    raw, used = {}, {}                  # every spectrum, and what the spectrometer did

    def snaps(name, k):
        s = []
        for _ in range(k):
            s.append(tm("spectrum", r.snap))
            used.setdefault(name, []).append(getattr(r, "last_used", (np.nan, -1)))
        raw.setdefault(name, []).append(np.array(s))
        return np.array(s)

    def block():
        tm("DMD pattern change", r.show_all, False)
        snaps("blocked", nbg)

    def line_back():
        tm("DMD pattern change", r.show_lines, [off], w)

    with make_rig(a) as r:
        print("\nleave the sample OUT and the beam as it is; nothing to do until the end")
        tm("exposure set", r.set_exposure, ms)
        tm("DMD first pattern (encoding it)", r.show_lines, [off], w)
        time.sleep(1.0)
        print("A  steady, the line's first display ...")
        sA = snaps("A_steady", STEADY)
        mask = (r.wl >= cal.lo - 20) & (r.wl <= cal.hi + 20)
        txt, clip = fill_report(sA, a, mask)
        print(f"   {txt}")
        if clip:
            print("   clipped: run again with a shorter exposure")
            return 1
        print("D  the DMD blocks everything, then the line back ...")
        bg = tm("background", r.background_stack).mean(axis=0)   # as the measurement
        if a.background != "dmd":
            block()                                    # D needs a DMD block
        line_back()

        nominal = w * cal.nm_per_row(wl0)
        lo, hi, centre, fwhm = band_window(r.wl, sA.mean(axis=0) - bg, cal.wl_at(off),
                                           nominal, a, a.search_nm)
        m = (r.wl >= lo) & (r.wl <= hi)

        def I(spectra, b=bg):
            return (np.atleast_2d(spectra)[:, m] - b[m]).sum(axis=1)

        IA = I(sA)
        if not np.isfinite(fwhm):
            print(f"   no clear peak near {cal.wl_at(off):.1f} nm -- is the light on? "
                  f"(integrating {lo:.1f}-{hi:.1f} nm anyway)")
        print(f"   peak at {centre:.2f} nm, FWHM {fwhm:.2f} nm, integrated "
              f"{lo:.2f}-{hi:.2f} nm: {IA.mean():.0f} counts")
        if IA.mean() < a.min_signal_counts:
            print(f"   less than min_signal_counts ({a.min_signal_counts:g}): too little "
                  f"light for the test -- longer exposure, or a brighter part of the "
                  f"spectrum")
            return 1
        ref = float(np.median(IA[1:]))          # the first one may be off (B, C)
        noise = float(np.std(IA[1:], ddof=1) / np.mean(IA[1:]))
        t_spec = tm.mean("spectrum")
        n_snap = (STEADY + R * (4 * (1 + AFTER) + 2 * (E_FRAMES + nbg)) + (R - 1) * nbg)
        est = n_snap * t_spec + R * (a.idle_s + E_PAUSE_S + 6 * (a.dmd_settle_s + 0.2))
        print(f"   one spectrum takes {t_spec:.2f} s -- about {est / 60:.1f} min to go")

        rows = {}                       # label: [(first/next, level/before)] per repeat
        level = [float(np.mean(IA[-AFTER:])) / ref]    # the light just before an action

        def after_action(name, label):
            s = I(snaps(name, 1 + AFTER)) / ref
            nxt = s[1:].mean()
            rows.setdefault(label, []).append((s[0] / nxt, nxt / level[0]))
            level[0] = nxt

        lab_d = "D  DMD blocked all, then the line back"
        for k in range(R):
            if k:
                block()
                line_back()
            after_action("D_line_back", lab_d)

        print(f"B  {R} x ({a.idle_s:g} s doing nothing, then {1 + AFTER} spectra) ...")
        lab_b = f"B  after {a.idle_s:g} s doing nothing"
        for _ in range(R):
            time.sleep(a.idle_s)
            after_action("B_idle", lab_b)

        print("C  exposure set again / changed and back ...")
        lab_c1 = "C1 exposure set again"
        lab_c2 = f"C2 exposure changed ({other:g} ms) and back"
        for _ in range(R):
            tm("exposure set", r.set_exposure, ms)
            after_action("C1_exposure_same", lab_c1)
        for _ in range(R):
            tm("exposure set", r.set_exposure, other)
            tm("exposure set", r.set_exposure, ms)
            after_action("C2_exposure_changed", lab_c2)

        print("E  the single measurement, sample IN and OUT, nothing moved ...")
        e = []
        for k in range(R):
            tm("exposure set", r.set_exposure, other)     # as at the start of the script
            tm("exposure set", r.set_exposure, ms)        # as before sample IN
            side = {}
            for name in ("in", "out"):
                if name == "out":
                    time.sleep(E_PAUSE_S)
                d = tm("one side of a single measurement", measure_lines, r, a, [off],
                       E_FRAMES)
                raw.setdefault(f"E_{name}", []).append(d["frames"])
                side[name] = I(d["frames"], d["bg"].mean(axis=0)) / ref
            e.append(side)

        print("A' steady again ...")
        drift = float(np.median(I(snaps("A_end", STEADY))) / ref)
        hardware, wl = r.describe(), r.wl

    # ---------------------------------------------------------------- report
    sd_f = noise * np.sqrt((1 + 1 / AFTER) / R)        # first / next, mean of R
    sd_l = noise * np.sqrt(2 / AFTER / R)              # level / before, mean of R
    print(f"\n{'':44s}{'first / next':>14s}{'level / before':>18s}")
    print(f"{'A  steady (nothing changes)':44s}{'':32s}noise {100 * noise:.2f} % "
          f"per spectrum")
    res = {}
    for label, v in rows.items():
        f, lev = np.array(v).T
        res[label] = (f.mean(), lev.mean(), lev)
        print(f"{label:44s}{f.mean():11.3f}{mark(f.mean(), sd_f)}{lev.mean():15.3f}"
              f"{mark(lev.mean(), sd_l)}   each time: "
              + "  ".join(f"{x:.3f}" for x in lev))
    eio = np.array([[x["in"].mean() for x in e], [x["out"].mean() for x in e]])
    ratio = eio[1] / eio[0]
    sd_r = noise * np.sqrt(2 / E_FRAMES / R)
    e_first = np.array([x["in"][0] / x["in"][1:].mean() for x in e])
    print(f"{'E  single measurement, nothing moved':44s}OUT/IN {ratio.mean():.3f}"
          f"{mark(ratio.mean(), sd_r)}   each time: " + "  ".join(f"{x:.3f}" for x in ratio))
    print(f"{'':44s}IN {eio[0].mean():.3f}, OUT {eio[1].mean():.3f} (of A); first IN "
          f"frame / the other IN frames: " + "  ".join(f"{x:.3f}" for x in e_first))
    lab_end = "A' steady at the end, over A"
    print(f"{lab_end:44s}{'':14s}{drift:15.3f}"
          f"      (source drift + anything that stayed)")
    ue = sorted({u for v in used.values() for u in v if np.isfinite(u[0])})
    if ue:
        print("spectrometer reported exposure x hw_average: "
              + ", ".join(f"{x:g} ms x {n}" for x, n in ue)
              + ("   << NOT always the same" if len(ue) > 1 else ""))

    print("\nWhat it means:")
    said = False
    for label in (lab_b, lab_c1, lab_c2, lab_d):
        f, lev, levs = res[label]
        if significant(f, sd_f):
            said = True
            cause = ("dmd_settle_s is too short: raise it" if label == lab_d else
                     "the spectrometer gets the first spectrum after this wrong")
            print(f"  * {label[3:]}: the FIRST spectrum is {100 * (f - 1):+.1f} % off the "
                  f"ones after it -- {cause}.")
        if label != lab_d and significant(lev, sd_l):
            said = True
            print(f"  * {label[3:]}: afterwards the light is {100 * (lev - 1):+.1f} % "
                  f"different and stays so.")
    if any(significant(res[x][0], sd_f) for x in (lab_b, lab_c1, lab_c2)):
        print("    Sample IN is always the first spectrum after the exposure is set and "
              "after a pause, so IN is biased. Fix: throw away one spectrum before each "
              "set of frames.")

    levs = res[lab_d][2]                      # light after each DMD block, over before
    sd1 = noise * np.sqrt(2 / AFTER)          # one of them
    later = levs[1:]
    dmd = ""
    first_only = (significant(levs[0], sd1) and len(later) > 0
                  and not significant(later.mean(), sd1 / np.sqrt(len(later)))
                  and (len(later) < 2 or np.std(later, ddof=1) <= max(3 * sd1, 0.01)))
    if first_only:
        dmd = (f"the FIRST time the line came back after a DMD block it gave "
               f"{100 * (levs[0] - 1):+.1f} % light, later times not: the line as first "
               f"shown differs from the re-shown line. Sample IN is measured on the line "
               f"as first shown, OUT on the line re-shown after the DMD background")
    elif len(levs) > 1 and np.std(levs, ddof=1) > max(3 * sd1, 0.01):
        dmd = (f"the line comes back from a DMD block at a different light level every "
               f"time (each time: {'  '.join(f'{x:.3f}' for x in levs)}): the DMD does not "
               f"reliably show the same pattern again")
    elif significant(levs.mean(), sd1 / np.sqrt(len(levs))):
        dmd = (f"every time the line comes back from a DMD block it gives "
               f"{100 * (levs.mean() - 1):+.1f} % light")
    if dmd:
        said = True
        print(f"  * {dmd}.\n    The DMD background between IN and OUT changes the light. "
              f"Confirm with background 'shutter' in calibrate_wavelength.json (the DMD then "
              f"keeps the line all the time).")
    if significant(ratio.mean(), sd_r):
        said = True
        print(f"  * The single measurement gives OUT/IN = {ratio.mean():.3f} with nothing "
              f"moved: the measurement sequence causes it, not the bench.")
    if not said:
        print(f"  * With nothing moved OUT/IN = {ratio.mean():.3f}: the sequence is fine. "
              f"A 0.8 with air then comes from something that changed on the bench "
              f"between the two Enters: an empty holder or mount clipping or steering "
              f"the beam, a reflection, a fibre or cable moved, or the source.")
    if abs(drift - 1) > max(3 * noise * np.sqrt(2 / STEADY), 0.01):
        print(f"  * The light at the end is {100 * (drift - 1):+.1f} % of the start, a few "
              f"minutes earlier" + (" (the DMD change above included)." if dmd else "."))
    if noise > 0.02:
        print(f"  * One spectrum scatters {100 * noise:.1f} %: at {ms:g} ms x "
              f"{a.hw_average} a single spectrum is noisy (source or DMD flicker on short "
              f"exposures) -- more frames, a larger hw_average or a longer exposure.")

    t_spec, t_dmd = tm.mean("spectrum"), tm.mean("DMD pattern change")
    n_dmd = 2 if a.background == "dmd" else 0
    steps = [
        (f"one spectrum ({ms:g} ms x hw_average {a.hw_average})", t_spec,
         f"light collected {ms * a.hw_average:g} ms, the rest is overhead"),
        (f"DMD pattern change (incl. dmd_settle_s {a.dmd_settle_s:g} s)", t_dmd, ""),
        ("DMD first pattern (encoding it, once)",
         tm.mean("DMD first pattern (encoding it)"), ""),
        ("exposure set", tm.mean("exposure set"), ""),
        (f"background ({nbg} spectra" + (" + DMD block)" if n_dmd else ", shutter)"),
         tm.mean("background"), ""),
        (f"one side of a single measurement ({E_FRAMES} frames)",
         tm.mean("one side of a single measurement"),
         f"frames + background + {n_dmd} DMD changes"),
    ]
    print("\nTime per step on this PC:")
    for label, t, note in steps:
        print(f"  {label:52s}{t:6.2f} s" + (f"   ({note})" if note else ""))
    for n in (1, 10):
        one = (n + nbg) * t_spec + n_dmd * t_dmd
        print(f"  -> {n:2d} frame(s): {one:5.1f} s per side, {2 * one:5.1f} s for IN + OUT")

    folder = new_folder(data_root(a) / "diagnostics", stamp())
    np.savez_compressed(folder / "spectra.npz", wavelength_nm=wl, background=bg,
                        **{k: np.concatenate(v).astype(np.float32) for k, v in raw.items()})
    out = {"wavelength_nm": wl0, "offset_rows": off, "exposure_ms": ms,
           "window_nm": [lo, hi], "centre_nm": centre, "fwhm_nm": fwhm,
           "steady_counts": ref, "noise_per_spectrum": noise, "end_over_start": drift,
           "first_over_next__level_over_before": rows,
           "E_over_A": [{s: list(x[s]) for s in x} for x in e],
           "reported_exposure_hw_average": {k: v for k, v in used.items()},
           "times_s": tm.t, "settings": vars(a), "hardware": hardware,
           "calibration_file": str(cal.path)}
    (folder / "diagnose.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nsaved: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
