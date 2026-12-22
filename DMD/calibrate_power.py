#!/usr/bin/env python3
"""One DMD line scan with the spectrometer, then the same scan with the power
meter, to connect the spectrometer reading to the optical power.

    python calibrate_power.py         # reads calibrate_power.json; the DMD and
                                      # spectrometer settings (and data_dir) from
                                      # calibrate_wavelength.json
    python calibrate_power.py --simulate
                                      # rehearse, no hardware
    python calibrate_power.py --analyze [run folder]
                                      # the analysis only (default: the newest run);
                                      # its settings: calibrate_power_analysis.json

    source -> prism -> DMD (one line) -> prism (recombine) -> spectrometer  (pass 1)
                                                           -> power meter   (pass 2)

The newest DMD calibration (calibrate_wavelength.py, or calibration_file)
turns the scan's wavelengths into line positions. Both passes visit the same
line positions in the same order.

Pass 1, spectrometer:
  * the DMD passes everything and you choose the exposure (the brightest any
    line can be, so no line clips), then the number of frames per step;
  * at every step: the line, frames spectra.
Then you replace the spectrometer with the power meter (and zero the meter
with the beam blocked, if zero_pm).
Pass 2, power meter:
  * at every step, with the meter set to the line's calibrated wavelength: the
    DMD blocks everything (the background: DMD scatter + room light), then the
    line; pm_readings readings each. The background is taken at every step
    because the meter's reading of the same scatter changes with the
    wavelength it is set to.

Reference points, before the first step, every reference_every steps and
after the last, in both passes: the DMD blocks everything, then passes
everything. Blocking gives the spectrometer's background (interpolated in time
between reference points); passing everything is a monitor of the source, so
the analysis can correct for its drift during a pass.

Everything is saved as soon as a pass is done, in
<data_dir>/calibrations/<date>_<time>_power/, beside the wavelength
calibrations. The analysis (lib/analyze_power.py) follows by itself: it compares
the power with the area and the peak of the line and saves the conversion, which
dmd_measure.py then finds by itself.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))   # the shared code

from power_common import (HARDWARE_JSON, dc, interp_rows, make_rig, runs_root,
                          write_csv)
from power_conversion import RUN_SUFFIX


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    dc.hardware_args(ap)
    g = ap.add_argument_group("scan")
    g.add_argument("--calibration-file", default=None, dest="calibration_file",
                   help="dmd_calibration.csv (or its folder); null = the newest in "
                        "<data_dir>/calibrations/")
    g.add_argument("--line-width-rows", type=int, default=20, dest="line_width_rows")
    g.add_argument("--exposure-ms", type=dc.float_or_none, default=None, dest="exposure_ms",
                   help="offered at the exposure prompt")
    g.add_argument("--frames", type=int, default=5,
                   help="spectra per step (offered at the prompt)")
    g.add_argument("--scan-start-nm", type=dc.float_or_none, default=None,
                   dest="scan_start_nm", help="offered at the prompt; null = the calibrated range")
    g.add_argument("--scan-stop-nm", type=dc.float_or_none, default=None, dest="scan_stop_nm")
    g.add_argument("--scan-step-nm", type=float, default=5.0, dest="scan_step_nm")
    g.add_argument("--reference-every", type=int, default=10, dest="reference_every",
                   help="a reference point (DMD blocks all, then passes all) every this "
                        "many steps, and before and after the scan; 0 = before and after only")
    g = ap.add_argument_group("power meter")
    g.add_argument("--pm-serial", default=None, dest="pm_serial",
                   help="power meter serial; null = the first found")
    g.add_argument("--pm-average-count", type=int, default=100, dest="pm_average_count",
                   help="samples the meter averages per reading")
    g.add_argument("--pm-readings", type=int, default=5, dest="pm_readings",
                   help="readings per line and per background")
    g.add_argument("--pm-discard", type=int, default=1, dest="pm_discard",
                   help="readings thrown away after every pattern change (range switch, "
                        "sensor settling)")
    g.add_argument("--pm-settle-s", type=float, default=0.2, dest="pm_settle_s",
                   help="extra wait after a pattern change before the meter is read "
                        "(thermal sensors need seconds)")
    g.add_argument("--pm-range-w", type=dc.float_or_none, default=None, dest="pm_range_w",
                   help="fixed range (W); null = auto range")
    g.add_argument("--zero-pm", type=dc.str2bool, default=True, dest="zero_pm",
                   help="zero the meter with the beam blocked before pass 2")
    g.add_argument("--notes", default="")
    return ap


# --------------------------------------------------------------------------- #
# the passes
# --------------------------------------------------------------------------- #


def progress(k, n, text):
    done = int(30 * k / n)
    print(f"\r  [{'#' * done}{'.' * (30 - done)}] {k}/{n}  {text}", end="", flush=True)
    if k == n:
        print()


def reference_steps(n_steps, every):
    """Steps before which a reference point is taken (the last one also after)."""
    every = every if every and every > 0 else n_steps
    return set(range(0, n_steps, every))


def choose_exposure(r, a, view):
    """The DMD passes everything; you type an exposure and see how full the
    brightest pixel gets. Every line is at most this bright at any pixel."""
    r.show_all(True)
    print("\nEXPOSURE: the DMD passes the whole spectrum now -- the brightest any line "
          "can be at any pixel,\n  so no line clips at an exposure that doesn't clip "
          "here. Aim for 50-70 %.")
    ms = dc.ask_exposure(a.exposure_ms)
    while True:
        r.set_exposure(ms)
        txt, clip = dc.fill_report(r.snap(), a, view)
        print(f"  {r.exposure_ms:g} ms x {r.hw_average}: {txt}")
        new = input("  Enter = keep this exposure, or type another (ms): ").strip()
        if new:
            try:
                ms = float(new)
                if not 0.01 <= ms <= 30000:
                    raise ValueError
            except ValueError:
                ms = dc.ask_exposure()
            continue
        if clip and input("  it CLIPS: lines may clip too. Keep it anyway? [y/N]: "
                          ).strip().lower() != "y":
            ms = dc.ask_exposure()
            continue
        return


def spectrometer_pass(r, a, cal, offsets, n):
    K = len(offsets)
    refs = reference_steps(K, a.reference_every)
    ref = {"t_bg": [], "bg": [], "t_all": [], "all": []}

    def reference():
        ref["t_bg"].append(r.now())
        ref["bg"].append(r.background_stack())          # DMD blocks all (or the shutter)
        r.show_all(True)
        ref["t_all"].append(r.now())
        ref["all"].append(r.frames(a.background_frames))

    frames, t = [], np.empty(K)
    for k, off in enumerate(offsets):
        if k in refs:
            reference()
        r.show_lines([off], a.line_width_rows)
        t[k] = r.now()
        frames.append(r.frames(n))
        progress(k + 1, K, f"{cal.wl_at(off):6.1f} nm")
    reference()
    return {"frames": np.array(frames), "t": t,
            **{k: np.array(v) for k, v in ref.items()}}


def pm_read(r, a):
    """After a pattern change: wait, throw pm_discard readings away, read."""
    r.sleep(a.pm_settle_s)
    if a.pm_discard > 0:
        r.read_power_w(a.pm_discard)
    return r.now(), r.read_power_w(a.pm_readings)


def pm_pass(r, a, cal, offsets, pm_wl, wl_ref):
    K = len(offsets)
    refs = reference_steps(K, a.reference_every)
    ref = {"t_bg": [], "bg": [], "t_all": [], "all": []}

    def reference():
        r.pm_wavelength(wl_ref)
        r.show_all(False)
        t_b, b = pm_read(r, a)
        r.show_all(True)
        t_a, al = pm_read(r, a)
        for key, v in (("t_bg", t_b), ("bg", b), ("t_all", t_a), ("all", al)):
            ref[key].append(v)

    line, bg = [], []
    t_line, t_bg = np.empty(K), np.empty(K)
    for k, off in enumerate(offsets):
        if k in refs:
            reference()
        r.pm_wavelength(pm_wl[k])
        r.show_all(False)
        t_bg[k], b = pm_read(r, a)
        r.show_lines([off], a.line_width_rows)
        t_line[k], v = pm_read(r, a)
        line.append(v)
        bg.append(b)
        progress(k + 1, K, f"{cal.wl_at(off):6.1f} nm  {1e6 * (v.mean() - b.mean()):9.4g} uW")
    reference()
    return {"line": np.array(line), "bg": np.array(bg), "t_line": t_line, "t_bg": t_bg,
            **{f"ref_{k}": np.array(v) for k, v in ref.items()}}


# --------------------------------------------------------------------------- #
# saving
# --------------------------------------------------------------------------- #


def save_meta(folder, meta):
    (folder / meta["files"]["meta"]).write_text(json.dumps(meta, indent=2, default=str))


def save_spectrometer(folder, st, r, a, cal, spec, steps):
    files = {"meta": f"{st}_meta.json", "steps": f"{st}_steps.csv",
             "spectra": f"{st}_spectra.csv", "spectrometer": f"{st}_spectrometer.npz",
             "power_meter": f"{st}_power_meter.npz"}
    np.savez_compressed(folder / files["spectrometer"], wavelength_nm=r.wl,
                        frames=spec["frames"].astype(np.float32), t=spec["t"],
                        ref_t_bg=spec["t_bg"], ref_bg=spec["bg"].astype(np.float32),
                        ref_t_all=spec["t_all"], ref_all=spec["all"].astype(np.float32))
    # quick look: frame mean - background (interpolated in time), one column per step
    bg = interp_rows(spec["t"], spec["t_bg"], spec["bg"].mean(axis=1))[0]
    cols = {"wavelength_nm": r.wl}
    cols.update({f"step{k:03d}_{c:.2f}nm": spec["frames"][k].mean(axis=0) - bg[k]
                 for k, c in enumerate(steps["cal_nm"])})
    write_csv(folder / files["spectra"], cols)
    write_csv(folder / files["steps"], steps)
    return files


def pm_columns(steps, pm):
    p = pm["line"].mean(axis=1) - pm["bg"].mean(axis=1)
    steps.update(t_pm_bg_s=pm["t_bg"], t_pm_line_s=pm["t_line"],
                 pm_line_w=pm["line"].mean(axis=1), pm_background_w=pm["bg"].mean(axis=1),
                 power_w=p,
                 power_w_std=np.sqrt(pm["line"].var(axis=1, ddof=1) + pm["bg"].var(axis=1, ddof=1))
                 if pm["line"].shape[1] > 1 else np.full(p.shape, np.nan))
    return p


# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--analyze" in argv:                   # no measurement: the analysis only
        import analyze_power
        argv.remove("--analyze")
        return analyze_power.main(argv)
    a = dc.parse_config(build_parser(), argv, dc.SETTINGS / "calibrate_power.json", HARDWARE_JSON)
    cal = dc.Calibration(dc.find_calibration(a, a.calibration_file))
    cal.check(a)
    root = runs_root(a)
    print(f"\ncalibration: {cal.describe()}")
    print(f"data       : {root}")

    start = dc.ask_float("\nScan start (nm)", a.scan_start_nm if a.scan_start_nm is not None
                         else round(cal.lo + 0.05, 1), cal.lo, cal.hi)
    stop = dc.ask_float("  stop (nm)", a.scan_stop_nm if a.scan_stop_nm is not None
                        else round(cal.hi - 0.05, 1), cal.lo, cal.hi)
    step = dc.ask_float("  step (nm)", a.scan_step_nm, 0.001)
    n_t = int(np.floor(abs(stop - start) / step + 1e-9))
    targets = start + (1 if stop >= start else -1) * step * np.arange(n_t + 1)
    offsets = list(dict.fromkeys(cal.offset_for(w) for w in targets))
    cal_nm = np.array([cal.wl_at(o) for o in offsets])
    K = len(offsets)
    print(f"  {K} steps, {cal_nm[0]:.1f} to {cal_nm[-1]:.1f} nm, line {a.line_width_rows} rows")
    steps = {"step": np.arange(K), "offset_rows": offsets, "cal_nm": cal_nm,
             "line_band_nm": [a.line_width_rows * cal.nm_per_row(c) for c in cal_nm]}

    with make_rig(a) as r:
        r.set_exposure(a.exposure_ms or 10.0)
        r.show_all(True)
        r.snap()                                           # the wavelength axis
        view = (r.wl >= cal.lo - 20) & (r.wl <= cal.hi + 20)
        lo_pm, hi_pm = r.pm_wavelength_range()
        pm_wl = np.clip(cal_nm, lo_pm, hi_pm)
        if (pm_wl != cal_nm).any():
            print(f"  WARNING: the power meter's sensor covers {lo_pm:g}-{hi_pm:g} nm; "
                  f"{int((pm_wl != cal_nm).sum())} steps are read with its correction "
                  f"at the edge")
        wl_ref = float(np.median(pm_wl))

        # ---- pass 1: spectrometer --------------------------------------------- #
        input("\nPASS 1 -- put the SPECTROMETER in the beam, then press Enter...")
        choose_exposure(r, a, view)
        n = dc.ask_int("  frames per step (separate spectra: mean and spread)", a.frames,
                       1, 100000)
        nref = len(reference_steps(K, a.reference_every)) + 1
        est_spec = (K * (a.dmd_settle_s + n * (r.exposure_ms * r.hw_average / 1e3 + 0.05))
                    + nref * 2 * (a.dmd_settle_s + a.background_frames
                                  * (r.exposure_ms * r.hw_average / 1e3 + 0.05)))
        t_read = (a.pm_discard + a.pm_readings) * (a.pm_average_count * 1e-3 + 0.01)
        est_pm = (K + nref) * 2 * (a.dmd_settle_s + a.pm_settle_s + t_read)
        print(f"  about {est_spec / 60:.1f} min for the spectrometer pass, "
              f"{est_pm / 60:.1f} min for the power meter pass")

        st = dc.stamp()
        folder = dc.new_folder(root, st + RUN_SUFFIX)
        print("\nspectrometer pass:")
        spec = spectrometer_pass(r, a, cal, offsets, n)
        steps["t_spec_s"] = spec["t"]
        clip = np.array([dc.clipped(f[:, view], a.full_scale_counts).any()
                         for f in spec["frames"]])
        steps["clipped"] = clip.astype(int)
        steps["pm_wavelength_nm"] = pm_wl
        files = save_spectrometer(folder, st, r, a, cal, spec, steps)
        meta = {"kind": "dmd_power_characterization", "stamp": st,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "calibration_file": str(cal.path), "line_width_rows": a.line_width_rows,
                "exposure_ms": r.exposure_ms, "hw_average": r.hw_average, "frames": n,
                "background": a.background, "background_frames": a.background_frames,
                "reference_every": a.reference_every, "pm_reference_nm": wl_ref,
                "view_nm": [cal.lo - 20, cal.hi + 20], "passes_done": ["spectrometer"],
                "files": files, "hardware": r.describe(), "settings": vars(a),
                "notes": a.notes}
        save_meta(folder, meta)
        top = 100 * float(spec["frames"][..., view].max()) / a.full_scale_counts
        print(f"  brightest pixel {top:.0f}% of full scale"
              + (f" -- WARNING: {int(clip.sum())} steps CLIPPED (the analysis leaves them out)"
                 if clip.any() else ""))
        print(f"  saved: {folder}")

        # ---- pass 2: power meter --------------------------------------------- #
        input("\nPASS 2 -- replace the SPECTROMETER with the POWER METER: the sensor where "
              "the spectrometer's\n  input was, the whole beam on it. Leave the source, "
              "prisms and DMD alone. Then press Enter...")
        if a.zero_pm:
            input("  Block the beam at the power meter (light-tight), then press Enter "
                  "to zero it...")
            r.zero_pm()
            input("  zeroed. Unblock the beam, then press Enter...")
        r.pm_wavelength(wl_ref)
        r.show_all(False)
        blocked = pm_read(r, a)[1].mean()
        r.show_all(True)
        passing = pm_read(r, a)[1].mean()
        print(f"  at {wl_ref:.1f} nm: DMD blocking everything {1e6 * blocked:.4g} uW "
              f"(scatter + room light), passing everything {1e6 * passing:.4g} uW")
        if passing <= blocked:
            input("  WARNING: passing everything gives no more power than blocking it -- is "
                  "the power meter in the beam?\n  Press Enter to go on anyway (Ctrl-C "
                  "stops; pass 1 is saved)...")
        print("\npower meter pass:")
        pm = pm_pass(r, a, cal, offsets, pm_wl, wl_ref)
        meta["hardware"] = r.describe()

    p = pm_columns(steps, pm)
    np.savez_compressed(folder / files["power_meter"], pm_wavelength_nm=pm_wl,
                        pm_reference_nm=wl_ref, **pm)
    write_csv(folder / files["steps"], steps)
    meta["passes_done"].append("power_meter")
    save_meta(folder, meta)
    print(f"  line power {1e6 * np.nanmin(p):.4g} to {1e6 * np.nanmax(p):.4g} uW")
    print(f"saved: {folder}")

    print(f"\nanalysis (again later: python calibrate_power.py --analyze \"{folder}\")")
    import analyze_power
    analyze_power.main([str(folder)] + (["--simulate"] if a.simulate else []))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n  stopped (whatever pass was finished is saved)")
        sys.exit(1)
