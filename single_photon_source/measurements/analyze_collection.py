#!/usr/bin/env python3
"""
analyze_collection.py
=====================
Analysis for collection_efficiency.py: net SPD clicks per laser pulse for every
run, the objective path's throughput against the fiber-direct reference, and
the photons per pulse the CS235MU camera sees.

    python analyze_collection.py                         # newest collection_* session
    python analyze_collection.py <session folder>
    python analyze_collection.py <session folder> --gate-after 150   # re-gate from the raw tags

collection_efficiency.py runs it at the end of a session. It needs only numpy
and matplotlib (no Time Tagger, no camera), so it also runs on the Mac.

Configurations
    A   source -> fiber -> SPD                          (the reference)
    B   source -> objective -> fiber tip at the image plane -> SPD
    C   source -> objective -> camera at the image plane

Symbols
    N_sync          laser sync pulses counted on ch5 during a run
    N_gate          ch1 clicks whose delay after the latest sync falls in the gate
    N_bg            ch1 clicks in the background window of the same run, far from
                    the peak: dark counts and room light
    w_gate, w_bg    widths of the two windows
    p               net clicks per pulse, (N_gate - N_bg w_gate / w_bg) / N_sync,
                    minus the same number from the source-blocked run at that rate
                    (scattered pump and fluorescence, which land inside the gate)
    B/A             p in B over p in A, A interpolated in time between the
                    reference runs either side of the B run
    K               camera conversion gain, electrons per ADU at the gain used
    QE              quantum efficiency (camera at 530 nm: CAMERA_QE below)

Results go to <session>/analysis/: summary.txt, results.csv and the plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

# -------------------- settings --------------------
CAMERA_QE = 0.752        # CS235MU at 530 nm, read off the QE curve in the Thorlabs
                         # manual ITN002518-D02, section 9.2 (peak 78 % at 500 nm)
CAMERA_E_PER_ADU = None  # electrons per ADU at the gain used. None = take the
                         # photon-transfer result measured in the session, if any
SPD_QE = None            # the SPD's detection efficiency at 530 nm, from its
                         # datasheet, e.g. 0.6. None = the SPD numbers stay in
                         # clicks and the camera-vs-SPD ratios are skipped
ROI_RADIUS_PX = None     # radius of the circle summed on the camera. None = the
                         # radius that holds 95 % of the spot's signal
ROI_MAX_RADIUS_PX = 150  # largest radius the automatic choice considers
SAME_RATE_TOL = 0.005    # set rates within 0.5 % of each other count as the same
OUT_ROOT = Path.home() / "Desktop" / "single_photon_source"
# --------------------------------------------------

PS_PER_NS = 1000
NAN = float("nan")
MAX_PEAK_SEARCH_NS = 2_000_000   # the delay peak is looked for in the first 2 ms


# ====================================================================== #
# SPD runs: delays, gate, background window, clicks per pulse
# ====================================================================== #
def delays_after_sync(sync_ps, click_ps):
    """Delay (ps) of every click after the latest sync before it.

    Clicks before the first sync have no reference and are dropped. The second
    array gives the index (into click_ps) of each delay.
    """
    sync_ps = np.asarray(sync_ps, dtype=np.int64)
    click_ps = np.asarray(click_ps, dtype=np.int64)
    if len(sync_ps) == 0 or len(click_ps) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    idx = np.searchsorted(sync_ps, click_ps, side="right") - 1
    keep = np.flatnonzero(idx >= 0)
    return click_ps[keep] - sync_ps[idx[keep]], keep


def period_ps(sync_ps):
    """Median spacing of the sync pulses (ps), or None with fewer than two."""
    if len(sync_ps) < 2:
        return None
    return float(np.median(np.diff(np.asarray(sync_ps, dtype=np.int64))))


def rate_from_syncs(sync_ps):
    """Mean sync rate (Hz) between the first and the last sync of a run."""
    if len(sync_ps) < 2:
        return 0.0
    return (len(sync_ps) - 1) / ((int(sync_ps[-1]) - int(sync_ps[0])) * 1e-12)


def histogram_ns(delays_ps, length_ns):
    """Clicks per 1 ns bin of delay, for bins 0 .. length_ns - 1."""
    d = np.asarray(delays_ps, dtype=np.int64) // PS_PER_NS
    d = d[(d >= 0) & (d < length_ns)]
    return np.bincount(d, minlength=int(length_ns))


def peak_from_histogram(hist, smooth_ns=10):
    """Delay (ps) of the histogram's peak after a smooth_ns-wide box average."""
    hist = np.asarray(hist)
    if hist.sum() == 0:
        return None
    k = max(1, int(smooth_ns))
    smooth = np.convolve(hist, np.ones(k) / k, mode="same")
    return (int(np.argmax(smooth)) + 0.5) * PS_PER_NS


def windows(peak_ps, period, gating):
    """Gate around the peak and a background window far from it, in ps.

    gating holds gate_before_ns, gate_after_ns, bg_guard_ns and bg_width_ns.
    The background window starts bg_guard_ns after the gate (past the SPD's
    afterpulsing) and stays inside one laser period. When there is no room
    for 1 us there, it goes before the peak instead; it is None when neither
    side fits.
    """
    before = gating["gate_before_ns"] * PS_PER_NS
    after = gating["gate_after_ns"] * PS_PER_NS
    guard = gating["bg_guard_ns"] * PS_PER_NS
    width = gating["bg_width_ns"] * PS_PER_NS
    lo, hi = max(0.0, peak_ps - before), peak_ps + after
    limit = period - before if period else hi + guard + width
    later = (hi + guard, min(hi + guard + width, limit))
    earlier = (max(0.0, lo - guard - width), lo - guard)
    bg = None
    for cand in (later, earlier):
        if cand[1] - cand[0] >= 1e6:        # at least 1 us of background
            bg = (float(cand[0]), float(cand[1]))
            break
    return (float(lo), float(hi)), bg


def _count(delays, lo, hi):
    return int(np.count_nonzero((delays >= lo) & (delays < hi)))


def spd_stats(sync_ps, click_ps, gating, chunk_syncs=None, chunk_clicks=None,
              peak_ps=None, duration_s=None):
    """Everything the analysis needs from one SPD run, as a dict.

    peak_ps fixes the gate (source-blocked runs reuse the gate of the signal
    run at the same rate); without it the peak is found in this run's own
    delay histogram. chunk_syncs / chunk_clicks are the tag counts of each ~1 s
    chunk, used for the chunk-to-chunk scatter of p.
    """
    sync_ps = np.asarray(sync_ps, dtype=np.int64)
    click_ps = np.asarray(click_ps, dtype=np.int64)
    out = {"n_sync": int(len(sync_ps)), "n_clicks": int(len(click_ps)),
           "f_meas_hz": rate_from_syncs(sync_ps)}
    if duration_s:
        out["click_rate_hz"] = len(click_ps) / duration_s
    per = period_ps(sync_ps)
    if per is None:                         # laser off: a click rate only
        return out

    delays, idx = delays_after_sync(sync_ps, click_ps)
    if peak_ps is None:
        hist = histogram_ns(delays, int(min(per // PS_PER_NS, MAX_PEAK_SEARCH_NS)) + 1)
        peak_ps = peak_from_histogram(hist, gating.get("smooth_ns", 10))
        if peak_ps is None:
            return out
    (glo, ghi), bg = windows(peak_ps, per, gating)
    n_sync = len(sync_ps)
    n_gate = _count(delays, glo, ghi)
    n_bg, w_bg = (_count(delays, *bg), bg[1] - bg[0]) if bg else (0, 0.0)
    scale = (ghi - glo) / w_bg if w_bg else 0.0
    net = n_gate - scale * n_bg
    var = n_gate + scale * scale * n_bg
    p = net / n_sync
    err_poisson = math.sqrt(var) / n_sync

    # Does the gate hold the whole peak? Compare with a gate three times wider.
    wlo = max(0.0, peak_ps - 3 * gating["gate_before_ns"] * PS_PER_NS)
    whi = peak_ps + 3 * gating["gate_after_ns"] * PS_PER_NS
    if bg and bg[0] > peak_ps:
        whi = min(whi, bg[0])
    if bg and bg[1] <= peak_ps:
        wlo = max(wlo, bg[1])
    net_wide = _count(delays, wlo, whi) - ((whi - wlo) / w_bg * n_bg if w_bg else 0.0)
    significance = net / math.sqrt(var) if var > 0 else 0.0
    capture = net / net_wide if net_wide > 0 and significance > 5 else NAN

    # Chunk-to-chunk scatter, which also catches pulse-energy fluctuations.
    err_scatter = NAN
    if chunk_syncs is not None and chunk_clicks is not None and len(chunk_syncs) >= 4:
        cs = np.asarray(chunk_syncs)
        edges = np.concatenate([[0], np.cumsum(chunk_clicks)])
        chunk_of = np.searchsorted(edges, idx, side="right") - 1
        k = len(cs)
        in_gate = (delays >= glo) & (delays < ghi)
        ng = np.bincount(chunk_of[in_gate], minlength=k)[:k]
        nb = (np.bincount(chunk_of[(delays >= bg[0]) & (delays < bg[1])], minlength=k)[:k]
              if bg else np.zeros(k))
        good = cs > 0.5 * np.median(cs)
        if good.sum() >= 4:
            pi = (ng[good] - scale * nb[good]) / cs[good]
            err_scatter = float(pi.std(ddof=1) / math.sqrt(good.sum()))

    err = err_poisson if not np.isfinite(err_scatter) else max(err_poisson, err_scatter)
    out.update(period_ps=per, peak_ps=float(peak_ps), gate_lo_ps=glo, gate_hi_ps=ghi,
               bg_lo_ps=bg[0] if bg else NAN, bg_hi_ps=bg[1] if bg else NAN,
               n_gate=n_gate, n_bg=n_bg, bg_scale=scale, p=p, p_err=err,
               p_err_poisson=err_poisson, p_err_scatter=err_scatter,
               significance=significance, capture=capture)
    return out


# ====================================================================== #
# Camera: spot, ROI, photon transfer
# ====================================================================== #
def box_blur(img, k):
    """k x k box average of a 2-D array (k odd), same shape as the input."""
    pad = k // 2
    a = np.pad(np.asarray(img, dtype=np.float64), pad, mode="edge")
    c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def median3(img):
    """3 x 3 median filter: removes isolated hot pixels before taking a maximum."""
    a = np.pad(np.asarray(img), 1, mode="edge")
    h, w = np.asarray(img).shape
    stack = np.stack([a[i:i + h, j:j + w] for i in range(3) for j in range(3)])
    return np.partition(stack, 4, axis=0)[4]


def spot_center(diff):
    """Row, column of the spot in a background-subtracted image."""
    blur = box_blur(diff, 9)
    r, c = np.unravel_index(int(np.argmax(blur)), blur.shape)
    rr, cc = np.indices(diff.shape)
    near = (rr - r) ** 2 + (cc - c) ** 2 <= 15 ** 2
    w = np.clip(diff, 0, None) * near
    if w.sum() > 0:
        return float((rr * w).sum() / w.sum()), float((cc * w).sum() / w.sum())
    return float(r), float(c)


def encircled(diff, center, r_max):
    """Summed signal inside radius r for r = 0 .. r_max (pixels)."""
    rr, cc = np.indices(diff.shape)
    dist = np.hypot(rr - center[0], cc - center[1]).ravel()
    order = np.argsort(dist)
    cum = np.cumsum(diff.ravel()[order])
    pos = np.searchsorted(dist[order], np.arange(r_max + 1), side="right")
    return np.where(pos > 0, cum[np.maximum(pos - 1, 0)], 0.0)


def choose_radius(diff, center, r_lim):
    """ROI radius that holds the whole spot, or None when there is no spot.

    The radial profile of the 5 x 5-blurred image is followed out to where it
    drops below 1 % of its peak or below 3x its noise (measured in the outer
    annulus); the ROI is 1.5x that radius plus 2 px, so the wings stay inside.
    """
    blur = box_blur(diff, 5)
    rr, cc = np.indices(diff.shape)
    dist = np.hypot(rr - center[0], cc - center[1])
    ring = np.minimum(dist.astype(int), r_lim + 1)
    counts = np.bincount(ring.ravel(), minlength=r_lim + 2)
    profile = np.bincount(ring.ravel(), weights=blur.ravel(), minlength=r_lim + 2) \
        / np.maximum(counts, 1)
    outer = diff[(dist >= 0.7 * r_lim) & (dist <= r_lim)]
    sigma = 1.4826 * float(np.median(np.abs(outer - np.median(outer)))) if outer.size else 0.0
    peak = float(profile[:3].max())
    threshold = max(0.01 * peak, 3 * sigma / 5)
    if peak <= threshold:
        return None
    below = np.flatnonzero(profile[1:r_lim + 1] < threshold)
    edge = int(below[0]) + 1 if below.size else r_lim
    return int(min(r_lim, math.ceil(1.5 * edge + 2)))


def photon_transfer(exposures_us, crops1, crops2, offset, full_scale):
    """Conversion gain K (electrons per ADU) from pairs of evenly lit frames.

    For every exposure the temporal noise is taken from the difference of the
    two frames, which cancels the fixed pattern; the second frame is scaled by
    the ratio of the two means first, so a slow drift of the light cancels too.
    Shot noise gives variance = mean / K + const, so K = 1 / slope.
    Returns (K, read-noise-ish intercept, table of points, mask of fitted points).
    """
    rows = []
    for t, a, b in zip(exposures_us, crops1, crops2):
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        sat = (a >= full_scale) | (b >= full_scale)    # hot pixels saturate too
        ok = ~sat
        if not ok.any():
            rows.append((float(t), float(a.mean()), NAN, True))
            continue
        ma, mb = a[ok].mean(), b[ok].mean()
        g = (ma - offset) / (mb - offset) if mb - offset > 0 else 1.0
        var = np.var((a - g * b)[ok]) / (1.0 + g * g)
        saturated = sat.mean() > 1e-3
        rows.append((float(t), 0.5 * (ma + mb), float(var), bool(saturated)))
    rows = np.array(rows, dtype=float)
    if len(rows) < 3:
        return None, None, rows, np.zeros(len(rows), bool)
    signal = rows[:, 1] - offset
    use = (rows[:, 3] == 0) & (signal > 0.03 * (full_scale - offset)) \
        & (signal < 0.75 * (full_scale - offset))
    if use.sum() < 3:
        return None, None, rows, use
    slope, intercept = np.polyfit(rows[use, 1], rows[use, 2], 1)
    if slope <= 0:
        return None, None, rows, use
    return float(1.0 / slope), float(intercept), rows, use


# ====================================================================== #
# Session files
# ====================================================================== #
def read_csv(path):
    """Rows of a CSV as dicts ([] when the file does not exist)."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value, default=NAN):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def same_rate(f1, f2):
    f1, f2 = num(f1), num(f2)
    return bool(np.isfinite(f1) and np.isfinite(f2) and f1 > 0
                and abs(f1 - f2) <= SAME_RATE_TOL * f1)


def fmt_rate(f):
    if not np.isfinite(f):
        return "-"
    if f >= 1e6:
        return f"{f / 1e6:g} MHz"
    if f >= 1e3:
        return f"{f / 1e3:g} kHz"
    return f"{f:g} Hz"


def newest_session(root=OUT_ROOT):
    sessions = sorted(Path(root).glob("collection_*"))
    if not sessions:
        raise SystemExit(f"No collection_* folder in {root}. Pass the session folder.")
    return sessions[-1]


# ====================================================================== #
# The analysis
# ====================================================================== #
def _spd_runs(folder, gating):
    """Recompute every kept SPD run from its raw tags (CSV values as fallback)."""
    runs = []
    for row in read_csv(folder / "runs.csv"):
        if row.get("kept", "1") != "1" or row.get("kind") not in ("signal", "blocked", "off"):
            continue
        run = dict(row)
        run["t"] = num(row["elapsed_s"])
        run["f_set"] = num(row["f_set_hz"])
        run["duration"] = num(row["duration_s"])
        raw = folder / "raw" / row["raw_file"] if row.get("raw_file") else None
        run["_raw"] = None
        if raw is not None and raw.exists():
            with np.load(raw) as z:
                run["_raw"] = {key: z[key] for key in z.files}
        runs.append(run)

    def stats(run, peak_ps=None):
        if run["_raw"] is not None:
            z = run["_raw"]
            return spd_stats(z["sync_ps"], z["click_ps"], gating, z["chunk_syncs"],
                             z["chunk_clicks"], peak_ps=peak_ps, duration_s=run["duration"])
        # no raw file: use what the acquisition script saved
        saved = {key: num(run.get(key)) for key in
                 ("p", "p_err", "f_meas_hz", "n_sync", "n_clicks", "click_rate_hz",
                  "capture", "n_gate")}
        saved["peak_ps"] = num(run.get("peak_ns")) * PS_PER_NS
        return saved

    for run in runs:
        if run["kind"] == "signal":
            run.update(stats(run))
    signals = [r for r in runs if r["kind"] == "signal" and np.isfinite(num(r.get("peak_ps")))]
    for run in runs:
        if run["kind"] == "blocked":
            mates = [s for s in signals if s["config"] == run["config"]
                     and same_rate(s["f_set"], run["f_set"])]
            mates = mates or [s for s in signals if s["config"] == run["config"]]
            mates = mates or signals
            peak = None
            if mates:
                peak = min(mates, key=lambda s: abs(s["t"] - run["t"]))["peak_ps"]
            run.update(stats(run, peak_ps=peak))
        elif run["kind"] == "off":
            run.update(stats(run))
            if not np.isfinite(num(run.get("click_rate_hz"))) and run["duration"] > 0:
                run["click_rate_hz"] = num(run.get("n_clicks")) / run["duration"]
    return runs


def _weighted(values, errors):
    v, e = np.asarray(values, float), np.asarray(errors, float)
    ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
    if not ok.any():
        return NAN, NAN
    w = 1 / e[ok] ** 2
    return float((v[ok] * w).sum() / w.sum()), float(1 / math.sqrt(w.sum()))


def _net_signal(runs, notes):
    """Signal runs with the source-blocked background subtracted."""
    out = []
    for run in [r for r in runs if r["kind"] == "signal" and np.isfinite(num(r.get("p")))]:
        blocked = [b for b in runs if b["kind"] == "blocked" and b["config"] == run["config"]
                   and same_rate(b["f_set"], run["f_set"]) and np.isfinite(num(b.get("p")))]
        p_blk, e_blk = _weighted([b["p"] for b in blocked], [b["p_err"] for b in blocked])
        if not blocked:
            p_blk, e_blk = 0.0, 0.0
            notes.add(f"No source-blocked run for {run['config']} at {fmt_rate(run['f_set'])}: "
                      f"laser-correlated background not subtracted there.")
        run = dict(run)
        run["p_blocked"] = p_blk
        run["p_net"] = run["p"] - p_blk
        run["p_net_err"] = math.hypot(run["p_err"], e_blk)
        out.append(run)
    return out


def _reference(net, t, f):
    """p of configuration A at time t and rate f, interpolated between the
    reference runs either side. Returns (p, err, note)."""
    refs = sorted([r for r in net if r["config"] == "A" and same_rate(r["f_set"], f)],
                  key=lambda r: r["t"])
    if not refs:
        return NAN, NAN, "no reference at this rate"
    before = [r for r in refs if r["t"] <= t]
    after = [r for r in refs if r["t"] >= t]
    if before and after:
        b, a = before[-1], after[0]
        if a["t"] == b["t"]:
            return b["p_net"], b["p_net_err"], ""
        w = (t - b["t"]) / (a["t"] - b["t"])
        p = (1 - w) * b["p_net"] + w * a["p_net"]
        drift = abs(a["p_net"] - b["p_net"]) / 2
        err = math.sqrt(((1 - w) * b["p_net_err"]) ** 2 + (w * a["p_net_err"]) ** 2 + drift ** 2)
        return p, err, f"between {b['run']} and {a['run']}"
    r = before[-1] if before else after[0]
    return r["p_net"], r["p_net_err"], f"one-sided: {r['run']} only"


def _ratio(a, ea, b, eb):
    if not (np.isfinite(a) and np.isfinite(b)) or b == 0:
        return NAN, NAN
    q = a / b
    return q, abs(q) * math.hypot(ea / a if a else 0.0, eb / b)


def _camera(folder, session, notes):
    """Photons per pulse at the sensor for every rate with a signal set."""
    sets = [c for c in read_csv(folder / "camera.csv") if c.get("kept", "1") == "1"]
    if not sets:
        return [], None
    for c in sets:
        c["t"] = num(c["elapsed_s"])
        c["f_set"] = num(c["f_set_hz"])
        c["f_meas"] = num(c["f_meas_hz"])
        c["exposure_s"] = num(c["exposure_s"])
        c["gain_db"] = num(c["gain_db"])

    # conversion gain: setting, else the session's photon-transfer frames
    k_value, ptc = CAMERA_E_PER_ADU, None
    ptc_file = folder / "camera" / "ptc.npz"
    if ptc_file.exists():
        with np.load(ptc_file) as z:
            k_fit, intercept, rows, use = photon_transfer(
                z["exposures_us"], z["crops1"], z["crops2"],
                float(z["offset"]), float(z["full_scale"]))
            ptc = {"k": k_fit, "intercept": intercept, "rows": rows, "use": use,
                   "gain_db": float(z["gain_db"]), "offset": float(z["offset"])}
        if k_value is None and k_fit is not None:
            k_value = k_fit
    if k_value is None:
        notes.add("Camera electrons per ADU unknown (no photon-transfer data and "
                  "CAMERA_E_PER_ADU = None): camera results stay in ADU.")

    def stack(c):
        return np.load(folder / "camera" / c["stack_file"]).astype(np.float64)

    def same_settings(c, ref):
        return (abs(c["exposure_s"] - ref["exposure_s"]) <= 1e-6 * max(1.0, ref["exposure_s"])
                and abs(c["gain_db"] - ref["gain_db"]) < 0.05)

    results = []
    for sig in [c for c in sets if c["kind"] == "signal"]:
        blocked = [c for c in sets if c["kind"] == "blocked" and same_rate(c["f_set"], sig["f_set"])
                   and same_settings(c, sig)]
        darks = [c for c in sets if c["kind"] == "dark" and same_settings(c, sig)]
        backs = blocked or darks
        if not backs:
            notes.add(f"Camera signal set {sig['set']} has no blocked or dark set at the same "
                      f"exposure and gain: skipped.")
            continue
        if not blocked:
            notes.add(f"Camera at {fmt_rate(sig['f_set'])}: no source-blocked set, the dark set "
                      f"is subtracted instead (laser-correlated background stays in).")
        back = min(backs, key=lambda c: abs(c["t"] - sig["t"]))
        s_stack, b_stack = stack(sig), stack(back)
        b_mean = b_stack.mean(axis=0)
        diff = s_stack.mean(axis=0) - b_mean
        center = spot_center(diff)
        r_lim = int(min(ROI_MAX_RADIUS_PX, center[0], center[1],
                        diff.shape[0] - 1 - center[0], diff.shape[1] - 1 - center[1]))
        r_lim = max(r_lim, 5)
        enc = encircled(diff, center, r_lim)
        radius = ROI_RADIUS_PX or choose_radius(diff, center, r_lim)
        if radius is None:
            radius = min(20, r_lim)
            notes.add(f"Camera at {fmt_rate(sig['f_set'])}: no spot above the background; "
                      f"summed a {radius} px circle anyway.")
        # does a 1.5x larger circle find significantly more signal?
        r_big = min(int(1.5 * radius), r_lim)
        if r_big > radius and enc[radius] > 0:
            outer = diff[(np.hypot(*(np.indices(diff.shape) - np.array(center)[:, None, None]))
                          >= 0.7 * r_lim)]
            sigma = 1.4826 * float(np.median(np.abs(outer - np.median(outer)))) if outer.size else 0.0
            extra = enc[r_big] - enc[radius]
            n_ring = math.pi * (r_big ** 2 - radius ** 2)
            if extra > max(0.02 * enc[radius], 3 * sigma * math.sqrt(n_ring)):
                notes.add(f"Camera at {fmt_rate(sig['f_set'])}: a {r_big} px circle holds "
                          f"{100 * extra / enc[radius]:.0f} % more signal than the {radius} px ROI; "
                          f"set ROI_RADIUS_PX larger and rerun the analysis.")
        rr, cc = np.indices(diff.shape)
        mask = (rr - center[0]) ** 2 + (cc - center[1]) ** 2 <= radius ** 2
        sums_sig = (s_stack[:, mask] - b_mean[mask]).sum(axis=1)
        sums_back = (b_stack[:, mask] - b_mean[mask]).sum(axis=1)
        adu = float(sums_sig.mean())
        adu_err = math.sqrt(sums_sig.var(ddof=1) / len(sums_sig)
                            + sums_back.var(ddof=1) / len(sums_back))
        dark = min(darks, key=lambda c: abs(c["t"] - sig["t"])) if darks else back
        d_stack = stack(dark) if dark is not back else b_stack
        noise = float((d_stack[:, mask] - d_stack.mean(axis=0)[mask]).sum(axis=1).std(ddof=1))
        ppf = sig["f_meas"] * sig["exposure_s"]
        res = {"set": sig["set"], "f_set": sig["f_set"], "t": sig["t"], "pulses_per_frame": ppf,
               "exposure_s": sig["exposure_s"], "gain_db": sig["gain_db"],
               "center": center, "radius": radius, "enc": enc, "diff": diff,
               "adu_per_pulse": adu / ppf, "adu_per_pulse_err": adu_err / ppf,
               "frame_noise_adu": noise, "limit_adu_per_pulse": 3 * noise / ppf,
               "back_set": back["set"], "k": k_value}
        if k_value:
            res["photons_per_pulse"] = res["adu_per_pulse"] * k_value / CAMERA_QE
            res["photons_per_pulse_err"] = res["adu_per_pulse_err"] * k_value / CAMERA_QE
            res["limit_photons_per_pulse"] = res["limit_adu_per_pulse"] * k_value / CAMERA_QE
        results.append(res)
    return results, ptc


def analyze(folder, gate_before_ns=None, gate_after_ns=None, show=False):
    """Run the whole analysis on one session folder; returns the summary text."""
    folder = Path(folder)
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    gating = dict(session["gating"])
    if gate_before_ns is not None:
        gating["gate_before_ns"] = gate_before_ns
    if gate_after_ns is not None:
        gating["gate_after_ns"] = gate_after_ns
    out_dir = folder / "analysis"
    out_dir.mkdir(exist_ok=True)
    notes = set()

    runs = _spd_runs(folder, gating)
    net = _net_signal(runs, notes)
    offs = {}
    for run in [r for r in runs if r["kind"] == "off"]:
        offs.setdefault(run["config"], []).append(num(run.get("click_rate_hz")))

    lines = [f"Session {folder.name}",
             f"gate {gating['gate_before_ns']:g} ns before to {gating['gate_after_ns']:g} ns "
             f"after the peak; background window from {gating['bg_guard_ns']:g} ns past the gate, "
             f"up to {gating['bg_width_ns'] / 1000:g} us wide", ""]
    results = []

    # --- clicks per pulse --------------------------------------------------
    lines.append("Net clicks per pulse (gated, minus in-run background and source-blocked run)")
    lines.append(f"{'run':>5} {'cfg':>3} {'rate':>9} {'measured':>11} {'p':>11} {'+-':>9} "
                 f"{'blocked p':>10} {'in gate':>8} {'capture':>8}")
    for r in sorted(net, key=lambda r: r["t"]):
        n_gate = num(r.get("n_gate"))
        n_gate = f"{int(n_gate):>8d}" if np.isfinite(n_gate) else f"{'-':>8}"
        lines.append(f"{r['run']:>5} {r['config']:>3} {fmt_rate(r['f_set']):>9} "
                     f"{r['f_meas_hz']:>9.1f}Hz {r['p_net']:>11.4e} {r['p_net_err']:>9.2e} "
                     f"{r['p_blocked']:>10.2e} {n_gate} {num(r.get('capture')):>8.3f}")
        results.append({"quantity": "clicks_per_pulse", "config": r["config"], "run": r["run"],
                        "rate_hz": r["f_set"], "value": r["p_net"], "error": r["p_net_err"],
                        "note": f"blocked {r['p_blocked']:.3e}"})
        if np.isfinite(num(r.get("f_meas_hz"))) and r["f_set"] > 0 \
                and abs(r["f_meas_hz"] / r["f_set"] - 1) > 0.01:
            notes.add(f"{r['run']}: measured sync rate {r['f_meas_hz']:.1f} Hz is off the set "
                      f"{fmt_rate(r['f_set'])} by more than 1 %.")
        if num(r.get("p"), 0) > 0.1:
            notes.add(f"{r['run']}: {r['p']:.3f} clicks per pulse, above 0.1 - the SPD "
                      f"undercounts there (one click per pulse at most).")
        if np.isfinite(num(r.get("capture"))) and r["capture"] < 0.95:
            notes.add(f"{r['run']}: the gate holds only {100 * r['capture']:.0f} % of the peak; "
                      f"rerun with a wider --gate-before/--gate-after.")
    for cfg, rates in sorted(offs.items()):
        lines.append(f"laser off, {cfg}: {np.nanmean(rates):.1f} clicks/s (dark counts + room light)")
    lines.append("")

    # --- B / A --------------------------------------------------------------
    ratio_rows = []
    lines.append("Throughput of the objective path, B / A")
    for b in sorted([r for r in net if r["config"] == "B"], key=lambda r: r["t"]):
        pa, ea, how = _reference(net, b["t"], b["f_set"])
        q, eq = _ratio(b["p_net"], b["p_net_err"], pa, ea)
        ratio_rows.append(("B/A", b["f_set"], q, eq))
        lines.append(f"  {fmt_rate(b['f_set']):>9}  B/A = {q:.4f} +- {eq:.4f}   "
                     f"photons lost {100 * (1 - q):.1f} %   ({b['run']}, reference {how})")
        results.append({"quantity": "B/A", "config": "B", "run": b["run"], "rate_hz": b["f_set"],
                        "value": q, "error": eq, "note": f"reference {how}"})
    lines.append("")

    # --- camera -------------------------------------------------------------
    cams, ptc = _camera(folder, session, notes)
    if ptc is not None:
        if ptc["k"]:
            lines.append(f"Photon transfer at {ptc['gain_db']:.1f} dB: K = {ptc['k']:.4f} "
                         f"electrons per ADU ({1 / ptc['k']:.2f} ADU per electron)")
        else:
            lines.append("Photon transfer: no usable fit (see ptc.png)")
    if cams:
        cam_info = session.get("camera", {})
        lines.append(f"Camera {cam_info.get('model', '')} (QE {CAMERA_QE:.3f} at 530 nm)")
        for c in cams:
            head = (f"  {fmt_rate(c['f_set']):>9}  {c['pulses_per_frame']:.0f} pulses/frame, "
                    f"ROI r = {c['radius']} px: {c['adu_per_pulse']:.3g} +- "
                    f"{c['adu_per_pulse_err']:.2g} ADU/pulse")
            if c.get("photons_per_pulse") is not None:
                head += (f" = {c['photons_per_pulse']:.4g} +- {c['photons_per_pulse_err']:.2g} "
                         f"photons/pulse at the sensor; detection limit (3 sigma, one frame) "
                         f"{c['limit_photons_per_pulse']:.3g} photons/pulse")
            else:
                head += f"; detection limit (3 sigma, one frame) {c['limit_adu_per_pulse']:.3g} ADU/pulse"
            lines.append(head)
            results.append({"quantity": "camera_adu_per_pulse", "config": "C", "run": c["set"],
                            "rate_hz": c["f_set"], "value": c["adu_per_pulse"],
                            "error": c["adu_per_pulse_err"], "note": f"ROI {c['radius']} px"})
            if c.get("photons_per_pulse") is not None:
                results.append({"quantity": "camera_photons_per_pulse", "config": "C",
                                "run": c["set"], "rate_hz": c["f_set"],
                                "value": c["photons_per_pulse"], "error": c["photons_per_pulse_err"],
                                "note": f"K {c['k']:.4g} e/ADU, QE {CAMERA_QE}"})
            # camera against the SPD, in photons
            if c.get("photons_per_pulse") is not None and SPD_QE:
                pa, ea, how = _reference(net, c["t"], c["f_set"])
                q, eq = _ratio(c["photons_per_pulse"], c["photons_per_pulse_err"],
                               pa / SPD_QE, ea / SPD_QE)
                ratio_rows.append(("C/A", c["f_set"], q, eq))
                lines.append(f"             C/A = {q:.4f} +- {eq:.4f} (photons at the camera over "
                             f"photons into the SPD in A, reference {how})")
                results.append({"quantity": "C/A", "config": "C", "run": c["set"],
                                "rate_hz": c["f_set"], "value": q, "error": eq,
                                "note": f"SPD_QE {SPD_QE}"})
                bs = [b for b in net if b["config"] == "B" and same_rate(b["f_set"], c["f_set"])]
                if bs:
                    pb, eb = _weighted([b["p_net"] for b in bs], [b["p_net_err"] for b in bs])
                    q, eq = _ratio(pb / SPD_QE, eb / SPD_QE, c["photons_per_pulse"],
                                   c["photons_per_pulse_err"])
                    lines.append(f"             B/C = {q:.4f} +- {eq:.4f} (share of the image-plane "
                                 f"light that the fiber carries to the SPD)")
                    results.append({"quantity": "B/C", "config": "B", "run": c["set"],
                                    "rate_hz": c["f_set"], "value": q, "error": eq,
                                    "note": f"SPD_QE {SPD_QE}"})
        if not SPD_QE:
            notes.add("SPD_QE not set: the camera is not compared with the SPD in photons.")
    lines.append("")
    if notes:
        lines.append("Notes")
        lines += [f"  - {n}" for n in sorted(notes)]

    summary = "\n".join(lines)
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["quantity", "config", "run", "rate_hz",
                                                    "value", "error", "note"])
        writer.writeheader()
        writer.writerows(results)

    _plots(out_dir, runs, net, ratio_rows, cams, ptc, gating, show)
    return summary


# ====================================================================== #
# Plots
# ====================================================================== #
def _plots(out_dir, runs, net, ratio_rows, cams, ptc, gating, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"A": "#1f77b4", "B": "#d62728", "C": "#2ca02c"}

    # 1. sync check and clicks per pulse against rate
    sig = [r for r in runs if r["kind"] == "signal" and np.isfinite(num(r.get("f_meas_hz")))]
    if sig:
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
        f_set = np.array([r["f_set"] for r in sig])
        f_meas = np.array([r["f_meas_hz"] for r in sig])
        left.plot(f_set / 1e3, 100 * (f_meas / f_set - 1), "o")
        left.axhline(0, color="k", lw=0.8)
        left.axhspan(-1, 1, color="0.9")
        left.set_xlabel("set repetition rate (kHz)")
        left.set_ylabel("measured ch5 rate - set (%)")
        left.set_title("sync check")
        for cfg in ("A", "B"):
            rs = [r for r in net if r["config"] == cfg]
            if rs:
                right.errorbar([r["f_set"] / 1e3 for r in rs], [r["p_net"] for r in rs],
                               yerr=[r["p_net_err"] for r in rs], fmt="o", capsize=3,
                               color=colors[cfg], label=cfg)
        right.set_xlabel("repetition rate (kHz)")
        right.set_ylabel("net clicks per pulse")
        right.set_title("clicks per pulse")
        right.legend()
        for axis in (left, right):
            axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "clicks_per_pulse.png", dpi=150)

    # 2. ratios against rate
    if ratio_rows:
        fig, axis = plt.subplots(figsize=(6, 4.5))
        for name, color in (("B/A", colors["B"]), ("C/A", colors["C"])):
            rows = [r for r in ratio_rows if r[0] == name]
            if rows:
                axis.errorbar([r[1] / 1e3 for r in rows], [r[2] for r in rows],
                              yerr=[r[3] for r in rows], fmt="o", capsize=3, color=color,
                              label=name)
        axis.set_xlabel("repetition rate (kHz)")
        axis.set_ylabel("ratio to the fiber-direct reference")
        axis.set_title("should be flat in rate")
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "ratios.png", dpi=150)

    # 3. delay histograms with the gate and the background window
    shown = [r for r in runs if r["kind"] in ("signal", "blocked") and r["_raw"] is not None
             and np.isfinite(num(r.get("peak_ps")))]
    if shown:
        configs = sorted({r["config"] for r in shown})
        fig, axes = plt.subplots(len(configs), 1, figsize=(10, 3.2 * len(configs)), squeeze=False)
        for axis, cfg in zip(axes[:, 0], configs):
            first = None
            for r in [r for r in shown if r["config"] == cfg]:
                z = r["_raw"]
                delays, _ = delays_after_sync(z["sync_ps"], z["click_ps"])
                end_ns = int(min(r["period_ps"], (r["bg_hi_ps"] if np.isfinite(r["bg_hi_ps"])
                                                  else r["gate_hi_ps"] + 2e6)) // PS_PER_NS) + 1
                hist = histogram_ns(delays, end_ns) / max(r["n_sync"], 1)
                style = "-" if r["kind"] == "signal" else ":"
                axis.step(np.arange(end_ns), np.where(hist > 0, hist, np.nan), where="post",
                          ls=style, lw=0.8, label=f"{r['run']} {r['kind']} {fmt_rate(r['f_set'])}")
                first = first or r
            axis.axvspan(first["gate_lo_ps"] / PS_PER_NS, first["gate_hi_ps"] / PS_PER_NS,
                         color="g", alpha=0.2, label="gate")
            if np.isfinite(first["bg_lo_ps"]):
                axis.axvspan(first["bg_lo_ps"] / PS_PER_NS, first["bg_hi_ps"] / PS_PER_NS,
                             color="0.6", alpha=0.2, label="background window")
            axis.set_yscale("log")
            axis.set_xscale("symlog", linthresh=max(10.0, first["gate_hi_ps"] / PS_PER_NS))
            axis.set_xlim(left=0)
            axis.set_xlabel("delay after the ch5 sync (ns)")
            axis.set_ylabel("clicks per pulse per ns")
            axis.set_title(f"configuration {cfg}")
            axis.legend(fontsize=7, ncol=2)
            axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "delay_histograms.png", dpi=150)

    # 4. camera spot and encircled signal
    for c in cams:
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
        r0, c0, rad = c["center"][0], c["center"][1], c["radius"]
        half = int(max(3 * rad, 40))
        diff = c["diff"]
        y0, y1 = max(0, int(r0) - half), min(diff.shape[0], int(r0) + half)
        x0, x1 = max(0, int(c0) - half), min(diff.shape[1], int(c0) + half)
        im = left.imshow(diff[y0:y1, x0:x1], origin="upper", extent=(x0, x1, y1, y0), cmap="magma")
        left.add_patch(plt.Circle((c0, r0), rad, fill=False, color="c", lw=1.2))
        fig.colorbar(im, ax=left, label="signal - background (ADU per frame)")
        left.set_title(f"camera at {fmt_rate(c['f_set'])}, ROI r = {rad} px")
        right.plot(np.arange(len(c["enc"])), c["enc"])
        right.axvline(rad, color="c")
        right.set_xlabel("radius (px)")
        right.set_ylabel("encircled signal (ADU per frame)")
        right.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"camera_{c['set']}.png", dpi=150)

    # 5. photon transfer
    if ptc is not None and len(ptc["rows"]):
        rows, use = ptc["rows"], ptc["use"]
        fig, axis = plt.subplots(figsize=(6, 4.5))
        axis.plot(rows[~use, 1], rows[~use, 2], "o", mfc="none", color="0.5", label="not fitted")
        axis.plot(rows[use, 1], rows[use, 2], "o", label="fitted")
        if ptc["k"]:
            x = np.linspace(rows[:, 1].min(), rows[:, 1].max(), 50)
            axis.plot(x, x / ptc["k"] + ptc["intercept"], "-",
                      label=f"K = {ptc['k']:.4f} e-/ADU")
        axis.set_xlabel("mean signal (ADU)")
        axis.set_ylabel("temporal variance (ADU$^2$)")
        axis.set_title(f"photon transfer at {ptc['gain_db']:.1f} dB")
        axis.grid(True, alpha=0.3)
        axis.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "ptc.png", dpi=150)

    if show:
        plt.show()
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", nargs="?", help="session folder (default: the newest)")
    parser.add_argument("--gate-before", type=float, help="ns before the peak (default: as recorded)")
    parser.add_argument("--gate-after", type=float, help="ns after the peak (default: as recorded)")
    parser.add_argument("--no-show", action="store_true", help="save the plots without showing them")
    args = parser.parse_args()
    folder = Path(args.folder) if args.folder else newest_session()
    print(analyze(folder, args.gate_before, args.gate_after, show=not args.no_show))
    print(f"\nSaved in {folder / 'analysis'}")


if __name__ == "__main__":
    main()
