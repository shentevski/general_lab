#!/usr/bin/env python3
"""
collection_efficiency.py
========================
Guided measurement of how many 530 nm photons the objective path loses
compared with the fiber-direct reference, and of how well the CS235MU camera
sees them. Run it on the Windows PC with the Time Tagger and the camera:

    python measurements/collection_efficiency.py
    python measurements/collection_efficiency.py --folder <session>   # continue a session

It tells you what to change on the table at every step:

    1      check the sync and the detector
    2  A   reference scan: source -> fiber -> SPD, at every repetition rate
    3  A   backgrounds: source blocked with the laser on, then laser off
    4  B   objective -> fiber tip at the image plane -> SPD
    5  B   backgrounds
    6  A   reference again
    7  C   CS235MU camera at the image plane (+ optional photon transfer)
    8  A   reference again

so every test configuration sits between two reference measurements. The
laser runs on its own at the repetition rate you set on it; no Arduino.

Channels: laser sync on ch5, SPD on ch1 (SYNC_CH and DET_CH below).

A run records every ch1 click's delay after the latest ch5 sync. Clicks in a
gate around the peak are signal; a window far from the peak gives the dark
counts and room light of the same run. Net clicks per pulse:

    p = (N_gate - N_bg * w_gate / w_bg) / N_sync

A signal run stops at TARGET_NET_COUNTS net clicks (1 % statistics) or after
MAX_TIME_S; background runs last BKG_TIME_S. Ctrl+C ends a run early and keeps
it. At any prompt, q stops the session and analyses what was taken.

Saved in ~/Desktop/single_photon_source/collection_<stamp>/:
    session.json   settings, rates, camera details, photon-transfer result
    runs.csv       one row per SPD run, rewritten after every run
    raw/           every ch5 and ch1 tag of each run (.npz), for re-gating
    camera.csv     one row per camera frame set
    camera/        frame stacks (.npy) and the photon-transfer frames
    analysis/      written by analyze_collection.py at the end

Needs TimeTagger (Swabian), numpy and matplotlib, and for step 7 the
thorlabs_camera package (SCRIPTS/HARDWARE/thorlabs_camera, pip install -e .).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import analyze_collection as ac      # gating maths and the analysis, same folder

# -------------------- settings --------------------
SYNC_CH = 5                  # laser sync output
DET_CH = 1                   # single-photon detector
SYNC_TRIGGER_LEVEL = 2.0     # V
DET_TRIGGER_LEVEL = 2.0      # V

GATE_BEFORE_NS = 20          # the gate starts this long before the delay peak
GATE_AFTER_NS = 80           # ... and ends this long after it
BG_GUARD_NS = 1000           # background window starts this far past the gate
BG_WIDTH_NS = 20_000         # ... and is at most this wide (kept inside one period)

TARGET_NET_COUNTS = 10_000   # a signal run stops at this many net clicks (1 %) ...
MIN_TIME_S = 5               # ... but not before this
MAX_TIME_S = 120             # ... and not after this
BKG_TIME_S = 30              # source-blocked and laser-off runs last this long
P_WARN = 0.1                 # above this many clicks per pulse the SPD undercounts
RATE_TOLERANCE = 0.01        # warn when ch5 is more than 1 % off the rate you set

USE_CAMERA = True            # False skips step 7
CAMERA_GAIN_DB = None        # None = the camera's maximum
CAMERA_EXPOSURE_S = None     # None = the camera's maximum (15.2 s on the CS235MU)
CAMERA_FRAMES = 10           # frames per set (signal, blocked, dark)
CAMERA_MAX_FILL = 0.8        # the spot's brightest pixel must stay below this
                             # fraction of full scale (4095 on a 12-bit camera)

OUT_DIR = Path.home() / "Desktop" / "single_photon_source"
# --------------------------------------------------

STREAM_BUFFER = 5_000_000    # tags the Time Tagger stream holds between reads
POLL_S = 0.2                 # how often the stream is read
CHUNK_S = 1.0                # runs are kept in ~1 s chunks for the scatter of p
MAX_HIST_NS = ac.MAX_PEAK_SEARCH_NS   # longest delay histogrammed live (2 ms)

RUN_FIELDS = ["run", "time", "elapsed_s", "step", "config", "kind", "f_set_hz", "f_meas_hz",
              "duration_s", "n_sync", "n_clicks", "click_rate_hz", "peak_ns", "gate_lo_ns",
              "gate_hi_ns", "bg_lo_ns", "bg_hi_ns", "n_gate", "n_bg", "p", "p_err",
              "p_err_poisson", "p_err_scatter", "capture", "significance", "overflow",
              "kept", "note", "raw_file"]
CAMERA_FIELDS = ["set", "time", "elapsed_s", "kind", "f_set_hz", "f_meas_hz", "exposure_s",
                 "gain_db", "n_frames", "pulses_per_frame", "max_adu", "full_scale",
                 "saturated_px", "mean_adu", "stack_file", "kept", "note"]


class Quit(Exception):
    """q (or Ctrl+C) at a prompt: stop the session and analyse what was taken."""


class Skip(Exception):
    """s at a prompt: skip the current measurement."""


# ====================================================================== #
# Prompts
# ====================================================================== #
def ask(prompt):
    """input() that turns q and Ctrl+C into Quit."""
    try:
        answer = input(prompt).strip()
    except (KeyboardInterrupt, EOFError):
        print()
        raise Quit
    if answer.lower() in ("q", "quit"):
        raise Quit
    return answer


def pause(instruction, monitor=None):
    """Show what to do, then wait for Enter. s skips, m opens the live monitor."""
    print(f"\n  >> {instruction}")
    keys = "Enter = go, s = skip, " + ("m = live count monitor, " if monitor else "") + "q = quit"
    while True:
        answer = ask(f"     [{keys}] ").lower()
        if answer == "":
            return
        if answer == "s":
            raise Skip
        if answer == "m" and monitor:
            monitor()
            print(f"\n  >> {instruction}")
            continue
        print("     ?")


def yes(question, default=False):
    hint = "[Y/n]" if default else "[y/N]"
    answer = ask(f"  {question} {hint} ").lower()
    return default if answer == "" else answer.startswith("y")


def banner(number, title, lines):
    print("\n" + "=" * 70)
    print(f" STEP {number}   {title}")
    print("-" * 70)
    for line in lines:
        print(f"  {line}")
    print("=" * 70)


def parse_rate(text):
    """'5000', '5k', '5 kHz', '0.5M' -> Hz."""
    text = text.strip().lower().replace(" ", "").removesuffix("hz")
    scale = 1.0
    if text.endswith("k"):
        scale, text = 1e3, text[:-1]
    elif text.endswith("m"):
        scale, text = 1e6, text[:-1]
    value = float(text) * scale
    if value <= 0:
        raise ValueError
    return value


def ask_rates(prompt, default=None):
    while True:
        answer = ask(prompt)
        if answer == "" and default:
            return default
        try:
            rates = sorted({parse_rate(t) for t in re.split(r"[,;\s]+", answer) if t})
        except ValueError:
            print("     could not read that - type rates like 1k 2k 5k 10k")
            continue
        if rates:
            return rates


def parse_steps(text, n):
    if text.strip() == "":
        return list(range(1, n + 1))
    steps = set()
    for part in re.split(r"[,\s]+", text.strip()):
        if "-" in part:
            a, b = part.split("-", 1)
            steps.update(range(int(a), int(b) + 1))
        elif part:
            steps.add(int(part))
    return sorted(s for s in steps if 1 <= s <= n)


R = ac.fmt_rate


# ====================================================================== #
# Session: folder, CSVs, session.json
# ====================================================================== #
class Session:
    def __init__(self, folder, info, runs, sets):
        self.folder = Path(folder)
        self.raw_dir = self.folder / "raw"
        self.cam_dir = self.folder / "camera"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.cam_dir.mkdir(exist_ok=True)
        self.info = info
        self.runs = runs
        self.sets = sets
        self.TT = None
        self.tagger = None

    @classmethod
    def new(cls):
        folder = OUT_DIR / f"collection_{datetime.now():%Y%m%d-%H%M%S}"
        info = {"created": datetime.now().isoformat(timespec="seconds"),
                "t0_epoch": time.time(),
                "channels": {"sync": SYNC_CH, "detector": DET_CH},
                "trigger_levels_v": {"sync": SYNC_TRIGGER_LEVEL, "detector": DET_TRIGGER_LEVEL},
                "gating": {"gate_before_ns": GATE_BEFORE_NS, "gate_after_ns": GATE_AFTER_NS,
                           "bg_guard_ns": BG_GUARD_NS, "bg_width_ns": BG_WIDTH_NS,
                           "smooth_ns": 10},
                "wavelength_nm": 530}
        sess = cls(folder, info, [], [])
        sess.save_info()
        return sess

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        info = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        return cls(folder, info, ac.read_csv(folder / "runs.csv"),
                   ac.read_csv(folder / "camera.csv"))

    @property
    def gating(self):
        return self.info["gating"]

    def elapsed(self):
        return time.time() - self.info["t0_epoch"]

    def save_info(self):
        (self.folder / "session.json").write_text(
            json.dumps(self.info, indent=2, default=str), encoding="utf-8")

    def _write(self, name, fields, rows):
        with open(self.folder / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def save_runs(self):
        self._write("runs.csv", RUN_FIELDS, self.runs)

    def save_sets(self):
        self._write("camera.csv", CAMERA_FIELDS, self.sets)

    def next_id(self, prefix, rows, key):
        used = [int(r[key][1:]) for r in rows if str(r.get(key, ""))[1:].isdigit()]
        return f"{prefix}{max(used, default=0) + 1:03d}"

    def signal_peak_ns(self, config, f_set):
        """Delay peak of the latest kept signal run in this configuration,
        preferring the same rate (source-blocked runs reuse its gate)."""
        def ok(r, same_rate):
            return (r.get("kind") == "signal" and r.get("config") == config
                    and str(r.get("kept")) == "1" and np.isfinite(ac.num(r.get("peak_ns")))
                    and (not same_rate or ac.same_rate(ac.num(r.get("f_set_hz")), f_set)))
        for same_rate in ((True, False) if f_set else (False,)):
            rows = [r for r in self.runs if ok(r, same_rate)]
            if rows:
                return ac.num(rows[-1]["peak_ns"])
        return None


# ====================================================================== #
# Time Tagger
# ====================================================================== #
def connect_tagger():
    """Open the Time Tagger and set both trigger levels."""
    try:
        import TimeTagger
    except ImportError:
        raise SystemExit("The Swabian TimeTagger package is not installed in this Python. "
                         "Install the Time Tagger software (it ships the Python module).")
    tagger = TimeTagger.createTimeTagger()
    tagger.setTriggerLevel(SYNC_CH, SYNC_TRIGGER_LEVEL)
    tagger.setTriggerLevel(DET_CH, DET_TRIGGER_LEVEL)
    print(f"Time Tagger connected: sync on ch{SYNC_CH} ({SYNC_TRIGGER_LEVEL} V), "
          f"SPD on ch{DET_CH} ({DET_TRIGGER_LEVEL} V)")
    return TimeTagger, tagger


class TagReader:
    """Streams the ch5 and ch1 tags, in time order, from the moment it is made."""

    def __init__(self, sess):
        self.sess = sess
        self.stream = sess.TT.TimeTagStream(sess.tagger, STREAM_BUFFER, [SYNC_CH, DET_CH])
        sess.tagger.sync()
        self.stream.getData()                 # drop anything older than this moment
        self.overflow = False

    def read(self, flush=False):
        if flush:
            self.sess.tagger.sync()
        buf = self.stream.getData()
        ts = np.asarray(buf.getTimestamps(), dtype=np.int64)
        ch = np.asarray(buf.getChannels())
        types = np.asarray(buf.getEventTypes())
        if len(ts) >= STREAM_BUFFER or (types != 0).any():
            self.overflow = True              # tags were lost
        ok = types == 0
        return ts[ok & (ch == SYNC_CH)], ts[ok & (ch == DET_CH)]

    def stop(self):
        self.stream.stop()


class LiveHistogram:
    """Click delays after the latest sync, accumulated chunk by chunk (1 ns bins)."""

    def __init__(self):
        self.hist = None
        self.last_sync = None
        self.period = None
        self.n_sync = 0
        self.n_clicks = 0

    def add(self, sync_ps, click_ps):
        self.n_sync += len(sync_ps)
        self.n_clicks += len(click_ps)
        if self.last_sync is not None:
            sync_ps = np.concatenate([[self.last_sync], sync_ps])
        if len(sync_ps) == 0:
            return
        if self.period is None and len(sync_ps) >= 3:
            self.period = ac.period_ps(sync_ps)
            length = int(min(1.2 * self.period / ac.PS_PER_NS, MAX_HIST_NS)) + 1
            self.hist = np.zeros(length, dtype=np.int64)
        if self.hist is not None:
            delays, _ = ac.delays_after_sync(sync_ps, click_ps)
            self.hist += ac.histogram_ns(delays, len(self.hist))
        self.last_sync = int(sync_ps[-1])

    def counts(self, gating, peak_ps=None):
        """Live estimate of (peak_ps, net clicks, p) from the binned histogram."""
        if self.hist is None or self.n_sync == 0:
            return None, 0.0, 0.0
        if peak_ps is None:
            peak_ps = ac.peak_from_histogram(self.hist, gating.get("smooth_ns", 10))
            if peak_ps is None:
                return None, 0.0, 0.0
        (glo, ghi), bg = ac.windows(peak_ps, self.period, gating)

        def total(lo, hi):
            return float(self.hist[int(lo // 1000):int(hi // 1000)].sum())

        n_gate = total(glo, ghi)
        net = n_gate - (total(*bg) * (ghi - glo) / (bg[1] - bg[0]) if bg else 0.0)
        return peak_ps, net, net / self.n_sync


def _status(text):
    print("\r    " + text.ljust(96)[:96], end="", flush=True)


def monitor(sess, config):
    """Live rates for alignment; Ctrl+C returns to the prompt."""
    print("\n    live monitor, Ctrl+C to stop")
    peak_ns = sess.signal_peak_ns(config, None)
    reader = TagReader(sess)
    window = []                                   # last ~2 s of (sync, clicks, dt)
    t_last = time.monotonic()
    try:
        while True:
            time.sleep(0.5)
            s, c = reader.read()
            now = time.monotonic()
            window.append((s, c, now - t_last))
            t_last = now
            window = window[-4:]
            dt = sum(w[2] for w in window)
            live = LiveHistogram()
            for ws, wc, _ in window:
                live.add(ws, wc)
            peak, net, p = live.counts(sess.gating, peak_ns * 1000 if peak_ns else None)
            peak_txt = f"peak {peak / 1000:.0f} ns" if peak else "no peak"
            _status(f"sync {live.n_sync / dt:9.1f} Hz | ch1 {live.n_clicks / dt:9.0f} /s | "
                    f"in gate {net / dt:8.1f} /s | p {p:.4f} | {peak_txt}")
    except KeyboardInterrupt:
        print()
    finally:
        reader.stop()


def tagger_run(sess, step, config, kind, f_set, note=""):
    """One SPD run. kind is signal, blocked or off. Returns the saved row."""
    run_id = sess.next_id("r", sess.runs, "run")
    fixed_ns = sess.signal_peak_ns(config, f_set) if kind == "blocked" else None
    fixed_ps = fixed_ns * 1000 if fixed_ns is not None else None
    limit = MAX_TIME_S if kind == "signal" else BKG_TIME_S
    print(f"\n    {run_id}: {config} {kind}" + (f" at {R(f_set)}" if f_set else "")
          + (f"  (up to {limit} s, Ctrl+C ends it early)"))
    reader = TagReader(sess)
    live = LiveHistogram()
    syncs, clicks, chunk_syncs, chunk_clicks = [], [], [], []
    cur_s, cur_c = [], []
    t0 = t_chunk = time.monotonic()

    def close_chunk(now):
        s = np.concatenate(cur_s) if cur_s else np.empty(0, np.int64)
        c = np.concatenate(cur_c) if cur_c else np.empty(0, np.int64)
        syncs.append(s)
        clicks.append(c)
        chunk_syncs.append(len(s))
        chunk_clicks.append(len(c))
        live.add(s, c)
        cur_s.clear()
        cur_c.clear()

    try:
        while True:
            time.sleep(POLL_S)
            s, c = reader.read()
            cur_s.append(s)
            cur_c.append(c)
            now = time.monotonic()
            if now - t_chunk < CHUNK_S:
                continue
            close_chunk(now)
            t_chunk = now
            elapsed = now - t0
            line = f"{elapsed:6.1f} s | sync {live.n_sync / elapsed:9.1f} Hz | ch1 {live.n_clicks / elapsed:9.0f} /s"
            if kind == "off":
                done = elapsed >= limit
            else:
                peak, net, p = live.counts(sess.gating, fixed_ps)
                if peak is not None:
                    line += f" | peak {peak / 1000:6.1f} ns | net {net:8.0f} | p {p:.4f}"
                done = elapsed >= limit or (kind == "signal" and elapsed >= MIN_TIME_S
                                            and net >= TARGET_NET_COUNTS)
            _status(line)
            if done:
                break
    except KeyboardInterrupt:
        pass
    s, c = reader.read(flush=True)                # everything up to now
    cur_s.append(s)
    cur_c.append(c)
    close_chunk(time.monotonic())
    duration = time.monotonic() - t0
    reader.stop()
    print()

    sync_ps = np.concatenate(syncs)
    click_ps = np.concatenate(clicks)
    stats = ac.spd_stats(sync_ps, click_ps, sess.gating, chunk_syncs, chunk_clicks,
                         peak_ps=fixed_ps, duration_s=duration)
    raw_file = f"{run_id}.npz"
    np.savez(sess.raw_dir / raw_file, sync_ps=sync_ps, click_ps=click_ps,
             chunk_syncs=np.asarray(chunk_syncs), chunk_clicks=np.asarray(chunk_clicks))

    def ns(key):
        value = stats.get(key, ac.NAN)
        return value / 1000 if np.isfinite(value) else ac.NAN

    row = {"run": run_id, "time": datetime.now().isoformat(timespec="seconds"),
           "elapsed_s": f"{sess.elapsed() - duration / 2:.1f}",   # middle of the run
           "step": step, "config": config, "kind": kind,
           "f_set_hz": f_set or "", "f_meas_hz": f"{stats['f_meas_hz']:.3f}",
           "duration_s": f"{duration:.2f}", "n_sync": stats["n_sync"],
           "n_clicks": stats["n_clicks"], "click_rate_hz": f"{stats['n_clicks'] / duration:.2f}",
           "peak_ns": f"{ns('peak_ps'):.2f}", "gate_lo_ns": f"{ns('gate_lo_ps'):.2f}",
           "gate_hi_ns": f"{ns('gate_hi_ps'):.2f}", "bg_lo_ns": f"{ns('bg_lo_ps'):.1f}",
           "bg_hi_ns": f"{ns('bg_hi_ps'):.1f}", "n_gate": stats.get("n_gate", ""),
           "n_bg": stats.get("n_bg", ""), "p": f"{stats.get('p', ac.NAN):.6e}",
           "p_err": f"{stats.get('p_err', ac.NAN):.3e}",
           "p_err_poisson": f"{stats.get('p_err_poisson', ac.NAN):.3e}",
           "p_err_scatter": f"{stats.get('p_err_scatter', ac.NAN):.3e}",
           "capture": f"{stats.get('capture', ac.NAN):.4f}",
           "significance": f"{stats.get('significance', ac.NAN):.1f}",
           "overflow": int(reader.overflow), "kept": 1, "note": note, "raw_file": raw_file}
    sess.runs.append(row)
    sess.save_runs()
    _report(row, stats, kind, f_set)
    return row


def _report(row, stats, kind, f_set):
    """Print the run's result; row["_redo"] says whether it looks like it needs a redo."""
    f_meas = stats["f_meas_hz"]
    print(f"    {row['run']}: {float(row['duration_s']):.1f} s, ch5 {f_meas:.1f} Hz, "
          f"ch1 {float(row['click_rate_hz']):.0f} clicks/s")
    problems = []
    if kind == "off":
        if stats["n_sync"] > 0:
            print("    note: syncs still arrive on ch5 - fine if you closed the shutter "
                  "instead of switching the laser off")
        row["_redo"] = False
        return
    if stats["n_sync"] == 0:
        problems.append(f"no sync pulses on ch{SYNC_CH}: is the laser on, the cable in, "
                        f"and SYNC_TRIGGER_LEVEL ({SYNC_TRIGGER_LEVEL} V) right?")
    elif f_set and abs(f_meas / f_set - 1) > RATE_TOLERANCE:
        ratio = f_meas / f_set
        hint = (" - about twice: the sync is double-counting, raise SYNC_TRIGGER_LEVEL"
                if 1.8 < ratio < 2.2 else "")
        problems.append(f"ch5 counts {f_meas:.1f} Hz but you set {R(f_set)} "
                        f"({100 * (ratio - 1):+.1f} %){hint}")
    if "p" in stats:
        print(f"    peak {stats['peak_ps'] / 1000:.1f} ns, gate {stats['gate_lo_ps'] / 1000:.1f}-"
              f"{stats['gate_hi_ps'] / 1000:.1f} ns, {stats['n_gate']} clicks in the gate, "
              f"p = {stats['p']:.4e} +- {stats['p_err']:.1e}"
              + (f" ({100 * stats['p_err'] / stats['p']:.1f} %)" if stats["p"] > 0 else ""))
        if kind == "signal":
            if stats["p"] > P_WARN:
                problems.append(f"{stats['p']:.3f} clicks per pulse is above {P_WARN}: the SPD "
                                f"undercounts. Add an ND filter, keep it in for EVERY "
                                f"configuration, and redo from step 2")
            if stats["significance"] < 5:
                problems.append(f"no clear peak above the background ({stats['significance']:.1f} "
                                f"sigma): is the light reaching the SPD?")
            capture = stats.get("capture", ac.NAN)
            if np.isfinite(capture) and capture < 0.95:
                print(f"    note: the gate holds {100 * capture:.0f} % of the peak; widen "
                      f"GATE_BEFORE_NS / GATE_AFTER_NS next time (the analysis can re-gate "
                      f"the saved tags with --gate-after)")
    if int(row["overflow"]):
        problems.append("the Time Tagger lost tags (overflow): less light or a lower rate")
    for text in problems:
        print(f"    WARNING: {text}")
    row["_redo"] = bool(problems)


def measure(sess, step, config, kind, f_set, instruction, monitor_config=None):
    """Prompt, run, and offer a redo when the run looks wrong."""
    mon = (lambda: monitor(sess, monitor_config)) if monitor_config else None
    pause(instruction, monitor=mon)
    while True:
        row = tagger_run(sess, step, config, kind, f_set)
        if not row.pop("_redo", False):
            return row
        if not yes("Redo it? (this run stays on disk, marked not kept)", default=True):
            return row
        row["kept"] = 0
        sess.save_runs()
        pause("Fix what is needed, then go again.", monitor=mon)


def each_rate(sess, rates, fn):
    """Call fn(rate) for every rate; s at its prompt skips that one."""
    for f in rates:
        try:
            fn(f)
        except Skip:
            print(f"    skipped {R(f)}")


# ====================================================================== #
# Steps
# ====================================================================== #
def step_check(sess, n):
    banner(n, "Check the sync and the detector (configuration A)", [
        "Configuration A: connect the fiber straight from the source to the SPD.",
        "Laser on, the same filters as for every configuration (266 nm blocked).",
        "This takes one short run: ch5 should count the rate you set, and the",
        "ch1 delay histogram should show a peak. Not used in the analysis."])
    f = sess.info["rates_hz"][0]
    pause(f"Set the laser to {R(f)}, SPD on.")
    global MAX_TIME_S, TARGET_NET_COUNTS
    saved = MAX_TIME_S, TARGET_NET_COUNTS
    MAX_TIME_S, TARGET_NET_COUNTS = 5, 10 ** 12
    try:
        row = tagger_run(sess, n, "A", "signal", f, note="check")
    finally:
        MAX_TIME_S, TARGET_NET_COUNTS = saved
    row["kind"], row["kept"] = "check", 0         # keep it out of the analysis
    row.pop("_redo", None)
    sess.save_runs()
    print("    If anything above says WARNING, fix it and run step 1 again "
          "(type 1 when the script asks for steps).")


def step_reference(sess, n, rates, again=False):
    title = "Reference again (A)" if again else "Reference scan (A)"
    banner(n, title, [
        ("Put the fiber back straight on the source, as in step 2." if again else
         "Configuration A: fiber straight from the source to the SPD."),
        "Laser on, source unblocked. For each rate: set it on the laser, press Enter.",
        f"Each run stops at {TARGET_NET_COUNTS} net clicks or {MAX_TIME_S} s."])
    each_rate(sess, rates, lambda f: measure(
        sess, n, "A", "signal", f, f"Set the laser to {R(f)}, source unblocked.",
        monitor_config="A"))


def step_backgrounds(sess, n, config):
    where = "fiber straight on the source" if config == "A" else "fiber tip at the image plane"
    banner(n, f"Backgrounds for {config}", [
        f"Leave everything as it is ({where}).",
        "First the laser stays on but the source is blocked: block the light the",
        "source emits, not the pump (e.g. the pump on a blank spot, or the source",
        "detuned). What is left - scattered pump, fluorescence - lands inside the",
        f"gate, so it is measured at each rate. Then the laser goes off. {BKG_TIME_S} s each."])
    each_rate(sess, sess.info["test_rates_hz"], lambda f: measure(
        sess, n, config, "blocked", f, f"Laser on at {R(f)}, source BLOCKED."))
    try:
        measure(sess, n, config, "off", None, "Turn the laser OFF (or close its shutter).")
    except Skip:
        print("    skipped the laser-off run")
    print("\n  >> Unblock the source and turn the laser back on before the next step.")


def step_objective(sess, n):
    banner(n, "Objective path (B)", [
        "Configuration B: the objective collects the light; put the fiber tip",
        "where the objective forms its image, fiber still to the SPD.",
        "Same filters as in A. Align for the most counts: type m at the prompt",
        "for a live count display (Ctrl+C leaves it)."])
    each_rate(sess, sess.info["test_rates_hz"], lambda f: measure(
        sess, n, "B", "signal", f, f"Set the laser to {R(f)}, source unblocked.",
        monitor_config="B"))


# ---------------------------------------------------------------------- #
# Camera (step 7)
# ---------------------------------------------------------------------- #
def grab(cam, n, exposure_s):
    """n frames as an (n, H, W) uint16 stack; Ctrl+C aborts."""
    frames = []
    timeout_ms = int(exposure_s * 1000 + 10_000)
    cam.arm(2)
    try:
        cam.issue_software_trigger()
        for i in range(n):
            _status(f"frame {i + 1}/{n} ({exposure_s:.3g} s each)")
            img = cam.get_frame(timeout_ms)
            if img is None:
                raise TimeoutError(f"no frame within {timeout_ms / 1000:.0f} s")
            frames.append(np.array(img, dtype=np.uint16))
    finally:
        cam.disarm()
        print()
    return np.stack(frames)


def set_exposure(cam, seconds):
    lo, hi = cam.exposure_range_us
    cam.exposure_us = int(min(max(seconds * 1e6, lo), hi))
    return cam.exposure_us / 1e6


def camera_set(sess, cam, kind, f_set, n_frames, note=""):
    """Grab one frame set while ch5 is counted; save the stack and a CSV row."""
    exposure_s = cam.exposure_us / 1e6
    print(f"\n    camera {kind}" + (f" at {R(f_set)}" if f_set else "")
          + f": {n_frames} x {exposure_s:.3g} s = about {n_frames * exposure_s:.0f} s")
    rate = sess.TT.Countrate(sess.tagger, [SYNC_CH])
    try:
        stack = grab(cam, n_frames, exposure_s)
    except KeyboardInterrupt:
        rate.stop()
        print("    set aborted, nothing saved")
        raise Skip
    f_meas = float(np.asarray(rate.getData())[0])
    rate.stop()
    set_id = sess.next_id("c", sess.sets, "set")
    rate_tag = f"_{f_set / 1e3:g}kHz" if f_set else ""
    stack_file = f"{set_id}_{kind}{rate_tag}.npy"
    np.save(sess.cam_dir / stack_file, stack)
    full = cam.max_pixel_value
    robust_max = ac.median3(stack.mean(axis=0))
    saturated = int((ac.median3(stack.max(axis=0)) >= full).sum())
    ppf = f_meas * exposure_s
    row = {"set": set_id, "time": datetime.now().isoformat(timespec="seconds"),
           "elapsed_s": f"{sess.elapsed() - n_frames * exposure_s / 2:.1f}",   # middle of the set
           "kind": kind, "f_set_hz": f_set or "",
           "f_meas_hz": f"{f_meas:.3f}", "exposure_s": f"{exposure_s:.6f}",
           "gain_db": f"{cam.gain_db:.2f}", "n_frames": n_frames,
           "pulses_per_frame": f"{ppf:.1f}", "max_adu": f"{robust_max.max():.1f}",
           "full_scale": full, "saturated_px": saturated,
           "mean_adu": f"{stack.mean():.2f}", "stack_file": stack_file, "kept": 1, "note": note}
    sess.sets.append(row)
    sess.save_sets()
    print(f"    {set_id}: ch5 {f_meas:.1f} Hz -> {ppf:.0f} pulses per frame; brightest pixel "
          f"{robust_max.max():.0f} of {full}; saved {stack_file}")
    if saturated and kind == "signal":
        print(f"    WARNING: {saturated} pixels of the spot are saturated - lower "
              f"CAMERA_EXPOSURE_S and redo step 7")
    return row, stack


def check_exposure(cam, f):
    """Test frames until the spot's brightest pixel is below CAMERA_MAX_FILL."""
    full = cam.max_pixel_value
    pause(f"Laser on at {R(f)}, source unblocked, camera at the image plane: "
          f"Enter takes a test frame ({cam.exposure_us / 1e6:.3g} s).")
    for _ in range(6):
        exposure_s = cam.exposure_us / 1e6
        img = grab(cam, 1, exposure_s)[0]
        smooth = ac.median3(img)
        top, base = float(smooth.max()), float(np.median(img))
        print(f"    test frame at {exposure_s:.3g} s: brightest {top:.0f} of {full} "
              f"({100 * top / full:.0f} %), background {base:.0f}")
        if top < CAMERA_MAX_FILL * full:
            if top - base < 20:
                print("    the spot is faint at this exposure - fine, the analysis sums the "
                      "whole spot over all frames")
            return
        new = set_exposure(cam, exposure_s * (0.5 * full - base) / max(top - base, 1.0))
        print(f"    too bright: exposure lowered to {new:.3g} s")
    print("    WARNING: could not get below the saturation limit - dim the light (ND filter)")


def photon_transfer(sess, cam, offset):
    """Electrons per ADU at the gain in use, from pairs of evenly lit frames."""
    print("\n  Photon transfer measures the camera's electrons per ADU at this gain")
    print("  (the manual does not list it). It needs steady, even light on the")
    print("  sensor: e.g. a battery LED or the Thorlabs LED shining on white paper in")
    print("  front of the camera. Mains-powered room light flickers; avoid it if you can.")
    pause("Steady light on the sensor, laser can stay off. Enter starts (1-2 min).")
    measuring_exposure = cam.exposure_us / 1e6
    full = cam.max_pixel_value
    h, w = cam.height, cam.width
    ch, cw = min(256, h), min(256, w)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    lo, hi = (v / 1e6 for v in cam.exposure_range_us)

    def crop(img):
        return img[y0:y0 + ch, x0:x0 + cw]

    t, frac = set_exposure(cam, 1e-3), 0.0
    for _ in range(10):                            # find ~30 % of full scale
        frac = (crop(grab(cam, 1, t)[0]).mean() - offset) / (full - offset)
        if 0.15 <= frac <= 0.5:
            break
        if frac > 0.5 and t <= lo * 1.01:
            pause("Too bright even at the shortest exposure: dim the light.")
        elif frac < 0.15 and t >= hi * 0.99:
            pause("Too dim even at the longest exposure: more light.")
        else:
            t = set_exposure(cam, t * 0.3 / max(frac, 1e-3))
    if not 0.05 <= frac <= 0.7:
        print("    could not find a usable exposure - skipping photon transfer")
        set_exposure(cam, measuring_exposure)
        return
    exposures, crops1, crops2 = [], [], []
    for target in (0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        actual = set_exposure(cam, t * target / frac)
        if exposures and abs(actual * 1e6 - exposures[-1]) < 1:
            continue
        pair = grab(cam, 2, actual)
        exposures.append(actual * 1e6)
        crops1.append(crop(pair[0]))
        crops2.append(crop(pair[1]))
    set_exposure(cam, measuring_exposure)
    np.savez(sess.cam_dir / "ptc.npz", exposures_us=np.asarray(exposures),
             crops1=np.stack(crops1), crops2=np.stack(crops2), offset=offset,
             full_scale=full, gain_db=cam.gain_db)
    k, _, _, use = ac.photon_transfer(exposures, crops1, crops2, offset, full)
    if k:
        print(f"    K = {k:.4f} electrons per ADU at {cam.gain_db:.1f} dB "
              f"({1 / k:.2f} ADU per electron, {use.sum()} points fitted)")
        sess.info["ptc"] = {"e_per_adu": k, "gain_db": cam.gain_db, "points": int(use.sum())}
        sess.save_info()
    else:
        print("    no usable fit - see analysis/ptc.png after the analysis")


def step_camera(sess, n):
    banner(n, "Camera (C): CS235MU at the image plane", [
        "Replace the fiber tip with the camera where the objective forms its image.",
        "Focus with ThorCam first, then CLOSE ThorCam (only one program can hold",
        f"the camera). Gain {'maximum' if CAMERA_GAIN_DB is None else CAMERA_GAIN_DB},"
        f" exposure {'maximum' if CAMERA_EXPOSURE_S is None else CAMERA_EXPOSURE_S}"
        " (lowered if the spot saturates).",
        f"At each rate: {CAMERA_FRAMES} signal frames, then {CAMERA_FRAMES} with the source "
        "blocked; then", f"{CAMERA_FRAMES} dark frames with the laser off."])
    if not USE_CAMERA:
        print("    USE_CAMERA is False - skipping")
        return
    try:
        from thorlabs_camera import Camera
    except ImportError:
        print("    The thorlabs_camera package is not installed in this Python.")
        print("    Install it in SCRIPTS/HARDWARE/thorlabs_camera with  pip install -e .")
        print("    and  pip install ./thorlabs_tsi_sdk-0.0.8 , then run step 7 again.")
        return
    pause("ThorCam closed, camera plugged in: Enter connects it.")
    with Camera() as cam:
        g_lo, g_hi = cam.gain_range_db
        cam.gain_db = g_hi if CAMERA_GAIN_DB is None else CAMERA_GAIN_DB
        e_hi = cam.exposure_range_us[1] / 1e6
        set_exposure(cam, e_hi if CAMERA_EXPOSURE_S is None else CAMERA_EXPOSURE_S)
        try:
            cam.set_hot_pixel_correction(False)    # keep raw pixel values
        except Exception:
            pass
        info = {}
        try:
            info = {k: v for k, v in cam.info().items()
                    if isinstance(v, (str, int, float, bool, list, tuple))}
        except Exception:
            pass
        info.update(gain_db=cam.gain_db, gain_range_db=[g_lo, g_hi],
                    exposure_s=cam.exposure_us / 1e6, full_scale=cam.max_pixel_value)
        try:
            info["black_level"] = cam.black_level
        except Exception:
            pass
        sess.info["camera"] = info
        sess.save_info()
        print(f"    camera {info.get('model', '')} {info.get('serial', cam.serial)}: gain "
              f"{cam.gain_db:.1f} dB (range {g_lo:.1f}-{g_hi:.1f}), exposure "
              f"{cam.exposure_us / 1e6:.3g} s, full scale {cam.max_pixel_value}")

        rates = sess.info["test_rates_hz"]
        try:
            check_exposure(cam, rates[0])
        except Skip:
            pass
        sess.info["camera"]["exposure_s"] = cam.exposure_us / 1e6
        sess.save_info()

        def at_rate(f):
            for kind, text in (("signal", f"Set the laser to {R(f)}, source unblocked."),
                               ("blocked", f"Laser on at {R(f)}, source BLOCKED.")):
                try:
                    pause(text)
                    camera_set(sess, cam, kind, f, CAMERA_FRAMES)
                except Skip:
                    print(f"    skipped the {kind} set at {R(f)}")
        each_rate(sess, rates, at_rate)

        offset = 0.0
        try:
            pause("Turn the laser OFF (camera stays as it is) for the dark frames.")
            _, dark = camera_set(sess, cam, "dark", None, CAMERA_FRAMES)
            offset = float(np.median(dark.mean(axis=0)))
        except Skip:
            print("    skipped the dark set")
        if yes("Measure the camera's electrons per ADU now (photon transfer)? "
               "Without it the camera result stays in ADU."):
            try:
                photon_transfer(sess, cam, offset)
            except Skip:
                print("    skipped photon transfer")
    print("\n  >> Put the fiber back for the last reference, and the laser back on.")


# ====================================================================== #
# Main
# ====================================================================== #
STEPS = [
    ("Check the sync and the detector", step_check),
    ("Reference scan (A), every rate", lambda s, n: step_reference(s, n, s.info["rates_hz"])),
    ("Backgrounds for A", lambda s, n: step_backgrounds(s, n, "A")),
    ("Objective path (B)", step_objective),
    ("Backgrounds for B", lambda s, n: step_backgrounds(s, n, "B")),
    ("Reference again (A)", lambda s, n: step_reference(s, n, s.info["test_rates_hz"], True)),
    ("Camera (C)", step_camera),
    ("Reference again (A)", lambda s, n: step_reference(s, n, s.info["test_rates_hz"], True)),
]


def main():
    parser = argparse.ArgumentParser(description="Guided photon collection efficiency measurement")
    parser.add_argument("--folder", help="continue the session in this folder")
    args = parser.parse_args()

    TT, tagger = connect_tagger()
    if args.folder:
        sess = Session.load(args.folder)
        print(f"Continuing {sess.folder}  ({len(sess.runs)} SPD runs, "
              f"{len(sess.sets)} camera sets so far)")
    else:
        sess = Session.new()
        print(f"New session: {sess.folder}")
    sess.TT, sess.tagger = TT, tagger
    try:
        sess.info["tagger_serial"] = tagger.getSerial()
    except Exception:
        pass

    try:
        if "rates_hz" not in sess.info:
            rates = ask_rates("\nRepetition rates for the reference scan (e.g. 1k 2k 5k 10k): ")
            pick = sorted({rates[0], rates[len(rates) // 2], rates[-1]})
            test = ask_rates(f"Rates for B, the camera and the repeat references "
                             f"[Enter = {' '.join(R(f) for f in pick)}]: ", default=pick)
            sess.info.update(rates_hz=rates, test_rates_hz=test)
            sess.save_info()
        print(f"\n  reference scan: {', '.join(R(f) for f in sess.info['rates_hz'])}")
        print(f"  test rates:     {', '.join(R(f) for f in sess.info['test_rates_hz'])}\n")
        for i, (title, _) in enumerate(STEPS, 1):
            print(f"  {i}  {title}")
        while True:
            try:
                todo = parse_steps(ask("\nSteps to run [Enter = all, or e.g. 4-8]: "), len(STEPS))
                break
            except ValueError:
                print("     type step numbers like 4-8 or 2 5 6")
        for n in todo:
            try:
                STEPS[n - 1][1](sess, n)
            except Skip:
                print(f"    step {n} skipped")
        print("\nAll requested steps done.")
    except Quit:
        print("\nStopping - everything measured so far is saved.")
    finally:
        sess.save_info()
        try:
            sess.TT.freeTimeTagger(sess.tagger)
        except Exception:
            pass

    if any(str(r.get("kept")) == "1" for r in sess.runs) or sess.sets:
        print("\nAnalysing ...\n")
        try:
            print(ac.analyze(sess.folder, show=True))
        except Exception as exc:                  # keep the data even if a plot fails
            print(f"The analysis failed ({exc!r}). Rerun it with\n"
                  f"    python analyze_collection.py \"{sess.folder}\"")
    print(f"\nData: {sess.folder}")


if __name__ == "__main__":
    main()
