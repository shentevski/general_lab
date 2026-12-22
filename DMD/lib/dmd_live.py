#!/usr/bin/env python3
"""Live view: the spectrometer spectrum in real time while up to three DMD
lines are switched on and off in a window. Menu item 3 of dmd_measure.py:

    python dmd_measure.py [--simulate]        then  3 = live view

The exposure is asked in the terminal (Enter keeps the last one), then the
window opens:

  spectrum   raw counts (no background subtracted) against wavelength, over
             the calibrated range +- 20 nm. Dashed grey line: full_scale_counts.
             Title: exposure, hw_average, spectra per second, and the brightest
             pixel as % of full scale (red, with CLIPPED, when it clips).
  Line 1-3   a checkbox, a square in the line's colour, and a box for its
             wavelength in nm (Enter, or a click elsewhere, applies it). The DMD
             shows exactly the checked lines that have a wavelength; with none
             checked it blocks everything. A line on the DMD is marked in the
             spectrum at its calibrated wavelength, with its number, and its row
             shows the peak measured there: centre, FWHM (full width at half
             maximum) and brightest pixel.

A wavelength is accepted only inside the calibrated range, which is stated
above the boxes, and only if its line does not overlap another checked line on
the DMD (closer than line_width_rows mirror rows). A rejected entry leaves the
line where it was; the box turns red and the reason is shown at the bottom.

Save spectrum writes the spectrum on screen to <data_dir>/live/ (the data
folder of dmd_measure.py: Desktop/DMD_data, or data_dir), as <date>_<time>_live_*:
spectrum.csv (wavelength_nm, raw_counts), meta.json (the settings, the three
lines, the peaks measured) and window.png (a picture of the window). If the
DMD is still changing to the checked lines, it saves the first spectrum taken
with them instead.

Stop, q, or closing the window returns to the menu; so does Ctrl+C in the
terminal.

Colours: a line has the approximate colour of light of its wavelength (Dan
Bruton's approximation), grey while it has no wavelength.

Threads: while the window is open, one worker thread owns the hardware (DMD
and spectrometer). It puts the newest requested pattern on the DMD (older
requests are dropped), takes a spectrum, hands it over, and repeats, at most
10 spectra per second. The window only queues requests and shows the newest
spectrum 10 times a second, so it keeps responding while a spectrum is taken.
"""

from __future__ import annotations

import json
import signal
import sys
import textwrap
import threading
import time
import traceback
import warnings
from collections import deque
from datetime import datetime
from math import ceil, floor
from pathlib import Path

import numpy as np

from dmd_common import (ask_exposure, clipped, find_peak, get_plt, stamp,
                        write_csv)
from dmd_measure import common_meta, lines_overlap, view_mask

N_LINES = 3
REDRAW_MS = 100              # the window shows the newest spectrum this often
MIN_PERIOD_S = 0.1           # at most 10 spectra per second (the simulator is instant)
MIN_GAP_S = 0.05             # and a pause after each, so the window always gets a turn
GREY = (0.6, 0.6, 0.6)       # a line without a wavelength
BAD = "#f6b3b3"              # a box whose last entry was rejected
WAITING = "waiting"          # a checked line that is not on the DMD yet (_peaks)
NON_INTERACTIVE = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}


def wavelength_colour(nm):
    """Approximate colour of light of wavelength nm as (r, g, b) in 0-1, after
    Dan Bruton: piecewise linear from violet (380 nm) to red (780 nm), dimmer
    towards both ends of vision. Outside 380-780 nm: the colour at the nearer
    end. Grey for None."""
    if nm is None or not np.isfinite(nm):
        return GREY
    w = min(max(float(nm), 380.0), 780.0)
    if w < 440:
        rgb = ((440 - w) / 60, 0.0, 1.0)
    elif w < 490:
        rgb = (0.0, (w - 440) / 50, 1.0)
    elif w < 510:
        rgb = (0.0, 1.0, (510 - w) / 20)
    elif w < 580:
        rgb = ((w - 510) / 70, 1.0, 0.0)
    elif w < 645:
        rgb = (1.0, (645 - w) / 65, 0.0)
    else:
        rgb = (1.0, 0.0, 0.0)
    f = (0.3 + 0.7 * (w - 380) / 40 if w < 420 else
         0.3 + 0.7 * (780 - w) / 80 if w > 700 else 1.0)
    return tuple((c * f) ** 0.8 for c in rgb)


def text_colour(rgb):
    """Black or white, whichever reads better on rgb."""
    r, g, b = rgb[:3]
    return "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45 else "white"


def _fmt(nm):
    return "" if nm is None else f"{nm:g}"


def _num(v):
    """v as a float for the meta file; None if it is not a finite number."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _short(path, n=50):
    """path as text, or … and its last folders if it is longer than n."""
    parts = Path(path).parts
    for i in range(len(parts)):
        s = str(Path(*parts[i:])) if i == 0 else str(Path("…", *parts[i:]))
        if len(s) <= n:
            return s
    return str(Path("…", parts[-1]))


# --------------------------------------------------------------------------- #
# the hardware thread
# --------------------------------------------------------------------------- #


class Worker(threading.Thread):
    """The only thread that touches the hardware while the window is open.
    Each turn: the newest requested DMD pattern (if it changed), then one
    spectrum, published as `latest`."""

    def __init__(self, r, width):
        super().__init__(name="dmd-live-hardware", daemon=True)
        self.r, self.width = r, int(width)
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._wanted = None          # offsets asked for and not yet taken up
        self.shown = None            # offsets on the DMD now; () = everything blocked
        self.latest = None           # (number, wavelengths, counts, offsets shown,
                                     #  spectra/s, time it came, as time.time())
        self.error = None            # the traceback, if the loop died
        self._n = 0
        self._times = deque(maxlen=10)

    def request(self, offsets):
        """Called by the window: show these line offsets next (() = block all)."""
        with self._lock:
            self._wanted = tuple(offsets)

    def cycle(self):
        with self._lock:
            wanted, self._wanted = self._wanted, None
        if wanted is not None and wanted != self.shown:
            if wanted:
                self.r.show_lines(list(wanted), self.width)
            else:
                self.r.show_all(False)               # nothing checked: block everything
            self.shown = wanted
        counts = self.r.snap()
        self._times.append(time.monotonic())
        t = self._times
        rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else np.nan
        self._n += 1
        self.latest = (self._n, self.r.wl, counts, self.shown, rate, time.time())

    def run(self):
        try:
            while not self.stop.is_set():
                t0 = time.monotonic()
                self.cycle()
                self.stop.wait(max(MIN_PERIOD_S - (time.monotonic() - t0), MIN_GAP_S))
        except Exception:
            self.error = traceback.format_exc()


# --------------------------------------------------------------------------- #
# the window
# --------------------------------------------------------------------------- #


def _checkbox(ax, label, active):
    """A one-item CheckButtons with a box big enough to hit."""
    from matplotlib.widgets import CheckButtons
    try:
        cb = CheckButtons(ax, [label], [active], frame_props={"s": 170},
                          check_props={"s": 170})
    except TypeError:                                # matplotlib < 3.7
        cb = CheckButtons(ax, [label], [active])
    for t in cb.labels:
        t.set_fontsize(13)
    for s in ax.spines.values():
        s.set_visible(False)
    return cb


class LiveView:
    """The live window. Its callbacks run in the GUI (main) thread and never
    touch the hardware: they only ask the Worker for a DMD pattern."""

    def __init__(self, plt, r, a, cal, state, root=None):
        self.plt, self.r, self.a, self.cal, self.state = plt, r, a, cal, state
        self.root = None if root is None else Path(root)    # None: no Save button
        self.width = int(a.line_width_rows)
        # the range as stated in the window, rounded inwards to 0.1 nm, so that
        # everything it calls allowed is inside the calibration
        self.lo = ceil(cal.lo * 10 - 1e-6) / 10
        self.hi = floor(cal.hi * 10 + 1e-6) / 10
        prev = state.get("live") or {}            # the last live view of this session
        self.nm = list(prev.get("nm") or [None] * N_LINES)
        self.worker = Worker(r, self.width)
        self.requested = None
        self.view = None                          # pixels in the plotted range
        self.drawn = 0                            # number of the spectrum on screen
        self.on_screen = None                     # that spectrum: the worker's `latest`
        self._save_pending = False                # Save clicked while the DMD was changing
        # what every save repeats (settings, hardware): taken once,
        # now, before the worker starts -- r.describe() may ask the spectrometer
        self._meta = (None if self.root is None else
                      common_meta(r, a, cal, "dmd_live", None, 1))
        self._error_shown = self._closed = False
        self._ctrl_c = threading.Event()          # Ctrl+C while the window is open
        self._old_sigint = None
        self._build(prev.get("on") or [False] * N_LINES)
        self._update_dmd()
        self._message("Type a wavelength in a box and press Enter, then check its line.")

    # -- layout ----------------------------------------------------------------
    def _build(self, on):
        from matplotlib import patheffects
        from matplotlib.widgets import Button, TextBox

        plt, a, cal = self.plt, self.a, self.cal
        fig = self.fig = plt.figure(figsize=(11, 8))
        try:
            fig.canvas.manager.set_window_title("DMD live view")
        except AttributeError:
            pass
        ax = self.ax = fig.add_axes((0.09, 0.47, 0.88, 0.44))
        ax.set_xlim(cal.lo - 20, cal.hi + 20)               # as view_mask
        ax.set_ylim(0, 1.05 * a.full_scale_counts, auto=None)   # until the first spectrum
        ax.set(xlabel="wavelength (nm)", ylabel="raw counts")
        ax.set_title("waiting for the first spectrum ...")
        self.trace, = ax.plot([], [], color="0.1", lw=1.0, zorder=3)
        ax.axhline(a.full_scale_counts, color="0.5", ls="--", lw=0.8, zorder=2)
        ax.text(0.995, a.full_scale_counts, "full scale", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", color="0.5", fontsize=11, clip_on=True)
        # 0.8 pt in all, so that the peak under it stays visible; the dark edge
        # shows yellow on white
        edge = [patheffects.withStroke(linewidth=0.8, foreground="0.25")]
        self.marks = []
        for k in range(N_LINES):
            line = ax.axvline(cal.lo, ls="--", lw=0.4, zorder=2.5, visible=False,
                              path_effects=edge)
            label = ax.text(cal.lo, 0.97 - 0.06 * k, str(k + 1),
                            transform=ax.get_xaxis_transform(), ha="center", va="top",
                            fontsize=12, fontweight="bold", zorder=4, visible=False,
                            bbox=dict(boxstyle="round,pad=0.25", ec="0.25"))
            self.marks.append((line, label))

        fig.text(0.19, 0.355, f"allowed: {self.lo:.1f}–{self.hi:.1f} nm "
                 f"(calibration {cal.path.parent.name})", fontsize=12)
        self.checks, self.swatches, self.boxes, self.readouts = [], [], [], []
        for k in range(N_LINES):
            y = 0.285 - 0.065 * k
            cb = _checkbox(fig.add_axes((0.03, y, 0.14, 0.05)), f"Line {k + 1}",
                           bool(on[k]) and self.nm[k] is not None)
            cb.on_clicked(lambda _label, k=k: self._on_check(k))
            sw = fig.add_axes((0.135, y + 0.0075, 0.035, 0.035))
            sw.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
            sw.set_aspect("equal", adjustable="box")       # stays square when resized
            sw.set_navigate(False)
            tb = TextBox(fig.add_axes((0.34, y, 0.08, 0.05)), "wavelength (nm) ",
                         initial=_fmt(self.nm[k]))
            tb.label.set_fontsize(13)
            tb.text_disp.set_fontsize(13)
            tb.on_submit(lambda text, k=k: self._on_submit(k, text))
            tb.on_text_change(lambda _text, k=k: self._mark_box(k, False))
            self.checks.append(cb)
            self.swatches.append(sw)
            self.boxes.append(tb)
            self.readouts.append(fig.text(0.425, y + 0.025, "", va="center", fontsize=12))
            self._swatch(k)
        self._box_colours = (self.boxes[0].color, self.boxes[0].hovercolor)
        stop = Button(fig.add_axes((0.86, 0.025, 0.11, 0.075)), "Stop")
        stop.label.set_fontsize(13)
        stop.on_clicked(lambda _event: self.plt.close(self.fig))
        self._stop_button = stop                       # widgets need a reference
        if self.root is not None:
            save = Button(fig.add_axes((0.72, 0.025, 0.13, 0.075)), "Save spectrum")
            save.label.set_fontsize(13)
            save.on_clicked(lambda _event: self._on_save())
            self._save_button = save
        self.dmd_text = fig.text(0.03, 0.12, "", fontsize=12)
        self.msg = fig.text(0.03, 0.088, "", fontsize=12, va="top")     # 3 lines fit

        self.timer = fig.canvas.new_timer(interval=REDRAW_MS)
        self.timer.add_callback(self._tick)
        fig.canvas.mpl_connect("close_event", lambda _event: self.worker.stop.set())

    # -- running ---------------------------------------------------------------
    def run(self):
        """Show the window until Stop, q, its close button, or Ctrl+C. The worker
        is stopped and joined in every case, before the menu comes back."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._keymaps = {k: v for k, v in self.plt.rcParams.items()
                             if k.startswith("keymap.")}
        self.worker.start()
        self.timer.start()
        self._catch_ctrl_c()
        try:
            self.plt.show(block=True)
        finally:
            self.close()
        if self._ctrl_c.is_set():
            raise KeyboardInterrupt                    # back to the menu, as in the other modes

    def _catch_ctrl_c(self):
        """Tk can crash Python when Ctrl+C raises KeyboardInterrupt inside its
        event loop (seen on a Mac with TkAgg). So while the window is open,
        Ctrl+C only sets a flag; the timer then closes the window and run()
        raises KeyboardInterrupt. Not with the macOS backend: it handles
        Ctrl+C itself, and closing its last window from a timer can leave
        plt.show() waiting for the next mouse or key event."""
        if ("macosx" in str(self.plt.get_backend()).lower()
                or threading.current_thread() is not threading.main_thread()
                or signal.getsignal(signal.SIGINT) is not signal.default_int_handler):
            return
        self._old_sigint = signal.signal(signal.SIGINT, lambda *_: self._ctrl_c.set())

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.timer.stop()
        self.worker.stop.set()
        told = False
        while self.worker.is_alive():         # the hardware must be free for the menu
            try:
                self.worker.join(0.5)
            except KeyboardInterrupt:
                pass
            if self.worker.is_alive() and not told:
                print("  waiting for the spectrum being taken to finish ...")
                told = True
        if self._old_sigint is not None:
            signal.signal(signal.SIGINT, self._old_sigint)
            self._old_sigint = None
        # a box that was being typed in when the window closed has switched the
        # keyboard shortcuts off for every figure: switch them back on
        if getattr(self, "_keymaps", None):
            self.plt.rcParams.update(self._keymaps)
        self.state["live"] = {"nm": list(self.nm),
                              "on": [self._checked(k) for k in range(N_LINES)]}
        self.plt.close(self.fig)
        if self._save_pending:
            print("  not saved: the window closed before a spectrum with the checked "
                  "lines came")
        if self.worker.error and not self._error_shown:
            print("\n  live view: the hardware loop stopped:\n" + self.worker.error)

    def _tick(self):
        """Timer, in the GUI thread: the newest spectrum and the DMD state."""
        if self._ctrl_c.is_set():                      # Ctrl+C in the terminal
            self.plt.close(self.fig)
            return
        w = self.worker
        changed = self._dmd_state()
        latest = w.latest
        if latest is not None and latest[0] != self.drawn:
            self._show(*latest)
            self.on_screen = latest
            if self._save_pending and latest[3] == self.requested:
                self._save()                     # Save was clicked while the DMD changed
            changed = True
        if w.error and not self._error_shown:
            self._error_shown = True
            lost = " The spectrum was not saved." if self._save_pending else ""
            self._save_pending = False
            self._message("The hardware loop stopped: " + w.error.strip().splitlines()[-1]
                          + " (details in the terminal)." + lost + " Close the window.",
                          error=True)
            print("\n  live view: the hardware loop stopped:\n" + w.error)
            changed = True
        if changed:
            self.fig.canvas.draw_idle()

    def _show(self, n, wl, counts, shown, rate, *_):
        self.drawn = n
        if self.view is None:
            self.view = view_mask(self.r, self.cal)
        c = counts[self.view]
        fs = self.a.full_scale_counts
        clip = bool(clipped(c, fs)[0])
        rate = f"{rate:.1f}" if np.isfinite(rate) else "–"
        title = (f"{self.r.exposure_ms:g} ms × hw_average {self.r.hw_average}  ·  {rate} "
                 f"spectra/s  ·  brightest pixel {100 * c.max() / fs:.0f}% of full scale")
        self.ax.set_title(("CLIPPED  ·  " if clip else "") + title,
                          color="red" if clip else "black",
                          fontweight="bold" if clip else "normal")
        self.trace.set_data(wl, counts)
        self._autoscale(c)
        self._readouts(wl, counts, shown)

    def _autoscale(self, c):
        """The y axis follows the data, unless the toolbar zoomed or panned
        (then it stays put until Home)."""
        ax = self.ax
        if not ax.get_autoscaley_on():
            return
        log = ax.get_yscale() == "log"
        data = np.array([np.min(c), np.max(c)], float)
        if log:
            data = np.log10(np.clip(data, 1.0, None))
            want = data + [-0.3, 0.5]                  # / 2 below, x 3 above
            cur = np.log10(np.clip(ax.get_ylim(), 1e-3, None))
        else:
            span = max(np.ptp(data), 1.0)
            want = data + [-0.1 * span, 0.45 * span]  # headroom for the line numbers
            want[0] = max(want[0], 0.0)               # raw counts are never negative
            cur = np.array(ax.get_ylim())
        # grow at once when the data reach the line numbers (top 22 % of the axis);
        # shrink only when they use under 2/3 of it, so that the noise does not
        # make the axis jump with every spectrum
        if (data[0] < cur[0] or data[1] > cur[0] + 0.78 * np.ptp(cur)
                or np.ptp(cur) > 1.5 * np.ptp(want)):
            ax.set_ylim(*(10 ** want if log else want), auto=None)

    def _peaks(self, wl, counts, shown):
        """The peak near each checked line's calibrated wavelength:
        {line: WAITING (the line was not on the DMD for this spectrum), None (no
        peak min_signal_counts above the dark level), or a dict with centre_nm,
        fwhm_nm and peak_counts (the brightest raw pixel)}, and the dark level:
        the 10th percentile of the plotted range."""
        on = {k: self.cal.offset_for(self.nm[k]) for k in range(N_LINES) if self._on_dmd(k)}
        centre = {k: self.cal.wl_at(o) for k, o in on.items()}
        base = float(np.percentile(counts[self.view], 10))     # about the dark level
        found = {}
        for k, o in on.items():
            if o not in (shown or ()):
                found[k] = WAITING
                continue
            s = min([self.a.search_nm] + [0.5 * abs(centre[k] - c)
                                          for j, c in centre.items() if j != k])
            lo, hi = centre[k] - s, centre[k] + s
            p = find_peak(wl, counts - base, lo, hi)
            found[k] = (None if p is None or p["peak"] < self.a.min_signal_counts else
                        {"centre_nm": p["centre_nm"], "fwhm_nm": p["fwhm_nm"],
                         "peak_counts": float(counts[(wl >= lo) & (wl <= hi)].max())})
        return found, base

    def _readouts(self, wl, counts, shown):
        """Each line's row: the peak near its calibrated wavelength."""
        found, _ = self._peaks(wl, counts, shown)
        for k in range(N_LINES):
            p = found.get(k, "")
            if p is None:
                txt = "no peak here"
            elif p == WAITING:
                txt = "waiting for the DMD ..."
            elif p:
                txt = (f"measured {p['centre_nm']:.2f} nm · FWHM {p['fwhm_nm']:.1f} nm"
                       f" · peak {p['peak_counts']:.0f} counts")
            else:
                txt = ""                               # not checked
            self.readouts[k].set_text(txt)

    # -- the DMD -----------------------------------------------------------------
    def _checked(self, k):
        return bool(self.checks[k].get_status()[0])

    def _on_dmd(self, k):
        return self._checked(k) and self.nm[k] is not None

    def _update_dmd(self):
        """Ask the worker for exactly the checked lines that have a wavelength."""
        self.requested = tuple(self.cal.offset_for(self.nm[k])
                               for k in range(N_LINES) if self._on_dmd(k))
        self.worker.request(self.requested)
        for k, (line, label) in enumerate(self.marks):
            on = self._on_dmd(k)
            line.set_visible(on)
            label.set_visible(on)
            if on:
                x = self.cal.wl_at(self.cal.offset_for(self.nm[k]))
                rgb = wavelength_colour(self.nm[k])
                line.set_xdata([x, x])
                line.set_color(rgb)
                label.set_x(x)
                label.set_color(text_colour(rgb))
                label.get_bbox_patch().set_facecolor(rgb)
        self._dmd_state()
        self.fig.canvas.draw_idle()

    def _dmd_state(self):
        """'DMD now: ...' from what the worker really shows; True if it changed."""
        shown = self.worker.shown
        if shown is None:
            txt = "DMD: starting ..."
        elif not shown:
            txt = "DMD now: everything blocked (no line checked)"
        else:
            txt = (f"DMD now: {len(shown)} line{'s' if len(shown) > 1 else ''} at "
                   + ", ".join(f"{self.cal.wl_at(o):.2f}" for o in shown) + " nm")
        if shown != self.requested:
            txt += "   (changing ...)"
        if txt == self.dmd_text.get_text():
            return False
        self.dmd_text.set_text(txt)
        return True

    def _clash(self, k, nm):
        """single()'s message if line k at nm would overlap another checked line
        on the DMD, else None."""
        lines = [k] + [j for j in range(N_LINES) if j != k and self._on_dmd(j)]
        nms = [nm] + [self.nm[j] for j in lines[1:]]
        offs = [self.cal.offset_for(w) for w in nms]
        c = lines_overlap(offs, self.width)
        if c is None:
            return None
        i, j = c
        return (f"{nms[i]:g} nm (line {lines[i] + 1}) and {nms[j]:g} nm (line {lines[j] + 1}) "
                f"are only {abs(offs[i] - offs[j])} rows apart on the DMD: the "
                f"{self.width}-row lines would overlap. Choose them further apart.")

    # -- widget callbacks -----------------------------------------------------
    def _on_check(self, k):
        name = f"line {k + 1}"
        if self._checked(k):
            why = (f"{name.capitalize()} has no wavelength yet: type one in its box first."
                   if self.nm[k] is None else self._clash(k, self.nm[k]))
            if why:
                self._set_check(k, False)
                self._message(why, error=True)
                return
        self._update_dmd()
        self._message(f"{name.capitalize()} on ({self.nm[k]:g} nm)." if self._checked(k)
                      else f"{name.capitalize()} off.")

    def _on_submit(self, k, text):
        txt = text.strip()
        if txt.lower().endswith("nm"):
            txt = txt[:-2].strip()
        if not txt or txt == _fmt(self.nm[k]):
            self._set_box(k, self.nm[k])           # emptied or unchanged: nothing to do
            return
        try:
            nm = float(txt)
        except ValueError:
            nm = np.nan
        name = f"Line {k + 1}"
        keep = (f"{name} stays at {self.nm[k]:g} nm." if self.nm[k] is not None
                else f"{name} has no wavelength yet.")
        if not np.isfinite(nm):
            return self._reject(k, f"'{text.strip()}' is not a wavelength. {keep}")
        if not self.lo <= nm <= self.hi:
            return self._reject(k, f"{nm:g} nm is outside {self.lo:.1f}–{self.hi:.1f} nm. "
                                   f"{keep}")
        clash = self._clash(k, nm) if self._checked(k) else None
        if clash:
            return self._reject(k, f"{clash} {keep}")
        self.nm[k] = nm
        self._set_box(k, nm)
        self._mark_box(k, False)
        self._swatch(k)
        o = self.cal.offset_for(nm)
        self._message(f"{name}: {nm:g} nm -> offset {o:+d} rows ({self.cal.wl_at(o):.2f} nm)"
                      + ("." if self._checked(k) else "; check it to put it on the DMD."))
        if self._checked(k):
            self._update_dmd()

    def _reject(self, k, why):
        self._set_box(k, self.nm[k])                # the box shows what is in use
        self._message(why, error=True)
        self._mark_box(k, True)

    def _on_save(self):
        """Save spectrum: the spectrum on screen if it was taken with the
        checked lines on the DMD, else the first one that is (in _tick)."""
        s = self.on_screen
        if s is not None and s[3] == self.requested:
            self._save()
        elif self.worker.error:
            self._message("Not saved: the hardware loop has stopped, so no spectrum with "
                          "the checked lines will come.", error=True)
        else:
            self._save_pending = True
            self._message("Saving the next spectrum taken with the checked lines on the "
                          "DMD ...")

    def _save(self):
        """Write the spectrum on screen (taken with the checked lines on the
        DMD) to <root>/live/ as <prefix>_spectrum.csv, _meta.json and
        _window.png. No hardware: it only writes files."""
        self._save_pending = False
        n, wl, counts, shown, rate, t = self.on_screen
        found, base = self._peaks(wl, counts, shown)
        on = [k for k in range(N_LINES) if self._on_dmd(k)]
        targets = [self.nm[k] for k in on]
        offsets = [self.cal.offset_for(w) for w in targets]
        lines = []
        for k in range(N_LINES):
            o = None if self.nm[k] is None else self.cal.offset_for(self.nm[k])
            p = found.get(k)
            lines.append({"line": k + 1, "checked": self._checked(k), "on_dmd": k in on,
                          "wavelength_nm": self.nm[k], "offset_rows": o,
                          "cal_nm": None if o is None else self.cal.wl_at(o),
                          "measured": ({key: _num(v) for key, v in p.items()}
                                       if isinstance(p, dict) else None)})
        c = counts[self.view]
        fs = self.a.full_scale_counts
        st = stamp()
        meta = dict(self._meta)
        meta.update(
            stamp=st, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            spectrum_taken=datetime.fromtimestamp(t).isoformat(timespec="milliseconds"),
            spectrum_number=n, spectra_per_s=_num(rate),
            counts="raw: no background subtracted", background=None, background_frames=0,
            targets_nm=targets, offsets_rows=offsets,
            cal_nm=[self.cal.wl_at(o) for o in offsets],
            line_band_nm=[self.width * self.cal.nm_per_row(w) for w in targets],
            lines=lines, dark_level_counts=base, brightest_counts=float(c.max()),
            full_scale_counts=fs, clipped=bool(clipped(c, fs)[0]))
        desc = (f"line{'s' if len(on) > 1 else ''} " + ", ".join(str(k + 1) for k in on)
                + " on the DMD" if on else "no line on the DMD")
        folder = self.root / "live"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            pre, i = f"{st}_live", 1
            while any((folder / f"{pre}_{end}").exists()
                      for end in ("spectrum.csv", "meta.json", "window.png")):
                i += 1
                pre = f"{st}_live_{i}"               # saved twice in one second
            meta["files"] = files = {"spectrum": f"{pre}_spectrum.csv",
                                     "window": f"{pre}_window.png"}
            write_csv(folder / files["spectrum"], {"wavelength_nm": wl, "raw_counts": counts})
            (folder / f"{pre}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
            self.fig.savefig(folder / files["window"], dpi=100)
        except Exception as e:                       # the SSD unplugged, a full disk ...
            print("\n  live view: saving failed:\n" + traceback.format_exc())
            self._message(f"Not saved: {e}", error=True)
            return
        print(f"  saved: {folder / pre}_*  ({desc})")
        self._message(f"Saved ({desc}) as {pre}_* in {_short(folder)}")

    # -- widget helpers -----------------------------------------------------------
    def _set_box(self, k, nm):
        """Put nm in box k without calling back."""
        tb = self.boxes[k]
        tb.cursor_index = len(_fmt(nm))
        tb.eventson = False
        try:
            tb.set_val(_fmt(nm))
        finally:
            tb.eventson = True
        tb.cursor.set_visible(tb.capturekeystrokes)   # set_val shows it even when not typing

    def _mark_box(self, k, bad):
        tb = self.boxes[k]
        colour, hover = (BAD, BAD) if bad else self._box_colours
        if tb.color != colour:
            tb.color, tb.hovercolor = colour, hover
            tb.ax.set_facecolor(colour)
            self.fig.canvas.draw_idle()

    def _set_check(self, k, value):
        """Set checkbox k without calling back (toggling works in every
        matplotlib version)."""
        cb = self.checks[k]
        if self._checked(k) != value:
            cb.eventson = False
            try:
                cb.set_active(0)
            finally:
                cb.eventson = True

    def _swatch(self, k):
        self.swatches[k].set_facecolor(wavelength_colour(self.nm[k]))

    def _message(self, text, error=False):
        for k in range(N_LINES):                       # a red box goes with the message
            self._mark_box(k, False)                   # that explains it
        self.msg.set_text(textwrap.fill(text, 76, break_on_hyphens=False, max_lines=3,
                                        placeholder=" …"))  # clear of the two buttons
        self.msg.set_color("tab:red" if error else "0.15")
        self.fig.canvas.draw_idle()


# --------------------------------------------------------------------------- #


def _window_pyplot(a):
    """pyplot, if a window can be opened; else None, after saying why."""
    if not a.show_plots:
        print("  the live view needs a window: show_plots is false "
              "(set it true in dmd_measure.json, or --show-plots true)")
        return None
    plt = get_plt(True)
    if plt is None:
        return None
    backend = str(plt.get_backend()).lower()
    if backend in NON_INTERACTIVE or "inline" in backend:
        print(f"  the live view needs a window, but matplotlib's backend is '{backend}', "
              f"which cannot open one (no screen?)")
        return None
    return plt


def live(r, a, cal, state, root=None):
    """Menu item 3 of dmd_measure.py. Returns when the window is closed; Ctrl+C
    raises KeyboardInterrupt as in the other modes, after the hardware thread
    has stopped. Save spectrum writes to root/live/ (no button if root is None)."""
    plt = _window_pyplot(a)
    if plt is None:
        return
    ms = ask_exposure(state["exposure_ms"])
    state["exposure_ms"] = ms
    r.set_exposure(ms)
    print("  live view: Stop, q or closing the window returns to the menu")
    if root is not None:
        print(f"  Save spectrum saves to {Path(root) / 'live'}")
    LiveView(plt, r, a, cal, state, root).run()
    print("  live view closed")


if __name__ == "__main__":
    sys.exit("dmd_live.py is the live view of dmd_measure.py: run "
             "python dmd_measure.py and choose 3")
