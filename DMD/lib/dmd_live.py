#!/usr/bin/env python3
"""Live view: the spectrometer spectrum in real time while up to three DMD
lines are switched on and off in a window. Menu item 3 of dmd_measure.py:

    python dmd_measure.py [--simulate]        then  3 = live view

The exposure is asked in the terminal (Enter keeps the last one), then the
window opens:

  top        the brightest raw pixel as % of full scale (red, with CLIPPED, when it
             clips), the exposure and the spectra per second; buttons for the
             spectrum: Show counts, New background, Save spectrum
  spectrum   power per nm (nW/nm, background subtracted) against wavelength,
             over the calibrated range +- 20 nm; hatched where there is no power
             calibration. Show counts switches to the raw counts (no background
             subtracted; dashed grey line: full_scale_counts), and back. A line on
             the DMD is marked at its calibrated wavelength, with its number.
  Equal ...  three buttons: what the lines have in common (Equal lines, below)
  lines      a table with a row for each of the three lines
               ON / OFF     the DMD shows exactly the lines that are on; with none
                            it blocks everything
               set          its wavelength in nm and its power, 0 to 1 (Line power,
                            below); Enter, or a click elsewhere, applies an entry
               measured     the peak at its calibrated wavelength: centre, FWHM (full
                            width at half maximum) and power in nW (with Show counts:
                            its brightest pixel)
               made with    its mirror rows, and the mirrors in each column
  bottom     what the DMD shows now, and messages; which calibrations are in use

Blue is what is in use (a line that is on, the option chosen, the box being typed
in), yellow an entry that is not applied yet, red what was refused or is wrong.

A wavelength is accepted only inside the calibrated range, which is stated above
the boxes, and only if its line does not share mirror rows with another line that
is on. A refused entry leaves the line where it was; the box turns red and the
reason is shown at the bottom.

Power: as in the other modes (Power in dmd_measure.py), with the same power
calibration and the same window around each peak, so a line's nW here is what a
single measurement gives. Without a power calibration (power_conversion null)
the window shows raw counts only.

Equal lines: what the lines have in common.
  Equal pixel width  line_width_rows mirror rows each.
  Equal width        the FWHM on the spectrometer, in nm: the number in the box,
                     at first that of the widest line in the calibration. How many
                     rows a line needs for it is measured (Worker._set_rows), from
                     the estimate the calibration gives: more rows in the blue than
                     in the red, as a prism spreads the red less. Fewer rows don't
                     make a line narrower than the optics blur it.
  Equal power        the nW at power 1: the full power of the dimmest line; the
                     others get fewer mirrors (Line power, next). Every line with a
                     wavelength counts, on or off, so that a line keeps its power
                     while others go on and off. Only where the power calibration
                     holds. A sample in the beam counts, too: set it without one.

Line power: 1 is the line with all its mirrors (with equal power: as bright as the
dimmest line), 0.5 half that power, 0 none. Less power means fewer mirrors in every
column of the line, spread evenly along it (thin_strips in dmd_common.py), so the
line keeps its spectrum. How many it takes is measured (Worker._set_mirrors): until
the line's counts are that fraction of the complete line's, within 1 % (or half a
mirror per column). The fraction doesn't change with a sample in the beam, as every
spectrum it is made of goes through the sample. Where the line is too dim to measure
it has that fraction of its mirrors, and its row says "not corrected".

All of this is measured with the line alone on the DMD, at a shorter exposure if it
would clip, and then held: the rows and mirrors are not adjusted any more, and are
used again when the same line comes back. Choosing the same option again measures
all lines again; typing the same power again, that line.

Background: background_frames spectra, taken as in the other modes (`background`:
the DMD blocking everything, or the shutter) when the window opens, so every
exposure gets its own. New background takes it again, for when the room light
or the detector's dark level has changed; the lines go off for that moment.

Save spectrum writes the spectrum on screen to <data_dir>/live/ (the data
folder of dmd_measure.py: Desktop/DMD_data, or data_dir), as <date>_<time>_live_*:
spectrum.csv (wavelength_nm, raw_counts, and with a power calibration
background_counts, net_counts, power_nW_per_nm), meta.json (the settings, the
three lines, how they were made, the peaks measured), power_conversion.json
(which power calibration) and window.png (a picture of the window). If the DMD is
still changing to the lines that are on, it saves the first spectrum taken with
them instead.

Close, q, or closing the window returns to the menu; so does Ctrl+C in the
terminal.

Colours: a line has the approximate colour of light of its wavelength (Dan
Bruton's approximation), grey while it has no wavelength.

Threads: while the window is open, one worker thread owns the hardware (DMD
and spectrometer). It puts the newest requested pattern on the DMD (older
requests are dropped), takes a spectrum, hands it over, and repeats, at most
10 spectra per second. The window only queues requests and shows the newest
spectrum, and it redraws only its parts that changed (_Parts), so it keeps
responding while a spectrum is taken (_Patient in dmd_common.py makes the
spectrometer's driver wait in a way that allows that).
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
from typing import NamedTuple

import numpy as np

from dmd_common import (ask_exposure, clipped, get_plt, line_length, most_rows, stamp,
                        write_csv)
from dmd_measure import (NO_CONVERSION, Power, band_window, common_meta, lines_overlap,
                         load_conversion, say_warnings, search_radius, view_mask)

N_LINES = 3
TICK_MS = 20                 # the window redraws what changed this often
MIN_PERIOD_S = 0.1           # at most 10 spectra per second (the simulator is instant)
MIN_GAP_S = 0.05             # and a pause after each, so the window always gets a turn
GREY = (0.6, 0.6, 0.6)       # a line without a wavelength
BLUE = "#2f6fb5"             # in use: a line that is on, the option chosen, the box typed in
TYPED = "#fff0b3"            # a box with an entry that is not applied yet
BAD = "#f6b3b3"              # a box whose last entry was rejected
ERROR = "tab:red"            # what is wrong
SMALL = "0.4"                # small print
BUTTON = "0.91", "0.84"      # a button that is not blue, and with the mouse on it
BOX = "white", "#edf4fc"     # a box to type in, and with the mouse on it
ROWS, WIDTH, POWER = "rows", "width", "power"      # what the lines have in common
SET_SPECTRA = 2              # spectra per pattern while a line is being set
SET_TRIES = 5                # numbers of rows, or of mirrors, tried at most
SET_TOL = 0.01               # good enough: within 1 % of the power asked for
WAITING = "waiting"          # a line that is not on the DMD yet (_peaks)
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


def _lines(ks):
    """'line 1', 'lines 1 and 3' ... for the lines ks, counted from 0."""
    n = [str(k + 1) for k in ks]
    return "line " + n[0] if len(n) == 1 else f"lines {', '.join(n[:-1])} and {n[-1]}"


def _nw(v):
    """A power in nW with 4 significant digits, trailing zeros kept, so that the
    text does not change width from one spectrum to the next."""
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:#.4g}"


def _short(path, n=50):
    """path as text, or … and its last folders if it is longer than n."""
    parts = Path(path).parts
    for i in range(len(parts)):
        s = str(Path(*parts[i:])) if i == 0 else str(Path("…", *parts[i:]))
        if len(s) <= n:
            return s
    return str(Path("…", parts[-1]))


# --------------------------------------------------------------------------- #
# lines: what the window asks for, and what the DMD shows
# --------------------------------------------------------------------------- #


class Pattern(NamedTuple):
    """Lines for the DMD, as the window asks for them."""
    equal: str = ROWS       # what they have in common: ROWS, WIDTH or POWER
    nm: float = None        # with WIDTH: how wide they are (FWHM)
    lines: tuple = ()       # (offset, power 0 to 1) of each; () = block everything
    others: tuple = ()      # with POWER: the offsets of lines that are off, but count


class Shown(NamedTuple):
    """A pattern on the DMD."""
    asked: Pattern
    made: dict              # {offset: how that line is made}, see Worker._plan
    nw: float = None        # with POWER: the nW that power 1 stands for
    dimmest: int = None     #   and the offset of the line whose full power that is
    new: tuple = ()         # the offsets of lines that were measured to make it


def rows_for(nm, nm_per_row, rows, fwhm):
    """How many rows make a line nm wide (FWHM), if `rows` rows make it fwhm wide.

    The mirrors alone would make it rows x nm_per_row wide. The optics (how sharp
    one wavelength is on the DMD, the spectrometer's resolution) blur that:
    fwhm^3 = (rows x nm_per_row)^3 + blur^3, right within 3.4 % for a Gaussian blur.
    Never fewer rows than half the blur: less would only cost light, as the line
    keeps the width of the blur."""
    band = rows * nm_per_row
    if fwhm <= band:                                   # no blur to be seen
        return max(round(rows * nm / fwhm), 1)
    blur = fwhm ** 3 - band ** 3
    return max(round(max(nm ** 3 - blur, blur / 8) ** (1 / 3) / nm_per_row), 1)


def about_rows(cal, offset, nm, rows):
    """rows_for before the line has been measured: from the width the calibration's
    own line had there (cal.rows, or `rows` if it doesn't say)."""
    d, n, fwhm = cal.nm_per_row(cal.wl_at(offset)), cal.rows or rows, cal.fwhm_at(offset)
    return rows_for(nm, d, n, fwhm if np.isfinite(fwhm) else n * d)


# --------------------------------------------------------------------------- #
# the hardware thread
# --------------------------------------------------------------------------- #


class _Superseded(Exception):
    """While a line was being set, something newer to do came in."""


class Worker(threading.Thread):
    """The only thread that touches the hardware while the window is open.
    Each turn: a background (if one was asked for), the newest requested DMD
    pattern (if there is one), then one spectrum, published as `latest`. What a
    pattern's lines need that is not known yet is measured first, each line alone
    on the DMD; those spectra are not shown.
    nw(centre in nm, counts, exposure in ms): a line's power in nW; None without a
    power calibration. background: True = take one before the first spectrum."""

    def __init__(self, r, width, cal, nw=None, background=False):
        super().__init__(name="dmd-live-hardware", daemon=True)
        self.r, self.width, self.cal, self.nw = r, int(width), cal, nw
        self.length = line_length(r.a)   # mirrors in each column of a line
        # what was measured, for when the same line comes back
        self.widths = {}             # (offset, nm): what _set_rows found
        self.powers = {}             # (offset,): _full_power
        self.levels = {}             # (offset, rows, share): _set_mirrors
        self.setting = None          # (what is being measured now, offset)
        self._fresh = {}             # what _complete measured for the pattern being set
        self._ms = r.exposure_ms     # the window's exposure
        self._x = 1.5                # power = (part of the mirrors) ** x, as last measured
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._wanted = None          # a Pattern asked for and not yet taken up
        self._again = set()          # offsets of lines to be measured again
        self.shown = None            # what the DMD shows (Shown); None = something else
        self._want_background = bool(background)
        self.taking_background = False
        self.background = None       # (mean counts, when, as time.time()); None = not taken
        self.latest = None           # (number, wavelengths, counts, what the DMD showed,
                                     #  spectra/s, time it came, as time.time(),
                                     #  the background that goes with it)
        self.error = None            # the traceback, if the loop died
        self._n = 0
        self._times = deque(maxlen=10)

    def request(self, pattern, again=()):
        """Called by the window: show this Pattern next. again: the offsets of the lines
        that are to be measured even if they were before."""
        with self._lock:
            self._wanted = pattern
            self._again.update(again)

    def request_background(self):
        """Called by the window: take a new background next."""
        with self._lock:
            self._want_background = True

    def ready(self, pattern):
        """Whether everything this pattern needs is known already."""
        try:
            self._plan(pattern, lambda _what, store, _measure, *key: store[key])
        except KeyError:
            return False
        return True

    def failed(self, offset):
        """Whether something about this line could not be measured."""
        return any(key[0] == offset and found["why"]
                   for store in (self.widths, self.powers, self.levels)
                   for key, found in list(store.items()))

    def _take_background(self):
        self.taking_background = True
        try:
            self.background = (self.r.background(), time.time())
        finally:
            self.taking_background = False
        if self.r.a.background == "dmd":
            self.shown = Shown(Pattern(), {})        # it left the DMD blocking everything
        self._times.clear()                          # it would count as a slow spectrum

    def _plan(self, p, known):
        """How pattern p is made: {offset: a dict with rows, share (the part of the
        complete line's power it is to have) and what they rest on: width (_set_rows),
        full (_full_power), mirrors (_set_mirrors); None = not needed}, and with POWER
        the nW of power 1 and the offset of the dimmest line. known(what, store,
        measure, *key) gives what is in the store, or else what measure(*key) finds."""
        made, nw, dimmest = {}, None, None
        for offset, power in p.lines:
            s = made[offset] = {"rows": self.width, "share": power, "width": None,
                                "full": None, "mirrors": None}
            if p.equal == WIDTH and power > 0:
                s["width"] = known("setting the width", self.widths, self._set_rows,
                                   offset, p.nm)
                s["rows"] = s["width"]["rows"]
        if p.equal == POWER:
            full = {o: known("measuring the full power", self.powers, self._full_power, o)
                    for o in (*made, *p.others)}
            nw, dimmest = min(((f["nW"], o) for o, f in full.items() if not f["why"]),
                              default=(None, None))
            for o, s in made.items():
                s["full"] = full[o]
                if not full[o]["why"]:
                    s["share"] *= nw / full[o]["nW"]
        for o, s in made.items():
            if 0 < s["share"] < 1:
                s["mirrors"] = known("setting the power", self.levels, self._set_mirrors,
                                     o, s["rows"], s["share"])
        return made, nw, dimmest

    def _make(self, p):
        """Measure what pattern p needs, and put it on the DMD."""
        def known(what, store, measure, *key):
            if key not in store:
                self.setting = what, key[0]
                store[key] = measure(*key)
                new.append(key[0])
            return store[key]

        self._ms, self._fresh, new = self.r.exposure_ms, {}, []
        try:
            made, nw, dimmest = self._plan(p, known)
        finally:
            if self.setting:
                self.setting = None
                self._expose(self._ms)
                self._times.clear()                  # it would count as a slow spectrum
        on = {o: s for o, s in made.items() if s["share"] > 0}
        if on:
            self.r.show_lines(list(on), [s["rows"] for s in on.values()],
                              [s["mirrors"] and s["mirrors"]["mirrors"] for s in on.values()])
        else:
            self.r.show_all(False)                   # no line, or no power: block everything
        self.shown = Shown(p, made, nw, dimmest, tuple(new))

    def _expose(self, ms):
        if self.r.exposure_ms != ms:
            self.r.set_exposure(ms)
            self.r.snap()                # the first one may still have the old exposure

    def _alone(self, offset, rows, mirrors=None):
        """SET_SPECTRA spectra with only this line on the DMD; rows 0: with nothing."""
        if self.stop.is_set() or self._wanted is not None:
            raise _Superseded
        self.shown = None
        if rows:
            self.r.show_lines([offset], rows, [mirrors])
        else:
            self.r.show_all(False)
        return self.r.frames(SET_SPECTRA)

    def _complete(self, offset, rows):
        """This line alone and with all its mirrors: net (its counts, background
        subtracted), lo, hi and centre (its window, nm), fwhm, dark (that background), ms
        (its exposure: a shorter one if it clips at the window's) and why it is of no
        use (None: it is)."""
        r, a, nm, fresh = self.r, self.r.a, self.cal.wl_at(offset), self._fresh
        s = fresh.get((offset, rows))
        if s is None:
            band = rows * self.cal.nm_per_row(nm)
            search = max(a.search_nm, band)
            near = np.abs(r.wl - nm) <= search
            ms = fresh.get(("ms", offset), self._ms)
            for i in range(5):
                self._expose(ms / 4 ** i)
                full = self._alone(offset, rows)
                clips = clipped(full[:, near], a.full_scale_counts).any()
                if not clips:
                    break
            ms = fresh["ms", offset] = r.exposure_ms
            if ("dark", ms) not in fresh:
                fresh["dark", ms] = self._alone(offset, 0).mean(axis=0)
            dark = fresh["dark", ms]
            net = full.mean(axis=0) - dark
            lo, hi, centre, fwhm = band_window(r.wl, net, nm, band, a, search)
            s = fresh[offset, rows] = {
                "net": net, "lo": lo, "hi": hi, "centre": centre, "fwhm": fwhm, "dark": dark,
                "ms": ms, "why": ("it clips at full power" if clips else None
                                  if np.isfinite(fwhm) else "no peak at full power")}
        self._expose(s["ms"])
        return s

    def _set_rows(self, offset, nm):
        """Measure how many rows make this line nm wide: rows, fwhm (the width they give;
        None = not measured), limit (what keeps it from being nm, None: it is, within
        half a row) and why it was not measured.
        Never more than span nm (and 5 %): the blur only makes a line wider than its
        rows. Where the spectrometer sees it narrower than them, the spectrum changes
        so much across the line that part of it is below half of its maximum."""
        d = self.cal.nm_per_row(self.cal.wl_at(offset))
        fit = most_rows(self.r.a, offset)
        most = min(fit, ceil(1.05 * nm / d))
        rows = min(about_rows(self.cal, offset, nm, self.width), most)
        found = {"rows": rows, "fwhm": None, "limit": None, "why": None}
        too_few, too_many, tried = 0, most + 1, {}
        while len(tried) < SET_TRIES:
            s = self._complete(offset, rows)
            if s["why"]:
                return {**found, "why": s["why"]}
            w = tried[rows] = s["fwhm"]
            n = rows_for(nm, d, rows, w)
            if abs(w - nm) <= d / 2 or n == rows or (n > rows) != (w < nm):
                break                        # there, or as close as it gets
            too_few, too_many = (rows, too_many) if w < nm else (too_few, rows)
            rows = min(max(n, too_few + 1), too_many - 1)
            if rows in tried:
                break
        rows = min(tried, key=lambda i: abs(tried[i] - nm))
        w = tried[rows]
        if abs(w - nm) > max(d, 0.03 * nm):
            found["limit"] = ("its narrowest" if w > nm else
                              "the DMD ends there" if rows == fit else "uneven spectrum")
        return {**found, "rows": rows, "fwhm": w}

    def _full_power(self, offset):
        """The power of this line with line_width_rows rows and all its mirrors: nW, and
        why it has none (None: it has)."""
        s, wl = self._complete(offset, self.width), self.r.wl
        nw = self.nw(s["centre"], s["net"][(wl >= s["lo"]) & (wl <= s["hi"])].sum(), s["ms"])
        return {"nW": nw, "why": s["why"] or (None if nw > 0 else "no power calibration there")}

    def _set_mirrors(self, offset, rows, share):
        """Measure how many mirrors in each column leave this line that share of its
        power: mirrors, of (all there are), measured (the share they give; None = not
        measured), noise (of measured) and why it was not measured."""
        n_all, wl = self.length, self.r.wl
        found = {"mirrors": int(np.clip(round(share * n_all), 1, n_all - 1)), "of": n_all,
                 "measured": None, "noise": None, "why": None}
        s = self._complete(offset, rows)
        if s["why"]:
            return {**found, "why": s["why"]}
        line, far = (wl >= s["lo"]) & (wl <= s["hi"]), np.abs(wl - s["centre"])
        away = far > min(2.5 * (s["hi"] - s["lo"]), np.median(far))     # none of its light

        def area(net):                       # without what the dark level drifted since
            return float((net[line] - net[away].mean()).sum())

        full, too_few, too_many, tried, x = area(s["net"]), 0, n_all, {}, self._x
        while len(tried) < SET_TRIES:
            # x is 1 if the optics catch all the light the gaps diffract, up to 2 if none
            n = int(np.clip(round(n_all * share ** (1 / x)), 1, n_all - 1))
            if not too_few < n < too_many:
                n = round((max(too_few, 1) * too_many) ** 0.5)
            if n in tried:
                break
            net = self._alone(offset, rows, n).mean(axis=0) - s["dark"]
            p = tried[n] = area(net) / full
            noise = float(np.std(net[away]) * line.sum() ** 0.5 / full)
            if share < 3 * noise:
                return {**found, "why": "too dim to measure"}
            if abs(p / share - 1) <= max(SET_TOL, 0.5 / n):         # 0.5 / n: half a mirror
                break
            too_few, too_many = (n, too_many) if p < share else (too_few, n)
            if 0 < p < 1:
                x = float(np.clip(np.log(p) / np.log(n / n_all), 0.5, 4))
        best = min(tried, key=lambda i: abs(tried[i] - share))
        self._x = min(max(x, 1.0), 2.0)
        return {**found, "mirrors": best, "measured": tried[best], "noise": noise}

    def cycle(self):
        with self._lock:
            wanted, self._wanted = self._wanted, None
            again, self._again = self._again, set()
            background, self._want_background = self._want_background, False
        for store in (self.widths, self.powers, self.levels):
            for key in [key for key in store if key[0] in again]:
                del store[key]
        if background:
            if wanted is None and self.shown is not None:
                wanted = self.shown.asked            # the lines go back on afterwards
            self._take_background()
        if wanted is not None:
            try:
                self._make(wanted)
            except _Superseded:
                return                               # the next turn does what is newer
        counts = self.r.snap()
        self._times.append(time.monotonic())
        t = self._times
        rate = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else np.nan
        self._n += 1
        self.latest = (self._n, self.r.wl, counts, self.shown, rate, time.time(),
                       self.background)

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


class _Parts:
    """The parts of the window that change, each redrawn on its own.

    matplotlib redraws the whole window at once, which takes long enough to feel, and
    the window reacts to nothing meanwhile. Here whatever changes only marks its part;
    the timer then calls paint, which redraws the marked parts: a picture of what does
    not change there, kept from the last full redraw, and on it the artists that do."""

    def __init__(self, fig):
        self.fig = fig
        self.parts = {}             # name: (its place in the window, its artists)
        self.pictures = {}
        self.size = None            # the window's, for these pictures; None: take new ones
        self.marked = set()
        self.buttons = {}           # the axes of a button: the button, and its part
        for event in ("axes_enter_event", "axes_leave_event"):
            fig.canvas.mpl_connect(event, self._mouse)

    def add(self, name, place, artists):
        """place: x0, y0, x1, y1 in figure fractions. Full redraws leave the artists
        out (they are drawn after it, in this order); saved figures don't."""
        from matplotlib.transforms import Bbox, TransformedBbox
        fig = self.fig
        self.parts[name] = TransformedBbox(Bbox.from_extents(*place), fig.transFigure), artists
        if fig.canvas.supports_blit:
            for x in artists:
                x.set_animated(True)
                x.get_animated = lambda: not fig.canvas.is_saving()

    def mark(self, *names):
        """Have these parts redrawn; without names, the whole window."""
        if not names:
            self.size = None
        self.marked.update(names or self.parts)

    def paint(self):
        canvas = self.fig.canvas
        names, self.marked = self.marked, set()
        if names and self.size != tuple(self.fig.bbox.size):
            canvas.draw_idle()
            return
        for name in names:
            place, artists = self.parts[name]
            canvas.restore_region(self.pictures[name])
            for x in artists:
                self.fig.draw_artist(x)
            canvas.blit(place)

    def on_draw(self, _event):
        """After every full redraw, and every saved figure."""
        canvas = self.fig.canvas
        if canvas.is_saving() or not canvas.supports_blit:
            self.size = None
            return
        self.size = tuple(self.fig.bbox.size)
        for name, (place, artists) in self.parts.items():
            self.pictures[name] = canvas.copy_from_bbox(place)
            for x in artists:
                self.fig.draw_artist(x)

    def _mouse(self, event):
        """The mouse has come to a button or left it, which changes its colour."""
        if event.inaxes in self.buttons:
            self.mark(self.buttons[event.inaxes][1])

    def button(self, name, place, label, on_click):
        """A Button in this part, which is what redraws it."""
        from matplotlib.widgets import Button
        b = Button(self.fig.add_axes(place), label, color=BUTTON[0], hovercolor=BUTTON[1])
        b.drawon = False
        b.label.set_fontsize(13)
        b.on_clicked(lambda _event: on_click())
        _frame(b.ax, "0.7")
        self.buttons[b.ax] = b, name        # a button that nothing holds stops working
        return b

    def text_box(self, name, place, text, on_change, on_submit):
        """A TextBox in this part, with a blue frame while it is typed in. matplotlib's
        redraws the whole window for every key, and for every click anywhere in the window;
        this one marks its part instead."""
        from matplotlib.widgets import TextBox
        parts, canvas = self, self.fig.canvas

        class Box(TextBox):
            def begin_typing(self, *args):
                _frame(self.ax, BLUE, 2)
                super().begin_typing(*args)

            def stop_typing(self):
                _frame(self.ax)
                super().stop_typing()

            def connect_event(self, event, callback):
                def call(e):
                    canvas.draw = lambda *_a, **_k: parts.mark(name)
                    try:
                        callback(e)
                    finally:
                        del canvas.draw
                super().connect_event(event, call)

        box = Box(self.fig.add_axes(place), "", initial=text, color=BOX[0], hovercolor=BOX[1])
        box.text_disp.set_fontsize(14)
        box.on_text_change(on_change)
        box.on_submit(on_submit)
        _frame(box.ax)
        return box


def _frame(ax, colour="0.55", width=0.8):
    for spine in ax.spines.values():
        spine.set(color=colour, linewidth=width)


class LiveView:
    """The live window. Its callbacks run in the GUI (main) thread and never
    touch the hardware: they only ask the Worker for a DMD pattern."""

    def __init__(self, plt, r, a, cal, state, root=None, conv=None):
        self.plt, self.r, self.a, self.cal, self.state = plt, r, a, cal, state
        self.root = None if root is None else Path(root)    # None: no Save button
        self.width = int(a.line_width_rows)
        prev = state.get("live") or {}            # the last live view of this session
        self.nm = list(prev.get("nm") or [None] * N_LINES)
        self.on = list(prev.get("on") or [False] * N_LINES)
        self.level = list(prev.get("level") or [1.0] * N_LINES)     # power, 0 to 1
        self.equal = prev.get("equal", ROWS)      # what the lines have in common
        self.fwhm = prev.get("fwhm") or self._widest()     # with WIDTH: how wide (nm)
        self._typed = set()                       # the boxes typed in (keys of self.boxes)
        # what every save repeats (settings, hardware): taken once,
        # now, before the worker starts -- r.describe() may ask the spectrometer
        self._meta = common_meta(r, a, cal, "dmd_live", None, 1)
        self.pw = Power(conv, self._meta, a) if conv else None   # None: counts only
        self.in_power = self.pw is not None and prev.get("power", True)
        if self.pw is None and self.equal == POWER:
            self.equal = ROWS
        self.worker = Worker(r, self.width, cal, self._power if self.pw else None,
                             background=self.pw is not None)
        self.requested = None                     # the Pattern the worker was asked for
        self._told = None                         # the Shown that _say_made was about
        self.view = None                          # pixels in the plotted range
        self.drawn = 0                            # number of the spectrum on screen
        self.on_screen = None                     # that spectrum: the worker's `latest`
        self._save_pending = False                # Save clicked while the DMD was changing
        self._replacing = None                    # the background New background replaces
        self._error_shown = self._closed = False
        self._ctrl_c = threading.Event()          # Ctrl+C while the window is open
        self._old_sigint = None
        self._build()
        self._update_dmd()
        self._message("Type a wavelength in a line's box and press Enter, then switch the line on.")
        if self.pw and self.pw.warnings:
            self._message(f"The power may be off: {conv.run} was made with another setup "
                          f"than this one ("
                          + ", ".join(w.split(";")[0] for w in self.pw.warnings)
                          + "). Details in the terminal.", error=True)

    def _widest(self):
        """The width to start with: of the widest line in the calibration (of the widest
        band, if it has no widths), rounded up to 0.1 nm. No line then needs fewer rows
        than it had there."""
        cal = self.cal
        nm = cal.widest
        if not np.isfinite(nm):
            nm = self.width * np.abs(np.diff(cal.wl) / np.diff(cal.off)).max()
        return ceil(nm * 10 - 1e-6) / 10

    def _range(self):
        """The wavelengths accepted, rounded inwards to 0.1 nm so that everything the
        window calls allowed is. With equal power: where the power calibration holds,
        less 0.3 nm, as a line's centre can be measured that far from where it should be."""
        lo, hi = self.cal.lo, self.cal.hi
        if self.equal == POWER:
            lo, hi = max(lo, self.pw.conv.lo + 0.3), min(hi, self.pw.conv.hi - 0.3)
        return ceil(lo * 10 - 1e-6) / 10, floor(hi * 10 + 1e-6) / 10

    def _power(self, centre, counts, ms):
        """The power in nW of a line with these counts at this exposure."""
        return float(self.pw.per_count(centre) * counts * self.pw.t / ms)

    # -- layout ----------------------------------------------------------------
    # Top: the spectrum, and what is done with it. Middle: the lines, a table with a row for
    # each, typed on the left and measured on the right. Bottom: messages. Places in the
    # window are fractions of its width and height.
    def _build(self):
        fig = self.fig = self.plt.figure(figsize=(11, 8))
        self.parts = _Parts(fig)
        try:
            fig.canvas.manager.set_window_title("DMD live view")
        except AttributeError:
            pass
        self._build_spectrum()
        self._build_lines()
        self._build_bottom()
        self._set_unit()
        self._set_equal()
        fig.canvas.mpl_connect("draw_event", self.parts.on_draw)
        self.timer = fig.canvas.new_timer(interval=TICK_MS)
        self.timer.add_callback(self._tick)
        fig.canvas.mpl_connect("close_event", lambda _event: self.worker.stop.set())
        fig.canvas.mpl_connect("close_event", lambda _event: self.timer.stop())

    def _build_spectrum(self):
        from matplotlib import patheffects

        a, cal, fig, parts = self.a, self.cal, self.fig, self.parts
        self.head = fig.text(0.03, 0.97, "waiting for the first spectrum ...", va="center",
                             fontsize=14)
        self.subhead = fig.text(0.03, 0.943, "", va="center", fontsize=11, color=SMALL)
        parts.add("head", (0, 0.927, 0.52, 1), [self.head, self.subhead])
        tools = []
        if self.pw:
            self._unit_button = parts.button("tools", (0.53, 0.936, 0.125, 0.045), "",
                                             self._on_unit)
            tools = [self._unit_button,
                     parts.button("tools", (0.665, 0.936, 0.155, 0.045), "New background",
                                  self._on_background)]
        if self.root is not None:
            tools.append(parts.button("tools", (0.83, 0.936, 0.14, 0.045), "Save spectrum",
                                      self._on_save))
        parts.add("tools", (0.52, 0.927, 1, 1), [b.ax for b in tools])

        ax = self.ax = fig.add_axes((0.08, 0.545, 0.89, 0.365))
        ax.set_xlim(cal.lo - 20, cal.hi + 20)               # as view_mask
        ax.set_ylim(0, 1.05 * a.full_scale_counts, auto=None)   # until the first spectrum
        ax.set_xlabel("wavelength (nm)")
        ax.ticklabel_format(axis="y", scilimits=(-2, 5))    # small powers: short numbers
        self.trace, = ax.plot([], [], color="0.1", lw=1.0, zorder=3)
        self._in_counts = [                                 # shown with raw counts only
            ax.axhline(a.full_scale_counts, color="0.5", ls="--", lw=0.8, zorder=2),
            ax.text(0.995, a.full_scale_counts, "full scale",
                    transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    color="0.5", fontsize=11, clip_on=True)]
        self._in_nw = []                                    # shown with power only
        if self.pw:
            self._in_nw.append(ax.axhline(0, color="0.75", lw=0.8, zorder=1))
            conv, (x0, x1) = self.pw.conv, ax.get_xlim()
            for lo, hi in ((x0, min(conv.lo, x1)), (max(conv.hi, x0), x1)):
                if hi > lo:
                    self._in_nw += [
                        ax.axvspan(lo, hi, **{**NO_CONVERSION, "edgecolor": "0.88"}),
                        ax.text(0.5 * (lo + hi), 0.5, "no power calibration", rotation=90,
                                transform=ax.get_xaxis_transform(), ha="center",
                                va="center", color="0.4", fontsize=11, clip_on=True,
                                bbox=dict(fc="white", ec="none", pad=2))]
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
        lines, labels = zip(*self.marks)
        parts.add("plot", (0, 0.525, 1, 0.927), [*lines, self.trace, *labels])

    def _build_lines(self):
        from matplotlib.lines import Line2D

        fig, parts = self.fig, self.parts
        y, h = 0.43, 0.043
        self.equal_buttons = {
            equal: parts.button("equal", (x, y, w, h), label,
                                lambda equal=equal: self._on_equal(equal))
            for equal, label, x, w in ((ROWS, "Equal pixel width", 0.03, 0.165),
                                       (WIDTH, "Equal width", 0.205, 0.115),
                                       (POWER, "Equal power", 0.415, 0.12))}
        self.boxes = {"width": parts.text_box(
            "equal", (0.32, y, 0.055, h), _fmt(self.fwhm),
            lambda text: self._on_typed("width", text), self._on_width)}
        fig.text(0.38, y + h / 2, "nm", va="center", fontsize=12)
        self.equal_text = fig.text(0.55, y + h / 2, "", va="center", fontsize=12, color=SMALL)
        parts.add("equal", (0, y - 0.008, 1, y + h + 0.008), [
            *(b.ax for b in self.equal_buttons.values()), self.boxes["width"].ax,
            self.equal_text])

        def rule(y, x0=0.03, x1=0.97):
            fig.add_artist(Line2D((x0, x1), (y, y), color="0.8", lw=0.8))

        def head(x, name, unit="", ha="left"):
            return (fig.text(x, 0.382, name, ha=ha, va="center", fontsize=12,
                             fontweight="bold"),
                    fig.text(x, 0.361, unit, ha=ha, va="center", fontsize=10.5, color=SMALL))

        for label, x0, x1 in (("set", 0.165, 0.364), ("measured", 0.385, 0.62)):
            fig.text((x0 + x1) / 2, 0.408, label, ha="center", va="center", fontsize=10.5,
                     color=SMALL)
            rule(0.3965, x0, x1)
        head(0.0625, "On / off", ha="center")
        head(0.1265, "Line", ha="center")
        _, self.allowed_text = head(0.165, "Wavelength")
        head(0.297, "Power", "0 to 1")
        head(0.445, "Centre", "nm", "right")
        head(0.52, "FWHM", "nm", "right")
        self.power_head = head(0.62, "", "", "right")
        head(0.64, "Made with")
        parts.add("table head", (0.16, 0.35, 0.294, 0.3715), [self.allowed_text])
        rule(0.347)
        self.toggles, self.chips, self.cells = [], [], []
        for k in range(N_LINES):
            y = 0.317 - 0.06 * k
            toggle = parts.button(k, (0.03, y - h / 2, 0.065, h), "",
                                  lambda k=k: self._on_toggle(k))
            chip = fig.add_axes((0.1125, y - 0.02, 0.029, 0.04))
            chip.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
            chip.set_aspect("equal", adjustable="box")      # stays square when resized
            chip.set_navigate(False)
            chip.text(0.5, 0.47, str(k + 1), ha="center", va="center", fontsize=13,
                      fontweight="bold")
            nm = self.boxes["nm", k] = parts.text_box(
                k, (0.165, y - h / 2, 0.1, h), _fmt(self.nm[k]),
                lambda text, k=k: self._on_typed(("nm", k), text),
                lambda text, k=k: self._on_submit(k, text))
            power = self.boxes["power", k] = parts.text_box(
                k, (0.297, y - h / 2, 0.067, h), _fmt(self.level[k]),
                lambda text, k=k: self._on_typed(("power", k), text),
                lambda text, k=k: self._on_level(k, text))
            parts.add(k, (0, y - 0.0285, 0.37, y + 0.0285), [toggle.ax, chip, nm.ax, power.ax])
            self.toggles.append(toggle)
            self.chips.append(chip)
            number = dict(ha="right", va="center", fontsize=13.5)
            self.cells.append((fig.text(0.445, y, "", **number), fig.text(0.52, y, "", **number),
                               fig.text(0.62, y, "", **number),
                               fig.text(0.64, y, "", va="center", fontsize=11.5),
                               fig.text(0.64, y, "", va="center", fontsize=10)))
            self._set_toggle(k)
            self._chip(k)
            rule(y - 0.03)
        parts.add("cells", (0.37, 0.168, 1, 0.346), [c for cells in self.cells for c in cells])

    def _build_bottom(self):
        from matplotlib.patches import Rectangle

        fig, parts = self.fig, self.parts
        self.bar = fig.add_artist(Rectangle((0.03, 0.036), 0.82, 0.111, ec="0.8", lw=0.8))
        self.dmd_text = fig.text(0.04, 0.139, "", fontsize=11.5, va="top")
        self.msg = fig.text(0.04, 0.114, "", fontsize=11.5, va="top")         # 3 lines fit
        self.info = fig.text(0.03, 0.017, "", fontsize=10, va="center", color=SMALL)
        close = parts.button("bottom", (0.865, 0.062, 0.105, 0.058), "Close",
                             lambda: self.plt.close(self.fig))
        parts.add("bottom", (0, 0, 1, 0.155), [self.bar, self.dmd_text, self.msg, self.info,
                                               close.ax])

    # -- running ---------------------------------------------------------------
    def run(self):
        """Show the window until Close, q, its close button, or Ctrl+C. The worker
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
        self.state["live"] = {"nm": list(self.nm), "on": list(self.on),
                              "level": list(self.level), "power": self.in_power,
                              "equal": self.equal, "fwhm": self.fwhm}
        self.plt.close(self.fig)
        if self._save_pending:
            print("  not saved: the window closed before a spectrum with these lines came")
        if self.worker.error and not self._error_shown:
            print("\n  live view: the hardware loop stopped:\n" + self.worker.error)

    def _tick(self):
        """Timer, in the GUI thread: the newest spectrum, the DMD state, and all that
        changed since the last time."""
        if self._ctrl_c.is_set():                      # Ctrl+C in the terminal
            self.plt.close(self.fig)
            return
        w = self.worker
        self._dmd_state()
        latest = w.latest
        if latest is not None and latest[0] != self.drawn:
            self._show(*latest)
            self.on_screen = latest
            if self._replacing and latest[6] is not self._replacing:
                self._replacing = None
                self._message("New background taken.")
            if latest[3] is not self._told:
                self._told = latest[3]
                self._say_equal()
                if latest[3].new and self._asked(latest[3]):
                    self._say_made(latest[3])
            if self._save_pending and self._asked(latest[3]):
                self._save()                     # Save was clicked while the DMD changed
        if w.error and not self._error_shown:
            self._error_shown = True
            lost = " The spectrum was not saved." if self._save_pending else ""
            self._save_pending = False
            self._message("The hardware loop stopped: " + w.error.strip().splitlines()[-1]
                          + " (details in the terminal)." + lost + " Close the window.",
                          error=True)
            print("\n  live view: the hardware loop stopped:\n" + w.error)
        self.parts.paint()

    def _put(self, part, text, txt, colour=None):
        """txt in this Text (in this colour), and its part marked if that changes it."""
        colour = colour or text.get_color()
        if (txt, colour) != (text.get_text(), text.get_color()):
            text.set(text=txt, color=colour)
            self.parts.mark(part)

    def _show(self, n, wl, counts, shown, rate, _t, background):
        self.drawn = n
        if self.view is None:
            self.view = view_mask(self.r, self.cal)
        c = counts[self.view]
        fs = self.a.full_scale_counts
        clip = bool(clipped(c, fs)[0])
        top = f"{100 * c.max() / fs:.0f} % of full scale"
        self._put("head", self.head, f"CLIPPED: the brightest pixel is at {top}" if clip else
                  f"Brightest pixel: {top}", "red" if clip else "black")
        rate = f"{rate:.1f}" if np.isfinite(rate) else "–"
        self._put("head", self.subhead, f"exposure {self.r.exposure_ms:g} ms × "
                  f"{self.r.hw_average} averages  ·  {rate} spectra/s")
        found, _ = self._peaks(wl, counts, background, shown)
        y = self._nw_per_nm(wl, counts, background, found) if self.in_power else counts
        self.trace.set_data(wl, y)
        self.parts.mark("plot")
        self._autoscale(y[self.view])
        self._readouts(found, shown)
        info = f"wavelengths: calibration {self.cal.path.parent.name}  ·  "
        if self.pw:
            c = self.pw.conv
            info += (f"power: {c.run} ({c.lo:.1f}–{c.hi:.1f} nm, {c.rms_pct:.1f} % rms)  ·  "
                     f"background taken {time.strftime('%H:%M', time.localtime(background[1]))}")
        else:
            info += "no power calibration: counts only"
        self._put("bottom", self.info, info)

    def _autoscale(self, y):
        """The y axis follows the data, unless the toolbar zoomed or panned
        (then it stays put until Home)."""
        ax = self.ax
        y = y[np.isfinite(y)]                         # NaN: no power calibration there
        if not ax.get_autoscaley_on() or not y.size:
            return
        log = ax.get_yscale() == "log"
        data = np.array([np.min(y), np.max(y)], float)
        if log:
            if data[1] <= 0:
                return
            # net power goes through zero: 4 decades below the highest pixel
            data = np.log10(np.clip(data, 1e-4 * data[1] if self.in_power else 1.0, None))
            want = data + [-0.3, 0.5]                  # / 2 below, x 3 above
            cur = np.log10(np.clip(ax.get_ylim(), 1e-3, None))
        else:
            span = max(np.ptp(data), 1e-9 if self.in_power else 1.0)
            want = data + [-0.1 * span, 0.45 * span]  # headroom for the line numbers
            if not self.in_power:
                want[0] = max(want[0], 0.0)           # raw counts are never negative
            cur = np.array(ax.get_ylim())
        # grow at once when the data reach the line numbers (top 22 % of the axis);
        # shrink only when they use under 2/3 of it, so that the noise does not
        # make the axis jump with every spectrum
        if (data[0] < cur[0] or data[1] > cur[0] + 0.78 * np.ptp(cur)
                or np.ptp(cur) > 1.5 * np.ptp(want)):
            ax.set_ylim(*(10 ** want if log else want), auto=None)
            self.parts.mark()                     # the numbers on the axis are in no part

    def _peaks(self, wl, counts, background, shown):
        """The peak near the calibrated wavelength of each line that is on:
        {line: WAITING (the line was not on the DMD for this spectrum), None (no
        peak min_signal_counts above the background), or a dict with centre_nm,
        fwhm_nm and peak_counts (the brightest raw pixel); with a power
        calibration also power_nW (NaN outside its range), the window it is
        summed over, and whether that overlaps another line's or clips}, and
        the dark level: the 10th percentile of the plotted range, used when
        there is no background."""
        on = {k: self._offset(k) for k in range(N_LINES)
              if self._on_dmd(k) and self.level[k] > 0}
        centre = {k: self.cal.wl_at(o) for k, o in on.items()}
        same = shown.asked[:2] == self.requested[:2]           # equal in the same way
        base = float(np.percentile(counts[self.view], 10))     # about the dark level
        net = counts - (base if background is None else background[0])
        found = {}
        for k, o in on.items():
            if not same or (o, self.level[k]) not in shown.asked.lines:
                found[k] = WAITING
                continue
            band = shown.made[o]["rows"] * self.cal.nm_per_row(self.nm[k])
            s = search_radius(self.a, centre[k], centre.values(), band)
            lo, hi, c, fwhm = band_window(wl, net, centre[k], band, self.a, s)
            if not np.isfinite(fwhm):
                found[k] = None
                continue
            near = (wl >= centre[k] - s) & (wl <= centre[k] + s)
            found[k] = {"centre_nm": c, "fwhm_nm": fwhm,
                        "peak_counts": float(counts[near].max())}
            if self.pw:
                m = (wl >= lo) & (wl <= hi)
                found[k].update(
                    power_nW=float(self.pw.per_count(c) * net[m].sum()),
                    window_lo_nm=lo, window_hi_nm=hi, windows_overlap=False,
                    clipped=bool(clipped(counts[m], self.a.full_scale_counts)[0]))
        if self.pw:
            peaks = [p for p in found.values() if isinstance(p, dict)]
            for p in peaks:
                p["windows_overlap"] = any(
                    q is not p and p["window_lo_nm"] < q["window_hi_nm"]
                    and q["window_lo_nm"] < p["window_hi_nm"] for q in peaks)
        return found, base

    def _nw_per_nm(self, wl, counts, background, found):
        """The spectrum in nW/nm, as in the other modes: the pixels of a line's
        window take the factor at its centre, so that their sum is the line's nW."""
        windows = [(p["window_lo_nm"], p["window_hi_nm"], p["centre_nm"])
                   for p in found.values() if isinstance(p, dict)]
        return self.pw.pixel_scale(wl, windows)[0] * (counts - background[0])

    def _readouts(self, found, shown):
        """The right half of the table: the peak near each line's calibrated wavelength, how
        the line is made, and under that what else there is to know (red: what is wrong)."""
        for k, cells in enumerate(self.cells):
            p = found.get(k)
            centre, fwhm, power, made, notes, wrong = "", "", "", "", [], []
            if self.nm[k] is None:
                notes = ["type its wavelength and press Enter"]
            elif self._on_dmd(k) and self.level[k] <= 0:
                made, notes = "no mirrors", ["power 0"]
            elif p == WAITING:
                notes = ["waiting for the DMD ..."]
            elif k in found:
                made, notes, wrong = self._made_text(shown.made[self._offset(k)])
                centre = fwhm = power = "–"
                if p is None:
                    wrong = ["no peak here"]
                else:
                    centre = f"{p['centre_nm']:.2f}"
                    fwhm = f"{p['fwhm_nm']:.{2 if self.equal == WIDTH else 1}f}"
                    if not self.in_power:
                        power = f"{p['peak_counts']:.0f}"
                    elif np.isfinite(p["power_nW"]):
                        power = _nw(p["power_nW"])
                        if p["clipped"]:
                            wrong = ["CLIPPED: the power reads too low"]
                        elif p["windows_overlap"]:
                            wrong = ["overlaps a neighbour: the power reads too high"]
                    else:
                        notes = notes or ["no power calibration here"]
            note = wrong[0] if wrong else " · ".join(notes)
            for cell, txt in zip(cells, (centre, fwhm, power, made)):
                self._put("cells", cell, txt)
            self._put("cells", cells[4], note, ERROR if wrong else SMALL)
            y, dy = cells[0].get_position()[1], 0.0125 if made and note else 0
            cells[3].set_y(y + dy)
            cells[4].set_y(y - dy)

    @staticmethod
    def _made_text(s):
        """How a line is made: its rows and mirrors, what to know about that, what is wrong."""
        width, full, m, notes, wrong = s["width"], s["full"], s["mirrors"], [], []
        if width and width["why"]:
            wrong.append(f"width not measured: {width['why']}")
        elif width and width["limit"]:
            notes.append(width["limit"])
        if full and full["why"]:
            wrong.append(f"not equal: {full['why']}")
        elif full and s["share"] == 1:
            notes.append("the dimmest line")
        if m and m["why"]:
            wrong.append(f"not corrected: {m['why']}")
        elif m:
            noise = f" ± {m['noise']:.1g}" if m["noise"] > 0.02 * s["share"] else ""
            notes.append(f"{m['measured']:.3g}{noise} of full power")
        return (f"{s['rows']} rows · "
                + (f"{m['mirrors']} of {m['of']} mirrors" if m else "all mirrors")), notes, wrong

    def _say_made(self, shown):
        """Once lines have been measured: how they are made now, or what went wrong."""
        p, bad = shown.asked, []
        on = {k: shown.made[self._offset(k)] for k in range(N_LINES) if self._on_dmd(k)}
        if p.equal == ROWS:                            # each line for itself
            on = {k: s for k, s in on.items() if self._offset(k) in shown.new}

        def which(part, what):
            """{what is noted there: the lines it is noted for}"""
            notes = {}
            for k, s in on.items():
                if s[part] and s[part][what]:
                    notes.setdefault(s[part][what], []).append(k)
            return notes.items()

        for why, ks in which("width", "why"):
            bad.append(f"The width of {_lines(ks)} could not be measured: {why}. The rows are "
                       f"what the calibration suggests.")
        for why, ks in which("full", "why"):
            bad.append(f"Not equal to the others: {_lines(ks)}, {why}.")
        for why, ks in which("mirrors", "why"):
            bad.append(f"The power of {_lines(ks)} is not corrected: {why}. That part of the "
                       f"mirrors is on.")
        if bad:
            bad.append("To try again, switch the line off and on, or use another exposure.")
        for limit, ks in which("width", "limit"):
            got = ", ".join(f"line {k + 1} ({on[k]['width']['fwhm']:.2f} nm with "
                            f"{on[k]['rows']} rows)" for k in ks)
            bad.append(f"Not {p.nm:g} nm wide: {got}. " + {
                "its narrowest": "Fewer rows don't make a line narrower than the optics blur "
                                 "it.",
                "uneven spectrum": f"The rows span {p.nm:g} nm, but the spectrum is so uneven "
                                   f"there that part of the line is below half its maximum.",
                "the DMD ends there": "The DMD ends there."}[limit])
        rows = {k: s["rows"] for k, s in on.items() if s["share"] > 0}
        c = lines_overlap([self._offset(k) for k in rows], list(rows.values()))
        if c:                                          # _clash had only estimated the rows
            i, j = (list(rows)[x] for x in c)
            bad.append(f"{_lines((i, j)).capitalize()} overlap on the DMD: they turned out to "
                       f"need {rows[i]} and {rows[j]} rows.")
        if bad:
            self._message(" ".join(bad), error=True)
        elif self.msg.get_color() == ERROR:
            return                                     # it explains a red box
        elif p.equal == POWER and shown.nw:
            dimmest = [k for k in range(N_LINES) if self.nm[k] is not None
                       and self._offset(k) == shown.dimmest]
            self._message(f"Equal power: every line now has {_nw(shown.nw)} nW at power 1, the "
                          f"full power of {_lines(dimmest)}.")
        elif p.equal == WIDTH and rows:
            self._message(f"Equal width, {p.nm:g} nm: " + ", ".join(
                f"line {k + 1} has {n} rows" for k, n in rows.items()) + ".")
        elif p.equal == ROWS and on:
            self._message(" ".join(
                f"Line {k + 1}: power {self.level[k]:g} set, with {s['mirrors']['mirrors']} of "
                f"the {s['mirrors']['of']} mirrors in each column." for k, s in on.items()))

    # -- power or counts ---------------------------------------------------------
    def _set_unit(self):
        """The axis, its marks and the button for power or raw counts."""
        self.ax.set_ylabel("power (nW/nm)" if self.in_power else "raw counts")
        for artist in self._in_nw:
            artist.set_visible(self.in_power)
        for artist in self._in_counts:
            artist.set_visible(not self.in_power)
        for text, txt in zip(self.power_head, ("Power", "nW") if self.in_power else
                             ("Peak", "counts")):
            text.set_text(txt)
        if self.pw:
            self._unit_button.label.set_text("Show counts" if self.in_power else "Show power")

    def _on_unit(self):
        self.in_power = not self.in_power
        self._set_unit()
        self.ax.set_autoscaley_on(True)            # a y zoom means nothing in the other unit
        if self.on_screen is not None:
            self._show(*self.on_screen)
        self.parts.mark()

    def _on_background(self):
        if self.worker.error:
            self._message("No new background: the hardware loop has stopped.", error=True)
            return
        self._replacing = self.worker.background
        self.worker.request_background()
        self._message("Taking a new background: the lines go off for a moment ...")

    # -- the DMD -----------------------------------------------------------------
    def _on_dmd(self, k):
        return self.on[k] and self.nm[k] is not None

    def _offset(self, k):
        return self.cal.offset_for(self.nm[k])

    def _asked(self, shown):
        """Whether this (a Shown, or None) is what the window asks for now."""
        return shown is not None and shown.asked == self.requested

    def _update_dmd(self, again=()):
        """Ask the worker for exactly the lines that are on; again: those to be measured
        even if they were before. Whether it has to measure."""
        on = [k for k in range(N_LINES) if self._on_dmd(k)]
        lo, hi = self._range()
        others = [self._offset(k) for k in range(N_LINES)
                  if self.nm[k] is not None and k not in on and lo <= self.nm[k] <= hi]
        self.requested = Pattern(
            self.equal, self.fwhm if self.equal == WIDTH else None,
            tuple((self._offset(k), self.level[k]) for k in on),
            tuple(others) if self.equal == POWER else ())
        again = [self._offset(k) for k in again if self.nm[k] is not None]
        measure = bool(again) or not self.worker.ready(self.requested)
        self.worker.request(self.requested, again)
        for k, (line, label) in enumerate(self.marks):
            on = self._on_dmd(k)
            line.set_visible(on)
            label.set_visible(on)
            if on:
                x = self.cal.wl_at(self._offset(k))
                rgb = wavelength_colour(self.nm[k])
                line.set_xdata([x, x])
                line.set_color(rgb)
                label.set_x(x)
                label.set_color(text_colour(rgb))
                label.get_bbox_patch().set_facecolor(rgb)
        self.parts.mark("plot")
        if self.on_screen is not None:
            self._show(*self.on_screen)        # the lines that change now wait for the DMD
        self._dmd_state()
        self._say_equal()
        return measure

    def _dmd_state(self):
        """'DMD now: ...' from what the worker really shows."""
        shown, setting = self.worker.shown, self.worker.setting
        lines = shown.asked.lines if shown else ()
        if setting:
            txt = f"DMD: {setting[0]} of the {self.cal.wl_at(setting[1]):.2f} nm line ..."
        elif self.worker.taking_background:
            txt = "DMD: lines off for the background ..."
        elif shown is None:
            txt = "DMD: starting ..."
        elif not any(power > 0 for _, power in lines):
            txt = ("DMD now: everything blocked ("
                   + ("power 0" if lines else "no line is on") + ")")
        else:
            nms = [f"{self.cal.wl_at(o):.2f}" for o, power in lines if power > 0]
            txt = (f"DMD now: {len(nms)} line{'s' if len(nms) > 1 else ''} at "
                   + ", ".join(nms) + " nm")
        if not (setting or self.worker.taking_background or self._asked(shown)):
            txt += "   (changing ...)"
        self._put("bottom", self.dmd_text, txt)

    def _rows(self, offset):
        """How many rows a line there gets: as measured, or before that about how many."""
        if self.equal != WIDTH:
            return self.width
        found = self.worker.widths.get((offset, self.fwhm))
        return found["rows"] if found else about_rows(self.cal, offset, self.fwhm, self.width)

    def _clash(self, first=None, nm=None):
        """Why the lines that are on, and line `first` at nm, can't be on the DMD together,
        as single() says it; None if they can."""
        nms = {} if first is None else {first: nm}
        nms.update({k: self.nm[k] for k in range(N_LINES) if k != first and self._on_dmd(k)})
        offs = {k: self.cal.offset_for(w) for k, w in nms.items()}
        rows = {k: self._rows(o) for k, o in offs.items()}
        lo, hi = self._range()
        for k in nms:
            if not lo <= nms[k] <= hi:
                return (f"Equal power works from {lo:.1f} to {hi:.1f} nm, where the power "
                        f"calibration holds, and line {k + 1} is at {nms[k]:g} nm.")
            if self.equal == WIDTH and rows[k] > most_rows(self.a, offs[k]):
                return (f"At {nms[k]:g} nm (line {k + 1}) a line {self.fwhm:g} nm wide does not "
                        f"fit on the DMD.")
        c = lines_overlap(list(offs.values()), list(rows.values()))
        if c is None:
            return None
        i, j = (list(nms)[x] for x in c)
        return (f"{nms[i]:g} nm (line {i + 1}) and {nms[j]:g} nm (line {j + 1}) "
                f"are only {abs(offs[i] - offs[j])} rows apart on the DMD: "
                + (f"lines {self.fwhm:g} nm wide (about {rows[i]} and {rows[j]} rows) would "
                   f"overlap. Choose them further apart, or a smaller width."
                   if self.equal == WIDTH else
                   f"the {self.width}-row lines would overlap. Choose them further apart."))

    # -- widget callbacks -----------------------------------------------------
    def _on_toggle(self, k):
        name, on = f"Line {k + 1}", not self.on[k]
        if on and self.nm[k] is None:
            return self._refuse(("nm", k), f"{name} has no wavelength yet: type one in its box "
                                           f"first.")
        why = self._clash(k, self.nm[k]) if on else None
        if why:
            return self._message(why, error=True)
        self.on[k] = on
        self._set_toggle(k)
        # what could not be measured may work this time
        failed = on and self.worker.failed(self._offset(k))
        self._update_dmd(again=[k] if failed else ())
        power = "" if self.level[k] == 1 else f", power {self.level[k]:g}"
        self._message(f"{name} is on ({self.nm[k]:g} nm{power})." if on else f"{name} is off.")

    def _in_use(self, box):
        """What this box stands for now, as its text."""
        if box == "width":
            return _fmt(self.fwhm)
        what, k = box
        return _fmt((self.nm if what == "nm" else self.level)[k])

    def _on_typed(self, box, text):
        self._typed.add(box)
        self._mark(box, None if text.strip() == self._in_use(box) else TYPED)

    def _entry(self, box, text):
        """The entry of a box (Enter, or a click elsewhere): its text, and whether it was typed
        in at all. The box shows what is in use again, until the new entry is accepted."""
        typed = box in self._typed
        self._typed.discard(box)
        self._set_text(box, self._in_use(box))
        if self.boxes[box].color == TYPED:             # a red box stays with its message
            self._mark(box)
        txt = text.strip()
        if box != "width" and box[0] == "power" or not txt.lower().endswith("nm"):
            return txt, typed
        return txt[:-2].strip(), typed

    def _refuse(self, box, why):
        self._message(why, error=True)
        self._mark(box, BAD)

    def _on_submit(self, k, text):
        box, name = ("nm", k), f"Line {k + 1}"
        txt, _ = self._entry(box, text)
        if not txt and self.nm[k] is not None and not self.on[k]:
            self.nm[k] = None                      # it then doesn't count for equal power
            self._set_text(box, "")
            self._chip(k)
            self._message(f"{name} has no wavelength now.")
            self._update_dmd()
            return
        if not txt or txt == _fmt(self.nm[k]):
            return                                 # emptied or unchanged: nothing to do
        try:
            nm = float(txt)
        except ValueError:
            nm = np.nan
        keep = (f"{name} stays at {self.nm[k]:g} nm." if self.nm[k] is not None
                else f"{name} has no wavelength yet.")
        lo, hi = self._range()
        if not np.isfinite(nm):
            return self._refuse(box, f"'{text.strip()}' is not a wavelength. {keep}")
        if not lo <= nm <= hi:
            return self._refuse(box, f"{nm:g} nm is outside {lo:.1f}–{hi:.1f} nm"
                                + (", where the power calibration holds" if
                                   self.equal == POWER else "") + f". {keep}")
        clash = self._clash(k, nm) if self.on[k] else None
        if clash:
            return self._refuse(box, f"{clash} {keep}")
        self.nm[k] = nm
        self._set_text(box, _fmt(nm))
        self._chip(k)
        self._message(f"{name}: {nm:g} nm" + ("." if self.on[k] else
                                              "; switch it on to put it on the DMD."))
        self._update_dmd()

    def _on_level(self, k, text):
        box, name, old = ("power", k), f"Line {k + 1}", _fmt(self.level[k])
        txt, typed = self._entry(box, text)
        if not txt or not typed and txt == old:
            return                                     # emptied or unchanged: nothing to do
        try:
            level = round(float(txt), 4)
        except (ValueError, OverflowError):
            level = np.nan
        why = None
        if not 0 <= level <= 1:                        # also NaN
            why = f"'{txt}' is not a power from 0 to 1 (1 = the line with all its mirrors)."
        elif 0 < level < 1 and self.worker.length is None:
            why = "A line's power can only be set with orientation 0 or 90."
        if why:
            return self._refuse(box, f"{why} {name} stays at {old}.")
        again = [k] if level == self.level[k] and 0 < level else []     # typed once more
        self.level[k] = level
        self._set_text(box, _fmt(level))
        measure = self._update_dmd(again)
        self._message(f"{name}: power {level:g}" + (
            "; switch it on to put it on the DMD." if not self.on[k] else
            ". Measuring how many mirrors that takes: the line is alone on the DMD for a "
            "moment ..." if measure else "."))

    def _on_equal(self, equal, fwhm=None):
        """What the lines have in common: one of the three buttons, or a width typed in
        its box (fwhm). Chosen again: everything is measured again. Why not, if it can't
        be."""
        old = self.equal, self.fwhm
        why = None
        if equal == POWER and self.pw is None:
            why = ("Equal power needs a power calibration: run calibrate_power.py, or see "
                   "power_conversion in dmd_measure.json.")
        elif equal == POWER and self.worker.length is None:
            why = "Equal power needs lines that can be thinned: orientation 0 or 90."
        else:
            self.equal, self.fwhm = equal, fwhm or self.fwhm
            why = self._clash()
        if why:
            self.equal, self.fwhm = old
            self._message(why, error=True)
            return why
        again = (self.equal, self.fwhm) == old and equal != ROWS
        self._set_equal()
        measure = self._update_dmd(range(N_LINES) if again else ())
        alone = " Measuring, each line alone on the DMD for a moment ..." if measure else ""
        if equal == ROWS:
            self._message(f"Equal pixel width: every line is {self.width} rows wide." + alone)
        elif equal == WIDTH:
            self._message(f"Equal width: every line gets as many rows as make it {self.fwhm:g} "
                          f"nm wide on the spectrometer (FWHM)." + alone)
        else:
            self._message("Equal power: every line gets the power of the dimmest one, on or off. "
                          "The spectrometer measures it, so have no sample in the beam now."
                          + alone)
        return None

    def _on_width(self, text):
        txt, typed = self._entry("width", text)
        if not txt or not typed:
            return
        try:
            nm = round(float(txt), 2)
        except (ValueError, OverflowError):
            nm = np.nan
        if not 0 < nm < np.inf:                        # also NaN
            self._refuse("width", f"'{text.strip()}' is not a width in nm. It stays at "
                                  f"{self.fwhm:g} nm.")
        elif self._on_equal(WIDTH, nm):
            self._mark("width", BAD)
        else:
            self._set_text("width", _fmt(self.fwhm))

    def _set_equal(self):
        """The three buttons, and what the option in use allows."""
        for equal, button in self.equal_buttons.items():
            self._set_button(button, "equal", equal == self.equal)
        lo, hi = self._range()
        self._put("table head", self.allowed_text, f"{lo:.1f}–{hi:.1f} nm")
        self._say_equal()

    def _say_equal(self):
        """What the option in use gives, next to the buttons."""
        shown = self._told
        nw = shown.nw if self._asked(shown) else None
        self._put("equal", self.equal_text, {
            ROWS: f"every line {self.width} rows wide",
            WIDTH: f"every line {self.fwhm:g} nm wide (FWHM)",
            POWER: (f"every line {_nw(nw)} nW at power 1" if nw else
                    "every line as bright as the dimmest one")}[self.equal])

    def _on_save(self):
        """Save spectrum: the spectrum on screen if it was taken with the lines
        that are on now, else the first one that is (in _tick)."""
        if self.on_screen is not None and self._asked(self.on_screen[3]):
            self._save()
        elif self.worker.error:
            self._message("Not saved: the hardware loop has stopped, so no spectrum with "
                          "these lines will come.", error=True)
        else:
            self._save_pending = True
            self._message("Saving the first spectrum with these lines on the DMD ...")

    def _save(self):
        """Write the spectrum on screen (taken with the lines that are on
        now) to <root>/live/ as <prefix>_spectrum.csv, _meta.json, _window.png
        and, with a power calibration, _power_conversion.json. No hardware: it
        only writes files."""
        self._save_pending = False
        n, wl, counts, shown, rate, t, background = self.on_screen
        found, base = self._peaks(wl, counts, background, shown)
        on = [k for k in range(N_LINES) if self._on_dmd(k) and self.level[k] > 0]
        targets = [self.nm[k] for k in on]
        offsets = [self.cal.offset_for(w) for w in targets]
        lines = []
        for k in range(N_LINES):
            o = None if self.nm[k] is None else self._offset(k)
            p = found.get(k)
            s = shown.made.get(o) if self._on_dmd(k) else None
            d = {"line": k + 1, "checked": self.on[k], "on_dmd": k in on,
                 "wavelength_nm": self.nm[k], "offset_rows": o,
                 "cal_nm": None if o is None else self.cal.wl_at(o),
                 "power_fraction": self.level[k]}
            if s:
                width, full, m = (s[key] or {} for key in ("width", "full", "mirrors"))
                d.update(rows=s["rows"], fwhm_alone_nm=width.get("fwhm"),
                         width_note=width.get("why") or width.get("limit"),
                         full_power_nW=_num(full.get("nW")), full_power_note=full.get("why"),
                         share_of_full_power=s["share"], share_measured=m.get("measured"),
                         share_noise=m.get("noise"), share_not_corrected=m.get("why"),
                         mirrors_per_column=m.get("mirrors", self.worker.length
                                                  if s["share"] > 0 else 0),
                         mirrors_per_column_full=self.worker.length)
            d["measured"] = ({key: v if isinstance(v, bool) else _num(v)
                              for key, v in p.items()} if isinstance(p, dict) else None)
            lines.append(d)
        c = counts[self.view]
        fs = self.a.full_scale_counts
        st = stamp()
        meta = dict(self._meta)
        meta.update(
            stamp=st, created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            spectrum_taken=datetime.fromtimestamp(t).isoformat(timespec="milliseconds"),
            spectrum_number=n, spectra_per_s=_num(rate),
            counts="raw_counts: no background subtracted",
            targets_nm=targets, offsets_rows=offsets,
            cal_nm=[self.cal.wl_at(o) for o in offsets],
            line_band_nm=[shown.made[o]["rows"] * self.cal.nm_per_row(w)
                          for o, w in zip(offsets, targets)],
            lines_equal=self.equal, equal_width_nm=shown.asked.nm, equal_power_nW=shown.nw,
            lines=lines, dark_level_counts=base, brightest_counts=float(c.max()),
            full_scale_counts=fs, clipped=bool(clipped(c, fs)[0]),
            window_shows="power" if self.in_power else "raw counts")
        cols = {"wavelength_nm": wl, "raw_counts": counts}
        if self.pw:
            meta["background_taken"] = datetime.fromtimestamp(background[1]).isoformat(
                timespec="milliseconds")
            cols.update(background_counts=background[0], net_counts=counts - background[0],
                        power_nW_per_nm=self._nw_per_nm(wl, counts, background, found))
        else:
            meta.update(background=None, background_frames=0)
        desc = (f"line{'s' if len(on) > 1 else ''} " + ", ".join(str(k + 1) for k in on)
                + " on the DMD" if on else "no line on the DMD")
        folder = self.root / "live"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            pre, i = f"{st}_live", 1
            while any((folder / f"{pre}_{end}").exists()
                      for end in ("spectrum.csv", "meta.json", "window.png",
                                  "power_conversion.json")):
                i += 1
                pre = f"{st}_live_{i}"               # saved twice in one second
            meta["files"] = files = {"spectrum": f"{pre}_spectrum.csv",
                                     "window": f"{pre}_window.png"}
            write_csv(folder / files["spectrum"], cols)
            if self.pw:
                files["power"] = f"{pre}_power_conversion.json"
                self.pw.record(folder / files["power"],
                               f"{files['spectrum']}: power_nW_per_nm; {pre}_meta.json: "
                               f"power_nW of each line")
            (folder / f"{pre}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
            self.fig.savefig(folder / files["window"], dpi=100)
        except Exception as e:                       # the SSD unplugged, a full disk ...
            print("\n  live view: saving failed:\n" + traceback.format_exc())
            self._message(f"Not saved: {e}", error=True)
            return
        print(f"  saved: {folder / pre}_*  ({desc})")
        self._message(f"Saved ({desc}) as {pre}_* in {_short(folder)}")

    # -- widget helpers -----------------------------------------------------------
    def _set_text(self, box, txt):
        """Put txt in this box without calling back."""
        tb = self.boxes[box]
        tb.cursor_index = len(txt)
        tb.eventson = False
        try:
            tb.set_val(txt)
        finally:
            tb.eventson = True
        tb.cursor.set_visible(tb.capturekeystrokes)   # set_val shows it even when not typing

    def _mark(self, box, colour=None):
        """This box in this colour (TYPED, BAD), or as usual."""
        tb = self.boxes[box]
        colours = (colour, colour) if colour else BOX
        if tb.color != colours[0]:
            tb.color, tb.hovercolor = colours
            tb.ax.set_facecolor(tb.color)
            self.parts.mark("equal" if box == "width" else box[1])

    def _set_button(self, button, part, active):
        """This button blue (in use) or grey."""
        button.color, button.hovercolor = (BLUE, BLUE) if active else BUTTON
        button.ax.set_facecolor(button.color)
        button.label.set_color("white" if active else "black")
        self.parts.mark(part)

    def _set_toggle(self, k):
        self.toggles[k].label.set_text("ON" if self.on[k] else "OFF")
        self._set_button(self.toggles[k], k, self.on[k])

    def _chip(self, k):
        """The square with the line's number, in the line's colour."""
        rgb = wavelength_colour(self.nm[k])
        self.chips[k].set_facecolor(rgb)
        self.chips[k].texts[0].set_color(text_colour(rgb))
        self.parts.mark(k)

    def _message(self, text, error=False):
        for box, tb in self.boxes.items():             # a red box goes with the message
            if tb.color == BAD:                        # that explains it
                self._mark(box)
        self.msg.set_text(textwrap.fill(text, 98, break_on_hyphens=False, max_lines=3,
                                        placeholder=" …"))
        self.msg.set_color(ERROR if error else "0.15")
        self.bar.set_facecolor("#fdeeee" if error else "0.965")
        self.parts.mark("bottom")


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
    conv = load_conversion(a, cal.path)
    print("  live view: Close, q or closing the window returns to the menu")
    if root is not None:
        print(f"  Save spectrum saves to {Path(root) / 'live'}")
    view = LiveView(plt, r, a, cal, state, root, conv)
    if view.pw:
        print(f"  power: {conv.describe()}\n         ({conv.chosen})")
        say_warnings(view.pw.warnings, indent="         ")
        if view.pw.simulated:
            print("  (simulated: the conversion is for the real setup, so these nW only "
                  "rehearse the window)")
    view.run()
    print("  live view closed")


if __name__ == "__main__":
    sys.exit("dmd_live.py is the live view of dmd_measure.py: run "
             "python dmd_measure.py and choose 3")
