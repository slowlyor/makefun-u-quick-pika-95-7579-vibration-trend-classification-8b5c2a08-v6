#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every ``*.in`` file in MAKEFUN_INPUT_DIR (default ``/input``).  Each
file holds one UTF-8 JSON line ``{"timestamps": [...], "values": [...]}``
and a matching ``*.out`` file with one JSON line
``{"label": ..., "onset_time": ...}`` is written to MAKEFUN_OUTPUT_DIR
(default ``/output``), using the same stem.

Method, in outline
------------------
* Work in log10 amplitude, so multiplicative changes become additive.
* Drop the low "floor" readings logged while the sensor is inactive:
  on the sorted log values the floor is a tight cluster separated from
  the active readings by the largest clear gap.  Glitches are isolated
  readings far from both neighbouring levels and are dropped for the
  trend fit, but they still count as active readings for the
  insufficient-data rules (rules A/B/C of the brief).
* Bin the clean active readings (median log level per time bin), smooth
  the bin levels with a 3-bin running median, and fit a piecewise-linear
  trend with 1..4 segments, chosen by a BIC-style penalty that is
  strong enough that noise wiggles do not earn a segment.  The segment
  pattern decides the label: a bump that returns near the baseline is a
  spike, a final segment that keeps rising is a sustained rise, a final
  flat segment at a new level is a step, and no significant departure is
  no change.
* Onset is the first breakpoint where the fitted level has departed
  substantially from the baseline (a small pre-onset drift does not
  count), refined by a two-piece kink fit over the two segments around
  it; when several kink positions fit almost equally well the earliest
  is preferred, so a gentle first stage of a two-stage rise is not
  mistaken for the later, steeper stage.
* A change is only accepted when the brief's confirmation counts hold
  (>= 6 active readings spanning >= 10 days before onset, >= 7 spanning
  >= 14 days after).  A clear departure confined to the last 2..5
  elevated readings is rule C: insufficient data.

Standard library only; deterministic; no network, no randomness.
"""

import json
import math
import os
from pathlib import Path

# --- tunables (fixed; chosen against the public examples and synthetic
# cases built from the brief) -------------------------------------------
FLOOR_GAP_DEX = 0.18        # smallest log gap that can separate floor
FLOOR_GROUP_DEX = 0.5       # widest a floor cluster may span (log10)
FLOOR_MAX_FRAC = 0.95       # floor cluster may hold at most this share
GLITCH_DEX = 0.45           # isolated deviation that marks a glitch
GLITCH_AGREE_DEX = 0.30     # neighbours must agree this closely
MIN_ACTIVE = 15             # rule A
MIN_SPAN_DAYS = 14.0        # rule B
MIN_PRE_COUNT = 6           # confirmation: readings strictly pre-onset
MIN_PRE_SPAN = 10.0         # confirmation: pre-onset span (days)
MIN_POST_COUNT = 7          # confirmation: readings at/after onset
MIN_POST_SPAN = 14.0        # confirmation: post-onset span (days)
DEPART_DEX = 0.06          # smallest departure that counts as a change
TAIL_ELEV_DEX = 0.06        # elevation that marks an elevated tail reading
RULE_C_MAX_DAYS = 7.0       # rule C window limit
RISE_LASTQ_DEX = 0.04       # gain in the last quarter that means "still rising"
SPIKE_RECOVER_FRAC = 0.55   # end level must be within this share of the peak
SPIKE_DROP_DEX = 0.08       # peak must exceed the end level by this much
KINK_TOL_REL = 0.005        # kink positions within this SSE share tie
PEN_MULT = 1.5              # multiplier on the BIC segment penalty


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _log10(x):
    return math.log10(x) if x > 0 else -12.0


# ----------------------------------------------------------------------
# cleaning: floor readings and glitches
# ----------------------------------------------------------------------

def _gap_split(y, t):
    """Split point between a tight low cluster and the rest, or None.

    ``y`` and ``t`` are parallel lists of log10 values and times.  The
    low cluster must be tight and separated by a clear gap; it must also
    be much lower than the rest (median ratio) and either interleave
    with the rest in time (floor readings, operating levels) or be
    overwhelmingly lower (a floor cluster with no interleaving, such as
    one confined to a long inactive stretch).  A plain level transition
    (a step) fails both extra tests and is never split off.
    """
    n = len(y)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    ts = [t[i] for i in order]
    t0, t1 = min(t), max(t)
    gaps = []
    for k in range(1, n):
        g = ys[k] - ys[k - 1]
        if g >= FLOOR_GAP_DEX:
            gaps.append((g, k))
    gaps.sort(key=lambda p: (-p[0], p[1]))
    for _g, k in gaps:
        lo_y = ys[:k]
        hi_y = ys[k:]
        if len(lo_y) < 2 or len(lo_y) > FLOOR_MAX_FRAC * n:
            continue
        if lo_y[-1] - lo_y[0] > FLOOR_GROUP_DEX:
            continue
        ratio = 10.0 ** (_median(hi_y) - _median(lo_y))
        if ratio < 2.5:
            continue
        lo_t = ts[:k]
        hi_t = ts[k:]
        # interleaving: windows holding both a low and a high reading
        w = (t1 - t0) / 10.0 if t1 > t0 else 0.0
        both = 0
        if w > 0:
            for kk in range(10):
                a = t0 + kk * w
                b = t0 + (kk + 1) * w
                has_lo = any(a <= tt < b for tt in lo_t)
                has_hi = any(a <= tt < b for tt in hi_t)
                if has_lo and has_hi:
                    both += 1
        inter = both / 10.0
        if inter >= 0.3 or ratio >= 6.0:
            return 0.5 * (ys[k - 1] + ys[k])
    return None


def _floor_threshold(y, t):
    """Split point between inactive floor readings and active ones."""
    return _gap_split(y, t)


def _oplev_low_mask(y, t):
    """Mask over ``y`` marking a low recurring operating level.

    After the floor is removed, a second clear gap can still separate a
    low operating level from the main level.  It is only treated as an
    operating level (excluded from the trend fit, kept as active for the
    counting rules) when it interleaves strongly with the main level in
    time; a step's two levels never do.
    """
    n = len(y)
    if n < 8:
        return [False] * n
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    ts = [t[i] for i in order]
    t0, t1 = min(t), max(t)
    gaps = []
    for k in range(1, n):
        g = ys[k] - ys[k - 1]
        if g >= FLOOR_GAP_DEX:
            gaps.append((g, k))
    gaps.sort(key=lambda p: (-p[0], p[1]))
    for _g, k in gaps:
        lo_y = ys[:k]
        hi_y = ys[k:]
        if len(lo_y) < 2 or len(lo_y) > FLOOR_MAX_FRAC * n:
            continue
        if lo_y[-1] - lo_y[0] > FLOOR_GROUP_DEX:
            continue
        ratio = 10.0 ** (_median(hi_y) - _median(lo_y))
        if ratio < 1.8:
            continue
        lo_t = ts[:k]
        hi_t = ts[k:]
        w = (t1 - t0) / 10.0 if t1 > t0 else 0.0
        both = 0
        if w > 0:
            for kk in range(10):
                a = t0 + kk * w
                b = t0 + (kk + 1) * w
                if any(a <= tt < b for tt in lo_t) and any(a <= tt < b for tt in hi_t):
                    both += 1
        if both / 10.0 >= 0.4:
            thr = 0.5 * (ys[k - 1] + ys[k])
            return [yy < thr for yy in y]
    return [False] * n


def _glitch_flags(active_t, active_y):
    """Boolean flags (True = glitch) for the active readings.

    A reading is a glitch when it deviates far from the median of its
    nearest neighbours on both sides while those neighbours agree with
    each other, so steps, ramps and real spikes are never flagged.
    """
    n = len(active_y)
    flags = [False] * n
    if n < 5:
        return flags
    for j in range(n):
        lo = max(0, j - 5)
        hi = min(n, j + 6)
        before = active_y[lo:j]
        after = active_y[j + 1:hi]
        if len(before) < 2 and len(after) < 2:
            continue
        if before and after:
            med_b = _median(before)
            med_a = _median(after)
            if abs(med_b - med_a) > GLITCH_AGREE_DEX:
                continue  # a transition, not an isolated outlier
            ref = 0.5 * (med_b + med_a)
        elif before:
            ref = _median(before)
        else:
            ref = _median(after)
        if abs(active_y[j] - ref) > GLITCH_DEX:
            flags[j] = True
    return flags


# ----------------------------------------------------------------------
# binning and smoothing
# ----------------------------------------------------------------------

def _upper_median(vals):
    """Bin level: median of the upper cluster when the bin is bimodal.

    When a bin's readings split into two clusters separated by a clear
    gap (a lower recurring operating level interleaved with the main
    level, or a bin straddling a step), the level is the median of the
    upper cluster.  Otherwise it is the plain median, so a rising series
    keeps its correct timing.  A gap over 1 dex is treated as an outlier
    cluster, not a level, and the lower side is used.
    """
    s = sorted(vals)
    m = len(s)
    if m < 2:
        return s[0] if s else 0.0
    best_gap = 0.0
    best_k = -1
    for k in range(1, m):
        g = s[k] - s[k - 1]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_k > 0 and best_gap >= 0.25:
        if best_gap > 1.0:
            return _median(s[:best_k])
        return _median(s[best_k:])
    return _median(s)


def _bin_series(ts, ys):
    """Median log level per time bin.

    Returns a list of ``(x, y, w)`` with x the median time of the bin,
    y the upper-median log value and w the reading count (capped).
    """
    n = len(ts)
    if n == 0:
        return []
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    nb = min(150, max(30, n // 3))
    if span <= 0 or nb <= 1:
        return [(0.5 * (t0 + t1), _upper_median(ys), min(n, 10))]
    bw = span / nb
    buckets = {}
    for tt, yy in zip(ts, ys):
        b = int((tt - t0) / bw)
        if b >= nb:
            b = nb - 1
        buckets.setdefault(b, []).append((tt, yy))
    out = []
    for b in sorted(buckets):
        pts = buckets[b]
        xs = [p[0] for p in pts]
        vs = [p[1] for p in pts]
        out.append((_median(xs), _upper_median(vs), min(len(pts), 10)))
    return out


def _smooth_bins(bins):
    """Running median of the bin levels over immediate neighbours only.

    A bin's level is replaced by the median of its own level and its two
    immediate neighbours' levels, but only when both neighbours' centres
    are close in time (within twice the median bin spacing).  That kills
    single-bin noise while keeping a real feature that sits alone after
    a long gap from being flattened by bins far away in time.
    """
    m = len(bins)
    if m < 3:
        return list(bins)
    gaps = [bins[i + 1][0] - bins[i][0] for i in range(m - 1)]
    med_gap = _median(gaps) if gaps else 0.0
    lim = 2.0 * med_gap if med_gap > 0 else 0.0
    out = []
    for i in range(m):
        if 0 < i < m - 1 and bins[i][0] - bins[i - 1][0] <= lim \
                and bins[i + 1][0] - bins[i][0] <= lim:
            out.append((bins[i][0],
                        _median([bins[i - 1][1], bins[i][1], bins[i + 1][1]]),
                        bins[i][2]))
        else:
            out.append(bins[i])
    # Low-outlier repair: a bin far below the median of its nearby
    # neighbours is a floor / low-operating-level artefact (two such
    # bins flanking one good bin survive a 3-bin median by shifting).
    # Only low outliers are repaired; a high bin is a spike or a step
    # and must stay.
    repaired = list(out)
    for i in range(m):
        nb = []
        for j in range(max(0, i - 3), min(m, i + 4)):
            if j != i and abs(out[j][0] - out[i][0]) <= 3.0 * lim:
                nb.append(out[j][1])
        if len(nb) >= 2:
            loc = _median(nb)
            if loc - out[i][1] > 0.25:
                repaired[i] = (out[i][0], loc, out[i][2])
    return repaired


# ----------------------------------------------------------------------
# piecewise-linear fit of the binned trend
# ----------------------------------------------------------------------

class _SegFit:
    """Least-squares line fit of one segment, from prefix sums."""

    __slots__ = ("sse", "slope", "intercept")

    def __init__(self, sse, slope, intercept):
        self.sse = sse
        self.slope = slope
        self.intercept = intercept


def _prefix_sums(pts):
    """Weighted prefix sums of (x, y): W, Wx, Wy, Wxx, Wxy, Wyy."""
    m = len(pts)
    pw = [0.0] * (m + 1)
    px = [0.0] * (m + 1)
    py = [0.0] * (m + 1)
    pxx = [0.0] * (m + 1)
    pxy = [0.0] * (m + 1)
    pyy = [0.0] * (m + 1)
    for i, (x, y, w) in enumerate(pts):
        pw[i + 1] = pw[i] + w
        px[i + 1] = px[i] + w * x
        py[i + 1] = py[i] + w * y
        pxx[i + 1] = pxx[i] + w * x * x
        pxy[i + 1] = pxy[i] + w * x * y
        pyy[i + 1] = pyy[i] + w * y * y
    return pw, px, py, pxx, pxy, pyy


def _seg_fit(pref, a, b):
    """Least-squares line over bins [a, b)."""
    pw, px, py, pxx, pxy, pyy = pref
    w = pw[b] - pw[a]
    if w <= 0:
        return _SegFit(0.0, 0.0, 0.0)
    sx = px[b] - px[a]
    sy = py[b] - py[a]
    sxx = pxx[b] - pxx[a]
    sxy = pxy[b] - pxy[a]
    syy = pyy[b] - pyy[a]
    den = w * sxx - sx * sx
    if abs(den) < 1e-12:
        mean = sy / w
        return _SegFit(max(0.0, syy - sy * sy / w), 0.0, mean)
    slope = (w * sxy - sx * sy) / den
    intercept = (sy - slope * sx) / w
    sse = syy - intercept * sy - slope * sxy
    return _SegFit(max(0.0, sse), slope, intercept)


def _piecewise_fit(pts):
    """Fit 1..4 segments; return (segments, sse, sigma).

    ``segments`` is a list of ``(a, b, fit)`` over bin indices, chosen by
    a BIC-style cost ``m*log(SSE/m) + PEN_MULT*params*log(m)`` so extra
    segments must earn their keep.  ``sigma`` is the residual scale per
    bin.
    """
    m = len(pts)
    if m == 0:
        return [], 0.0, 0.0
    pref = _prefix_sums(pts)
    min_len = 2 if m >= 12 else 1
    max_k = 4
    while max_k > 1 and m < max_k * min_len:
        max_k -= 1
    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(max_k + 1)]
    bp = [[-1] * (m + 1) for _ in range(max_k + 1)]
    dp[0][0] = 0.0
    for k in range(1, max_k + 1):
        for j in range(k * min_len, m + 1):
            best = inf
            best_i = -1
            lo = (k - 1) * min_len
            hi = j - min_len
            for i in range(lo, hi + 1):
                if dp[k - 1][i] == inf:
                    continue
                c = dp[k - 1][i] + _seg_fit(pref, i, j).sse
                if c < best:
                    best = c
                    best_i = i
            dp[k][j] = best
            bp[k][j] = best_i
    best_k = 1
    best_cost = inf
    for k in range(1, max_k + 1):
        sse = dp[k][m]
        if sse == inf:
            continue
        sse_c = max(sse, 1e-12)
        params = 3 * k - 1  # slope+intercept per segment, k-1 breakpoints
        cost = m * math.log(sse_c / m) + PEN_MULT * params * math.log(m)
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_k = k
    segs = []
    j = m
    for k in range(best_k, 0, -1):
        i = bp[k][j]
        segs.append((i, j, _seg_fit(pref, i, j)))
        j = i
    segs.reverse()
    sse = dp[best_k][m]
    dof = max(1, m - 3 * best_k)
    sigma = math.sqrt(max(sse, 0.0) / dof)
    return segs, sse, sigma


def _fit_value(seg, x):
    _a, _b, fit = seg
    return fit.slope * x + fit.intercept


def _piecewise_value(segs, pts, x):
    """Fitted trend value at time x (clamped to the outer segments)."""
    if not segs:
        return 0.0
    for a, b, fit in segs:
        if x <= pts[b - 1][0]:
            return fit.slope * x + fit.intercept
    _a, _b, fit = segs[-1]
    return fit.slope * x + fit.intercept


# ----------------------------------------------------------------------
# onset refinement
# ----------------------------------------------------------------------

def _jump_onset(clean_t, clean_y, tau, depart, win):
    """Onset of an abrupt transition: the largest sustained level jump.

    Scans adjacent clean readings within ``win`` days of ``tau``; for
    each pair the score is the (log) gap between the median of the 3
    readings after the pair and the median of the 3 before it, counting
    only readings within 7 days of the pair, so a pair just before a
    long gap cannot borrow the post-gap level and look like a jump.
    Returns ``(tau, best, second)`` with the midpoint of the best pair,
    its score, and the best score among pairs at least 3 apart from it,
    so a single abrupt jump (a step) can be told from a spread-out
    ramp, whose neighbouring pairs score nearly as well.
    """
    n = len(clean_t)
    if n < 8:
        return None, 0.0, 0.0
    scored = []
    for i in range(2, n - 3):
        if clean_t[i + 1] - clean_t[i] > 7.0:
            # a pair spanning a long gap has no meaningful midpoint;
            # the step could sit anywhere in the gap
            continue
        if abs(clean_t[i] - tau) > win and abs(clean_t[i + 1] - tau) > win:
            continue
        before = [clean_y[j] for j in range(max(0, i - 2), i + 1)
                  if clean_t[i] - clean_t[j] <= 7.0]
        after = [clean_y[j] for j in range(i + 1, min(n, i + 4))
                 if clean_t[j] - clean_t[i + 1] <= 7.0]
        if len(before) < 2 or len(after) < 2:
            continue
        scored.append((_median(after) - _median(before), i))
    if not scored:
        return None, 0.0, 0.0
    scored.sort(key=lambda p: -p[0])
    best_score, best_i = scored[0]
    second = 0.0
    for s, i in scored[1:]:
        if abs(i - best_i) >= 3:
            second = s
            break
    tau_jump = 0.5 * (clean_t[best_i] + clean_t[best_i + 1])
    return tau_jump, best_score, second


def _kink_onset(bins, tau0, t_hi):
    """Onset from a discontinuous two-line kink fit over the bin levels.

    Fits one line to the bins up to a candidate kink and an independent
    line to the bins after it, over the window ending at ``t_hi`` (just
    past the half-departure point, so the later shape cannot drag the
    kink).  Bin medians make the fit robust to single-reading outliers.
    The winner minimises the SSE and, among kinks within
    ``KINK_TOL_REL`` of the best SSE, the earliest is taken, so a gentle
    first stage is not traded for a later, steeper stage.
    """
    pts = [b for b in bins if b[0] <= t_hi]
    if len(pts) < 6:
        return tau0
    n = len(pts)
    pw = [0.0] * (n + 1)
    px = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pxx = [0.0] * (n + 1)
    pxy = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    for i, (x, y, w) in enumerate(pts):
        pw[i + 1] = pw[i] + w
        px[i + 1] = px[i] + w * x
        py[i + 1] = py[i] + w * y
        pxx[i + 1] = pxx[i] + w * x * x
        pxy[i + 1] = pxy[i] + w * x * y
        pyy[i + 1] = pyy[i] + w * y * y

    def sse_line(a, b):
        w = pw[b] - pw[a]
        if w <= 0:
            return 0.0
        sx = px[b] - px[a]
        sy = py[b] - py[a]
        sxx = pxx[b] - pxx[a]
        sxy = pxy[b] - pxy[a]
        syy = pyy[b] - pyy[a]
        den = w * sxx - sx * sx
        if abs(den) < 1e-12:
            return max(0.0, syy - sy * sy / w)
        slope = (w * sxy - sx * sy) / den
        inter = (sy - slope * sx) / w
        return max(0.0, syy - inter * sy - slope * sxy)

    best = None
    scored = []
    for c in range(3, n - 2):
        s = sse_line(0, c) + sse_line(c, n)
        scored.append((s, pts[c][0]))
        if best is None or s < best[0]:
            best = (s, pts[c][0])
    if best is None:
        return tau0
    limit = best[0] * (1.0 + KINK_TOL_REL) + 1e-12
    return min(t for s, t in scored if s <= limit)


def _shape_value(kind, x):
    """Monotone rise shape on [0, 1]: 0 at the onset, 1 at the end."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if kind == "lin":
        return x
    if kind == "accel":
        return (x + 0.25 * x * x) / 1.25
    if kind == "slow":
        return math.sqrt(x)
    if kind.startswith("ts_"):
        # two-stage: ``frac`` of the gain in the first ``knee`` of the
        # post-onset span, then linear to 1
        _ts, frac, knee = kind.split("_")
        frac = float(frac) / 100.0
        knee = float(knee) / 100.0
        if x < knee:
            return frac * x / knee
        return frac + (1.0 - frac) * (x - knee) / (1.0 - knee)
    return x


_SHAPES = ("lin", "accel", "slow",
           "ts_25_10", "ts_25_20", "ts_25_30",
           "ts_60_15", "ts_60_30")


def _solve3(S, r):
    """Solve a 3x3 linear system by Gaussian elimination, or None."""
    M = [row[:] + [r[i]] for i, row in enumerate(S)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda rr: abs(M[rr][col]))
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        if abs(pv) < 1e-12:
            return None
        for rr in range(3):
            if rr != col:
                f = M[rr][col] / pv
                for cc in range(col, 4):
                    M[rr][cc] -= f * M[col][cc]
    return [M[i][3] / M[i][i] for i in range(3)]


def _shape_onset(bins, depart):
    """Onset from a profile fit of a monotone rise shape.

    Fits ``y = a + b*t + D*g(t)`` with ``g`` zero before the onset and
    rising to 1 at the end, over a small set of rise shapes, for every
    candidate onset.  A pre-onset wiggle cannot be absorbed by ``g``
    (it is zero there), so the onset is placed where the sustained
    rise actually starts.  Degenerate fits are excluded: the onset
    must leave at least 10 days and 14 days of post-onset span, the
    fitted gain must be near the observed departure, and the drift
    slope must stay small.
    """
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    ws = [b[2] for b in bins]
    t0, t_end = xs[0], xs[-1]
    span = t_end - t0
    if span <= 0:
        return None
    best = None
    for tau in xs:
        if tau < t0 + 10.0:
            continue
        if t_end - tau < 14.0:
            continue
        post_span = t_end - tau
        for kind in _SHAPES:
            g = [_shape_value(kind, (x - tau) / post_span) for x in xs]
            S = [[0.0] * 3 for _ in range(3)]
            r = [0.0] * 3
            for i in range(len(xs)):
                A = (1.0, xs[i], g[i])
                w = ws[i]
                for a in range(3):
                    r[a] += w * A[a] * ys[i]
                    for b in range(3):
                        S[a][b] += w * A[a] * A[b]
            beta = _solve3(S, r)
            if beta is None:
                continue
            D = beta[2]
            if D <= 0.0 or D > 1.5 * depart + 0.05:
                continue
            if abs(beta[1]) > 0.30 / span:
                continue
            sse = 0.0
            for i in range(len(xs)):
                pred = beta[0] + beta[1] * xs[i] + beta[2] * g[i]
                sse += ws[i] * (ys[i] - pred) ** 2
            if best is None or sse < best[0]:
                best = (sse, tau)
    return best[1] if best is not None else None


def _change_significant(bins, tau):
    """True when the trend really changes at ``tau``.

    Fits one line to the bins up to ``tau`` and another to the bins
    after it.  A real change shows either a level offset at the kink
    (a step) or a slope change (a rise); a slow drift shows neither —
    two lines with nearly the same slope and a tiny offset — and is
    not a change however large its total departure.
    """
    pre = [b for b in bins if b[0] <= tau - 2.0]
    post = [b for b in bins if b[0] >= tau + 2.0]
    if len(pre) < 3 or len(post) < 3:
        return True
    f1 = _seg_fit(_prefix_sums(pre), 0, len(pre))
    f2 = _seg_fit(_prefix_sums(post), 0, len(post))
    offset = abs((f2.slope * tau + f2.intercept)
                 - (f1.slope * tau + f1.intercept))
    slope_change = abs(f2.slope - f1.slope)
    return offset >= 0.035 or slope_change >= 0.0025


# ----------------------------------------------------------------------
# rule C (tail departure) and the main analysis
# ----------------------------------------------------------------------

def _rule_c(active_t, clean_t, clean_y, base, sigma):
    """True when the tail is a rule-C insufficient-data departure.

    Requires 2..5 elevated, non-glitch readings at the very end, a flat
    (not decaying) tail, and the brief's < 7 day window, measured on the
    full active timestamps before glitch removal.
    """
    if not active_t or not clean_t:
        return False
    thresh = base + max(TAIL_ELEV_DEX, 4.0 * sigma)
    tail = []
    j = len(clean_t) - 1
    while j >= 0 and clean_y[j] > thresh:
        tail.append(j)
        j -= 1
    tail.reverse()
    if len(tail) < 2 or len(tail) > 5:
        return False
    first_tail_t = clean_t[tail[0]]
    for k in range(len(clean_t)):
        if clean_t[k] < first_tail_t - 1e-9 and clean_y[k] > thresh:
            if first_tail_t - clean_t[k] < 30.0:
                return False
    if clean_y[tail[-1]] < clean_y[tail[0]] - 0.05:
        return False  # a decaying tail is a restart transient, not rule C
    # a tail that returns to an earlier high regime is not rule C
    # either: the early level matches the tail level and sits well
    # above the middle regime
    span = clean_t[-1] - clean_t[0]
    early = [yy for tt, yy in zip(clean_t, clean_y)
             if tt <= clean_t[0] + 0.25 * span]
    mid = [yy for tt, yy in zip(clean_t, clean_y)
           if clean_t[0] + 0.30 * span <= tt <= clean_t[0] + 0.70 * span]
    if len(early) >= 5 and len(mid) >= 3:
        early_level = _median(early)
        mid_level = _median(mid)
        tail_level = _median([clean_y[j] for j in tail])
        if (abs(tail_level - early_level) < 0.10
                and early_level - mid_level > 0.10):
            return False
    t_last = active_t[-1]
    pre = [tt for tt in active_t if tt < first_tail_t - 1e-9]
    if not pre:
        return False
    mid = 0.5 * (pre[-1] + first_tail_t)
    return (t_last - mid) < RULE_C_MAX_DAYS


def analyze(t, v):
    """Return ``(label, onset_time)`` for one case."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [_log10(x) for x in v]
    thr = _floor_threshold(y, t)
    active_idx = [i for i in range(n) if thr is None or y[i] >= thr]
    active_t = [t[i] for i in active_idx]
    active_y = [y[i] for i in active_idx]
    # rule A: fewer than 15 active readings
    if len(active_idx) < MIN_ACTIVE:
        return "insufficient_data", None
    # rule B: active span under 14 days
    if active_t[-1] - active_t[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    # a low recurring operating level is excluded from the trend fit
    # (it would flip the bin medians) but stays active for the counting
    # rules above
    low_mask = _oplev_low_mask(active_y, active_t)
    trend_t = [tt for tt, m in zip(active_t, low_mask) if not m]
    trend_y = [yy for yy, m in zip(active_y, low_mask) if not m]
    flags = _glitch_flags(trend_t, trend_y)
    clean_t = [tt for tt, f in zip(trend_t, flags) if not f]
    clean_y = [yy for yy, f in zip(trend_y, flags) if not f]
    if len(clean_t) < 8:
        return "insufficient_data", None

    bins = _smooth_bins(_bin_series(clean_t, clean_y))
    if len(bins) < 4:
        return "no_change", None
    segs, _sse, sigma = _piecewise_fit(bins)
    if not segs:
        return "no_change", None

    t_start = bins[0][0]
    t_end = bins[-1][0]
    # baseline: weighted median of the bin levels in the first quarter
    # of the span (robust to a short noisy first DP segment)
    q = t_start + 0.25 * (t_end - t_start)
    early = [(yy, w) for (x, yy, w) in bins if x <= q]
    if len(early) >= 3:
        vals = []
        for yy, w in early:
            vals.extend([yy] * w)
        base = _median(vals)
    else:
        a0, b0, _f0 = segs[0]
        base = _median([bins[k][1] for k in range(a0, b0)])
    end_level = _fit_value(segs[-1], t_end)
    peak = end_level
    for a, b, fit in segs:
        for k in range(a, b):
            val = fit.slope * bins[k][0] + fit.intercept
            if val > peak:
                peak = val
    depart = peak - base
    if depart <= DEPART_DEX or len(segs) == 1:
        # one segment is a drift, not a change: a real departure needs a
        # kink in the trend
        if _rule_c(active_t, clean_t, clean_y, base, sigma):
            return "insufficient_data", None
        return "no_change", None

    # onset: a discontinuous two-line kink fit over the bins up to just
    # past the half-departure point, so the later shape cannot drag it.
    # The crossing must be sustained (the next bin's fitted value above
    # half too), so one noisy bin cannot fake the departure.
    half = base + 0.5 * depart
    t_half = t_end
    for k in range(len(bins)):
        if _piecewise_value(segs, bins, bins[k][0]) >= half:
            nxt = bins[k + 1][0] if k + 1 < len(bins) else t_end
            if _piecewise_value(segs, bins, nxt) >= half:
                t_half = bins[k][0]
                break
    span = active_t[-1] - active_t[0]
    t_hi = min(t_end, t_half + max(5.0, 0.1 * span))
    tau = _kink_onset(bins, bins[len(segs[0]) - 1][0] if len(segs) > 1 else t_start, t_hi)
    tau = min(max(tau, t[0]), t[-1])
    # an abrupt transition is timed better by its largest sustained
    # jump than by the kink fit, which a pre-onset drift can pull early;
    # the jump must dominate its neighbours, so a ramp is not mistaken
    # for a step
    jump_tau, s1, s2 = _jump_onset(clean_t, clean_y, t_half, depart,
                                   max(20.0, 0.2 * span))
    if jump_tau is not None and s1 >= 0.7 * depart and s1 >= 1.5 * max(s2, 0.01):
        tau = jump_tau

    # confirmation counts on the full active set (glitches included)
    pre = [tt for tt in active_t if tt < tau - 1e-9]
    post = [tt for tt in active_t if tt >= tau - 1e-9]
    pre_ok = len(pre) >= MIN_PRE_COUNT and (
        len(pre) > 1 and pre[-1] - pre[0] >= MIN_PRE_SPAN)
    post_ok = len(post) >= MIN_POST_COUNT and (
        len(post) > 1 and post[-1] - post[0] >= MIN_POST_SPAN)
    if not (pre_ok and post_ok):
        if _rule_c(active_t, clean_t, clean_y, base, sigma):
            return "insufficient_data", None
        if end_level - base <= 0.10:
            # a departure too small to be a change, with too little
            # post-onset support to confirm anything, is noise
            return "no_change", None
        return "insufficient_data", None

    # a slow drift is not a change: it shows neither a level offset
    # nor a slope change at the kink
    if not _change_significant(bins, tau):
        return "no_change", None

    # spike: peak well above the end level, end back near the baseline
    end_excess = end_level - base
    if (peak - end_level > SPIKE_DROP_DEX
            and peak - end_level > 0.5 * depart
            and end_excess < SPIKE_RECOVER_FRAC * depart):
        rec = [x for (x, yy, _w) in bins
               if x > tau and yy < base + SPIKE_RECOVER_FRAC * depart]
        if rec and (bins[-1][0] - rec[0] >= 5.0):
            return "spike_recovery", tau

    # a step or a rise must still be elevated at the end; a bump that
    # has faded back to the baseline is a temporary effect, not a change
    if end_excess < 0.5 * depart:
        return "no_change", None
    # still rising in the last quarter after onset?
    q = tau + 0.75 * (t_end - tau)
    late_gain = end_level - _piecewise_value(segs, bins, q)
    if late_gain > RISE_LASTQ_DEX:
        # a monotone rise shape locates a rise onset better than the
        # kink fit (a pre-onset wiggle cannot be absorbed by the shape);
        # but the shape fit is pulled early by a large pre-onset drift,
        # where the kink fit is better, so when the shape onset lands
        # well before the kink onset, keep the kink
        tau_shape = _shape_onset(bins, depart)
        if tau_shape is not None:
            pre2 = [tt for tt in active_t if tt < tau_shape - 1e-9]
            post2 = [tt for tt in active_t if tt >= tau_shape - 1e-9]
            if (len(pre2) >= MIN_PRE_COUNT and len(pre2) > 1
                    and pre2[-1] - pre2[0] >= MIN_PRE_SPAN
                    and len(post2) >= MIN_POST_COUNT and len(post2) > 1
                    and post2[-1] - post2[0] >= MIN_POST_SPAN):
                if tau - tau_shape <= 5.0:
                    tau = tau_shape
        return "sustained_rise", tau
    # the kink can land late on a gradual rise, which then looks like a
    # step because little rise is left after it: try the shape onset
    tau_shape = _shape_onset(bins, depart)
    if tau_shape is not None and tau_shape < tau - 5.0:
        pre2 = [tt for tt in active_t if tt < tau_shape - 1e-9]
        post2 = [tt for tt in active_t if tt >= tau_shape - 1e-9]
        if (len(pre2) >= MIN_PRE_COUNT and len(pre2) > 1
                and pre2[-1] - pre2[0] >= MIN_PRE_SPAN
                and len(post2) >= MIN_POST_COUNT and len(post2) > 1
                and post2[-1] - post2[0] >= MIN_POST_SPAN):
            q2 = tau_shape + 0.75 * (t_end - tau_shape)
            if end_level - _piecewise_value(segs, bins, q2) > RISE_LASTQ_DEX:
                return "sustained_rise", tau_shape
    return "step_stable", tau


# ----------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------

def _process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = analyze(t, v)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = sorted(in_dir.glob("*.in"))
    for in_path in inputs:
        _process_file(in_path, out_dir / (in_path.stem + ".out"))


if __name__ == "__main__":
    main()
