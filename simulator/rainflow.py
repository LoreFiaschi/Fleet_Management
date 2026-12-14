"""Rainflow count: turning points and the four-point method (ASTM E1049-85)."""
import numpy as np


def turning_points(x, t=None):
    """Turning points of a series: the first and last samples and every local extremum.

    Consecutive equal values are merged and a monotone run keeps only its ends.
    Returns (values, times); the times are the indices if t is None. A plateau keeps its first sample.
    """
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x), dtype=float) if t is None else np.asarray(t, dtype=float)
    if len(x) == 0:
        return x, t
    keep = np.ones(len(x), dtype=bool)
    keep[1:] = x[1:] != x[:-1]                   # drop repeated values
    xv, tv = x[keep], t[keep]
    if len(xv) <= 2:
        return xv, tv
    d = np.sign(np.diff(xv))
    inner = np.nonzero(d[1:] != d[:-1])[0] + 1   # direction changes
    idx = np.concatenate(([0], inner, [len(xv) - 1]))
    return xv[idx], tv[idx]


def rainflow(x, t=None):
    """Four-point rainflow count of the series x (ASTM E1049-85).

    Returns a dict of arrays, one entry per cycle: `range`, `low` (lowest value), `weight` (1 for a closed
    cycle, 0.5 for a half cycle of the residue), `t_a` and `t_b` (the times of its two turning points)
    and `duration` (twice |t_b - t_a|: a cycle is a rise and a fall of the same time).
    """
    xv, tv = turning_points(x, t)
    rng, low, wt, ta, tb = [], [], [], [], []

    def add(i, j, w):
        rng.append(abs(xv_s[j] - xv_s[i]))
        low.append(min(xv_s[i], xv_s[j]))
        wt.append(w)
        ta.append(tv_s[i])
        tb.append(tv_s[j])

    # stack of turning points; a full cycle is extracted when the inner range of the last four
    # points does not exceed the two outer ranges
    xv_s, tv_s = [], []
    for xi, ti in zip(xv, tv):
        xv_s.append(xi)
        tv_s.append(ti)
        while len(xv_s) >= 4:
            r1 = abs(xv_s[-3] - xv_s[-4])
            r2 = abs(xv_s[-2] - xv_s[-3])
            r3 = abs(xv_s[-1] - xv_s[-2])
            if r2 <= r1 and r2 <= r3:
                add(len(xv_s) - 3, len(xv_s) - 2, 1.0)
                del xv_s[-3:-1]
                del tv_s[-3:-1]
            else:
                break
    for i in range(len(xv_s) - 1):                # residue: half cycles
        add(i, i + 1, 0.5)
    rng = np.array(rng, dtype=float)
    ta = np.array(ta, dtype=float)
    tb = np.array(tb, dtype=float)
    return dict(range=rng, low=np.array(low, dtype=float), weight=np.array(wt, dtype=float),
                t_a=ta, t_b=tb, duration=2.0 * np.abs(tb - ta))
