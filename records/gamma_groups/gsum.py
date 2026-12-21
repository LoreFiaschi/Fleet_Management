"""Tails of sums of independent Gamma terms, and the worst case of Theorem A.

Units: rate-normalised (scale c in (0, 1], threshold t = beta* tau).
A term of scale s and mean m is s * Ga(m / s, 1); scale 0 is the constant m.
"""
import math
import numpy as np
from scipy.special import gammaincc, gammaincinv, gammainc
from scipy.optimize import minimize_scalar, brentq


def Q(a, x):
    """Regularised upper incomplete gamma, Q(a, x) = P(Ga(a, 1) > x)."""
    if x <= 0.0:
        return 1.0
    return float(gammaincc(a, x))


def _merge(scales, means):
    """Drop zero means, merge equal scales; return (const, scales, shapes)."""
    const = 0.0
    acc = {}
    for s, m in zip(scales, means):
        if m <= 0.0:
            continue
        if s <= 0.0:
            const += m
            continue
        key = float(s)
        acc[key] = acc.get(key, 0.0) + m / s
    sc = np.array(sorted(acc.keys()))
    sh = np.array([acc[k] for k in sc])
    return const, sc, sh


def mosch_weights(scales, shapes, tol=1e-14, kmax=60000):
    """Series for sum_i s_i Ga(a_i, 1), as in Moschopoulos (1985, Ann. Inst. Statist. Math. 37; not read here,
    the formula is recalled and checked against quadrature and Monte Carlo in check.py, section 1):
    the sum is the mixture over k of s1 * Ga(rho + k, 1)
    with weights p_k (p_0 = prod (s1/s_i)^a_i, p_k = (1/k) sum_{i<=k} eta_i p_{k-i},
    eta_i = sum_j a_j r_j^i, r_j = 1 - s1/s_j).  Returns s1, rho, p, missing mass."""
    scales = np.asarray(scales, float)
    shapes = np.asarray(shapes, float)
    s1 = scales.min()
    rho = shapes.sum()
    r = 1.0 - s1 / scales
    p0 = math.exp(float(np.sum(shapes * np.log(s1 / scales))))
    if p0 == 0.0:
        raise ValueError("p0 underflows")
    if np.all(r == 0.0):
        return s1, rho, np.array([1.0]), 0.0
    cap = kmax
    p = np.zeros(cap + 1)
    eta = np.zeros(cap + 1)
    p[0] = p0
    total = p0
    rpow = np.ones_like(r)
    k = 0
    while 1.0 - total > tol and k < cap:
        k += 1
        rpow = rpow * r
        eta[k] = float(np.dot(shapes, rpow))
        p[k] = float(np.dot(eta[1:k + 1], p[k - 1::-1])) / k
        total += p[k]
    return s1, rho, p[:k + 1].copy(), max(0.0, 1.0 - total)


def mosch_tail(wts, x):
    """Tail of the mixture at the points x (array); x <= 0 gives 1."""
    s1, rho, p, miss = wts
    x = np.atleast_1d(np.asarray(x, float))
    out = np.ones_like(x)
    pos = x > 0
    if np.any(pos):
        k = np.arange(len(p))
        Qm = gammaincc(rho + k[:, None], (x[pos] / s1)[None, :])
        out[pos] = p @ Qm
    return out, miss


def tail_terms(scales, shapes, x, nquad=3000, spread=0.05):
    """P(sum_i scales[i] * Ga(shapes[i], 1) > x).

    Moschopoulos series when min scale / max scale >= spread; otherwise the largest-scale
    term is integrated out by Gauss-Legendre on its quantile, and the rest by recursion.
    Returns (value, bound on the missing mass of the series)."""
    scales = np.asarray(scales, float)
    shapes = np.asarray(shapes, float)
    if len(scales) == 0:
        return (1.0 if x < 0 else 0.0), 0.0
    if x <= 0.0:
        return 1.0, 0.0
    if len(scales) == 1:
        return Q(shapes[0], x / scales[0]), 0.0
    if scales.min() / scales.max() >= spread:
        wts = mosch_weights(scales, shapes)
        v, miss = mosch_tail(wts, [x])
        return float(v[0]), miss
    i = int(np.argmax(scales))
    s_top, a_top = scales[i], shapes[i]
    rest_s = np.delete(scales, i)
    rest_a = np.delete(shapes, i)
    F = float(gammainc(a_top, x / s_top))
    xg, wg = np.polynomial.legendre.leggauss(nquad)
    u = 0.5 * F * (xg + 1.0)
    y = gammaincinv(a_top, u) * s_top
    z = x - y
    if len(rest_s) == 1:
        vals = gammaincc(rest_a[0], np.maximum(z, 0.0) / rest_s[0])
        vals = np.where(z <= 0, 1.0, vals)
        miss = 0.0
    elif rest_s.min() / rest_s.max() >= spread:
        wts = mosch_weights(rest_s, rest_a)
        vals, miss = mosch_tail(wts, z)
    else:
        vals = np.array([tail_terms(rest_s, rest_a, zz, nquad=400)[0] for zz in z])
        miss = 0.0
    return (1.0 - F) + 0.5 * F * float(np.dot(wg, vals)), miss


def tail_member(scales, means, t, spread=0.05):
    """P(S > t) for S = sum of terms (scale, mean); scale 0 is a constant."""
    const, sc, sh = _merge(scales, means)
    x = t - const
    if len(sc) == 0:
        return 1.0 if x < 0 else 0.0
    v, b = tail_terms(sc, sh, x, spread=spread)
    return v


def tail_two_quad(s1, a1, s2, a2, x, n=4000):
    """Independent check: P(s1 Ga(a1) + s2 Ga(a2) > x) by the quantile transform of the first term."""
    # P = P(s1 Y1 > x) + int_0^{F1(x)} Q(a2, (x - s1 F1^{-1}(u)) / s2) du
    F = float(gammainc(a1, x / s1))
    # Gauss-Legendre on [0, F]
    xg, wg = np.polynomial.legendre.leggauss(n)
    u = 0.5 * F * (xg + 1.0)
    y = gammaincinv(a1, u) * s1
    integrand = gammaincc(a2, np.maximum(x - y, 0.0) / s2)
    return (1.0 - F) + 0.5 * F * float(np.sum(wg * integrand))


def member_c(caps, means, c):
    """The element S_c of Theorem A: group g at scale min(c, c_g)."""
    scales = [min(c, cg) for cg in caps]
    return scales, list(means)


def T_of_c(caps, means, t, c):
    sc, mm = member_c(caps, means, c)
    return tail_member(sc, mm, t)


def W_claim(caps, means, t, ngrid=300, cmin=1e-6):
    """max over c in (0, 1] of P(S_c > t): grid on log c, plus the caps, then a local refinement."""
    grid = np.unique(np.concatenate([np.logspace(math.log10(cmin), 0.0, ngrid),
                                     np.array([cg for cg in caps if cg > 0])]))
    vals = np.array([T_of_c(caps, means, t, c) for c in grid])
    i = int(np.argmax(vals))
    best_c, best = grid[i], vals[i]
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, len(grid) - 1)]
    if hi > lo:
        res = minimize_scalar(lambda lc: -T_of_c(caps, means, t, math.exp(lc)),
                              bounds=(math.log(lo), math.log(hi)), method="bounded",
                              options={"xatol": 1e-10})
        if -res.fun > best:
            best, best_c = -res.fun, math.exp(res.x)
    return best, best_c


def w_one(A, t, cap=1.0):
    """max over c in (0, cap] of Q(A/c, t/c): the one-group worst tail (cap = 1: the sharp-cap w)."""
    return W_claim([cap], [A], t)[0]


def A1(t, eps, cap=1.0):
    """Largest A in [0, t) with max_{c <= cap} Q(A/c, t/c) <= eps (bisection, lower end returned)."""
    lo, hi = eps * t * cap / cap * 0.0, t
    # lower end: Markov, w(eps t) <= eps
    lo = eps * t
    if w_one(lo, t, cap) > eps:
        lo = 0.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if w_one(mid, t, cap) <= eps:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10 * t:
            break
    return lo
