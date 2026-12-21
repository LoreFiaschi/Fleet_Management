"""Vertex and tangent weights (Proposition B) and the face test (Proposition C)."""
import math
import itertools
import numpy as np
from scipy.optimize import minimize_scalar
from gsum import Q, tail_terms, tail_member, W_claim, A1


def vertex_tangent(t, eps, caps):
    """For each group g: (A^(g), vertex bound A_1/A^(g), tangent bound).

    The tangent bound is omega_{S^1}(min(c_g, c*)) / omega_{S^1}(c*), by finite differences
    of exact tails (Lemma gamma_rates (a)); omega at scale 0 is the density at t."""
    a1 = A1(t, eps)
    _, cstar = W_claim([1.0], [a1], t)
    base = Q(a1 / cstar, t / cstar)
    h = 1e-5 * a1
    d_top = (Q((a1 + h) / cstar, t / cstar) - Q((a1 - h) / cstar, t / cstar)) / (2 * h)
    out = []
    for cg in caps:
        if cg <= 0.0:
            ag = t
            d = (Q(a1 / cstar, (t - h) / cstar) - Q(a1 / cstar, (t + h) / cstar)) / (2 * h)
        else:
            ag = A1(t, eps, cap=cg) if cg < 1.0 else a1
            s = min(cg, cstar)
            if s < cstar:
                d = (tail_terms([cstar, s], [a1 / cstar, h / s], t)[0] - base) / h
            else:
                d = d_top
        out.append((ag, a1 / ag, d / d_top))
    return a1, cstar, out


def face_points(G, step):
    """Barycentric grid of the simplex with G vertices."""
    n = int(round(1.0 / step))
    for comb in itertools.product(range(n + 1), repeat=G - 1):
        if sum(comb) <= n:
            lam = [c / n for c in comb]
            yield [1.0 - sum(lam)] + lam


def face_max(t, caps, a1, w, step=0.1, ngrid=100):
    """max over the face sum_g w_g m_g = A_1 of W (Theorem A), on a barycentric grid."""
    best, arg = 0.0, None
    for lam in face_points(len(caps), step):
        m = [a1 * l / wg for l, wg in zip(lam, w)]
        if sum(m) >= t:
            return float("inf"), lam
        if all(mi == 0 or cg == 0 for mi, cg in zip(m, caps)):
            v = 0.0
        else:
            v = W_claim(caps, m, t, ngrid=ngrid)[0]
        if v > best:
            best, arg = v, lam
    return best, arg
