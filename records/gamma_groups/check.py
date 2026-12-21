"""Numerical check of the statements in results.tex (Gamma cap with several rate groups).

Sections
  1. Library: tails of Gamma sums, series against quadrature and Monte Carlo; G = 1 against the scoping table.
  2. Theorem thm:gamma_groups: random members, local search, Monte Carlo, against max_c T_m(c).
  3. Proposition prop:gamma_weights_lower: weights 2 % below a bound give a face point with W > eps.
  4. Propositions prop:gamma_weights_test and prop:gamma_weights_build: face test of w^0 (two groups),
     witnesses against w^0 for three groups, and the coarsened rows.
Run:  python -I check.py > check_output.txt
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from gsum import Q, tail_terms, tail_two_quad, tail_member, W_claim, A1, T_of_c, member_c
from wlib import vertex_tangent, face_max

rng = np.random.default_rng(20261221)
T0 = time.time()
summary = {}


def section(name):
    print("\n== " + name + " ==", flush=True)


def mc_tail(scales, means, t, n):
    """Monte Carlo of P(S > t); returns estimate and standard error."""
    s = np.zeros(n)
    for sc, m in zip(scales, means):
        if m <= 0:
            continue
        if sc <= 0:
            s += m
        else:
            s += sc * rng.gamma(m / sc, size=n)
    p = float(np.mean(s > t))
    return p, math.sqrt(max(p * (1 - p), 1e-300) / n)


# ---------------------------------------------------------------- 1. library
section("1. Library")
worst = 0.0
for (s1, a1, s2, a2, x) in [(1, 0.3, 0.2, 2.0, 1.5), (1, 4.0, 0.1, 30.0, 10.0), (0.5, 0.01, 0.05, 0.2, 0.1),
                            (1, 0.004, 0.3, 0.05, 0.1), (1, 2.0, 0.01, 100.0, 6.0)]:
    v = tail_terms([s1, s2], [a1, a2], x)[0]
    q = tail_two_quad(s1, a1, s2, a2, x)
    p, se = mc_tail([s1, s2], [s1 * a1, s2 * a2], x, 2_000_000)
    worst = max(worst, abs(v - q) / q)
    print(f"  {s1},{a1},{s2},{a2},{x}: series {v:.10g} quadrature {q:.10g} MC {p:.5g} +- {se:.1g}")
print(f"  largest relative difference series - quadrature: {worst:.2e}")
summary["library series vs quadrature (relative)"] = worst
# G = 1 reproduces the scoping table A_1 / A_hat at eps = 0.01 (0.142, 0.641, 0.961, 1, 1)
from scipy.special import gammaincc
from scipy.optimize import brentq
dev = 0.0
for t, ref in [(0.01, 0.142), (0.1, 0.641), (0.3, 0.961), (1.0, 1.0), (10.0, 1.0)]:
    ahat = brentq(lambda a: gammaincc(a, t) - 0.01, 1e-12, 10 * t + 10)
    r = A1(t, 0.01) / ahat
    dev = max(dev, abs(r - ref))
    print(f"  t={t}: A_1/A_hat = {r:.4f} (scoping: {ref})")
print(f"  largest deviation from the scoping table (3 digits): {dev:.1e}")
summary["G=1 table deviation"] = dev


# ---------------------------------------------------------------- 2. Theorem A
section("2. Theorem thm:gamma_groups")


def random_caps(G, allow_zero):
    c = np.sort(rng.uniform(0.05, 0.95, size=G - 1))[::-1]
    caps = [1.0] + list(c)
    if allow_zero and rng.random() < 0.3:
        caps[-1] = 0.0
    return caps


def random_member(caps, m):
    """Up to two Gamma atoms per group and a constant share; scales in [0.002 cap, cap]."""
    scales, means = [], []
    for cg, mg in zip(caps, m):
        if mg <= 0:
            continue
        if cg <= 0:
            scales.append(0.0); means.append(mg); continue
        k = rng.integers(1, 3)
        frac = rng.dirichlet(np.ones(k + 1))
        if rng.random() < 0.5:
            frac[-1] = 0.0
            frac /= frac.sum()
        for j in range(k):
            u = rng.random()
            s = cg if u < 0.25 else max(0.03, cg * 10 ** (-1.5 * rng.random()))
            scales.append(min(s, cg)); means.append(mg * frac[j])
        scales.append(0.0); means.append(mg * frac[k])
    return scales, means


viol_rand = -1.0
n_rand = 0
for trial in range(120):
    G = int(rng.integers(2, 4))
    caps = random_caps(G, allow_zero=True)
    t = float(10 ** rng.uniform(-1, 1))
    mt = t * rng.uniform(0.02, 0.6)
    m = list(mt * rng.dirichlet(np.ones(G)))
    if all(mi == 0 or cg == 0 for mi, cg in zip(m, caps)):
        continue
    Wc, cbest = W_claim(caps, m, t, ngrid=200)
    for _ in range(5):
        sc, mm = random_member(caps, m)
        p = tail_member(sc, mm, t, spread=0.0)
        viol_rand = max(viol_rand, (p - Wc) / Wc)
        n_rand += 1
print(f"  random members: {n_rand}; largest (P(S>t) - W_claim)/W_claim = {viol_rand:.3e}")
summary["Thm A: random members, largest relative excess"] = viol_rand


def search_instance(caps, m, t, starts=3):
    """Nelder-Mead over members with two Gamma atoms and a constant per group."""
    groups = [(cg, mg) for cg, mg in zip(caps, m) if mg > 0]

    def decode(z):
        scales, means = [], []
        i = 0
        for cg, mg in groups:
            if cg <= 0:
                scales.append(0.0); means.append(mg); continue
            u = z[i:i + 2]; v = z[i + 2:i + 5]; i += 5
            f = np.exp(v - v.max()); f /= f.sum()
            for j in range(2):
                lo = min(0.03, cg)
                s = lo + (cg - lo) / (1.0 + math.exp(-u[j]))
                scales.append(s); means.append(mg * f[j])
            scales.append(0.0); means.append(mg * f[2])
        return scales, means

    dim = 5 * sum(1 for cg, _ in groups if cg > 0)
    best = 0.0
    for _ in range(starts):
        z0 = rng.normal(0, 2, size=dim)
        res = minimize(lambda z: -tail_member(*decode(z), t, spread=0.0), z0, method="Nelder-Mead",
                       options={"maxfev": 300, "xatol": 1e-6, "fatol": 1e-14})
        best = max(best, -res.fun)
    return best


viol_search = -1.0
for trial in range(14):
    G = 2 if trial < 8 else 3
    caps = random_caps(G, allow_zero=(trial % 4 == 3))
    t = float(10 ** rng.uniform(-1, 1))
    m = list(t * rng.uniform(0.05, 0.5) * rng.dirichlet(np.ones(G)))
    Wc, cbest = W_claim(caps, m, t, ngrid=200)
    b = search_instance(caps, m, t)
    viol_search = max(viol_search, (b - Wc) / Wc)
    print(f"  search G={G} caps={[round(c, 3) for c in caps]} t={t:.3f}: best found {b:.8g}, "
          f"claimed W {Wc:.8g} at c={cbest:.4f}, ratio {b / Wc:.8f}", flush=True)
print(f"  local search: largest (best found - W_claim)/W_claim = {viol_search:.3e}")
summary["Thm A: local search, largest relative excess"] = viol_search

mc_z = 0.0
for trial in range(6):
    G = 2 + trial % 2
    caps = random_caps(G, allow_zero=(trial == 5))
    t = float(10 ** rng.uniform(-0.7, 0.7))
    m = list(t * rng.uniform(0.1, 0.4) * rng.dirichlet(np.ones(G)))
    Wc, cbest = W_claim(caps, m, t, ngrid=200)
    sc, mm = member_c(caps, m, cbest)
    p, se = mc_tail(sc, mm, t, 4_000_000)
    z = (p - Wc) / se
    mc_z = max(mc_z, abs(z))
    print(f"  MC of the claimed maximiser: W {Wc:.6g}, MC {p:.6g} +- {se:.1g} (z = {z:+.2f})")
    for _ in range(3):
        sc2, mm2 = random_member(caps, m)
        p2, se2 = mc_tail(sc2, mm2, t, 1_000_000)
        print(f"     random member: MC {p2:.5g} +- {se2:.1g} <= W {Wc:.5g}: {p2 <= Wc + 4 * se2}")
print(f"  largest |z| of the maximiser's Monte Carlo: {mc_z:.2f}")
summary["Thm A: Monte Carlo of the maximiser, largest |z|"] = mc_z


# ---------------------------------------------------------------- 3. Proposition B
section("3. Proposition prop:gamma_weights_lower")
nec_ok = True
for eps, t, c2 in [(0.01, 0.3, 0.2), (0.01, 1.0, 0.3), (0.01, 3.0, 0.3), (0.1, 5.0, 0.1), (0.001, 2.0, 0.6)]:
    caps = [1.0, c2]
    a1, cstar, vt = vertex_tangent(t, eps, caps)
    ag, wv, wt = vt[1]
    # (a) 2 % below the vertex bound: the vertex is unsafe
    w = 0.98 * wv
    Wv = W_claim(caps, [0.0, a1 / w], t)[0] if a1 / w < t else 1.0
    # (b) 2 % below the tangent bound: a point near vertex 1 on the face is unsafe
    w = 0.98 * wt
    d = 1e-3 * a1
    Wt = W_claim(caps, [a1 - w * d, d], t, ngrid=300)[0]
    ok = (Wv > eps) and (Wt > eps or wt >= 1.0)
    nec_ok = nec_ok and ok
    print(f"  eps={eps} t={t} c2={c2}: c*={cstar:.4f} vertex {wv:.4f} tangent {wt:.4f}; "
          f"W/eps at 0.98*vertex: {Wv / eps:.5f}; near vertex 1 at 0.98*tangent: {Wt / eps:.7f}; ok {ok}")
print(f"  bounds necessary on all cases: {nec_ok}")
summary["Prop B: necessity confirmed"] = nec_ok


# ---------------------------------------------------------------- 4. rows
section("4. Rows: face test")
worst2 = 0.0
for eps, t, c2 in [(0.01, 0.2, 0.1), (0.01, 1.0, 0.3), (0.01, 2.0, 0.1), (0.01, 5.0, 0.3),
                   (0.1, 3.0, 0.3), (0.001, 2.0, 0.1)]:
    caps = [1.0, c2]
    a1, cstar, vt = vertex_tangent(t, eps, caps)
    w0 = [1.0, max(vt[1][1], vt[1][2])]
    fm, lam = face_max(t, caps, a1, w0, step=0.025, ngrid=120)
    worst2 = max(worst2, fm / eps - 1.0)
    print(f"  two groups eps={eps} t={t} c2={c2}: w0={w0[1]:.4f}, face max / eps = {fm / eps:.8f}")
print(f"  two groups, w^0: largest face max / eps - 1 = {worst2:.2e}")
summary["two groups, w^0: largest face max/eps - 1"] = worst2

# witnesses: w^0 is not safe for three groups
section("4b. Witnesses against w^0 for three groups")
for eps, caps, t, lam in [(0.01, [1.0, 0.3, 0.0], 1.0, (0.0, 0.5, 0.5)),
                          (0.001, [1.0, 0.4, 0.1], 2.0, (0.0, 0.6, 0.4))]:
    a1, cstar, vt = vertex_tangent(t, eps, caps)
    w0 = [1.0] + [max(v, tg) for (_, v, tg) in vt[1:]]
    m = [a1 * l / w for l, w in zip(lam, w0)]
    Wc, cb = W_claim(caps, m, t, ngrid=300)
    sc, mm = member_c(caps, m, cb)
    p, se = mc_tail(sc, mm, t, 8_000_000)
    print(f"  eps={eps} caps={caps} t={t}: w0={[round(x, 4) for x in w0]}, m={[round(x, 5) for x in m]} "
          f"(sum w m = {sum(w * x for w, x in zip(w0, m)):.6g} = A_1 {a1:.6g}); element at c={cb:.4f}: "
          f"exact tail/eps {Wc / eps:.5f}, MC/eps {p / eps:.5f} +- {se / eps:.5f}")

# coarsened rows (prop:gamma_weights_build (c)): three groups, groups 2 and 3 get the two-group weight of cap c_2
section("4c. Coarsened rows for three groups")
worst3 = 0.0
for eps, caps, t in [(0.01, [1.0, 0.4, 0.1], 1.0), (0.001, [1.0, 0.4, 0.1], 2.0), (0.01, [1.0, 0.3, 0.0], 1.0)]:
    a1, cstar, vt = vertex_tangent(t, eps, caps)
    v2 = max(vt[1][1], vt[1][2])
    w = [1.0, v2, v2]
    fm, lam = face_max(t, caps, a1, w, step=0.05, ngrid=120)
    worst3 = max(worst3, fm / eps - 1.0)
    print(f"  eps={eps} caps={caps} t={t}: w=(1, {v2:.4f}, {v2:.4f}), face max / eps = {fm / eps:.8f}")
print(f"  coarsened rows: largest face max / eps - 1 = {worst3:.2e}")
summary["coarsened rows: largest face max/eps - 1"] = worst3

section("Summary")
for k, v in summary.items():
    print(f"  {k}: {v}")
print(f"  total time {time.time() - T0:.0f} s")
