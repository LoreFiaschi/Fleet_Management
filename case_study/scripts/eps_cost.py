"""Cost of the risk level eps in the case-study models: usable share of the threshold.

Tires (inverse Gaussian cap of the library, and Gamma exact tail), battery (Gamma exact tail),
inverter (Hoeffding margin at the last admissible weekday, lines 31 and 83).
"""
import math
import sys
import numpy as np
from scipy import stats, integrate, optimize

sys.stdout.reconfigure(encoding="utf-8")
EPS = (1e-2, 1e-3, 1e-4)

print("Tires, drive axle, tau = 18.4 mm: largest mean as a share of tau")
tau = 18.4
for c in (0.19, 0.30):
    lam = 1.0 / (c * c)
    Z = stats.invgauss(mu=1.0 / lam, scale=lam)
    beta = 1.0 / (c * c * tau)
    row = []
    for eps in EPS:
        q = Z.isf(eps)
        tail, _ = integrate.quad(lambda z: z * Z.pdf(z), q, np.inf)
        f_ig = eps / tail
        m_ga = optimize.brentq(lambda m: stats.gamma(a=beta * m, scale=1.0 / beta).sf(tau) - eps, 1e-6, tau)
        row.append(f"eps={eps:g}: IG cap {f_ig:.3f}, Gamma {m_ga / tau:.3f}")
    print(f"  c={c:.2f}: " + " | ".join(row))

print("Battery, tau = 0.20, c = 0.29 (Gamma rate 1/(c^2 tau)): largest mean as a share of tau")
tau, c = 0.20, 0.29
beta = 1.0 / (c * c * tau)
row = []
for eps in EPS:
    m = optimize.brentq(lambda m: stats.gamma(a=beta * m, scale=1.0 / beta).sf(tau) - eps, 1e-9, tau)
    row.append(f"eps={eps:g}: {m / tau:.3f}")
print("  " + " | ".join(row))

print("Inverter, tau = 0.57, Hoeffding, support 1.725 mu: margin share of tau")
TAU, BF = 0.57, 1.725
for name, mu in (("31", 4.323e-4), ("83", 1.385e-4)):
    b = BF * mu
    row = []
    for eps in EPS:
        n = 0
        while True:
            m = n + 1
            t = TAU - m * mu
            if t <= 0 or math.exp(-2.0 * t * t / (m * b * b)) > eps:
                break
            n = m
        row.append(f"eps={eps:g}: {100 * (TAU - n * mu) / TAU:.1f} %")
    print(f"  line {name}: " + " | ".join(row))
