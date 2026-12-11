"""Share of the threshold that each reliability row keeps as a margin at the last admissible period,
for the inverter power modules (table tab:cs_inv_bounds of scoping.tex).

The damage grows by equal weekday increments without repair: mean mu, support b = 1.725 mu (1.5 x 1.15,
component_inverter.md), variance at most mu (b - mu) for Bernstein and Cantelli.
For each bound, n is the largest number of periods whose row still holds; the margin is (tau - n mu) / tau.
Usage: python bound_margins.py [mu ...]   (default: the weekday means of the case-study lines)
"""
import math
import sys

TAU = 0.57
B_FACTOR = 1.725


def margin(mu, eps, bound):
    b = B_FACTOR * mu
    var = mu * (b - mu)
    n = 0
    while True:
        m = n + 1
        t = TAU - m * mu
        if t <= 0:
            break
        if bound == "hoeffding":
            ok = math.exp(-2.0 * t * t / (m * b * b)) <= eps
        elif bound == "bernstein":
            ok = math.exp(-t * t / (2.0 * (m * var + b * t / 3.0))) <= eps
        else:  # cantelli
            ok = m * var / (m * var + t * t) <= eps
        if not ok:
            break
        n = m
    return (TAU - n * mu) / TAU


lines = {"759": 2.0e-4, "768": 2.65e-4} if len(sys.argv) == 1 else {}
for a in sys.argv[1:]:
    name, mu = a.split("=")
    lines[name] = float(mu)
for bound in ("hoeffding", "bernstein", "cantelli"):
    cells = []
    for eps in (0.01, 0.001):
        for name, mu in lines.items():
            cells.append(f"{name}, eps={eps}: {100 * margin(mu, eps, bound):.1f} %")
    print(f"{bound:9s} " + " | ".join(cells))
