import math

# Semikron Danfoss AN 21-001, Table 3 (sintered chips), Sec. 2.5 (k_thickness)
A0, A1, T0, LAM, ALPHA = 2.05e11, 60.0, 38.0, 17.0, -4.3
EA, KB, C, GAMMA = 2.54e-20, 1.38e-23, 1.44, -1.21
TJMIN_C, TON = 60.0, 10.0


def nf(dT, kth=1.0, tjmin_c=TJMIN_C, ton=TON):
    beta = math.exp(-(dT - T0) / LAM)
    tjm = tjmin_c + dT / 2.0 + 273.15
    return (A0 * A1 ** beta * dT ** (-beta) * dT ** ALPHA * math.exp(EA / (KB * tjm))
            * (C + ton ** GAMMA) / (C + 2.0 ** GAMMA) * kth)


def grade(dT, x, kth=1.0):
    n0 = nf(dT, kth)
    return 0.5 * (n0 / nf((1 + x) * dT, kth) + n0 / nf((1 - x) * dT, kth))


def solve_x(G, dT):
    lo, hi = 0.0, 0.95
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if grade(dT, mid) < G:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


dref = 40.0
d_si = 2.0 / nf(dref)
print("N_f Si(40 K) = %.3e, delta_stop Si = %.3e" % (nf(dref), d_si))

lines = {"31": (1.76, 4.32e-4), "83": (1.30, 1.39e-4)}
xs = {k: solve_x(v[0], dref) for k, v in lines.items()}
for k, x in xs.items():
    print("line %s: x = %.3f, G check = %.3f" % (k, x, grade(dref, x)))

print("\nSiC (k_th = 0.33), swing ratio r = dT_SiC / dT_Si")
for r in (0.3, 0.5, 0.7, 1.0, 1.2):
    dsic = r * dref
    n = nf(dsic, 0.33)
    d = 2.0 / n
    row = "r=%.1f dT=%.1f K: N_f=%.3e, delta_stop=%.3e (x%.3g of Si)" % (r, dsic, n, d, d / d_si)
    for k, (G, mu_si) in lines.items():
        Gs = grade(dsic, xs[k], 0.33)
        mu = mu_si * (d * Gs) / (d_si * G)
        row += " | L%s: G=%.2f mu=%.3e" % (k, Gs, mu)
    print(row)

# coolant factor for +/-10 K at the SiC reference swing (T_jm changes with the swing)
for r in (0.7, 1.0):
    dsic = r * dref
    tjm = TJMIN_C + dsic / 2 + 273.15
    up = math.exp(EA / KB * (1 / tjm - 1 / (tjm + 10)))
    dn = math.exp(EA / KB * (1 / tjm - 1 / (tjm - 10)))
    print("r=%.1f coolant factor +10 K: %.3f, -10 K: %.3f" % (r, up, dn))

print("\nthreshold tau = (ln 0.99 / ln 0.85)^(1/k)")
for k in (3, 4, 5, 13.5):
    print("k=%s tau=%.3f" % (k, (math.log(0.99) / math.log(0.85)) ** (1 / k)))

# years to tau on line 31 and 83 (250 weekdays per year as a simple count is NOT used; use days)
print("\ndays to tau at the weekday increment (every day a weekday)")
for r in (0.7, 1.0):
    dsic = r * dref
    d = 2.0 / nf(dsic, 0.33)
    for k, (G, mu_si) in lines.items():
        Gs = grade(dsic, xs[k], 0.33)
        mu = mu_si * (d * Gs) / (d_si * G)
        for tau in (0.396, 0.573):
            print("r=%.1f line %s tau=%.3f: %.0f days (%.1f years)" % (r, k, tau, tau / mu, tau / mu / 365))
for k, (G, mu_si) in lines.items():
    print("Si line %s tau=0.573: %.0f days (%.1f years)" % (k, 0.573 / mu_si, 0.573 / mu_si / 365))

# Yu et al. 2021 (T3), Table 3: inverter parts cost, US$ (120 kW rated)
si_parts = 756 + 56 + 225 + 150 + 37 + 169
sic_parts = 1875 + 56 + 225 + 150 + 37 + 169
print("\nT3 parts: Si %d US$ (%.1f US$/kW), SiC %d US$ (%.1f US$/kW), ratio %.2f"
      % (si_parts, si_parts / 120, sic_parts, sic_parts / 120, sic_parts / si_parts))
for p in (360.0,):
    for rpe in (1.36, 2.05):
        print("  %0.f kW, RPE %.2f: Si %.0f US$, SiC %.0f US$" % (p, rpe, si_parts / 120 * p * rpe, sic_parts / 120 * p * rpe))
