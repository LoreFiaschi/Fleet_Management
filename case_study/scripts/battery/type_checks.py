# Checks of the two battery types against maker claims and field data (my computation).
import statistics as st

# Central values chosen in the dossier (secant rates, 25 C)
cal = {"NMC": 2.3e-5, "LFP": 1.0e-5}            # per day
kefc = {"NMC_d06": 3.6e-5, "NMC_d04": 2.5e-5, "NMC_d08": 5.1e-5, "LFP": 4.0e-5}

# medians of BLAST secant values (from blast_types.py output)
nmc_cal_secant10 = [4.30e-6, 3.76e-5, 2.43e-5, 2.26e-5]
print("NMC calendar secant 10y median", st.median(nmc_cal_secant10))
for dod, vals in {"0.4": [3.24e-5, 1.71e-5, 5.53e-6, 5.43e-5],
                  "0.6": [4.68e-5, 2.49e-5, 2.62e-5, 6.85e-5],
                  "0.8": [5.88e-5, 3.23e-5, 4.39e-5, 8.68e-5]}.items():
    print("NMC k_EFC secant 3000, DOD", dod, "median", st.median(vals), "min", min(vals), "max", max(vals))

# Lines from scoping.tex: EFC per weekday 1.02 (line 31) and 0.50 (line 83)
for line, efc in (("31", 1.02), ("83", 0.50)):
    for t, kk in (("NMC depot DOD0.6", ("NMC", "NMC_d06")), ("NMC opp DOD0.4", ("NMC", "NMC_d04")), ("LFP", ("LFP", "LFP"))):
        mu = cal[kk[0]] + efc * kefc[kk[1]]
        print(f"line {line} {t:18s} mu/day {mu:.2e}  years to 0.20 {0.20/mu/365:5.1f}  years to 0.30 {0.30/mu/365:5.1f}")

# MAN claim: 1 million km over up to 14 years
for E in (356, 445):
    for e in (1.0, 1.1):
        efc = 1e6 * e / E
        D = 14 * 365 * cal["NMC"] + efc * kefc["NMC_d06"]
        print(f"MAN claim: E {E} kWh, e {e} kWh/km -> EFC {efc:.0f}, fade after 14 y {D:.3f}")

# Akasol claim 4,000 cycles, ten years
for k in ("NMC_d04", "NMC_d06", "NMC_d08"):
    print(f"Akasol 4000 EFC in 10 y, {k}: fade {3650*cal['NMC'] + 4000*kefc[k]:.3f}")

# MAN reliable range: DOD 65 % at start, max 90 %
print("SOH at which 65 % of new capacity needs 90 % DOD:", round(0.65/0.90, 3))
# BVB lighTram 25 OPP: usable share
print("lighTram 25 OPP usable share:", round(185/533, 3))

# CB B9 check (one LFP bus, 404 Ah x 598.92 V, 46,380 km, about one year, 3.6 % measured)
E9 = 404 * 598.92 / 1000
for e in (0.8, 1.2):
    efc = 46380 * e / E9
    lin = 365 * cal["LFP"] + efc * kefc["LFP"]
    # power-law BLAST LFP at 25 C, 50 % SOC, DOD 0.8, 0.3C: 1.10 % at 1 year; 5.03 % at 1000 EFC, exponent 0.828
    pl = 0.0110 + 0.0503 * (efc / 1000) ** 0.828
    print(f"B9: E {E9:.0f} kWh, e {e} -> EFC {efc:.0f}; linear model {lin*100:.2f} %, BLAST power law {pl*100:.2f} %, measured 3.60 %")

# mass per kWh
for name, kwh, kg in (("MAN NMC FF04", 89, 620), ("MAN NMC FF02", 89, 595), ("MAN NMC FF03", 89, 600),
                      ("Volvo LFP flat 44", 44, 263), ("Volvo LFP flat 39", 39, 234.5),
                      ("Volvo NCA flat", 94, 600), ("Volvo NCA cube", 90, 535)):
    print(f"{name:18s} {kg/kwh:5.2f} kg/kWh  {kwh*1000/kg:5.0f} Wh/kg")

# Price ratio LFP/NMC
print("BNEF 2025 LFP/NMC", round(81/128, 2), "; Goehlich 2017 LFP/NMC", round(430/800, 2))
for E in (264,):
    for p in (230, 140):
        print(f"E {E} kWh x {p} EUR/kWh = {E*p:.0f} EUR")
print("NMC C_rep/E 60000/264 =", round(60000/264), "EUR/kWh")
print("LFP C_rep central 0.6*60000 =", 0.6*60000, "; range", 0.54*40000, 0.63*110000)
for crep in (60000, 36000):
    print(f"C_R = C_rep/D at D 0.15: {crep/0.15:.0f}; at D 0.10: {crep/0.10:.0f}")
print("beta at tau 0.20:", round(1/(0.29**2*0.20)), " at tau 0.28:", round(1/(0.29**2*0.28)), " at tau 0.30:", round(1/(0.29**2*0.30)))
