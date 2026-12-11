# Retyped formulas of NREL BLAST-Lite models (read as text, not imported).
# Computes calendar fade per day and cycle fade per EFC for LFP and NMC cells.
import math

def Ua(soc):
    Xa = 8.5e-3 + soc * (0.78 - 8.5e-3)
    return (0.6379 + 0.5416 * math.exp(-305.5309 * Xa)
            + 0.044 * math.tanh(-(Xa - 0.1958) / 0.1088)
            - 0.1978 * math.tanh((Xa - 1.0571) / 0.0854)
            - 0.6875 * math.tanh((Xa + 0.0117) / 0.0529)
            - 0.0175 * math.tanh((Xa - 0.5692) / 0.0875))

def K(TC):
    return TC + 273.15

# Each model: cal(T,soc) -> (k, p, scale) with loss = k*(days/scale)^p
#             cyc(T,soc,dod,c) -> (k, p, scale) with loss = k*(efc/scale)^p
def lfp250_cal(TC, soc):
    T = K(TC)
    return 8.37e4 * math.exp(-5.21e3 / T) * math.exp(-3.56e3 * Ua(soc) / T), 0.526, 1.0

def lfp250_cyc(TC, soc, dod, c):
    T = K(TC)
    return (4.38e-8 + 1.55e-8 * dod + 1.68e-7 * c) * (math.exp(2.19e3 / T) + math.exp(-1.55e5 / T)), 0.828, 1.0

def nmcA_cal(TC, soc):
    TN = K(TC) / (273.15 + 35); UaN = Ua(soc) / 0.123
    return 8.71e-7 * math.exp(10 * TN**3 * (1 / UaN**(1/3))), 0.578, 1e3

def nmcA_cyc(TC, soc, dod, c):
    TN = K(TC) / (273.15 + 35)
    k = abs(0.0267 + 1.64 * TN**3 * dod**0.5 + 0.011 * math.exp((1 / TN**0.5) * c**2)
            - 0.44 * math.exp(dod**0.5 * TN**2 * c**0.5))
    return k, 1.11, 1e4

def nmcB1_cal(TC, soc):
    TN = K(TC) / (273.15 + 35); UaN = Ua(soc) / 0.123
    return 36.2 * math.exp(-4.4 * (1 / TN**3) * UaN**(1/3)), 0.708, 1e4

def nmcB1_cyc(TC, soc, dod, c):
    TN = K(TC) / (273.15 + 35)
    return abs(0.844 * ((dod**2) * TN**3 * c**0.5)**0.458), 0.467, 1e5

def nmcB2_cal(TC, soc):
    TN = K(TC) / (273.15 + 35); UaN = Ua(soc) / 0.123
    return 12 * math.exp(-3.91 * (1 / TN**3) * UaN**(1/3)), 0.584, 1e4

def nmcB2_cyc(TC, soc, dod, c):
    TN = K(TC) / (273.15 + 35)
    k = (2.2e9 * (dod * (1 / TN**3) * c**0.5)**11.9
         * math.exp(-35.7 * dod * (1 / TN**2) * c**0.5)
         * math.exp(13.7 * dod**2 * (1 / TN**3) * c))
    return k, 0.907, 1e4

def arr(T, Ea):
    return math.exp(-(Ea / 8.3144) * ((1 / T) - (1 / 298.15)))

def denso_b1t(TC, soc):
    T = K(TC)
    return arr(T, 37000) * (-0.000197 + 0.0101 * soc - 0.0157 * soc**2 + 0.00835 * soc**3
                            - 4.06e-6 * soc * T + 3.32e-5 * max(0, T - 328.15))

def denso_cal(TC, soc):
    return denso_b1t(TC, soc), 0.5, 1.0

def denso_cyc(TC, soc, dod, c):
    T = K(TC)
    stress = (dod * c)**0.5   # c = mean charging C-rate
    b1N = max(0, 3.24 * arr(T, -58000) * stress * (1 + 2.1 * soc) - 0.099) + 1.44 * arr(T, -13000) * dod**6
    return denso_b1t(TC, soc) * b1N * 0.985, 0.5, 1.0

def loss(kps, x):
    k, p, s = kps
    return k * (x / s)**p

def marginal(kps, x):
    k, p, s = kps
    return k * p * (x / s)**(p - 1) / s

models = {
    "LFP 250Ah (B8a)": (lfp250_cal, lfp250_cyc),
    "NMC-Gr A 75Ah": (nmcA_cal, nmcA_cyc),
    "NMC-Gr B1 50Ah": (nmcB1_cal, nmcB1_cyc),
    "NMC-Gr B2 50Ah": (nmcB2_cal, nmcB2_cyc),
    "NMC622 DENSO 50Ah": (denso_cal, denso_cyc),
}

print("Ua(0.5) =", round(Ua(0.5), 4))
print("\n== Calendar, 25 C, SOC 0.5 ==")
for name, (cal, cyc) in models.items():
    kp = cal(25, 0.5)
    print(f"{name:20s} loss 1y {loss(kp,365)*100:6.2f}%  3y {loss(kp,1095)*100:6.2f}%  10y {loss(kp,3650)*100:6.2f}%  "
          f"marg@3y {marginal(kp,1095):.2e}/d  secant10y {loss(kp,3650)/3650:.2e}/d")

print("\n== Calendar: ratio of 10-year loss to 25 C / SOC 0.5 ==")
for name, (cal, cyc) in models.items():
    base = loss(cal(25, 0.5), 3650)
    temps = [10, 15, 20, 30, 35]
    socs = [0.3, 0.7, 0.9, 1.0]
    rt = " ".join(f"{t}C:{loss(cal(t,0.5),3650)/base:5.2f}" for t in temps)
    rs = " ".join(f"SOC{s}:{loss(cal(25,s),3650)/base:5.2f}" for s in socs)
    print(f"{name:20s} {rt} | {rs}")

print("\n== Cycle, 25 C, SOC 0.5 ==")
for name, (cal, cyc) in models.items():
    for dod in (0.4, 0.6, 0.8):
        for c in (0.3, 0.5, 1.0):
            kp = cyc(25, 0.5, dod, c)
            print(f"{name:20s} DOD {dod} C {c}: loss@1000 {loss(kp,1000)*100:6.2f}% @3000 {loss(kp,3000)*100:6.2f}% @4000 {loss(kp,4000)*100:6.2f}%  "
                  f"marg@1000 {marginal(kp,1000):.2e} marg@3000 {marginal(kp,3000):.2e} secant3000 {loss(kp,3000)/3000:.2e}")

print("\n== Cycle: temperature ratio of loss at 3000 EFC (DOD 0.8, C 0.3) to 25 C ==")
for name, (cal, cyc) in models.items():
    base = loss(cyc(25, 0.5, 0.8, 0.3), 3000)
    print(f"{name:20s} " + " ".join(f"{t}C:{loss(cyc(t,0.5,0.8,0.3),3000)/base:5.2f}" for t in (10, 15, 20, 30, 35)))
