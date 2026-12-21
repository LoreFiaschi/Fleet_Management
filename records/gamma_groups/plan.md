# Gamma cap with several rate groups: plan of results

Status: done (21 Dec 2026). results.tex, check.py (+ check_output.txt), lean_targets.md, refs.bib written;
results.tex builds in wrap.tex with 0 errors, 0 undefined references, 0 overfull boxes (7 pages, read).
Next (main session): check the proofs; decide whether to extract F2 as a lemma of scoping.tex; Lean on the
targets of lean_targets.md.

Labels in results.tex: def:gamma_groups, lem:gamma_omega_shape (F2), thm:gamma_groups (Theorem A),
lem:gamma_groups_class, eq:gamma_groups_row, prop:gamma_weights_lower (B), prop:gamma_weights_test (C),
prop:gamma_weights_build (D), prop:gamma_groups_safe, rem:gamma_weights_open.
Notation: the caps are written \bar c_g in results.tex (c is the scale variable); here c_g.

Notation of `scoping.tex` (subsection "Gamma: a sharp cap on the mean"): Q(a, x), G(m), W(m, t), omega_S,
A_1(t, eps), w(A) = max_{c in (0,1]} Q(A/c, t/c). Units of 1/beta*, t = beta* tau.

## Facts (no proof; reference)

- **F1 (first-order rates).** Lemma lem:gamma_rates holds for every law in G(m) with at least one term; the rate is
  linear in the change of the Levy density (proof of lem:gamma_rates).
- **F2 (shape of omega_S).** Let the law of S be in G(m), m < t, with at least one term; gamma = 1/c. Then
  (i) for every constant v, omega_S - v has at most two zeros in gamma > 0, counted with multiplicity;
  (ii) omega_S is quasi-concave in c on [0, infinity);
  (iii) for every gamma_0 > 0, the maximum of omega_S over [gamma_0, infinity] is attained at one point only.
  Reference: steps 3 and 4 of the proof of thm:gamma_oneterm, which use only that the law of S* is in G(m) with a
  term (unimodality: Roosta-Khorasani and Szekely 2015, Theorem 4; Szekely and Bakirov 2003, proof of Theorem 4).
  Step 4 states (iii) for gamma_0 = 1; its argument ("two maximisers would make omega constant between them")
  does not use gamma_0 = 1. **Proposal for the main session:** state F2 as a lemma of its own in scoping.tex,
  so that thm:gamma_oneterm and Theorem A both cite it.
- **F3 (existence and continuity).** Step 1 of the proof of thm:gamma_oneterm: the tail is continuous on a
  compact set of atoms, because only the constant element has an atom of probability.
- **F4 (classes are nested).** G(m; c) is a subset of G(sum_g m_g) (every scale is at most 1). Moving mean from a
  group to a group with a larger cap enlarges the class. Adding a constant to a group raises the tail
  (proof of lem:gamma_monotone). So W(m; c, t) is non-decreasing in each m_g and W(m; c, t) <= W(sum_g m_g, t).
- **F5 (one group alone).** Theorem A with one non-zero mean, and the scale invariance
  Q(A/c, t/c) = Q((A/c_g)/(c/c_g), (t/c_g)/(c/c_g)): the cap of group g alone is
  A^(g) = c_g A_1(t/c_g, eps) for c_g > 0, the sharp cap computed with the group's own rate
  (A_1(beta_g tau, eps)/beta_g in units of damage).

## Definitions

- **D1 (class with groups of scale caps).** 1 = c_1 > c_2 > ... > c_G >= 0; m_g >= 0. G(m; c): laws of
  S = sum_g S_g, independent, S_g = delta_g + sum_i c_{g,i} Y_{g,i}, scales in (0, c_g], E S_g = m_g.
  The constant: delta_g >= 0 may sit in any group (scale 0 <= c_g). A group of cap 0 holds only a constant.
  Known constants of a state go into the group of cap 0 if the formulation has one, otherwise into any group.
- **D2.** W(m; c, t) = sup of P(S > t) over G(m; c), for sum_g m_g < t.
- **D3 (the merged element).** For c in (0, 1]: S_c(m) = sum_g T_g, T_g = s Ga(m_g/s, 1) with s = min(c, c_g),
  T_g = m_g if s = 0. T_m(c) = P(S_c(m) > t).
- **D4 (safe row).** For w in (0, 1]^G with w_1 = 1: the row sum_g w_g m_g <= A_1(t, eps) is safe if every
  m >= 0 that satisfies it has sum_g m_g < t and W(m; c, t) <= eps.

## Statements that need a proof

1. **Theorem A (worst case with several groups).** If 0 < sum_g m_g < t and m_g > 0 for some g with c_g > 0, then
   W(m; c, t) = max_{c in (0,1]} T_m(c). The maximiser merges the groups with c_g >= c into one term at
   scale c and keeps every other group at its own cap. G = 1 is thm:gamma_oneterm. **Proved** (results.tex).
2. **Lemma (true states).** On every day, the law of beta* D_k is in G(beta* mu^(1)_k, ..., beta* mu^(G)_k; c),
   with mu^(g)_k the mean of the terms of group g. As lem:gamma_class. **Proved** (one paragraph).
3. **Proposition B (lower bounds on the weights).** If eps < 1/2 and the row with weights w is safe:
   (a) vertex bound: w_g >= A_1/A^(g) (for c_g = 0: w_g > A_1/t);
   (b) tangent bound at every binding vertex: if w_g = A_1/A^(g), then for every h,
   w_h >= w_g max_{s in [0, c_h]} omega^g(s) / omega^g(c*_g), with S^g = c*_g Ga(A^(g)/c*_g, 1) the worst element
   at the vertex of g. Vertex 1 always binds. Both bounds from vertex 1 are in (0, 1] and equal 1 for c_h >= c*:
   a group whose cap is at least c* gains nothing. w^0 = max of (a) and (b) from vertex 1. **Proved**.
4. **Proposition C (exact test).** The row is safe iff A_1/w_g < t for every g and
   max_{c in (0,1]} T_m(c) <= eps for every m >= 0 with sum_g w_g m_g = A_1. **Proved** (Theorem A + F4).
5. **Proposition D (safe rows from safe rows).** (a) up-closed, (b) convex, (c) coarsening: a safe two-group row
   for caps (1, c_{k+1}) with weight v gives the safe G-group row (1, ..., 1, v, ..., v) (k ones). **Proved**.
6. **Proposition (schedules).** A safe row, imposed on a tracked value nu_k >= sum_g w_g mu^(g)_k with the
   one-sided day map, gives P(D_k > tau) <= eps. **Proved** (Lemma of item 2 + safety).
7. **Open (remark rem:gamma_weights_open).** Two groups: w^0 safe on 84 grid cases, not proved. Three groups:
   w^0 is NOT safe in general (two witnesses, exact and Monte Carlo); w^1 (w^0 raised until (b) holds at every
   binding vertex) passed 6 of 6 grid cases, not proved.

## Literature

Searched 21 Dec 2026 (web search, four queries). Evidence basis per work:

| Work | Basis | What it gives for the question |
|---|---|---|
| Diaconis, Perlman (1990), IMS LNMS 16, 147-166, doi:10.1214/lnms/1215457557 | **read in full** later on 21 Dec 2026 (Internet Archive copy of the Project Euclid chapter): `records/reading_gamma_tails.md` | iid gamma units of one shape, majorisation with equal sums; unique crossing in four cases (p. 149); no caps, no groups: no answer to item 7 |
| Bock, Diaconis, Huffer, Perlman (1987), Canad. J. Statist. 15, 387-395 | article **not read** (Wiley, JSTOR: bot checks); its technical report (Stanford TR 379, 1986, three authors) **read in full** later on 21 Dec 2026: `records/reading_gamma_tails.md` | Theorem 5 of the report (p. 21): the cdf is concave in the weights where t ≥ (nα + 1) max θ_i, also across different sums; no answer to item 7, a possible tool (see the record) |
| Szekely, Bakirov (2003); Roosta-Khorasani, Szekely, Ascher (2015); Yu (2017); Roosta-Khorasani, Szekely (2015); Janson (2018) | read in full on 26 Oct 2026; record `archive/merge-2026/analysis/gamma_literature.md` (used as the record states it, not re-read) | every extremal result is for weighted sums of iid gamma units of one shape, weights on the simplex or ordered by majorisation; none treats unequal shapes with a cap on the scales, and none treats several groups of caps |
| Roosta-Khorasani, Szekely (2015), Theorem 4; Szekely, Bakirov (2003), proof of Theorem 4 | record `archive/merge-2026/analysis/gamma_unimodal.md` | unimodality of sums of independent gamma variables (used by thm:gamma_oneterm, step 3, so by F2) |
| Strack, Westermann (2026), "Sharp tail bounds beyond twice the mean", arXiv:2608.06317 | **not read** (search snippet only) | Samuels-type problem: sup of P(S >= t) over independent nonnegative variables with prescribed means; its extremals are not gamma laws, so at most a weaker bound for our class |

Downloads: two attempts, both refused (the budget of two is used). Nothing downloaded into `literature/gamma/`.

Verdict: no work read or found proves thm:gamma_oneterm or its extension to several groups of scale caps. The
extension is our own. Diaconis and Perlman (1990) and the report behind Bock et al. (1987) were read later on
21 Dec 2026 and do not change this verdict (`records/reading_gamma_tails.md`).

## Numerical check

`check.py` (run 21 Dec 2026, 489 s; output `check_output.txt`). Tails of Gamma sums: a series recalled from
Moschopoulos (1985, not read) and a quantile quadrature (`gsum.py`); both checked against each other and Monte Carlo.

| Statement | Check | Largest violation |
|---|---|---|
| library | series against quadrature, 5 cases; Monte Carlo 2e6 draws | relative difference 2.4e-8; Monte Carlo within 2 standard errors |
| G = 1 (thm:gamma_oneterm) | A_1/A_hat at eps = 0.01 against the scoping table | 4.7e-4 (the table has 3 digits) |
| Theorem A | 600 random members (G = 2, 3, with constants and caps 0), P(S > t) against max_c T_m(c) | relative excess 0 (no member above the claim) |
| Theorem A | Nelder-Mead over members with two atoms and a constant per group, 14 instances x 3 starts | relative excess 1.6e-13 (rounding) |
| Theorem A | Monte Carlo (4e6 draws) of the claimed maximiser, 6 instances; 18 random members | largest abs(z) = 1.80; members all below W |
| Proposition B | weights at 0.98 x each bound, 5 cases | W > eps in every case (bounds necessary) |
| Proposition C, w^0, two groups | face test, 6 cases, face step 0.025 | face max / eps - 1 = 0 |
| w^0, three groups | 2 witnesses, exact and Monte Carlo (8e6 draws) | W / eps = 1.233 (MC 1.236 +- 0.004) and 1.138 (MC 1.128 +- 0.012) |
| Proposition D (c), three groups | coarsened rows, 3 cases | face max / eps - 1 = 0 |

Wider grids (scripts and outputs in this folder):
- `explore.py` (15 cases) and `explore2.py` (63 cases: eps 0.001, 0.01, 0.1; t 0.2 to 5; c_2 0.6, 0.3, 0.1):
  two groups, w^0, face max / eps = 1.0000000 in all 78 cases. Vertex weights alone fail for large t (up to 2.72),
  tangent weights alone fail for small t (up to 10.6).
- `explore3.py` (36 cases, three groups, caps (1, 0.4, 0.1) and (1, 0.3, 0)): w^0 fails in 7 cases, up to 1.68
  (one more case is outside the domain: the vertex bound of a cap-0 group is strict).
- `explore4.py`: w^1 passes all 6 failing cases tested (face step 0.05, face max / eps = 1.0000000).

Limits of the check: the maximum over c uses a grid of 100 to 300 points plus a bounded refinement; the face
test uses grids (step 0.025 for two groups, 0.05 to 0.1 for three). It is evidence, not a certificate.

## Exploration (two groups, eps = 0.01; explore.py, explore_out_001.txt)

Face of the row: m = ((1 - th) A_1, th A_1 / w), th in [0, 1]; value max over the face of W / eps.

| t | c_2 | c* | vertex w | tangent w | face max, vertex w | face max, tangent w |
|---|---|---|---|---|---|---|
| 0.1 | 0.06 | 0.223 | 0.534 | 0.498 | 1.000 | 1.082 (at th = 1) |
| 0.3 | 0.06 | 0.669 | 0.150 | 0.062 | 1.000 | 10.6 (at th = 1) |
| 1 | 0.2 | 1 | 0.185 | 0.113 | 1.000 | 3.67 (at th = 1) |
| 3 | 0.2 | 1 | 0.274 | 0.341 | 1.099 (th = 0.45) | 1.000 |
| 10 | 0.06 | 1 | 0.480 | 0.640 | 2.72 (th = 0.8) | 1.000 |

- Small t: the vertex bound binds; the safe set is convex along the face.
- Large t: the tangent bound binds; the vertex weight fails in the middle of the face (the Gaussian picture:
  safe iff mean + k sqrt(variance) <= t, a concave function of m, so the unsafe set is convex).
- In all 15 cases, max(vertex, tangent) gave face max = 1 exactly (at a vertex).

## Open points

- **A proof that w^0 is safe for two groups.** The numerics say the safe region along the face is either convex
  (small t: the vertex bound binds) or has a convex complement (large t: the tangent bound binds, as in the
  Gaussian picture mean + k sqrt(variance) <= t); no proof that there is no mixed case.
- **A proof that w^1 is safe for three or more groups**, or a counterexample with an interior maximum.
- **Explicit weights proven safe without computation.** None below 1 is proven: every safe row with some w_g < 1
  rests on the face test of Proposition C, which is a numerical maximum over the face and c. For two groups this
  is a maximum over two variables; Proposition D builds G-group rows from such two-group certificates.
- **A certified face test** (interval arithmetic or Lipschitz bounds on T_m(c)) would turn the offline
  computation into a proof for each instance.
- **Diaconis and Perlman (1990)** read on 21 Dec 2026: no equivalent result (`records/reading_gamma_tails.md`).
  A lead from the same record: Theorem 5 of the Bock-Diaconis-Huffer report (p. 21) makes the tail convex in the
  weights where t ≥ (nα + 1) max θ_i, which could support a partial proof for large t.
- **Proposal:** extract F2 (steps 3-4 of the proof of thm:gamma_oneterm) into a lemma of scoping.tex, so that
  thm:gamma_oneterm and Theorem A cite it; results.tex already states it as lem:gamma_omega_shape.
- **Choice of the weights for the formulation** (for the user): w^1 with the face test, or a convex combination
  of coarsened rows (Proposition D); the second is cheaper to certify for many groups.
