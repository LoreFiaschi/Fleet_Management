# Lean 4 targets: Gamma cap with several rate groups (results.tex)

Status: statements fixed; not yet formalised.

The probabilistic layer (laws of sums of independent Gamma variables, Levy densities, unimodality) is far from
Mathlib. The targets below therefore split each result into an **abstract core**, which Lean can check with
Mathlib as it is, and **analytic hypotheses**, which the core takes as assumptions and which are proved in the
text from the cited facts. The list of analytic facts that Mathlib may lack is at the end.

## Objects

- `G : ℕ`, `G ≥ 1`; groups indexed by `Fin G`, group `0` is the first group (cap 1).
- Caps `cbar : Fin G → ℝ`, strictly antitone, `cbar 0 = 1`, `0 ≤ cbar g`.
- Means `m : Fin G → ℝ`, `0 ≤ m g`.
- Threshold `t : ℝ`, `0 < t`; level `ε : ℝ`, `0 < ε < 1/2`.
- `Q : ℝ → ℝ → ℝ`, the regularised upper incomplete gamma function, `Q a x = P(Ga(a,1) > x)`.
- `wfun t A = sSup {Q (A/c) (t/c) | c ∈ (0,1]}` (the function `w` of the scoping document); `A1 t ε` the largest
  `A ∈ [0,t)` with `wfun t A ≤ ε`.
- `omega : ℝ → ℝ`, the first-order rate `omega_S` of a fixed element `S`, as a function of the scale `c ∈ [0,∞)`.
- `W : (Fin G → ℝ) → ℝ`, the supremum of the tail over the class with groups (Definition def:gamma_groups);
  in the abstract cores `W` is any function with the stated properties.
- Weights `w : Fin G → ℝ`, `0 < w g ≤ 1`, `w 0 = 1`; the row `∑ g, w g * m g ≤ A1 t ε`.

## T1. Argmax under a cap (Theorem thm:gamma_groups, step 4) — abstract core, fully formalisable

Hypotheses:
- `hq : QuasiconcaveOn ℝ (Set.Ici 0) omega`;
- `huniq : ∀ c0 > 0, ∃! s, s ∈ Set.Icc 0 c0 ∧ ∀ c ∈ Set.Icc 0 c0, omega c ≤ omega s`;
- `s0` the unique maximiser on `Set.Icc 0 1`; `cap ∈ Set.Icc 0 1`.

Claim: `min cap s0` is a maximiser of `omega` on `Set.Icc 0 cap` (and the unique one when `cap > 0`).

Proof idea (the text): case `s0 ≤ cap`; case `s0 > cap`, quasi-concavity on `c ≤ cap < s0`.

## T2. One atom per group (Theorem thm:gamma_groups, step 3) — abstract core

Hypotheses: a finite set `P ⊆ Set.Ioc 0 cbar_g` of distinct scales; a multiplicity map `μ : P → ℕ` with
`μ p ≥ 2` for `p < cbar_g` and `μ p ≥ 1` for `p = cbar_g`; `∑ p, μ p ≤ 2`.
Claim: `P.card ≤ 1`.
(The analytic input, Lemma lem:gamma_omega_shape (a), gives `∑ μ ≤ 2`; it is an analytic hypothesis.)

## T3. Theorem thm:gamma_groups — conditional statement

Hypotheses (analytic, proved in the text):
- (H1) for each `N ≥ 3` a maximiser `S*` of the tail over the elements with at most `N` atoms per group exists,
  and `W = sup_N max_N` (compactness and continuity, step 1 of the proof of thm:gamma_oneterm);
- (H2) the first-order conditions (i)-(iii) at `S*` (Lemma lem:gamma_rates);
- (H3) Lemma lem:gamma_omega_shape for `omega = omega_{S*}`;
- (H4) every merged element `S_c(m)` belongs to the class, and `T_m(c)` is its tail.
Claim: `W m = sSup (T_m '' Set.Ioc 0 1)` and the supremum is attained.
The combinatorial part is T1 + T2; the rest is bookkeeping of suprema.

## T4. Proposition prop:gamma_weights_lower

(a) Vertex bound. Hypotheses: `W (A • e g) = wfun (t / cbar g) (A / cbar g)` for `cbar g > 0` (Theorem A with
one non-zero mean plus the identity `Q (A/(cbar g * u)) (t/(cbar g * u)) = Q ((A/cbar g)/u) ((t/cbar g)/u)`,
which is `ring`/`field_simp`); `A1` is the largest value with `wfun ≤ ε` and lies below its threshold.
Claim: the row safe ⇒ `A1 t ε / w g ≤ cbar g * A1 (t / cbar g) ε`.

(b) Tangent bound, abstract core. Hypotheses: `f : ℝ → ℝ`, `f 0 = ε`, `∀ δ ∈ Set.Ioo 0 η, f δ ≤ ε`,
`HasDerivWithinAt f d (Set.Ici 0) 0`. Claim: `d ≤ 0`.
Analytic hypothesis: `d = omega_g s - (w h / w g) * omega_g (c*_g)` (Lemma lem:gamma_rates (a), linear in the
change of the Levy density). Then `w h ≥ w g * omega_g s / omega_g (c*_g)` needs `omega_g (c*_g) > 0`.

(c) The "moreover" part: `omega_1 (c*) = max` on `[0,1]` (hypothesis, from the proof of thm:gamma_oneterm);
monotonicity of `Q` in its first argument (strict) gives `A^(h) = A1` when `cbar h ≥ c*`.

## T5. Proposition prop:gamma_weights_test — fully formalisable core

Hypotheses: `W` monotone in each coordinate on the nonnegative orthant (`Monotone` on `Fin G → ℝ` restricted to
`0 ≤ m`); `w` positive with `w 0 = 1`; `A > 0`; `A / w g < t` for all `g`; `W m ≤ ε` for every `m ≥ 0` with
`∑ w g * m g = A`. Claim: every `m ≥ 0` with `∑ w g * m g ≤ A` has `∑ m g < t` and `W m ≤ ε`.
Lemmas used: `m' = m + (A - ∑ w m) • e 0` is on the face and `m ≤ m'`; `∑ m' ≤ (∑ w m') / min w`.

## T6. Proposition prop:gamma_weights_build — fully formalisable core

(a) up-closure, (b) convexity: pure inequalities (`min (a, b) ≤ α a + (1-α) b`).
(c) coarsening. Hypothesis: `W m ≤ W2 (∑_{g ≤ k} m g, ∑_{g > k} m g)`, where `W2` is the two-group function
for caps `(1, cbar (k+1))` (the move of mean to a larger cap; analytic hypothesis, a class inclusion).
Claim: the two-group row safe ⇒ the coarsened `G`-group row safe.

## T7. Proposition prop:gamma_groups_safe — fully formalisable core

Hypotheses: `P(D_k > τ) ≤ W m` with `m = β* μ_k` (Lemma lem:gamma_groups_class); `∑ w g * m g ≤ β* ν_k ≤ A1`;
the row safe. Claim: `P(D_k > τ) ≤ ε`. A two-line chain.

## Analytic facts that Mathlib may lack

| Fact | Used in | Status in Mathlib (to check) |
|---|---|---|
| regularised upper incomplete gamma `Q(a,x)`, continuity in `(a,x)`, strict increase in `a` for `x > 0` | T4, the sharp cap | `Real.Gamma` and the gamma distribution exist; the incomplete gamma function and its monotonicity in the shape are probably absent |
| `Q(s, s) → 1/2` and median of a Gamma law below its mean | the cap is below `t` (scoping) | probably absent |
| Levy–Khintchine form of a sum of independent Gamma variables; Levy density `a e^{-y/c}/(c y)` | Lemma lem:gamma_rates | absent (no infinitely divisible laws) |
| differentiation of the tail in the Levy density (the rate formula) | Lemma lem:gamma_rates | absent |
| unimodality of the density of a sum of independent Gamma variables (Yamazato 1978, via self-decomposability) | Lemma lem:gamma_omega_shape | absent |
| running average of a unimodal function is unimodal | Lemma lem:gamma_omega_shape | absent, elementary |
| a Laplace transform of a function with `n` sign changes has at most `n` zeros, counted with multiplicity | Lemma lem:gamma_omega_shape (a) | absent (a Descartes rule for Laplace transforms) |
| identity theorem for analytic functions of one real variable | Lemma lem:gamma_omega_shape (c) | present (`AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq`) |
| Abelian limit `γ ∫ h e^{-γu} du → h(0+)` | `omega(0) = f_S(t)` | probably absent |
| weak convergence and the portmanteau theorem, continuity of the tail in the atoms | step 1 (existence) | partly present (`MeasureTheory.ProbabilityMeasure`, portmanteau for closed and open sets) |
| compactness of the atom set | step 1 | present (`IsCompact` of products of closed intervals) |

Recommendation: formalise T1, T2, T5, T6, T7 and the cores of T4 now; keep the analytic facts as named
hypotheses, each traced to its source in the text.
