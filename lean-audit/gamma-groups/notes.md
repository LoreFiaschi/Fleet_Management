# Lean audit notes: Gamma cap with several rate groups

Status: done

Independent check (fidelity of the translation): done. Record: scratchpad `lean_fidelity/fidelity.md`. 6 rows; 1 changed truth (`hmono` of `prop_weights_test` lacked the condition `sum m' < t`): fixed in Lean (hypothesis and witness), file rechecked (`ok: true`, SHA-256 equal). 5 cosmetic rows: generalisations (arbitrary `a1`, `0 < eps`, lower bound `zmult`, `tail_le_one`/`hQle`, `GroupFacts` without `sum m < t`) now stated in the docstrings; the sign hypothesis `0 < omg cstar` is a paper gap, recorded as Finding 6 (fixed in text, open in Lean). 11 missing items are listed in the report, Section 3. Added Finding 3 (domain of omega).

## Request

Paper: `records/gamma_groups/results.tex` (builds on `scoping.tex`, subsection "Gamma: a sharp cap on the mean").
Scope (set by the main session): abstract cores T1, T2, T3 (conditional), T4 (a), (b), (c), T5, T6 (a), (b), (c), T7 of
`records/gamma_groups/lean_targets.md`. The analytic facts (incomplete gamma function, Levy density, rate formula,
unimodality, sign changes, existence step) are not formalised; each enters as an explicit hypothesis and is recorded as
"open: analytic, not formalised".

Files: `LeanAudit/GammaGroups/{Defs,Core,Rows,Build,Main,Witness}.lean`, merged into `PaperFormalization.lean`
(copy in this folder; SHA-256 equals `file_sha256` of `lean_check.json`; `ok: true`, 46 theorems, 0 errors, 0 `sorry`,
only standard axioms). Report: `report/gamma_groups_lean_audit.pdf`. Statements for the fidelity checker:
scratchpad `statements_part1.lean` (made with `extract_statements.py --part 1`).

## Inventory

| Id | Kind | Location in results.tex | Text (short) | Uses | Lean name | Outcome |
|---|---|---|---|---|---|---|
| D0 | definition | Def. def:gamma_groups, l.14 | caps, class with groups | | `IsCaps`, `Elem`, `IsElem`, `Wcls`, `merged`, `Tm` | translated (see Decisions) |
| L1 | lemma, analytic | Lemma lem:gamma_omega_shape, l.41 | shape of the rate (a), (b), (c) | scoping Lemma rates, Yamazato | `GroupFacts.shape_a/b/c` | open: analytic, not formalised; Mathlib lacks unimodality of Gamma sums and a sign-change rule for Laplace transforms |
| L2 | lemma, analytic | Lemma lem:gamma_rates (scoping) | rate formula, first-order conditions | | `GroupFacts.foc_move/foc_scale`, `hrate` in T4b | open: analytic, not formalised; Mathlib lacks infinitely divisible laws and the rate formula |
| S1 | proof step, analytic | proof of thm:gamma_groups, step 1 | maximiser exists, tail values | | `GroupFacts.exists_max/tail_le_one/tail_const/tail_merged_pos` | open: analytic, not formalised |
| T1 | proof step 4 (core) | step 4, l.100 | `s_g = min(cbar_g, s0)` | shape (b), (c) | `argmax_under_cap` | proved (conditional on L1) |
| T2 | proof step 3 (core) | step 3, l.91 | at most one atom per group | shape (a) | `one_atom_of_multiplicity` | proved (conditional on L1) |
| T3 | Theorem thm:gamma_groups | l.56 | `W = max_c T_m(c)` | T1, T2, `GroupFacts` | `thm_gamma_groups` (+ `maximiser_eq_merged`) | proved, conditional on `GroupFacts` (L1, L2, S1); witness: `witness_thm_gamma_groups`, `wfacts` |
| T4a | Prop. prop:gamma_weights_lower (a) | l.175 | vertex bound | Thm for one mean (hypothesis `hW`) | `prop_weights_lower_a`, `wfun_scale` | proved, conditional on `hW`; witness `witness_prop_weights_lower_a` |
| T4b | same (b) | l.176 | tangent bound | rate formula (`hrate`), `hclass` | `prop_weights_lower_b`, `tangent_nonpos` | proved, conditional on the rate formula and on `0 < omg cstar`; witness `witness_prop_weights_lower_b` |
| T4c | same, last paragraph | l.182 | bounds in (0,1], equal 1 if cbar_h >= c* | `hmax`, `hpos`, `hQ*`, `hmove`, `hW` | `prop_weights_lower_c`, `_c_cap`, `_c_vertex`, `_c_vertex_eq` | proved, conditional; witnesses `witness_prop_weights_lower_c`, `witness_prop_weights_lower_a` |
| T5 | Prop. prop:gamma_weights_test | l.230 | exact test of a row | `hmono`, `hthm`, `hconst`, `hTle` | `prop_weights_test` | proved, conditional; witness `witness_prop_weights_test` |
| T6a-c | Prop. prop:gamma_weights_build | l.256 | up-closure, convexity, coarsening | class inclusion (`hclass`) in (c) | `prop_weights_build_a/b/c` | proved (a), (b) unconditional; (c) conditional; witness `witness_prop_weights_build_c` |
| T7 | Prop. prop:gamma_groups_safe | l.290 | safe row gives safe schedule | `hPD` (Lemma groups_class) | `prop_groups_safe` | proved, conditional on `hPD`; witness `witness_prop_groups_safe` |
| P1 | prose claim | proof of Prop. lower (b) | divides by `omega^g(c*_g)`; positivity stated for `g = 1` only | | hypothesis in `prop_weights_lower_b` | open: analytic (sign of the rate for `g != 1`) |

No item is refuted. No proof gap and no missing assumption was found in the combinatorial parts.

## Decisions

1. **Groups.** `Fin G` with `[NeZero G]`; group `0` is the paper's group 1. Caps: `IsCaps` (strictly antitone, `cbar 0 = 1`, `0 <= cbar g`).
2. **Class.** An element is described by its atoms, as the paper does: `Elem G := Fin G -> (R ->0 R)` (scale to positive mean; scale `0` is the constant). `IsElem cbar m N S` = atoms in `[0, cbar g]`, positive means, sum `m g`, at most `N` atoms per group. The class `G(m)` is `exists N, IsElem ..`. `tail` (`Pr(S>t)`) and `omega` are abstract functions of the atoms; `W` is `sSup` of `tail` over the class (`Wcls`). Because tail and omega depend only on the atoms, no extensionality hypothesis is needed.
3. **Analytic facts** are fields of one structure, `GroupFacts`, each quoting its source. Multiplicity of a zero is modelled by the lower bound `zmult` (2 if the derivative is zero, else 1); `HasDerivAt` is used, never `deriv` (junk value).
4. **Foc_move.** The paper's step "(i) and (iii)" is stated as one field: at a maximiser with a term, moving mean from an atom at `p` to a scale `c` is not profitable (`omega c <= omega p`) if `c` is an atom or the group has fewer than `N` atoms.
5. **tail_le_one** only for elements of the class (`IsElem`), so the supremum `W` is bounded (needed for `sSup` on `R`).
6. **T4 abstractions.** `Q` is an arbitrary function; `wfun`, `IsSharpCap`, `RowSafe` as in the paper. The maximum over `s` in `(b)` is stated as the bound for every `s` (equivalent when the maximum exists).
7. **Hypotheses added that are implicit in the paper:** `0 <= a1` (A_1 in [0,t)), `0 < t`, `0 < a1` (T4a, T4c: "A_1 > 0"), `0 <= mu`, `0 < beta*` (T7), `0 < epsilon` (T5), `0 < omega^g(c*_g)` in T4b (stated by the paper only for g = 1: item P1).
8. **Hypotheses of the printed statements that the Lean proofs do not use** (kept as printed, named with `_`): `0 < sum m` in thm:gamma_groups (implied by `m_h > 0`), `h != g` in T4b, `k in {1..G-1}` and `v in (0,1]` in T6c, the sign of the weights and `t = beta* tau` in T7, `w'' in (0,1]^G` in T6a.
9. **Hypotheses `hQle`, `hQmono`** hold only for a non-negative first argument and positive second argument (where the paper uses Q).

## Attempts

- Mathlib search (grep of the local Mathlib, 21 Dec 2026): present: `gammaMeasure`, portmanteau, identity theorem for analytic functions (`AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq`), Descartes rule of signs for polynomials only. Absent: incomplete gamma tail function, infinitely divisible laws, Levy-Khintchine, unimodality, self-decomposability, sign changes of Laplace transforms.
- Every core was proved at the first or second attempt; no refutation attempt was needed, because no core failed.
- Extra hypotheses (decision 7): dropping them changes the meaning (negative means or thresholds do not occur in the paper), so no refutation without them was attempted; T5 holds also for `a1 < 0` if `0 < t` (the row is empty), not proved.
- Non-vacuity: `witness_argmax_under_cap`, `witness_one_atom_of_multiplicity`, `witness_thm_gamma_groups` (+ `wfacts`: `GroupFacts` proved for a linear-tail model with caps (1, 1/2)), `witness_prop_weights_lower_a/b/c`, `witness_prop_weights_test`, `witness_prop_weights_build_c`, `witness_prop_groups_safe`.

## Outcomes

- Proved (cores, conditional on the listed analytic hypotheses): T1, T2, T3, T4 (a), (b), (c), T5, T6 (a), (b), (c), T7.
- Open (analytic, not formalised): L1, L2, S1, the one-mean form of the theorem and class inclusions used in T4 to T7 (`hW`, `hclass`, `hmono`, `hthm`, `hconst`, `hTle`, `hmove`, `hPD`, properties of Q), P1.
- Shorter proofs: none found (`shorter_proofs.md`).
- Phase 4 done (see above). Final: `check_lean.py` ok: true; report rebuilt, 0 overfull, every page viewed.
