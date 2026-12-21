/-
  Formal audit of: "Gamma cap with several rate groups" (results.tex; builds on the subsection
  "Gamma: a sharp cap on the mean" of scoping.tex), Fleet_Management project.
  Checked with Lean 4 and Mathlib (versions in lean_check.json).  No `sorry`; no axioms beyond
  propext, Classical.choice and Quot.sound.
  Scope: the abstract cores T1 to T7 of lean_targets.md.  The analytic facts (incomplete gamma function,
  Levy density and rate formula, unimodality, sign changes of Laplace transforms, existence of a maximiser)
  are NOT formalised: they enter as hypotheses, collected in `GroupFacts` or listed in the statements.
-/
import Mathlib

set_option autoImplicit false

namespace GammaGroups

open Finset

/-! ## Part 1: results as stated
Definitions, the results that hold as printed (conditional on the analytic hypotheses), and the witnesses. -/
/-! ### Module: definitions and the analytic facts taken as hypotheses -/
/-!
# Definitions for the audit of "Gamma cap with several rate groups" (results.tex)

Translation decisions:
* Groups are indexed by `Fin G` with `[NeZero G]`; group `0` is the paper's group 1 (cap 1).
* An element of the class (a law of a weighted sum of independent Gamma variables, merged by scale) is
  described by its atoms, as in the paper: for each group `g`, a finitely supported map from scales to
  positive means (`(*@\leanincomment{ℝ}@*) (*@\leanincomment{→₀}@*) (*@\leanincomment{ℝ}@*)`; the scale `0` is the constant `(*@\leanincomment{δ}@*)_g`).  The tail `Pr(S > t)` and the first-order
  rate `(*@\leanincomment{ω}@*)_S` are not formalised: they are abstract functions `tail`, `omega` on atom descriptions that
  satisfy the analytic facts of the paper, collected in `GroupFacts`.
-/

/-- Definition def:gamma_groups, caps: "Let $G \ge 1$ and
$1 = \bar c_1 > \bar c_2 > \dots > \bar c_G \ge 0$."  (Group `0` of Lean is group 1.) -/
structure IsCaps {G : (*@ℕ@*)} [NeZero G] (cbar : Fin G (*@→@*) (*@ℝ@*)) : Prop where
  /-- `\bar c_1 > \bar c_2 > \dots > \bar c_G` -/
  anti : StrictAnti cbar
  /-- `1 = \bar c_1` -/
  first : cbar 0 = 1
  /-- `\bar c_G \ge 0` -/
  nonneg : (*@∀@*) g, 0 (*@≤@*) cbar g

/-- An element of the class described by its atoms: for each group `g`, the finitely supported map
`p (*@\leanincomment{↦}@*) mean of the atom at scale p` (the support is the set of scales of atoms of positive mean; scale `0`
is the constant).  Paper, proof of thm:gamma_groups: "Atoms of one group at one scale merge, so the atoms of a
group have distinct scales."  and the `atoms` paragraph of the scoping document: "the pairs $(m_i, c_i)$ of a
term mean $m_i = c_i a_i$ and a scale $c_i$, and the constant $\delta$, read as an atom at scale $c = 0$." -/
abbrev Elem (G : (*@ℕ@*)) := Fin G (*@→@*) (*@ℝ@*) (*@→₀@*) (*@ℝ@*)

/-- `IsElem cbar m N S`: `S` is an element of $\mathcal{G}_N(\mathbf m)$ of the paper: "Let $N \ge 3$, and let
$\mathcal{G}_N(\mathbf{m})$ be the elements with at most $N$ atoms in each group, the constant $\delta_g$ read as an
atom at scale $0$."  With Definition def:gamma_groups: atoms of group `g` have scale in $[0,\bar c_g]$ and positive
mean, and $\mathbb E S_g = m_g$.  The class $\mathcal G(\mathbf m)$ is `(*@\leanincomment{∃}@*) N, IsElem cbar m N S`
("Every element has finitely many atoms"). -/
def IsElem {G : (*@ℕ@*)} (cbar m : Fin G (*@→@*) (*@ℝ@*)) (N : (*@ℕ@*)) (S : Elem G) : Prop :=
  (*@∀@*) g, ((*@∀@*) p (*@∈@*) (S g).support, 0 < S g p (*@∧@*) p (*@∈@*) Set.Icc 0 (cbar g)) (*@∧@*)
    (*@∑@*) p (*@∈@*) (S g).support, S g p = m g (*@∧@*) (S g).support.card (*@≤@*) N

/-- "with at least one term": some atom has a positive scale (an atom at scale `0` is the constant). -/
def HasTerm {G : (*@ℕ@*)} (S : Elem G) : Prop := (*@∃@*) g, (*@∃@*) p (*@∈@*) (S g).support, 0 < p

/-- The merged element $S_c(\mathbf m)$: "For $c \in (0, 1]$, let $s_g = \min(c, \bar c_g)$ and let
$S_c(\mathbf{m}) = \sum_g T_g$, with independent terms $T_g = s_g\, \mathrm{Ga}(m_g/s_g, 1)$ if $s_g m_g > 0$,
$T_g = m_g$ if $s_g = 0$, $T_g = 0$ if $m_g = 0$."  In atoms: group `g` is the single atom
$(m_g, s_g)$ when $m_g > 0$, and empty when $m_g = 0$. -/
noncomputable def merged {G : (*@ℕ@*)} (cbar m : Fin G (*@→@*) (*@ℝ@*)) (c : (*@ℝ@*)) : Elem G :=
  fun g => if 0 < m g then Finsupp.single (min c (cbar g)) (m g) else 0

/-- "For $\sum_g m_g < t$, let $W(\mathbf{m}; t)$ be the supremum of $\Pr(S > t)$ over the random variables $S$
whose law is in $\mathcal{G}(\mathbf{m})$."  Here `tail S` stands for $\Pr(S>t)$ (abstract). -/
noncomputable def Wcls {G : (*@ℕ@*)} (cbar m : Fin G (*@→@*) (*@ℝ@*)) (tail : Elem G (*@→@*) (*@ℝ@*)) : (*@ℝ@*) :=
  sSup (tail '' {S | (*@∃@*) N, IsElem cbar m N S})

/-- "Let $T_{\mathbf{m}}(c) = \Pr(S_c(\mathbf{m}) > t)$." -/
noncomputable def Tm {G : (*@ℕ@*)} (cbar m : Fin G (*@→@*) (*@ℝ@*)) (tail : Elem G (*@→@*) (*@ℝ@*)) (c : (*@ℝ@*)) : (*@ℝ@*) :=
  tail (merged cbar m c)

open Classical in
/-- *Note: this is weaker than the paper's statement, which counts true multiplicities; it is implied by it and sufficient.* A lower bound of the multiplicity of a zero `p` of `f - v`, counted in the scale `c`: "$\omega_S - v$ has
at most two zeros in $\gamma \in (0,\infty)$, counted with multiplicity" (Lemma lem:gamma_omega_shape (a)).
A zero with `f' p = 0` has multiplicity at least `2`, every zero at least `1`; the change `(*@\leanincomment{γ}@*) = 1/c` preserves
both (`dc/d(*@\leanincomment{γ}@*) (*@\leanincomment{≠}@*) 0`). -/
noncomputable def zmult (f : (*@ℝ@*) (*@→@*) (*@ℝ@*)) (p : (*@ℝ@*)) : (*@ℕ@*) := if HasDerivAt f 0 p then 2 else 1

/-- The analytic facts that the paper proves from cited results (Lemmas lem:gamma_rates and
lem:gamma_omega_shape, step 1 of the proof of Theorem thm:gamma_oneterm, step 1 of the proof of
Theorem thm:gamma_groups).  They are not formalised: Mathlib lacks Levy-Khintchine laws, the rate formula,
unimodality of sums of independent Gamma variables and the Descartes rule for Laplace transforms.  Each field
quotes its source.  *Note:* the fields do not state $\sum_g m_g < t$ (the lemmas need $m<t$); the structure is used only with that hypothesis, in `thm_gamma_groups`.  `tail S` is $\Pr(S>t)$ and `omega S` is $\omega_S$. -/
structure GroupFacts {G : (*@ℕ@*)} [NeZero G] (cbar m : Fin G (*@→@*) (*@ℝ@*)) (t : (*@ℝ@*)) (tail : Elem G (*@→@*) (*@ℝ@*))
    (omega : Elem G (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) : Prop where
  /-- A probability is at most one. *Added to make the supremum `W` meaningful on `(*@\leanincomment{ℝ}@*)`; the paper does not state it.* -/
  tail_le_one : (*@∀@*) N S, IsElem cbar m N S (*@→@*) tail S (*@≤@*) 1
  /-- Step 1 of the proof of thm:gamma_groups: "As in step 1 of the proof of Theorem thm:gamma_oneterm, [...]
  $\Pr(S > t)$ attains its maximum on $\mathcal{G}_N(\mathbf{m})$ at some $S^*$."  (for each `N (*@\leanincomment{≥}@*) 3`) -/
  exists_max : (*@∀@*) N, 3 (*@≤@*) N (*@→@*) (*@∃@*) S, IsElem cbar m N S (*@∧@*) (*@∀@*) S', IsElem cbar m N S' (*@→@*) tail S' (*@≤@*) tail S
  /-- Step 2 of the proof (i) and step 3 (iii), from Lemma lem:gamma_rates (a): "Moving mean between two atoms
  of group $g$ [...] keeps the law in $\mathcal{G}_N(\mathbf{m})$", the rate of moving mean from the atom at `p`
  to the scale `c` is `(*@\leanincomment{ω}@*) c - (*@\leanincomment{ω}@*) p`, which is at most `0` at a maximiser, if the move stays in
  $\mathcal G_N$ (`c` is an atom, or the group has fewer than `N` atoms). -/
  foc_move : (*@∀@*) N, 3 (*@≤@*) N (*@→@*) (*@∀@*) S, IsElem cbar m N S (*@→@*) ((*@∀@*) S', IsElem cbar m N S' (*@→@*) tail S' (*@≤@*) tail S) (*@→@*)
    HasTerm S (*@→@*) (*@∀@*) g, (*@∀@*) p (*@∈@*) (S g).support, (*@∀@*) c (*@∈@*) Set.Icc 0 (cbar g),
      (c (*@∈@*) (S g).support (*@∨@*) (S g).support.card < N) (*@→@*) omega S c (*@≤@*) omega S p
  /-- Step 2 (ii), from Lemma lem:gamma_rates (b): "at an atom of group $g$ with scale in $(0, \bar c_g)$,
  $\partial\omega/\partial c = 0$." -/
  foc_scale : (*@∀@*) N, 3 (*@≤@*) N (*@→@*) (*@∀@*) S, IsElem cbar m N S (*@→@*) ((*@∀@*) S', IsElem cbar m N S' (*@→@*) tail S' (*@≤@*) tail S) (*@→@*)
    HasTerm S (*@→@*) (*@∀@*) g, (*@∀@*) p (*@∈@*) (S g).support, p (*@∈@*) Set.Ioo 0 (cbar g) (*@→@*) HasDerivAt (omega S) 0 p
  /-- Lemma lem:gamma_omega_shape (a): "For every $v \in \mathbb{R}$, $\omega_S - v$ has at most two zeros in
  $\gamma \in (0, \infty)$, counted with multiplicity." -/
  shape_a : (*@∀@*) N S, IsElem cbar m N S (*@→@*) HasTerm S (*@→@*) (*@∀@*) v : (*@ℝ@*), (*@∀@*) P : Finset (*@ℝ@*),
    ((*@∀@*) p (*@∈@*) P, 0 < p (*@∧@*) omega S p = v) (*@→@*) (*@∑@*) p (*@∈@*) P, zmult (omega S) p (*@≤@*) 2
  /-- Lemma lem:gamma_omega_shape (b): "$\omega_S$ is quasi-concave in $c \in [0, \infty)$." -/
  shape_b : (*@∀@*) N S, IsElem cbar m N S (*@→@*) HasTerm S (*@→@*) QuasiconcaveOn (*@ℝ@*) (Set.Ici 0) (omega S)
  /-- Lemma lem:gamma_omega_shape (c): "For every $c_0 > 0$, $\omega_S$ has exactly one maximiser on
  $[0, c_0]$." -/
  shape_c : (*@∀@*) N S, IsElem cbar m N S (*@→@*) HasTerm S (*@→@*) (*@∀@*) c0 : (*@ℝ@*), 0 < c0 (*@→@*)
    (*@∃@*)! s, s (*@∈@*) Set.Icc 0 c0 (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc 0 c0, omega S c (*@≤@*) omega S s
  /-- Step 1: "$\Pr(\sum_g m_g > t) = 0 < T_{\mathbf m}(1)$, $S^*$ has at least one term": an element without a
  term is the constant $\sum_g m_g < t$, with tail `0`. -/
  tail_const : (*@∑@*) g, m g < t (*@→@*) (*@∀@*) N S, IsElem cbar m N S (*@→@*) ¬ HasTerm S (*@→@*) tail S = 0
  /-- Step 1: "$0 < T_{\mathbf m}(1)$" (the tail of a Gamma term is positive; $m_h>0$ with $\bar c_h > 0$). -/
  tail_merged_pos : (*@∑@*) g, m g < t (*@→@*) ((*@∃@*) h, 0 < m h (*@∧@*) 0 < cbar h) (*@→@*) 0 < tail (merged cbar m 1)

/-- Sharp cap setup: "the function $w$": `wfun Q t A = sup {Q(A/c, t/c) | c (*@\leanincomment{∈}@*) (0,1]}`
(`Q` is the regularised upper incomplete gamma function, abstract here). -/
noncomputable def wfun (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (t A : (*@ℝ@*)) : (*@ℝ@*) :=
  sSup ((fun c => Q (A / c) (t / c)) '' Set.Ioc 0 1)

/-- "the sharp cap $A_1(t,\varepsilon)$ is the largest $A \in [0, t)$ with $w(A) \le \varepsilon$". -/
def IsSharpCap (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a : (*@ℝ@*)) : Prop :=
  IsGreatest {A | A (*@∈@*) Set.Ico 0 t (*@∧@*) wfun Q t A (*@≤@*) (*@ε@*)} a

/-- "the row $\sum_g w_g m_g \le A_1$ is \emph{safe} if every $\mathbf{m} \ge 0$ that satisfies it has
$\sum_g m_g < t$ and $W(\mathbf{m}; t) \le \varepsilon$." (`Wf` is the function $\mathbf m \mapsto W(\mathbf m;t)$.) -/
def RowSafe {G : (*@ℕ@*)} (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*)) (w : Fin G (*@→@*) (*@ℝ@*)) : Prop :=
  (*@∀@*) m : Fin G (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, w g * m g (*@≤@*) a1 (*@→@*) (*@∑@*) g, m g < t (*@∧@*) Wf m (*@≤@*) (*@ε@*)

/-- "For $\mathbf{w} \in (0, 1]^G$ with $w_1 = 1$". -/
def IsWeights {G : (*@ℕ@*)} [NeZero G] (w : Fin G (*@→@*) (*@ℝ@*)) : Prop :=
  ((*@∀@*) g, 0 < w g (*@∧@*) w g (*@≤@*) 1) (*@∧@*) w 0 = 1

/-- Helper: the weighted sum of a vertex. -/
lemma sum_w_single {G : (*@ℕ@*)} (w : Fin G (*@→@*) (*@ℝ@*)) (g : Fin G) (x : (*@ℝ@*)) :
    (*@∑@*) i, w i * (Pi.single g x : Fin G (*@→@*) (*@ℝ@*)) i = w g * x := by
  simp [Pi.single_apply]

/-- Helper: the plain sum of a vertex. -/
lemma sum_single {G : (*@ℕ@*)} (g : Fin G) (x : (*@ℝ@*)) : (*@∑@*) i, (Pi.single g x : Fin G (*@→@*) (*@ℝ@*)) i = x := by
  simp [Pi.single_apply]

/-! ### Module: T1 and T2: the combinatorial cores (step 3 and step 4) -/
/-- T1. Proof of Theorem thm:gamma_groups, step 4: "Let $s^\circ$ be the maximiser of $\omega$ on $[0, 1]$
(Lemma lem:gamma_omega_shape(c)). Then $s_g = \min(\bar c_g, s^\circ)$: if $s^\circ \le \bar c_g$, then
$s^\circ \in [0, \bar c_g]$ and $\omega(s^\circ) = \max_{[0,1]} \omega \ge \max_{[0, \bar c_g]} \omega$; if
$s^\circ > \bar c_g$, then every $c \in [0, \bar c_g]$ has $c \le \bar c_g < s^\circ$, and by Lemma
lem:gamma_omega_shape(b) $\omega(\bar c_g) \ge \min(\omega(c), \omega(s^\circ)) = \omega(c)$."
Hypotheses: Lemma lem:gamma_omega_shape (b) `hq` and (c) `huniq` (analytic, taken as hypotheses).
Conclusion: `min cap s0` is a maximiser of `omega` on `[0, cap]`, and the only one. -/
theorem argmax_under_cap (omega : (*@ℝ@*) (*@→@*) (*@ℝ@*)) (hq : QuasiconcaveOn (*@ℝ@*) (Set.Ici 0) omega)
    (huniq : (*@∀@*) c0 : (*@ℝ@*), 0 < c0 (*@→@*) (*@∃@*)! s, s (*@∈@*) Set.Icc 0 c0 (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc 0 c0, omega c (*@≤@*) omega s)
    (s0 : (*@ℝ@*)) (hs0 : s0 (*@∈@*) Set.Icc 0 1 (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc 0 1, omega c (*@≤@*) omega s0)
    (cap : (*@ℝ@*)) (hcap : cap (*@∈@*) Set.Icc 0 1) :
    (min cap s0 (*@∈@*) Set.Icc 0 cap (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc 0 cap, omega c (*@≤@*) omega (min cap s0)) (*@∧@*)
    (*@∀@*) s, s (*@∈@*) Set.Icc 0 cap (*@→@*) ((*@∀@*) c (*@∈@*) Set.Icc 0 cap, omega c (*@≤@*) omega s) (*@→@*) s = min cap s0 := by
  have hmax : min cap s0 (*@∈@*) Set.Icc 0 cap (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc 0 cap, omega c (*@≤@*) omega (min cap s0) := by
    rcases le_total s0 cap with h | h
    · -- case `s0 (*@\leanincomment{≤}@*) cap`
      rw [min_eq_right h]
      exact (*@⟨⟨@*)hs0.1.1, h(*@⟩@*), fun c hc => hs0.2 c (*@⟨@*)hc.1, hc.2.trans hcap.2(*@⟩⟩@*)
    · rw [min_eq_left h]
      refine (*@⟨⟨@*)hcap.1, le_rfl(*@⟩@*), fun c hc => ?_(*@⟩@*)
      rcases eq_or_lt_of_le h with he | hlt
      · -- `cap = s0`
        rw [he]; exact hs0.2 c (*@⟨@*)hc.1, hc.2.trans hcap.2(*@⟩@*)
      · -- case `s0 > cap`: quasi-concavity on `c (*@\leanincomment{≤}@*) cap < s0`
        have hc1 : omega c (*@≤@*) omega s0 := hs0.2 c (*@⟨@*)hc.1, hc.2.trans hcap.2(*@⟩@*)
        have hmem : c (*@∈@*) {x (*@∈@*) Set.Ici (0 : (*@ℝ@*)) | min (omega c) (omega s0) (*@≤@*) omega x} :=
          (*@⟨@*)hc.1, min_le_left _ _(*@⟩@*)
        have hmem' : s0 (*@∈@*) {x (*@∈@*) Set.Ici (0 : (*@ℝ@*)) | min (omega c) (omega s0) (*@≤@*) omega x} :=
          (*@⟨@*)hs0.1.1, min_le_right _ _(*@⟩@*)
        have hoc := (convex_iff_ordConnected.mp (hq (min (omega c) (omega s0)))).out hmem hmem'
        have := (hoc (*@⟨@*)hc.2, hlt.le(*@⟩@*)).2
        rwa [min_eq_left hc1] at this
  refine (*@⟨@*)hmax, fun s hs hsm => ?_(*@⟩@*)
  rcases eq_or_lt_of_le hcap.1 with h0 | hpos
  · -- `cap = 0`
    have : s = 0 := le_antisymm (h0 (*@▸@*) hs.2) hs.1
    rw [this, (*@←@*) h0, min_eq_left hs0.1.1]
  · obtain (*@⟨@*)u, _, hu(*@⟩@*) := huniq cap hpos
    rw [hu s (*@⟨@*)hs, hsm(*@⟩@*), hu _ (*@⟨@*)hmax.1, hmax.2(*@⟩@*)]

/-- T2. Proof of Theorem thm:gamma_groups, step 3: "By (i), (ii) and Lemma lem:gamma_omega_shape(a), an atom of
group $g$ with scale in $(0, \bar c_g)$ is a zero of $\omega - \omega_g$ of multiplicity at least $2$, an atom
at $\bar c_g$ a zero of multiplicity at least $1$ [...] So group $g$ has at most two atoms of positive mean."
Here `cb` is $\bar c_g$, `P` the set of atoms with positive scale, `(*@\leanincomment{μ}@*) p` a lower bound of the multiplicity of the
zero `p`, and `(*@\leanincomment{∑}@*) (*@\leanincomment{μ}@*) (*@\leanincomment{≤}@*) 2` is Lemma lem:gamma_omega_shape(a) (hypothesis).  Conclusion: at most one atom of
positive scale (the constant atom at scale `0` is the second atom). -/
theorem one_atom_of_multiplicity (cb : (*@ℝ@*)) (P : Finset (*@ℝ@*)) (hP : (*@∀@*) p (*@∈@*) P, p (*@∈@*) Set.Ioc 0 cb)
    ((*@μ@*) : (*@ℝ@*) (*@→@*) (*@ℕ@*)) (h2 : (*@∀@*) p (*@∈@*) P, p < cb (*@→@*) 2 (*@≤@*) (*@μ@*) p) (h1 : (*@∀@*) p (*@∈@*) P, p = cb (*@→@*) 1 (*@≤@*) (*@μ@*) p)
    (hs : (*@∑@*) p (*@∈@*) P, (*@μ@*) p (*@≤@*) 2) : P.card (*@≤@*) 1 := by
  by_contra hcon
  obtain (*@⟨@*)a, ha, b, hb, hab(*@⟩@*) := Finset.one_lt_card.mp (not_le.mp hcon)
  have hsub : ({a, b} : Finset (*@ℝ@*)) (*@⊆@*) P := by
    intro x hx; simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl <;> assumption
  have hpair : (*@μ@*) a + (*@μ@*) b (*@≤@*) 2 := by
    have := Finset.sum_le_sum_of_subset (f := (*@μ@*)) hsub
    rw [Finset.sum_pair hab] at this
    omega
  have hale := (hP a ha).2
  have hble := (hP b hb).2
  rcases lt_or_eq_of_le hale with h | h <;> rcases lt_or_eq_of_le hble with h' | h'
  · have := h2 a ha h; have := h2 b hb h'; omega
  · have := h2 a ha h; have := h1 b hb h'; omega
  · have := h1 a ha h; have := h2 b hb h'; omega
  · exact hab (h.trans h'.symm)

/-- Non-vacuity of T1: `(*@\leanincomment{ω}@*) c = -(c-1/2)^2` is quasi-concave on `[0,(*@\leanincomment{∞}@*))` with a unique maximiser on every `[0,c0]`,
`c0 > 0`, and it satisfies all hypotheses of `argmax_under_cap` with `s0 = 1/2`. -/
theorem witness_argmax_under_cap :
    (*@∃@*) omega : (*@ℝ@*) (*@→@*) (*@ℝ@*), QuasiconcaveOn (*@ℝ@*) (Set.Ici 0) omega (*@∧@*)
      ((*@∀@*) c0 : (*@ℝ@*), 0 < c0 (*@→@*) (*@∃@*)! s, s (*@∈@*) Set.Icc 0 c0 (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc 0 c0, omega c (*@≤@*) omega s) (*@∧@*)
      (*@∃@*) s0, (s0 (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1 (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, omega c (*@≤@*) omega s0) (*@∧@*)
        (*@∃@*) cap (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, cap < s0 := by
  refine (*@⟨@*)fun c => -(c - 1/2)^2, ?_, ?_, 1/2, (*@⟨⟨@*)by norm_num, by norm_num(*@⟩@*), fun c _ => ?_(*@⟩@*),
    1/4, (*@⟨@*)by norm_num, by norm_num(*@⟩@*), by norm_num(*@⟩@*)
  · intro r
    refine convex_iff_ordConnected.mpr (*@⟨@*)fun x hx z hz y hy => (*@⟨@*)hx.1.trans hy.1, ?_(*@⟩⟩@*)
    obtain (*@⟨@*)hx1, hx2(*@⟩@*) := hx; obtain (*@⟨@*)hz1, hz2(*@⟩@*) := hz
    simp only at hx2 hz2 (*@⊢@*)
    rcases le_total y (1/2) with h | h
    · nlinarith [hy.1]
    · nlinarith [hy.2]
  · intro c0 hc0
    refine (*@⟨@*)min c0 (1/2), (*@⟨⟨@*)le_min hc0.le (by norm_num), min_le_left _ _(*@⟩@*), fun c hc => ?_(*@⟩@*), ?_(*@⟩@*)
    · rcases le_total c0 (1/2) with h | h
      · rw [min_eq_left h]; nlinarith [hc.1, hc.2]
      · rw [min_eq_right h]; nlinarith [sq_nonneg (c - 1/2)]
    · rintro s (*@⟨@*)hs, hsm(*@⟩@*)
      have h1 := hsm (min c0 (1/2)) (*@⟨@*)le_min hc0.le (by norm_num), min_le_left _ _(*@⟩@*)
      rcases le_total c0 (1/2) with h | h
      · rw [min_eq_left h] at h1 (*@⊢@*)
        nlinarith [hs.1, hs.2]
      · rw [min_eq_right h] at h1 (*@⊢@*)
        nlinarith [sq_nonneg (s - 1/2)]
  · simp only; nlinarith [sq_nonneg (c - 1/2)]

/-- Non-vacuity of T2: `cb = 1`, one atom at scale `1/2` with multiplicity `2` satisfies all hypotheses. -/
theorem witness_one_atom_of_multiplicity :
    (*@∃@*) (cb : (*@ℝ@*)) (P : Finset (*@ℝ@*)) ((*@μ@*) : (*@ℝ@*) (*@→@*) (*@ℕ@*)), ((*@∀@*) p (*@∈@*) P, p (*@∈@*) Set.Ioc 0 cb) (*@∧@*)
      ((*@∀@*) p (*@∈@*) P, p < cb (*@→@*) 2 (*@≤@*) (*@μ@*) p) (*@∧@*) ((*@∀@*) p (*@∈@*) P, p = cb (*@→@*) 1 (*@≤@*) (*@μ@*) p) (*@∧@*) (*@∑@*) p (*@∈@*) P, (*@μ@*) p (*@≤@*) 2 (*@∧@*)
      P.card (*@≤@*) 1 := by
  refine (*@⟨@*)1, {1 / 2}, fun _ => 2, ?_, ?_, ?_, ?_, ?_(*@⟩@*) <;> norm_num

/-! ### Module: T4: Proposition prop:gamma_weights_lower -/
/-- "One group alone. With $s = \bar c_g u$, $Q(A/s, t/s) = Q((A/\bar c_g)/u, (t/\bar c_g)/u)$":
the supremum over the scales $s \in (0, \bar c_g]$ equals `wfun` at the rescaled arguments. -/
theorem wfun_scale (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (cb t A : (*@ℝ@*)) (hcb : 0 < cb) :
    sSup ((fun s => Q (A / s) (t / s)) '' Set.Ioc 0 cb) = wfun Q (t / cb) (A / cb) := by
  unfold wfun
  congr 1
  ext y; constructor
  · rintro (*@⟨@*)s, hs, rfl(*@⟩@*)
    refine (*@⟨@*)s / cb, (*@⟨@*)div_pos hs.1 hcb, (div_le_one hcb).2 hs.2(*@⟩@*), ?_(*@⟩@*)
    have hs0 : s (*@≠@*) 0 := hs.1.ne'
    have hc0 : cb (*@≠@*) 0 := hcb.ne'
    have e1 : A / cb / (s / cb) = A / s := by field_simp
    have e2 : t / cb / (s / cb) = t / s := by field_simp
    simp only [e1, e2]
  · rintro (*@⟨@*)u, hu, rfl(*@⟩@*)
    refine (*@⟨@*)cb * u, (*@⟨@*)mul_pos hcb hu.1, by nlinarith [hu.2](*@⟩@*), ?_(*@⟩@*)
    have hu0 : u (*@≠@*) 0 := hu.1.ne'
    have hc0 : cb (*@≠@*) 0 := hcb.ne'
    have e1 : A / (cb * u) = A / cb / u := by field_simp
    have e2 : t / (cb * u) = t / cb / u := by field_simp
    simp only [e1, e2]

/-- *Note: the Lean statement generalises the paper's.* `a1` is any number in $[0,t)$ (the paper's $A_1 = A_1(t,\varepsilon)$ with $\varepsilon < 1/2$ is one such value), so the proof does not use that `a1` is the sharp cap; `0 < t` and `0 < a1` are the paper's "$A_1 > 0$", $t=\beta^*\tau>0$.
T4 (a). Proposition prop:gamma_weights_lower (a), "Vertex bound. For every $g$: $w_g \ge A_1/A^{(g)}$ if
$\bar c_g > 0$, and $w_g > A_1/t$ if $\bar c_g = 0$", for a safe row.  Here `a1` is $A_1 = A_1(t,\varepsilon)$
(positive), `a1g` is $A_1(t/\bar c_g, \varepsilon)$ and $A^{(g)} = \bar c_g\,$`a1g`.  The hypothesis `hW` is
Theorem thm:gamma_groups with one non-zero mean ("Theorem thm:gamma_groups with one non-zero mean and the scale
invariance above give $\varepsilon \ge W(\mathbf m;t) = \max_u Q(\dots)$"): it is analytic and not formalised
here (Theorem thm:gamma_groups is only proved conditionally, `thm_gamma_groups`, and `Q` is abstract). -/
theorem prop_weights_lower_a {G : (*@ℕ@*)} [NeZero G] (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (cbar : Fin G (*@→@*) (*@ℝ@*))
    (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*)) (w : Fin G (*@→@*) (*@ℝ@*)) (hw : IsWeights w)
    (ht : 0 < t) (ha1 : 0 < a1) (hsafe : RowSafe Wf t (*@ε@*) a1 w)
    (hW : (*@∀@*) g, 0 < cbar g (*@→@*) (*@∀@*) A, 0 < A (*@→@*) A < t (*@→@*)
      Wf (Pi.single g A) = sSup ((fun s => Q (A / s) (t / s)) '' Set.Ioc 0 (cbar g)))
    (g : Fin G) :
    a1 / t < w g (*@∧@*) (*@∀@*) a1g, 0 < cbar g (*@→@*) IsSharpCap Q (t / cbar g) (*@ε@*) a1g (*@→@*)
      0 < a1g (*@∧@*) a1 / (cbar g * a1g) (*@≤@*) w g := by
  have hwg : 0 < w g := (hw.1 g).1
  -- "The point $\mathbf m = (A_1/w_g) e_g$ satisfies the row"
  have hrow : (*@∑@*) i, w i * (Pi.single g (a1 / w g) : Fin G (*@→@*) (*@ℝ@*)) i (*@≤@*) a1 := by
    rw [sum_w_single]; exact le_of_eq (by field_simp)
  have hnn : (*@∀@*) i, 0 (*@≤@*) (Pi.single g (a1 / w g) : Fin G (*@→@*) (*@ℝ@*)) i := by
    intro i; by_cases h : i = g
    · subst h; simp only [Pi.single_eq_same]; positivity
    · simp [Pi.single_eq_of_ne h]
  obtain (*@⟨@*)hlt, hle(*@⟩@*) := hsafe _ hnn hrow
  rw [sum_single] at hlt
  -- "so $A_1/w_g < t$"
  have h1 : a1 / t < w g := by
    rw [div_lt_iff(*@₀@*) ht]; rw [div_lt_iff(*@₀@*) hwg] at hlt; linarith
  refine (*@⟨@*)h1, fun a1g hcb hsc => ?_(*@⟩@*)
  have hA : 0 < a1 / w g := by positivity
  have hW' := hW g hcb _ hA hlt
  rw [hW', wfun_scale Q _ _ _ hcb] at hle
  have hmem : a1 / w g / cbar g (*@∈@*) {A | A (*@∈@*) Set.Ico 0 (t / cbar g) (*@∧@*) wfun Q (t / cbar g) A (*@≤@*) (*@ε@*)} := by
    refine (*@⟨⟨@*)by positivity, ?_(*@⟩@*), hle(*@⟩@*)
    exact div_lt_div_of_pos_right hlt hcb
  have hup := hsc.2 hmem
  have hpos : 0 < a1g := lt_of_lt_of_le (by positivity) hup
  refine (*@⟨@*)hpos, ?_(*@⟩@*)
  -- "$A_1/(w_g \bar c_g) \le A_1(t/\bar c_g, \varepsilon)$ by the definition of the sharp cap"
  rw [div_le_iff(*@₀@*) (by positivity)]
  rw [div_div, div_le_iff(*@₀@*) (by positivity)] at hup
  nlinarith [hup]

/-- Core of T4 (b): a function with `f 0 = (*@\leanincomment{ε}@*)` that stays at most `(*@\leanincomment{ε}@*)` on `(0, (*@\leanincomment{η}@*))` has a non-positive right
derivative at `0`. -/
lemma tangent_nonpos (f : (*@ℝ@*) (*@→@*) (*@ℝ@*)) ((*@ε@*) d (*@η@*) : (*@ℝ@*)) (h(*@η@*) : 0 < (*@η@*)) (hf0 : f 0 = (*@ε@*))
    (hle : (*@∀@*) (*@δ@*) (*@∈@*) Set.Ioo 0 (*@η@*), f (*@δ@*) (*@≤@*) (*@ε@*)) (hd : HasDerivWithinAt f d (Set.Ici 0) 0) : d (*@≤@*) 0 := by
  have hset : Set.Ici (0 : (*@ℝ@*)) \ {0} = Set.Ioi 0 := by
    ext x; simp only [Set.mem_sdiff, Set.mem_Ici, Set.mem_singleton_iff, Set.mem_Ioi]
    exact (*@⟨@*)fun h => lt_of_le_of_ne h.1 (Ne.symm h.2), fun h => (*@⟨@*)h.le, h.ne'(*@⟩⟩@*)
  rw [hasDerivWithinAt_iff_tendsto_slope, hset] at hd
  refine le_of_tendsto hd ?_
  filter_upwards [Ioo_mem_nhdsGT h(*@η@*)] with (*@δ@*) h(*@δ@*)
  rw [slope_def_field, hf0, sub_zero]
  exact div_nonpos_of_nonpos_of_nonneg (by linarith [hle (*@δ@*) h(*@δ@*)]) h(*@δ@*).1.le

/-- *Note: `0 < omg cstar` is a hypothesis that the paper does not state for $g \ne 1$ (it states $\omega^1>0$ only); see the report.* *Note: the Lean statement generalises the paper's.* `a1` is any number in $[0,t)$ (the paper's $A_1 = A_1(t,\varepsilon)$ with $\varepsilon < 1/2$ is one such value), so the proof does not use that `a1` is the sharp cap; 
T4 (b). Proposition prop:gamma_weights_lower (b), "Tangent bound. For every $g$ with $\bar c_g > 0$ and
$w_g = A_1/A^{(g)}$, and every $h \ne g$: $w_h \ge w_g \max_{s \in [0, \bar c_h]} \omega^g(s)/\omega^g(c^*_g)$."
Here `Ag` is $A^{(g)}$ (so `w g * Ag = a1`), `omg` is $\omega^g$, `cstar` is $c^*_g$, `ch` is $\bar c_h$, and
`Pf s (*@\leanincomment{δ}@*)` is $\Pr(S(\delta) > t)$ for the scale `s`.  Analytic hypotheses (Mathlib lacks the rate formula and the
class inclusion): `hP0` ("$\Pr(S^g > t) = W(A^{(g)} e_g; t) = \varepsilon$"), `hclass` ("the law of $S(\delta)$
is in $\mathcal{G}(\mathbf{m}(\delta))$"), `hrate` ("By Lemma lem:gamma_rates(a), whose rate is linear in the
change of the drift and of the Levy density, $\frac{d}{d\delta}\Pr(S(\delta)>t)|_{\delta=0^+} = \omega^g(s) -
\rho\,\omega^g(c^*_g)$").  The maximum over `s` is stated as the bound for every `s`. -/
theorem prop_weights_lower_b {G : (*@ℕ@*)} [NeZero G] (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*))
    (w : Fin G (*@→@*) (*@ℝ@*)) (hw : IsWeights w) (hsafe : RowSafe Wf t (*@ε@*) a1 w)
    (g h : Fin G) (_hgh : h (*@≠@*) g) (Ag : (*@ℝ@*)) (hAgpos : 0 < Ag) (hAg : w g * Ag = a1)
    (omg : (*@ℝ@*) (*@→@*) (*@ℝ@*)) (cstar ch : (*@ℝ@*)) (h(*@ω@*)c : 0 < omg cstar)
    (Pf : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (hP0 : (*@∀@*) s (*@∈@*) Set.Icc 0 ch, Pf s 0 = (*@ε@*))
    (hclass : (*@∀@*) s (*@∈@*) Set.Icc 0 ch, (*@∀@*) (*@δ@*), 0 < (*@δ@*) (*@→@*) (*@δ@*) < Ag / (w h / w g) (*@→@*)
      Pf s (*@δ@*) (*@≤@*) Wf (Pi.single g (Ag - (w h / w g) * (*@δ@*)) + Pi.single h (*@δ@*)))
    (hrate : (*@∀@*) s (*@∈@*) Set.Icc 0 ch,
      HasDerivWithinAt (Pf s) (omg s - (w h / w g) * omg cstar) (Set.Ici 0) 0) :
    (*@∀@*) s (*@∈@*) Set.Icc 0 ch, w g * (omg s / omg cstar) (*@≤@*) w h := by
  intro s hs
  have hwg : 0 < w g := (hw.1 g).1
  have hwh : 0 < w h := (hw.1 h).1
  set (*@ρ@*) := w h / w g with h(*@ρ@*)
  have h(*@ρ@*)pos : 0 < (*@ρ@*) := div_pos hwh hwg
  have h(*@η@*) : 0 < Ag / (*@ρ@*) := div_pos hAgpos h(*@ρ@*)pos
  -- "$\mathbf m(\delta) = (A^{(g)} - \rho\delta) e_g + \delta e_h$ satisfies the row with equality"
  have hsafe(*@δ@*) : (*@∀@*) (*@δ@*), 0 < (*@δ@*) (*@→@*) (*@δ@*) < Ag / (*@ρ@*) (*@→@*)
      Wf (Pi.single g (Ag - (*@ρ@*) * (*@δ@*)) + Pi.single h (*@δ@*)) (*@≤@*) (*@ε@*) := by
    intro (*@δ@*) h(*@δ@*) h(*@δ@*)2
    have hlt : (*@ρ@*) * (*@δ@*) < Ag := by rwa [lt_div_iff(*@₀@*) h(*@ρ@*)pos, mul_comm] at h(*@δ@*)2
    have hnn : (*@∀@*) i, 0 (*@≤@*) ((Pi.single g (Ag - (*@ρ@*) * (*@δ@*)) + Pi.single h (*@δ@*) : Fin G (*@→@*) (*@ℝ@*))) i := by
      intro i
      simp only [Pi.add_apply, Pi.single_apply]
      split_ifs <;> linarith
    have hrow : (*@∑@*) i, w i * ((Pi.single g (Ag - (*@ρ@*) * (*@δ@*)) + Pi.single h (*@δ@*) : Fin G (*@→@*) (*@ℝ@*))) i (*@≤@*) a1 := by
      simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib, sum_w_single]
      have : w g * (Ag - (*@ρ@*) * (*@δ@*)) + w h * (*@δ@*) = a1 := by
        rw [(*@←@*) hAg, h(*@ρ@*)]; field_simp; ring
      linarith
    exact (hsafe _ hnn hrow).2
  -- Lemma `tangent_nonpos`, with "Safety gives $\Pr(S(\delta) > t) \le W(\mathbf m(\delta);t) \le \varepsilon$"
  have hd := tangent_nonpos (Pf s) (*@ε@*) _ (Ag / (*@ρ@*)) h(*@η@*) (hP0 s hs)
    (fun (*@δ@*) h(*@δ@*) => (hclass s hs (*@δ@*) h(*@δ@*).1 h(*@δ@*).2).trans (hsafe(*@δ@*) (*@δ@*) h(*@δ@*).1 h(*@δ@*).2)) (hrate s hs)
  -- "So the rate is at most $0$, that is $w_h \ge w_g\, \omega^g(s)/\omega^g(c^*_g)$."
  rw [(*@←@*) mul_div_assoc, div_le_iff(*@₀@*) h(*@ω@*)c]
  have : omg s (*@≤@*) (*@ρ@*) * omg cstar := by linarith
  have h2 := mul_le_mul_of_nonneg_left this hwg.le
  calc w g * omg s (*@≤@*) w g * ((*@ρ@*) * omg cstar) := h2
    _ = w h * omg cstar := by rw [h(*@ρ@*)]; field_simp

/-- T4 (c), first part. Proposition prop:gamma_weights_lower, last paragraph: "The bounds of (a), and of (b)
with $g = 1$, lie in $(0, 1]$, and they equal $1$ for every $h$ with $\bar c_h \ge c^*$", with the paper's
"$\omega^1(c^*) = \max_{[0,1]} \omega^1$" (`hmax`, from step 2 (iii) of the proof of thm:gamma_oneterm) and
"$\omega^1 > 0$ on $[0,1]$" (`hpos`), both analytic hypotheses. -/
theorem prop_weights_lower_c (omg : (*@ℝ@*) (*@→@*) (*@ℝ@*)) (cstar ch : (*@ℝ@*)) (hc : cstar (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1)
    (hch : ch (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1) (hmax : (*@∀@*) s (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, omg s (*@≤@*) omg cstar)
    (hpos : (*@∀@*) s (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, 0 < omg s) :
    ((*@∀@*) s (*@∈@*) Set.Icc 0 ch, 0 < omg s / omg cstar (*@∧@*) omg s / omg cstar (*@≤@*) 1) (*@∧@*)
      (cstar (*@≤@*) ch (*@→@*) IsGreatest ((fun s => omg s / omg cstar) '' Set.Icc 0 ch) 1) := by
  have hcp : 0 < omg cstar := hpos cstar (*@⟨@*)hc.1.le, hc.2(*@⟩@*)
  refine (*@⟨@*)fun s hs => (*@⟨@*)div_pos (hpos s (*@⟨@*)hs.1, hs.2.trans hch.2(*@⟩@*)) hcp, ?_(*@⟩@*), fun hle => ?_(*@⟩@*)
  · rw [div_le_one hcp]; exact hmax s (*@⟨@*)hs.1, hs.2.trans hch.2(*@⟩@*)
  · refine (*@⟨⟨@*)cstar, (*@⟨@*)hc.1.le, hle(*@⟩@*), div_self hcp.ne'(*@⟩@*), ?_(*@⟩@*)
    rintro y (*@⟨@*)s, hs, rfl(*@⟩@*)
    rw [div_le_one hcp]; exact hmax s (*@⟨@*)hs.1, hs.2.trans hch.2(*@⟩@*)

/-- *Note: the Lean statement generalises the paper's.* `a1` is any number in $[0,t)$ (the paper's $A_1 = A_1(t,\varepsilon)$ with $\varepsilon < 1/2$ is one such value), so the proof does not use that `a1` is the sharp cap; `hQle` and `hQmono` are used only to make the supremum meaningful on `(*@\leanincomment{ℝ}@*)`.
T4 (c), second part. "If $\bar c_h \ge c^*$, then for every $A \in (A_1, t)$ $W(A e_h; t) \ge Q(A/c^*,
t/c^*) > Q(A_1/c^*, t/c^*) = \varepsilon$, because $c^* \in (0, \bar c_h]$ and $Q$ increases in its first
argument; so $A^{(h)} = A_1$."  Hypotheses (analytic): `hW` (Theorem thm:gamma_groups with one non-zero mean),
`hQmono` ("$Q$ increases in its first argument", for a non-negative first argument and `x > 0`), `hQ(*@\leanincomment{ε}@*)` ($Q(A_1/c^*, t/c^*) = \varepsilon$, since $c^*$ attains
$w(A_1) = \varepsilon$), `hmove` ("By the move of mean to a larger cap, $W(A_1 e_h; t) \le W(A_1, t) =
\varepsilon$"), `hQle` ($Q \le 1$ for $a \ge 0$, $x > 0$).  `ch` is $\bar c_h$.  Conclusion: `a1` is the largest mean $A < t$ with
$W(A e_h; t) \le \varepsilon$, that is $A^{(h)} = A_1$. -/
theorem prop_weights_lower_c_cap {G : (*@ℕ@*)} (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 cstar ch : (*@ℝ@*))
    (h : Fin G) (hc : cstar (*@∈@*) Set.Ioc 0 ch) (ha1 : a1 (*@∈@*) Set.Ico 0 t)
    (hQle : (*@∀@*) a x, 0 (*@≤@*) a (*@→@*) 0 < x (*@→@*) Q a x (*@≤@*) 1)
    (hQmono : (*@∀@*) a b x, 0 (*@≤@*) a (*@→@*) 0 < x (*@→@*) a < b (*@→@*) Q a x < Q b x)
    (hQ(*@ε@*) : Q (a1 / cstar) (t / cstar) = (*@ε@*))
    (hmove : Wf (Pi.single h a1) (*@≤@*) (*@ε@*))
    (hW : (*@∀@*) A, 0 < A (*@→@*) A < t (*@→@*)
      Wf (Pi.single h A) = sSup ((fun s => Q (A / s) (t / s)) '' Set.Ioc 0 ch)) :
    IsGreatest {A | A (*@∈@*) Set.Ico 0 t (*@∧@*) Wf (Pi.single h A) (*@≤@*) (*@ε@*)} a1 := by
  refine (*@⟨⟨@*)ha1, hmove(*@⟩@*), ?_(*@⟩@*)
  rintro A (*@⟨@*)hA, hAle(*@⟩@*)
  by_contra hlt
  replace hlt := not_le.mp hlt
  have hApos : 0 < A := lt_of_le_of_lt ha1.1 hlt
  have hct : 0 < t / cstar := div_pos (hApos.trans hA.2) hc.1
  have h1 : Q (A / cstar) (t / cstar) (*@≤@*) Wf (Pi.single h A) := by
    rw [hW A hApos hA.2]
    refine le_csSup (*@⟨@*)1, ?_(*@⟩@*) (*@⟨@*)cstar, hc, rfl(*@⟩@*)
    rintro y (*@⟨@*)s, hs, rfl(*@⟩@*)
    have hts : 0 < t := hApos.trans hA.2
    exact hQle _ _ (div_nonneg hApos.le hs.1.le) (div_pos hts hs.1)
  have h2 : Q (a1 / cstar) (t / cstar) < Q (A / cstar) (t / cstar) :=
    hQmono _ _ _ (div_nonneg ha1.1 hc.1.le) hct (div_lt_div_of_pos_right hlt hc.1)
  linarith

/-- *Note: the Lean statement generalises the paper's.* `a1` is any number in $[0,t)$ (the paper's $A_1 = A_1(t,\varepsilon)$ with $\varepsilon < 1/2$ is one such value), so the proof does not use that `a1` is the sharp cap; 
T4 (c), vertex bound. "By the move of mean to a larger cap, $W(A_1 e_h; t) \le W(A_1, t) = \varepsilon$,
so $A^{(h)} \ge A_1$": with $A^{(h)} = \bar c_h\,A_1(t/\bar c_h, \varepsilon)$ (`ch * a1h`), the vertex bound
$A_1/A^{(h)}$ lies in $(0, 1]$.  Hypotheses `hmove` and `hW` as in `prop_weights_lower_c_cap`. -/
theorem prop_weights_lower_c_vertex {G : (*@ℕ@*)} (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*))
    (t (*@ε@*) a1 ch a1h : (*@ℝ@*)) (h : Fin G) (hch : 0 < ch) (ha1 : 0 < a1) (hlt : a1 < t)
    (hmove : Wf (Pi.single h a1) (*@≤@*) (*@ε@*))
    (hW : (*@∀@*) A, 0 < A (*@→@*) A < t (*@→@*)
      Wf (Pi.single h A) = sSup ((fun s => Q (A / s) (t / s)) '' Set.Ioc 0 ch))
    (hsc : IsSharpCap Q (t / ch) (*@ε@*) a1h) :
    0 < a1h (*@∧@*) a1 (*@≤@*) ch * a1h (*@∧@*) 0 < a1 / (ch * a1h) (*@∧@*) a1 / (ch * a1h) (*@≤@*) 1 := by
  have hle := hmove
  rw [hW a1 ha1 hlt, wfun_scale Q _ _ _ hch] at hle
  have hmem : a1 / ch (*@∈@*) {A | A (*@∈@*) Set.Ico 0 (t / ch) (*@∧@*) wfun Q (t / ch) A (*@≤@*) (*@ε@*)} :=
    (*@⟨⟨@*)by positivity, div_lt_div_of_pos_right hlt hch(*@⟩@*), hle(*@⟩@*)
  have hup := hsc.2 hmem
  have hpos : 0 < a1h := lt_of_lt_of_le (by positivity) hup
  have h1 : a1 (*@≤@*) ch * a1h := by rw [div_le_iff(*@₀@*) hch] at hup; linarith
  refine (*@⟨@*)hpos, h1, by positivity, ?_(*@⟩@*)
  rw [div_le_one (by positivity)]; exact h1

/-- T4 (c), the vertex bound is `1` if the cap is large: "If $\bar c_h \ge c^*$ [...] so $A^{(h)} = A_1$ and
the vertex bound is $1$."  Same hypotheses as `prop_weights_lower_c_cap` and `prop_weights_lower_c_vertex`. -/
theorem prop_weights_lower_c_vertex_eq {G : (*@ℕ@*)} (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*))
    (t (*@ε@*) a1 cstar ch a1h : (*@ℝ@*)) (h : Fin G) (hc : cstar (*@∈@*) Set.Ioc 0 ch) (ha1 : 0 < a1)
    (hlt : a1 < t) (hQle : (*@∀@*) a x, 0 (*@≤@*) a (*@→@*) 0 < x (*@→@*) Q a x (*@≤@*) 1)
    (hQmono : (*@∀@*) a b x, 0 (*@≤@*) a (*@→@*) 0 < x (*@→@*) a < b (*@→@*) Q a x < Q b x)
    (hQ(*@ε@*) : Q (a1 / cstar) (t / cstar) = (*@ε@*)) (hmove : Wf (Pi.single h a1) (*@≤@*) (*@ε@*))
    (hW : (*@∀@*) A, 0 < A (*@→@*) A < t (*@→@*)
      Wf (Pi.single h A) = sSup ((fun s => Q (A / s) (t / s)) '' Set.Ioc 0 ch))
    (hsc : IsSharpCap Q (t / ch) (*@ε@*) a1h) :
    ch * a1h = a1 (*@∧@*) a1 / (ch * a1h) = 1 := by
  have hch : 0 < ch := hc.1.trans_le hc.2
  obtain (*@⟨@*)hpos, h1, -, -(*@⟩@*) := prop_weights_lower_c_vertex Q Wf t (*@ε@*) a1 ch a1h h hch ha1 hlt hmove hW hsc
  have hgr := prop_weights_lower_c_cap Q Wf t (*@ε@*) a1 cstar ch h hc (*@⟨@*)ha1.le, hlt(*@⟩@*) hQle hQmono hQ(*@ε@*) hmove hW
  have hlt2 : ch * a1h < t := by
    have := hsc.1.1.2
    rw [lt_div_iff(*@₀@*) hch] at this; linarith
  have hmem : ch * a1h (*@∈@*) {A | A (*@∈@*) Set.Ico 0 t (*@∧@*) Wf (Pi.single h A) (*@≤@*) (*@ε@*)} := by
    refine (*@⟨⟨@*)by positivity, hlt2(*@⟩@*), ?_(*@⟩@*)
    rw [hW _ (by positivity) hlt2, wfun_scale Q _ _ _ hch]
    have e : ch * a1h / ch = a1h := by field_simp
    rw [e]; exact hsc.1.2
  have h2 := hgr.2 hmem
  have heq : ch * a1h = a1 := le_antisymm h2 h1
  exact (*@⟨@*)heq, by rw [heq]; exact div_self ha1.ne'(*@⟩@*)

/-- Helper: a function that is constant on `(0, cb]` has that constant as supremum. -/
lemma sSup_image_const (cb : (*@ℝ@*)) (hcb : 0 < cb) (f : (*@ℝ@*) (*@→@*) (*@ℝ@*)) (v : (*@ℝ@*))
    (hf : (*@∀@*) s (*@∈@*) Set.Ioc 0 cb, f s = v) : sSup (f '' Set.Ioc 0 cb) = v := by
  have : f '' Set.Ioc 0 cb = {v} := by
    ext y; constructor
    · rintro (*@⟨@*)s, hs, rfl(*@⟩@*); simp [hf s hs]
    · intro hy; rw [Set.mem_singleton_iff.mp hy]; exact (*@⟨@*)cb, (*@⟨@*)hcb, le_rfl(*@⟩@*), hf cb (*@⟨@*)hcb, le_rfl(*@⟩⟩@*)
  rw [this, csSup_singleton]

/-- Non-vacuity of T4 (a) and of `prop_weights_lower_c_cap`/`_vertex`: one group (`G = 1`, cap `1`), with
`Q a x = a/(a+x)`, `t = 1`, `(*@\leanincomment{ε}@*) = 1/5`, `A_1 = 1/4` and `W(m) = m_0/(m_0+1)`; all hypotheses hold and the
conclusion of (a) is instantiated. -/
theorem witness_prop_weights_lower_a :
    (*@∃@*) (Q : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (Wf : (Fin 1 (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*)) (w : Fin 1 (*@→@*) (*@ℝ@*)),
      0 < t (*@∧@*) 0 < a1 (*@∧@*) IsWeights w (*@∧@*) RowSafe Wf t (*@ε@*) a1 w (*@∧@*)
      ((*@∀@*) A, 0 < A (*@→@*) A < t (*@→@*)
        Wf (Pi.single 0 A) = sSup ((fun s => Q (A / s) (t / s)) '' Set.Ioc 0 1)) (*@∧@*)
      ((*@∀@*) a x, 0 (*@≤@*) a (*@→@*) 0 < x (*@→@*) Q a x (*@≤@*) 1) (*@∧@*) ((*@∀@*) a b x, 0 (*@≤@*) a (*@→@*) 0 < x (*@→@*) a < b (*@→@*) Q a x < Q b x) (*@∧@*)
      Q (a1 / 1) (t / 1) = (*@ε@*) (*@∧@*) Wf (Pi.single 0 a1) (*@≤@*) (*@ε@*) (*@∧@*) a1 < t (*@∧@*)
      IsSharpCap Q (t / 1) (*@ε@*) (1 / 4) (*@∧@*) a1 / t < w 0 (*@∧@*) a1 / (1 * (1 / 4)) (*@≤@*) w 0 := by
  refine (*@⟨@*)fun a x => a / (a + x), fun m => m 0 / (m 0 + 1), 1, 1 / 5, 1 / 4, fun _ => 1,
    one_pos, by norm_num, (*@⟨@*)fun _ => (*@⟨@*)one_pos, le_rfl(*@⟩@*), rfl(*@⟩@*), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_(*@⟩@*)
  · intro m hm hrow
    simp only [Fin.sum_univ_one, one_mul] at hrow (*@⊢@*)
    have h0 := hm 0
    refine (*@⟨@*)by linarith, ?_(*@⟩@*)
    rw [div_le_iff(*@₀@*) (by linarith)]; linarith
  · intro A hA hAt
    simp only [Pi.single_eq_same]
    symm
    refine sSup_image_const 1 one_pos _ _ fun s hs => ?_
    have hs0 := hs.1.ne'
    field_simp
  · intro a x ha hx
    rw [div_le_one (by linarith)]; linarith
  · intro a b x ha hx hab
    rw [div_lt_div_iff(*@₀@*) (by linarith) (by linarith)]; nlinarith
  · norm_num
  · simp only [Pi.single_eq_same]; norm_num
  · norm_num
  · refine (*@⟨⟨⟨@*)by norm_num, by norm_num(*@⟩@*), ?_(*@⟩@*), ?_(*@⟩@*)
    · unfold wfun
      rw [sSup_image_const 1 one_pos _ (1 / 4 / (1 / 4 + 1)) fun s hs => by
        have := hs.1.ne'; field_simp]
      norm_num
    · rintro A (*@⟨⟨@*)hA0, hA1(*@⟩@*), hA(*@⟩@*)
      unfold wfun at hA
      rw [sSup_image_const 1 one_pos _ (A / (A + 1)) fun s hs => by
        have := hs.1.ne'; field_simp] at hA
      rw [div_le_iff(*@₀@*) (by linarith)] at hA; linarith
  · norm_num
  · norm_num

/-- Non-vacuity of T4 (b): a witness for the hypotheses of `prop_weights_lower_b` with two groups,
`W(m) = m_0 + m_1`, `(*@\leanincomment{ε}@*) = 1/4`, weights `(1,1)`, `A^{(g)} = 1/4`. -/
theorem witness_prop_weights_lower_b :
    (*@∃@*) (Wf : (Fin 2 (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (w : Fin 2 (*@→@*) (*@ℝ@*)) (Pf : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (omg : (*@ℝ@*) (*@→@*) (*@ℝ@*)),
      RowSafe Wf 1 (1 / 4) (1 / 4) w (*@∧@*) IsWeights w (*@∧@*) 0 < omg 1 (*@∧@*)
      ((*@∀@*) s (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, Pf s 0 = 1 / 4) (*@∧@*)
      ((*@∀@*) s (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, (*@∀@*) (*@δ@*), 0 < (*@δ@*) (*@→@*) (*@δ@*) < (1 / 4) / (w 1 / w 0) (*@→@*)
        Pf s (*@δ@*) (*@≤@*) Wf (Pi.single 0 ((1 / 4) - (w 1 / w 0) * (*@δ@*)) + Pi.single 1 (*@δ@*))) (*@∧@*)
      ((*@∀@*) s (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1,
        HasDerivWithinAt (Pf s) (omg s - (w 1 / w 0) * omg 1) (Set.Ici 0) 0) := by
  refine (*@⟨@*)fun m => m 0 + m 1, fun _ => 1, fun _ _ => 1 / 4, fun _ => 1, ?_, (*@⟨@*)fun _ => (*@⟨@*)one_pos, le_rfl(*@⟩@*), rfl(*@⟩@*),
    one_pos, fun _ _ => rfl, ?_, ?_(*@⟩@*)
  · intro m hm hrow
    simp only [Fin.sum_univ_two, one_mul] at hrow (*@⊢@*)
    exact (*@⟨@*)by linarith [hm 0, hm 1], hrow(*@⟩@*)
  · intro s _ (*@δ@*) _ _
    simp
  · intro s _
    simpa using (hasDerivWithinAt_const (0 : (*@ℝ@*)) (Set.Ici 0) (1 / 4 : (*@ℝ@*)))

/-- Non-vacuity of T4 (c), first part: `(*@\leanincomment{ω}@*)(c) = 1 - (c - 1/2)^2` has its maximum on `[0,1]` at `c* = 1/2`,
is positive there, and the bound equals `1` for a cap `ch (*@\leanincomment{≥}@*) c*`. -/
theorem witness_prop_weights_lower_c :
    (*@∃@*) omg : (*@ℝ@*) (*@→@*) (*@ℝ@*), ((*@∀@*) s (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, omg s (*@≤@*) omg (1 / 2)) (*@∧@*)
      ((*@∀@*) s (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1, 0 < omg s) (*@∧@*) (1 / 2 : (*@ℝ@*)) (*@≤@*) 3 / 4 (*@∧@*)
      IsGreatest ((fun s => omg s / omg (1 / 2)) '' Set.Icc 0 (3 / 4)) 1 := by
  have key := prop_weights_lower_c (fun c : (*@ℝ@*) => 1 - (c - 1 / 2) ^ 2) (1 / 2) (3 / 4)
    (*@⟨@*)by norm_num, by norm_num(*@⟩@*) (*@⟨@*)by norm_num, by norm_num(*@⟩@*)
    (fun s _ => by nlinarith [sq_nonneg (s - 1 / 2)])
    (fun s hs => by nlinarith [hs.1, hs.2])
  exact (*@⟨@*)fun c => 1 - (c - 1 / 2) ^ 2, fun s _ => by nlinarith [sq_nonneg (s - 1 / 2)],
    fun s hs => by nlinarith [hs.1, hs.2], by norm_num, key.2 (by norm_num)(*@⟩@*)

/-! ### Module: T5, T6, T7: Propositions prop:gamma_weights_test, prop:gamma_weights_build, prop:gamma_groups_safe -/
/-- *Note: the Lean statement generalises the paper's.* `a1` is any number in $[0,t)$ (the paper's $A_1 = A_1(t,\varepsilon)$ with $\varepsilon < 1/2$ is one such value), so the proof does not use that `a1` is the sharp cap; `0 < (*@\leanincomment{ε}@*)` is added (the paper's standing assumption $0<\varepsilon<1/2$). 
T5. Proposition prop:gamma_weights_test, "The row $\sum_g w_g m_g \le A_1$ is safe if and only if (i)
$A_1/w_g < t$ for every $g$, and (ii) $T_{\mathbf{m}}(c) \le \varepsilon$ for every $c \in (0, 1]$ and every
$\mathbf{m} \ge 0$ with $\sum_g w_g m_g = A_1$."
Hypotheses taken from the paper's earlier results (analytic; the paper's proof uses them):
* `ha1`: $A_1 \in [0, t)$ is the sharp cap (so `0 (*@\leanincomment{≤}@*) a1`);
* `hmono`: "$W(\mathbf{m}; t)$ is non-decreasing in each $m_g$" (Facts after Theorem thm:gamma_groups), for
  $\sum_g m'_g < t$, where $W$ is defined ("For $\sum_g m_g < t$, let $W(\mathbf{m}; t)$ be");
* `hthm`: Theorem thm:gamma_groups, "$W(\mathbf{m}; t) = \max_{c \in (0, 1]} T_{\mathbf{m}}(c)$" when
  $\sum m_g < t$ and $m_h > 0$ for some $h$ with $\bar c_h > 0$ (here `T m c` is $T_{\mathbf m}(c)$);
* `hconst`: "If all the mean of $\mathbf{m}'$ lies in groups of cap $0$, the element is the constant
  $\sum_g m'_g < t$ and $W(\mathbf{m}'; t) = 0$";
* `hTle`: "The law of $S_c(\mathbf{m})$ is in $\mathcal{G}(\mathbf{m})$, so $T_{\mathbf{m}}(c) \le
  W(\mathbf{m}; t)$". -/
theorem prop_weights_test {G : (*@ℕ@*)} [NeZero G] (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (T : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*))
    (cbar : Fin G (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*)) (h(*@ε@*) : 0 < (*@ε@*)) (ha1 : 0 (*@≤@*) a1) (w : Fin G (*@→@*) (*@ℝ@*))
    (hw : IsWeights w)
    (hmono : (*@∀@*) m m' : Fin G (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) m (*@≤@*) m' (*@→@*) (*@∑@*) g, m' g < t (*@→@*) Wf m (*@≤@*) Wf m')
    (hthm : (*@∀@*) m : Fin G (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*) ((*@∃@*) h, 0 < cbar h (*@∧@*) 0 < m h) (*@→@*)
      (*@∃@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, Wf m = T m c)
    (hconst : (*@∀@*) m : Fin G (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*) ((*@∀@*) h, 0 < cbar h (*@→@*) m h = 0) (*@→@*)
      Wf m = 0)
    (hTle : (*@∀@*) m : Fin G (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*) (*@∀@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1,
      T m c (*@≤@*) Wf m) :
    RowSafe Wf t (*@ε@*) a1 w (*@↔@*)
      (((*@∀@*) g, a1 / w g < t) (*@∧@*) (*@∀@*) m : Fin G (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, w g * m g = a1 (*@→@*)
        (*@∀@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, T m c (*@≤@*) (*@ε@*)) := by
  have hwpos : (*@∀@*) g, 0 < w g := fun g => (hw.1 g).1
  constructor
  · intro hsafe
    refine (*@⟨@*)fun g => ?_, fun m hm hsum c hc => ?_(*@⟩@*)
    · -- "The vertices $(A_1/w_g)\, e_g$ satisfy the row, which gives (i)."
      have hnn : (*@∀@*) i, 0 (*@≤@*) (Pi.single g (a1 / w g) : Fin G (*@→@*) (*@ℝ@*)) i := by
        intro i; by_cases h : i = g
        · subst h; simp only [Pi.single_eq_same]; exact div_nonneg ha1 (hwpos i).le
        · simp [Pi.single_eq_of_ne h]
      have hrow : (*@∑@*) i, w i * (Pi.single g (a1 / w g) : Fin G (*@→@*) (*@ℝ@*)) i (*@≤@*) a1 := by
        rw [sum_w_single]; exact le_of_eq (by have := (hwpos g).ne'; field_simp)
      have := (hsafe _ hnn hrow).1
      rwa [sum_single] at this
    · -- "The law of $S_c(\mathbf{m})$ is in $\mathcal{G}(\mathbf{m})$, so $T_{\mathbf{m}}(c) \le
      -- W(\mathbf{m}; t) \le \varepsilon$, which gives (ii)."
      obtain (*@⟨@*)hlt, hle(*@⟩@*) := hsafe m hm hsum.le
      exact (hTle m hm hlt c hc).trans hle
  · rintro (*@⟨@*)hi, hii(*@⟩@*) m hm hrow
    -- "$\mathbf{m}' = \mathbf{m} + (A_1 - \sum_g w_g m_g) e_1$"
    set e := a1 - (*@∑@*) g, w g * m g with he
    have he0 : 0 (*@≤@*) e := by linarith
    set m' : Fin G (*@→@*) (*@ℝ@*) := m + Pi.single 0 e with hm'
    have hm'nn : (*@∀@*) g, 0 (*@≤@*) m' g := by
      intro g; simp only [hm', Pi.add_apply, Pi.single_apply]
      split_ifs <;> linarith [hm g]
    have hmle : m (*@≤@*) m' := fun g => by
      simp only [hm', Pi.add_apply, Pi.single_apply]
      split_ifs <;> linarith [hm g]
    -- "Then $\sum_g w_g m'_g = A_1$"
    have hwm' : (*@∑@*) g, w g * m' g = a1 := by
      simp only [hm', Pi.add_apply, mul_add, Finset.sum_add_distrib, sum_w_single, hw.2]
      rw [he]; ring
    -- "and by (i) $\sum_g m_g \le \sum_g m'_g \le \frac{\sum_g w_g m'_g}{\min_g w_g} =
    -- \frac{A_1}{\min_g w_g} < t$"
    obtain (*@⟨@*)g0, -, hg0(*@⟩@*) := Finset.exists_min_image Finset.univ w Finset.univ_nonempty
    have hsum : (*@∑@*) g, m' g (*@≤@*) a1 / w g0 := by
      calc (*@∑@*) g, m' g (*@≤@*) (*@∑@*) g, (w g * m' g) / w g0 := by
            refine Finset.sum_le_sum fun g _ => ?_
            rw [le_div_iff(*@₀@*) (hwpos g0)]
            nlinarith [mul_le_mul_of_nonneg_right (hg0 g (Finset.mem_univ g)) (hm'nn g)]
        _ = a1 / w g0 := by rw [(*@←@*) Finset.sum_div, hwm']
    have hlt' : (*@∑@*) g, m' g < t := hsum.trans_lt (hi g0)
    have hmm' : (*@∑@*) g, m g (*@≤@*) (*@∑@*) g, m' g := Finset.sum_le_sum fun g _ => hmle g
    -- "by monotonicity in each mean, Theorem thm:gamma_groups and (ii)"
    have hWm' : Wf m' (*@≤@*) (*@ε@*) := by
      by_cases hex : (*@∃@*) h, 0 < cbar h (*@∧@*) 0 < m' h
      · obtain (*@⟨@*)c, hc, hWc(*@⟩@*) := hthm m' hm'nn hlt' hex
        rw [hWc]; exact hii m' hm'nn hwm' c hc
      · have hz : (*@∀@*) h, 0 < cbar h (*@→@*) m' h = 0 := fun h hh =>
          le_antisymm (not_lt.mp (fun hp => hex (*@⟨@*)h, hh, hp(*@⟩@*))) (hm'nn h)
        rw [hconst m' hm'nn hlt' hz]; exact h(*@ε@*).le
    exact (*@⟨@*)lt_of_le_of_lt hmm' hlt', (hmono m m' hm hmle hlt').trans hWm'(*@⟩@*)

/-- T6 (a). Proposition prop:gamma_weights_build (a): "Every $\mathbf{w}'' \in (0,1]^G$ with $w''_1 = 1$ and
$\mathbf{w}'' \ge \mathbf{w}$ gives a safe row."  (The hypothesis `_hw''` is not needed by the proof.) -/
theorem prop_weights_build_a {G : (*@ℕ@*)} [NeZero G] (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*))
    (w w'' : Fin G (*@→@*) (*@ℝ@*)) (hsafe : RowSafe Wf t (*@ε@*) a1 w) (_hw'' : IsWeights w'')
    (hle : (*@∀@*) g, w g (*@≤@*) w'' g) : RowSafe Wf t (*@ε@*) a1 w'' := by
  intro m hm hrow
  apply hsafe m hm
  -- "$\sum_g w_g m_g \le \sum_g w''_g m_g \le A_1$"
  calc (*@∑@*) g, w g * m g (*@≤@*) (*@∑@*) g, w'' g * m g :=
        Finset.sum_le_sum fun g _ => mul_le_mul_of_nonneg_right (hle g) (hm g)
    _ (*@≤@*) a1 := hrow

/-- T6 (b). Proposition prop:gamma_weights_build (b): "For every $\alpha \in [0, 1]$,
$\alpha\mathbf{w} + (1-\alpha)\mathbf{w}'$ gives a safe row." -/
theorem prop_weights_build_b {G : (*@ℕ@*)} [NeZero G] (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*))
    (w w' : Fin G (*@→@*) (*@ℝ@*)) (hsafe : RowSafe Wf t (*@ε@*) a1 w) (hsafe' : RowSafe Wf t (*@ε@*) a1 w')
    ((*@α@*) : (*@ℝ@*)) (h(*@α@*) : (*@α@*) (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1) :
    RowSafe Wf t (*@ε@*) a1 (fun g => (*@α@*) * w g + (1 - (*@α@*)) * w' g) := by
  intro m hm hrow
  have hsplit : (*@∑@*) g, ((*@α@*) * w g + (1 - (*@α@*)) * w' g) * m g
      = (*@α@*) * (*@∑@*) g, w g * m g + (1 - (*@α@*)) * (*@∑@*) g, w' g * m g := by
    rw [Finset.mul_sum, Finset.mul_sum, (*@←@*) Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun g _ => by ring
  rw [hsplit] at hrow
  -- "$\mathbf m$ satisfies one of the two safe rows"
  by_cases h1 : (*@∑@*) g, w g * m g (*@≤@*) a1
  · exact hsafe m hm h1
  · refine hsafe' m hm ?_
    by_contra h2
    push Not at h1 h2
    rcases eq_or_lt_of_le h(*@α@*).1 with h0 | hpos
    · rw [(*@←@*) h0] at hrow; linarith
    · nlinarith [mul_pos hpos (sub_pos.mpr h1), mul_nonneg (sub_nonneg.mpr h(*@α@*).2) (sub_pos.mpr h2).le]

/-- T6 (c). Proposition prop:gamma_weights_build (c): "Let $k \in \{1, \dots, G-1\}$ and $v \in (0, 1]$, and
let the row $m_1 + v\, m_2 \le A_1$ be safe for the two groups of caps $(1, \bar c_{k+1})$. Then the row with
$w_g = 1$ for $g \le k$ and $w_g = v$ for $g > k$ is safe."  Groups `g` of Lean are numbered from `0`, so
"$g \le k$" is `g.val < k`.  `W2 a b` is the function $W$ of the two-group class (caps $(1, \bar c_{k+1})$) at the
means $(a,b)$; `hclass` is the paper's class inclusion ("Moving the mean of every group $g \le k$ to group $1$,
and of every group $g > k$ to group $k+1$, moves mean to a larger cap, so it does not lower $W$"), an analytic
hypothesis.  `hsafe2` is "the row $m_1 + v m_2 \le A_1$ is safe for the two groups".  The hypotheses `_hk`,
`_hv` are not needed by the proof. -/
theorem prop_weights_build_c {G : (*@ℕ@*)} (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (W2 : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 v : (*@ℝ@*))
    (k : (*@ℕ@*)) (_hk : 1 (*@≤@*) k (*@∧@*) k < G) (_hv : 0 < v (*@∧@*) v (*@≤@*) 1)
    (hclass : (*@∀@*) m : Fin G (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*)
      Wf m (*@≤@*) W2 ((*@∑@*) g with g.val < k, m g) ((*@∑@*) g with ¬ g.val < k, m g))
    (hsafe2 : (*@∀@*) a b : (*@ℝ@*), 0 (*@≤@*) a (*@→@*) 0 (*@≤@*) b (*@→@*) a + v * b (*@≤@*) a1 (*@→@*) a + b < t (*@∧@*) W2 a b (*@≤@*) (*@ε@*)) :
    RowSafe Wf t (*@ε@*) a1 (fun g => if g.val < k then 1 else v) := by
  intro m hm hrow
  -- "$\mathbf{m}' = (\sum_{g \le k} m_g, \sum_{g > k} m_g)$"
  have hsum : (*@∑@*) g, m g = ((*@∑@*) g with g.val < k, m g) + (*@∑@*) g with ¬ g.val < k, m g :=
    (Finset.sum_filter_add_sum_filter_not Finset.univ (fun g : Fin G => g.val < k) m).symm
  have hw : (*@∑@*) g, (if g.val < k then (1 : (*@ℝ@*)) else v) * m g
      = ((*@∑@*) g with g.val < k, m g) + v * (*@∑@*) g with ¬ g.val < k, m g := by
    rw [(*@←@*) Finset.sum_filter_add_sum_filter_not Finset.univ (fun g : Fin G => g.val < k)]
    congr 1
    · exact Finset.sum_congr rfl fun g hg => by simp [(Finset.mem_filter.mp hg).2]
    · rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun g hg => by simp [(Finset.mem_filter.mp hg).2]
  have ha : 0 (*@≤@*) (*@∑@*) g with g.val < k, m g := Finset.sum_nonneg fun g _ => hm g
  have hb : 0 (*@≤@*) (*@∑@*) g with ¬ g.val < k, m g := Finset.sum_nonneg fun g _ => hm g
  -- "$m'_1 + v\, m'_2 = \sum_g w_g m_g \le A_1$, so $\sum_g m_g = m'_1 + m'_2 < t$ and $W \le \varepsilon$
  -- at $\mathbf{m}'$"
  obtain (*@⟨@*)hlt, hW2(*@⟩@*) := hsafe2 _ _ ha hb (by rw [(*@←@*) hw]; exact hrow)
  rw [(*@←@*) hsum] at hlt
  exact (*@⟨@*)hlt, (hclass m hm hlt).trans hW2(*@⟩@*)

/-- *Note: the Lean statement generalises the paper's.* `a1` is any number in $[0,t)$ (the paper's $A_1 = A_1(t,\varepsilon)$ with $\varepsilon < 1/2$ is one such value), so the proof does not use that `a1` is the sharp cap; 
T7. Proposition prop:gamma_groups_safe: "Let the row be safe, and let the tracked value $\nu_k$ satisfy
$\beta^*\nu_k \le A_1(\beta^*\tau, \varepsilon)$ and $\nu_k \ge \sum_g w_g\,\mu^{(g)}_k$. Then
$\Pr(D_k > \tau) \le \varepsilon$."  Here `PD` is $\Pr(D_k > \tau)$, `(*@\leanincomment{β}@*)s` is $\beta^*$, `(*@\leanincomment{μ}@*)` is
$\boldsymbol\mu_k$, `(*@\leanincomment{ν}@*)` is $\nu_k$, and `a1` is $A_1(\beta^*\tau, \varepsilon)$ (with `t = (*@\leanincomment{β}@*)* (*@\leanincomment{τ}@*)`).  The
hypothesis `hPD` is the paper's "$\Pr(D_k > \tau) = \Pr(\beta^* D_k > t) \le W(\mathbf{m}; t)$ by Lemma
lem:gamma_groups_class" with $\mathbf m = \beta^*\boldsymbol\mu_k$ (analytic: the law of $\beta^* D_k$ lies in the
class), and `h(*@\leanincomment{μ}@*)`: the means are non-negative (they are means of non-negative damage). -/
theorem prop_groups_safe {G : (*@ℕ@*)} [NeZero G] (Wf : (Fin G (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*)) (w : Fin G (*@→@*) (*@ℝ@*))
    (hsafe : RowSafe Wf t (*@ε@*) a1 w) (_hw : IsWeights w) ((*@β@*)s (*@τ@*) : (*@ℝ@*)) (h(*@β@*) : 0 < (*@β@*)s) (_ht : t = (*@β@*)s * (*@τ@*))
    ((*@μ@*) : Fin G (*@→@*) (*@ℝ@*)) (h(*@μ@*) : (*@∀@*) g, 0 (*@≤@*) (*@μ@*) g) ((*@ν@*) : (*@ℝ@*)) (h(*@ν@*)1 : (*@β@*)s * (*@ν@*) (*@≤@*) a1)
    (h(*@ν@*)2 : (*@∑@*) g, w g * (*@μ@*) g (*@≤@*) (*@ν@*)) (PD : (*@ℝ@*)) (hPD : PD (*@≤@*) Wf (fun g => (*@β@*)s * (*@μ@*) g)) : PD (*@≤@*) (*@ε@*) := by
  -- "$\sum_g w_g m_g \le \beta^*\nu_k \le A_1$"
  have hrow : (*@∑@*) g, w g * ((*@β@*)s * (*@μ@*) g) (*@≤@*) a1 := by
    have : (*@∑@*) g, w g * ((*@β@*)s * (*@μ@*) g) = (*@β@*)s * (*@∑@*) g, w g * (*@μ@*) g := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun g _ => by ring
    rw [this]
    nlinarith [mul_le_mul_of_nonneg_left h(*@ν@*)2 h(*@β@*).le]
  exact hPD.trans (hsafe (fun g => (*@β@*)s * (*@μ@*) g) (fun g => mul_nonneg h(*@β@*).le (h(*@μ@*) g)) hrow).2

/-- Non-vacuity of T5, T6 (a), (b), T7: one group of cap `1`, `W(m) = T(m,c) = m_0`, `t = 1`, `(*@\leanincomment{ε}@*) = 1/4`,
`A_1 = 1/4`, weights `(1)`.  All hypotheses of `prop_weights_test` hold, and the row is safe. -/
theorem witness_prop_weights_test :
    (*@∃@*) (Wf : (Fin 1 (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (T : (Fin 1 (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (cbar : Fin 1 (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*))
      (w : Fin 1 (*@→@*) (*@ℝ@*)), 0 < (*@ε@*) (*@∧@*) 0 (*@≤@*) a1 (*@∧@*) IsWeights w (*@∧@*)
      ((*@∀@*) m m' : Fin 1 (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) m (*@≤@*) m' (*@→@*) (*@∑@*) g, m' g < t (*@→@*) Wf m (*@≤@*) Wf m') (*@∧@*)
      ((*@∀@*) m : Fin 1 (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*) ((*@∃@*) h, 0 < cbar h (*@∧@*) 0 < m h) (*@→@*)
        (*@∃@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, Wf m = T m c) (*@∧@*)
      ((*@∀@*) m : Fin 1 (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*) ((*@∀@*) h, 0 < cbar h (*@→@*) m h = 0) (*@→@*) Wf m = 0) (*@∧@*)
      ((*@∀@*) m : Fin 1 (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*) (*@∀@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1,
        T m c (*@≤@*) Wf m) (*@∧@*) RowSafe Wf t (*@ε@*) a1 w := by
  refine (*@⟨@*)fun m => m 0, fun m _ => m 0, fun _ => 1, 1, 1 / 4, 1 / 4, fun _ => 1, by norm_num,
    by norm_num, (*@⟨@*)fun _ => (*@⟨@*)one_pos, le_rfl(*@⟩@*), rfl(*@⟩@*), fun m m' _ h _ => h 0, ?_, ?_, fun m _ _ _ _ => le_rfl,
    ?_(*@⟩@*)
  · intro m _ _ _; exact (*@⟨@*)1, (*@⟨@*)one_pos, le_rfl(*@⟩@*), rfl(*@⟩@*)
  · intro m _ _ h; exact h 0 one_pos
  · intro m hm hrow
    simp only [Fin.sum_univ_one, one_mul] at hrow (*@⊢@*)
    exact (*@⟨@*)by linarith, hrow(*@⟩@*)

/-- Non-vacuity of T6 (c): two groups, `W(m) = m_0 + m_1`, `W2 a b = a + b`, `t = 1`, `(*@\leanincomment{ε}@*) = A_1 = 1/4`,
`v = 1`, `k = 1`. -/
theorem witness_prop_weights_build_c :
    (*@∃@*) (Wf : (Fin 2 (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (W2 : (*@ℝ@*) (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 v : (*@ℝ@*)) (k : (*@ℕ@*)), (1 (*@≤@*) k (*@∧@*) k < 2) (*@∧@*)
      (0 < v (*@∧@*) v (*@≤@*) 1) (*@∧@*)
      ((*@∀@*) m : Fin 2 (*@→@*) (*@ℝ@*), ((*@∀@*) g, 0 (*@≤@*) m g) (*@→@*) (*@∑@*) g, m g < t (*@→@*)
        Wf m (*@≤@*) W2 ((*@∑@*) g with g.val < k, m g) ((*@∑@*) g with ¬ g.val < k, m g)) (*@∧@*)
      ((*@∀@*) a b : (*@ℝ@*), 0 (*@≤@*) a (*@→@*) 0 (*@≤@*) b (*@→@*) a + v * b (*@≤@*) a1 (*@→@*) a + b < t (*@∧@*) W2 a b (*@≤@*) (*@ε@*)) := by
  refine (*@⟨@*)fun m => m 0 + m 1, fun a b => a + b, 1, 1 / 4, 1 / 4, 1, 1, (*@⟨@*)le_rfl, by norm_num(*@⟩@*),
    (*@⟨@*)one_pos, le_rfl(*@⟩@*), ?_, ?_(*@⟩@*)
  · intro m _ _
    simp [Finset.sum_filter, Fin.sum_univ_two]
  · intro a b ha hb h
    exact (*@⟨@*)by linarith, by linarith(*@⟩@*)

/-- Non-vacuity of T7: the one-group instance of `witness_prop_weights_test`, with `(*@\leanincomment{β}@*)* = 1`, `(*@\leanincomment{τ}@*) = 1`,
`(*@\leanincomment{μ}@*) = 1/8`, `(*@\leanincomment{ν}@*) = 1/8`, `Pr(D_k > (*@\leanincomment{τ}@*)) = 1/10`. -/
theorem witness_prop_groups_safe :
    (*@∃@*) (Wf : (Fin 1 (*@→@*) (*@ℝ@*)) (*@→@*) (*@ℝ@*)) (t (*@ε@*) a1 : (*@ℝ@*)) (w : Fin 1 (*@→@*) (*@ℝ@*)) ((*@β@*)s (*@τ@*) : (*@ℝ@*)) ((*@μ@*) : Fin 1 (*@→@*) (*@ℝ@*)) ((*@ν@*) PD : (*@ℝ@*)),
      RowSafe Wf t (*@ε@*) a1 w (*@∧@*) IsWeights w (*@∧@*) 0 < (*@β@*)s (*@∧@*) t = (*@β@*)s * (*@τ@*) (*@∧@*) ((*@∀@*) g, 0 (*@≤@*) (*@μ@*) g) (*@∧@*) (*@β@*)s * (*@ν@*) (*@≤@*) a1 (*@∧@*)
      (*@∑@*) g, w g * (*@μ@*) g (*@≤@*) (*@ν@*) (*@∧@*) PD (*@≤@*) Wf (fun g => (*@β@*)s * (*@μ@*) g) (*@∧@*) PD (*@≤@*) (*@ε@*) := by
  refine (*@⟨@*)fun m => m 0, 1, 1 / 4, 1 / 4, fun _ => 1, 1, 1, fun _ => 1 / 8, 1 / 8, 1 / 10, ?_,
    (*@⟨@*)fun _ => (*@⟨@*)one_pos, le_rfl(*@⟩@*), rfl(*@⟩@*), one_pos, by norm_num, fun _ => by norm_num, by norm_num,
    by simp [Fin.sum_univ_one], by norm_num, by norm_num(*@⟩@*)
  intro m hm hrow
  simp only [Fin.sum_univ_one, one_mul] at hrow (*@⊢@*)
  exact (*@⟨@*)by linarith, hrow(*@⟩@*)

/-! ### Module: T3: Theorem thm:gamma_groups (conditional) -/
/-- Helper: more atoms allowed. -/
lemma IsElem.mono {G : (*@ℕ@*)} {cbar m : Fin G (*@→@*) (*@ℝ@*)} {N N' : (*@ℕ@*)} {S : Elem G} (h : IsElem cbar m N S)
    (hN : N (*@≤@*) N') : IsElem cbar m N' S :=
  fun g => (*@⟨@*)(h g).1, (h g).2.1, (h g).2.2.trans hN(*@⟩@*)

/-- Sanity lemma for the translation: the merged element $S_c(\mathbf m)$ belongs to $\mathcal G_N(\mathbf m)$
for `N (*@\leanincomment{≥}@*) 1` (paper: "The law of $S_c(\mathbf{m})$ is in $\mathcal{G}_1(\mathbf{m}) \subseteq
\mathcal{G}_N(\mathbf{m})$" and "Its law is in $\mathcal{G}(\mathbf{m})$"). -/
lemma merged_isElem {G : (*@ℕ@*)} (cbar m : Fin G (*@→@*) (*@ℝ@*)) (hcb : (*@∀@*) g, 0 (*@≤@*) cbar g) (hm : (*@∀@*) g, 0 (*@≤@*) m g)
    {c : (*@ℝ@*)} (hc : 0 (*@≤@*) c) {N : (*@ℕ@*)} (hN : 1 (*@≤@*) N) : IsElem cbar m N (merged cbar m c) := by
  intro g
  by_cases h : 0 < m g
  · simp only [merged, h, ite_true]
    rw [Finsupp.support_single_ne_zero _ h.ne']
    refine (*@⟨@*)?_, ?_, ?_(*@⟩@*)
    · intro p hp
      rw [Finset.mem_singleton] at hp
      subst hp
      simp only [Finsupp.single_eq_same]
      exact (*@⟨@*)h, le_min hc (hcb g), min_le_right _ _(*@⟩@*)
    · simp
    · simpa using hN
  · have h0 : m g = 0 := le_antisymm (not_lt.mp h) (hm g)
    simp [merged, h0]

/-- Core of step 3 and 4 of the proof of Theorem thm:gamma_groups: for `N (*@\leanincomment{≥}@*) 3`, a maximiser of the tail on
$\mathcal G_N(\mathbf m)$ with at least one term is the merged element $S_{s^\circ}(\mathbf m)$, with
$s^\circ \in (0,1]$ the maximiser of $\omega$ on $[0,1]$.  Uses the analytic facts `GroupFacts`. -/
lemma maximiser_eq_merged {G : (*@ℕ@*)} [NeZero G] {cbar m : Fin G (*@→@*) (*@ℝ@*)} {t : (*@ℝ@*)} {tail : Elem G (*@→@*) (*@ℝ@*)}
    {omega : Elem G (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)} (hc : IsCaps cbar) (F : GroupFacts cbar m t tail omega)
    {N : (*@ℕ@*)} (hN : 3 (*@≤@*) N) {S : Elem G} (hS : IsElem cbar m N S)
    (hmax : (*@∀@*) S', IsElem cbar m N S' (*@→@*) tail S' (*@≤@*) tail S) (hT : HasTerm S) :
    (*@∃@*) s (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, S = merged cbar m s := by
  have hcap : (*@∀@*) g, cbar g (*@∈@*) Set.Icc (0 : (*@ℝ@*)) 1 := fun g =>
    (*@⟨@*)hc.nonneg g, hc.first (*@▸@*) hc.anti.antitone (by rw [(*@←@*) (bot_eq_zero : ((*@⊥@*) : Fin G) = 0)]; exact bot_le)(*@⟩@*)
  -- "Let $s^\circ$ be the maximiser of $\omega$ on $[0, 1]$ (Lemma lem:gamma_omega_shape(c))."
  obtain (*@⟨@*)s0, hs0, -(*@⟩@*) := F.shape_c N S hS hT 1 one_pos
  -- "Then $s_g = \min(\bar c_g, s^\circ)$": every atom of group `g` is at `min (cbar g) s0`.
  have hgrp : (*@∀@*) g, (*@∀@*) p (*@∈@*) (S g).support, p = min (cbar g) s0 := by
    intro g p hp
    have hpI : p (*@∈@*) Set.Icc 0 (cbar g) := ((hS g).1 p hp).2
    -- (i): "$\omega$ takes one value $\omega_g$ at every atom of group $g$"
    have hi : (*@∀@*) q (*@∈@*) (S g).support, omega S q (*@≤@*) omega S p := fun q hq =>
      F.foc_move N hN S hS hmax hT g p hp q ((hS g).1 q hq).2 (Or.inl hq)
    -- step 3: at most one atom of positive scale, by Lemma lem:gamma_omega_shape(a)
    have hcard1 : ((S g).support.filter (fun q => 0 < q)).card (*@≤@*) 1 := by
      refine one_atom_of_multiplicity (cbar g) _ ?_ (zmult (omega S)) ?_ ?_ ?_
      · intro q hq
        rw [Finset.mem_filter] at hq
        exact (*@⟨@*)hq.2, ((hS g).1 q hq.1).2.2(*@⟩@*)
      · intro q hq hlt
        rw [Finset.mem_filter] at hq
        have hd := F.foc_scale N hN S hS hmax hT g q hq.1 (*@⟨@*)hq.2, hlt(*@⟩@*)
        simp [zmult, hd]
      · intro q _ _
        unfold zmult; split_ifs <;> omega
      · refine F.shape_a N S hS hT (omega S p) _ ?_
        intro q hq
        rw [Finset.mem_filter] at hq
        refine (*@⟨@*)hq.2, le_antisymm (hi q hq.1) ?_(*@⟩@*)
        exact F.foc_move N hN S hS hmax hT g q hq.1 p hpI (Or.inl hp)
    have hcard2 : (S g).support.card (*@≤@*) 2 := by
      have hsub : (S g).support (*@⊆@*) (S g).support.filter (fun q => 0 < q) (*@∪@*) {0} := by
        intro q hq
        rw [Finset.mem_union, Finset.mem_filter, Finset.mem_singleton]
        by_cases hq0 : 0 < q
        · exact Or.inl (*@⟨@*)hq, hq0(*@⟩@*)
        · exact Or.inr (le_antisymm (not_lt.mp hq0) ((hS g).1 q hq).2.1)
      calc (S g).support.card (*@≤@*) ((S g).support.filter (fun q => 0 < q) (*@∪@*) {0}).card :=
            Finset.card_le_card hsub
        _ (*@≤@*) ((S g).support.filter (fun q => 0 < q)).card + ({0} : Finset (*@ℝ@*)).card :=
            Finset.card_union_le _ _
        _ (*@≤@*) 2 := by simp; omega
    -- (iii): "a new atom can be opened in group $g$ at every $c \in [0, \bar c_g]$", since $N \ge 3$
    have hiii : (*@∀@*) c (*@∈@*) Set.Icc 0 (cbar g), omega S c (*@≤@*) omega S p := fun c hcI =>
      F.foc_move N hN S hS hmax hT g p hp c hcI (Or.inr (by omega))
    -- Step 4, with T1: the maximiser of `omega` on `[0, cbar g]` is `min (cbar g) s0`
    have hq := F.shape_b N S hS hT
    have hu := F.shape_c N S hS hT
    exact (argmax_under_cap (omega S) hq hu s0 hs0 (cbar g) (hcap g)).2 p hpI hiii
  -- "So group $g$ is the single atom $(m_g, s_g)$."
  have hS_eq : S = merged cbar m s0 := by
    funext g
    simp only [merged]
    have hsub : (S g).support (*@⊆@*) {min s0 (cbar g)} := fun p hp => by
      rw [Finset.mem_singleton, min_comm]; exact hgrp g p hp
    have hsum := (hS g).2.1
    by_cases hmg : 0 < m g
    · rw [if_pos hmg]
      have hsum' : (*@∑@*) p (*@∈@*) (S g).support, S g p = S g (min s0 (cbar g)) := by
        rw [Finset.sum_subset hsub (fun x _ hx => by simpa using hx), Finset.sum_singleton]
      have hx : S g (min s0 (cbar g)) = m g := hsum'.symm.trans hsum
      exact (Finsupp.support_subset_singleton.mp hsub).trans (by rw [hx])
    · rw [if_neg hmg]
      have h0 : (S g).support = (*@∅@*) := by
        rcases Finset.eq_empty_or_nonempty (S g).support with he | (*@⟨@*)q, hq(*@⟩@*)
        · exact he
        · exfalso
          have hqpos := ((hS g).1 q hq).1
          have := Finset.single_le_sum (f := fun p => S g p)
            (fun p hp => ((hS g).1 p hp).1.le) hq
          exact hmg (by linarith [(hS g).2.1])
      exact Finsupp.support_eq_empty.mp h0
  refine (*@⟨@*)s0, (*@⟨@*)?_, hs0.1.2(*@⟩@*), hS_eq(*@⟩@*)
  obtain (*@⟨@*)g, p, hp, hp0(*@⟩@*) := hT
  rw [hgrp g p hp] at hp0
  exact lt_of_lt_of_le hp0 (min_le_right _ _)

/-- T3. Theorem thm:gamma_groups (Worst case with several groups): "Let $0 < \sum_g m_g < t$, and $m_h > 0$ for
some $h$ with $\bar c_h > 0$. Then $W(\mathbf{m}; t) = \max_{c \in (0, 1]} T_{\mathbf{m}}(c)$."
Conditional on the analytic facts `GroupFacts` (steps 1 and 2 of the proof, Lemmas lem:gamma_rates and
lem:gamma_omega_shape); the combinatorial part (steps 3 and 4, T1 and T2) and the bookkeeping of suprema
are proved.  The maximum is stated as: the supremum equals the value at some `c (*@\leanincomment{∈}@*) (0,1]` and bounds all values. -/
theorem thm_gamma_groups {G : (*@ℕ@*)} [NeZero G] (cbar m : Fin G (*@→@*) (*@ℝ@*)) (t : (*@ℝ@*)) (tail : Elem G (*@→@*) (*@ℝ@*))
    (omega : Elem G (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)) (hc : IsCaps cbar) (hm : (*@∀@*) g, 0 (*@≤@*) m g) (_hpos : 0 < (*@∑@*) g, m g)
    (hlt : (*@∑@*) g, m g < t) (hh : (*@∃@*) h, 0 < m h (*@∧@*) 0 < cbar h) (F : GroupFacts cbar m t tail omega) :
    Wcls cbar m tail = sSup (Tm cbar m tail '' Set.Ioc 0 1) (*@∧@*)
      (*@∃@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, Wcls cbar m tail = Tm cbar m tail c (*@∧@*)
        (*@∀@*) c' (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, Tm cbar m tail c' (*@≤@*) Tm cbar m tail c := by
  -- Step 1: "$S^*$ has at least one term" and, by steps 2 to 4, $S^* = S_{s^\circ}(\mathbf m)$.
  have hform : (*@∀@*) N, 3 (*@≤@*) N (*@→@*) (*@∃@*) s (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, (*@∀@*) S', IsElem cbar m N S' (*@→@*)
      tail S' (*@≤@*) tail (merged cbar m s) := by
    intro N hN
    obtain (*@⟨@*)S, hS, hmax(*@⟩@*) := F.exists_max N hN
    have hT : HasTerm S := by
      by_contra hnT
      have h0 := F.tail_const hlt N S hS hnT
      have h1 := hmax _ (merged_isElem cbar m hc.nonneg hm zero_le_one (by omega : 1 (*@≤@*) N))
      have h2 := F.tail_merged_pos hlt hh
      linarith
    obtain (*@⟨@*)s, hs, rfl(*@⟩@*) := maximiser_eq_merged hc F hN hS hmax hT
    exact (*@⟨@*)s, hs, hmax(*@⟩@*)
  obtain (*@⟨@*)s3, hs3, hmax3(*@⟩@*) := hform 3 le_rfl
  have hmem : (*@∀@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, IsElem cbar m 3 (merged cbar m c) := fun c hc' =>
    merged_isElem cbar m hc.nonneg hm hc'.1.le (by omega)
  -- "the supremum over $c$ is attained"
  have hupper : (*@∀@*) c' (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, Tm cbar m tail c' (*@≤@*) Tm cbar m tail s3 := fun c' hc' =>
    hmax3 _ (hmem c' hc')
  have hWle : Wcls cbar m tail (*@≤@*) Tm cbar m tail s3 := by
    refine csSup_le (*@⟨@*)_, (*@⟨@*)merged cbar m 1, (*@⟨@*)3, hmem 1 (*@⟨@*)one_pos, le_rfl(*@⟩⟩@*), rfl(*@⟩⟩@*) ?_
    rintro _ (*@⟨@*)S, (*@⟨@*)N, hSN(*@⟩@*), rfl(*@⟩@*)
    obtain (*@⟨@*)s, hs, hmaxN(*@⟩@*) := hform (max N 3) (le_max_right _ _)
    exact (hmaxN S (hSN.mono (le_max_left _ _))).trans (hupper s hs)
  have hWge : Tm cbar m tail s3 (*@≤@*) Wcls cbar m tail :=
    le_csSup (*@⟨@*)1, by rintro _ (*@⟨@*)S, (*@⟨@*)N, hSN(*@⟩@*), rfl(*@⟩@*); exact F.tail_le_one N S hSN(*@⟩@*)
      (*@⟨@*)merged cbar m s3, (*@⟨@*)3, hmem s3 hs3(*@⟩@*), rfl(*@⟩@*)
  have hWeq : Wcls cbar m tail = Tm cbar m tail s3 := le_antisymm hWle hWge
  refine (*@⟨@*)?_, s3, hs3, hWeq, hupper(*@⟩@*)
  rw [hWeq]
  have hgr : IsGreatest (Tm cbar m tail '' Set.Ioc 0 1) (Tm cbar m tail s3) :=
    (*@⟨⟨@*)s3, hs3, rfl(*@⟩@*), by rintro _ (*@⟨@*)c', hc', rfl(*@⟩@*); exact hupper c' hc'(*@⟩@*)
  exact hgr.csSup_eq.symm

/-! ### Module: non-vacuity witness for T3 -/
/-! ### Non-vacuity witness for Theorem thm:gamma_groups (`witness_thm_gamma_groups`)

A concrete model of `GroupFacts`: `G = 2`, caps `(1, 1/2)`, means `(1/8, 1/8)`, `t = 1`; the tail is the linear
functional `S (*@\leanincomment{↦}@*) (*@\leanincomment{∑}@*) mass · (*@\leanincomment{φ}@*)(scale)` with `(*@\leanincomment{φ}@*)(c) = 81/256 - (c - 9/16)^2` (so `(*@\leanincomment{φ}@*)(0) = 0`, `(*@\leanincomment{φ}@*) > 0` on `(0,1]`,
vertex at `9/16`), and `(*@\leanincomment{ω}@*)_S = (*@\leanincomment{φ}@*)` for every `S`.  The hypotheses of `GroupFacts` are proved for this model,
so they are consistent and the conclusion of `thm_gamma_groups` is a statement about a non-empty situation. -/

/-- The profile `(*@\leanincomment{φ}@*)(c) = c (9/8 - c)`, written with its vertex. -/
noncomputable def wphi (c : (*@ℝ@*)) : (*@ℝ@*) := 81 / 256 - (c - 9 / 16) ^ 2

/-- Caps `(1, 1/2)`. -/
noncomputable def wcb : Fin 2 (*@→@*) (*@ℝ@*) := ![1, 1 / 2]

/-- Means `(1/8, 1/8)`. -/
noncomputable def wm : Fin 2 (*@→@*) (*@ℝ@*) := fun _ => 1 / 8

/-- The model tail: a linear functional of the atoms. -/
noncomputable def wtail (S : Elem 2) : (*@ℝ@*) := (*@∑@*) g, (*@∑@*) p (*@∈@*) (S g).support, S g p * wphi p

/-- The model first-order rate. -/
noncomputable def womega (_ : Elem 2) (c : (*@ℝ@*)) : (*@ℝ@*) := wphi c

lemma wcb_caps : IsCaps wcb := by
  refine (*@⟨@*)?_, by simp [wcb], fun g => by fin_cases g <;> simp [wcb](*@⟩@*)
  intro a b hab
  fin_cases a <;> fin_cases b <;> simp [wcb] at hab (*@⊢@*) <;> norm_num

lemma wphi_le {cb p : (*@ℝ@*)} (hp : p (*@∈@*) Set.Icc 0 cb) : wphi p (*@≤@*) wphi (min cb (9 / 16)) := by
  unfold wphi
  rcases le_total cb (9 / 16) with h | h
  · rw [min_eq_left h]
    nlinarith [mul_nonneg (sub_nonneg.2 hp.2) (by linarith [hp.1, hp.2] : 0 (*@≤@*) (9 / 16 - p) + (9 / 16 - cb))]
  · rw [min_eq_right h]; nlinarith [sq_nonneg (p - 9 / 16)]

lemma wphi_eq {cb p : (*@ℝ@*)} (hp : p (*@∈@*) Set.Icc 0 cb) (h : wphi p = wphi (min cb (9 / 16))) :
    p = min cb (9 / 16) := by
  unfold wphi at h
  rcases le_total cb (9 / 16) with hc | hc
  · rw [min_eq_left hc] at h (*@⊢@*)
    by_contra h'
    have hlt : p < cb := lt_of_le_of_ne hp.2 h'
    nlinarith [mul_pos (sub_pos.2 hlt) (by linarith : 0 < (9 / 16 - p) + (9 / 16 - cb))]
  · rw [min_eq_right hc] at h (*@⊢@*)
    have h0 : (p - 9 / 16) ^ 2 = 0 := by linarith
    have := pow_eq_zero_iff (two_ne_zero) |>.mp h0
    linarith

lemma wtail_le {N : (*@ℕ@*)} {S : Elem 2} (hS : IsElem wcb wm N S) :
    wtail S (*@≤@*) (*@∑@*) g, wm g * wphi (min (wcb g) (9 / 16)) := by
  unfold wtail
  refine Finset.sum_le_sum fun g _ => ?_
  calc (*@∑@*) p (*@∈@*) (S g).support, S g p * wphi p
      (*@≤@*) (*@∑@*) p (*@∈@*) (S g).support, S g p * wphi (min (wcb g) (9 / 16)) :=
        Finset.sum_le_sum fun p hp =>
          mul_le_mul_of_nonneg_left (wphi_le ((hS g).1 p hp).2) ((hS g).1 p hp).1.le
    _ = wm g * wphi (min (wcb g) (9 / 16)) := by rw [(*@←@*) Finset.sum_mul, (hS g).2.1]

lemma wtail_merged (c : (*@ℝ@*)) :
    wtail (merged wcb wm c) = (*@∑@*) g, wm g * wphi (min c (wcb g)) := by
  unfold wtail
  refine Finset.sum_congr rfl fun g _ => ?_
  have hpos : 0 < wm g := by simp [wm]
  simp only [merged, hpos, ite_true]
  rw [Finsupp.support_single_ne_zero _ hpos.ne']
  simp

lemma wtail_vertex :
    wtail (merged wcb wm (9 / 16)) = (*@∑@*) g, wm g * wphi (min (wcb g) (9 / 16)) := by
  rw [wtail_merged]
  exact Finset.sum_congr rfl fun g _ => by rw [min_comm]

lemma wm_nonneg : (*@∀@*) g, 0 (*@≤@*) wm g := fun g => by simp [wm]

lemma wmax_atoms {N : (*@ℕ@*)} (hN : 1 (*@≤@*) N) {S : Elem 2} (hS : IsElem wcb wm N S)
    (hmax : (*@∀@*) S', IsElem wcb wm N S' (*@→@*) wtail S' (*@≤@*) wtail S) :
    (*@∀@*) g, (*@∀@*) p (*@∈@*) (S g).support, p = min (wcb g) (9 / 16) := by
  have h1 := hmax _ (merged_isElem wcb wm wcb_caps.nonneg wm_nonneg (c := 9 / 16) (by norm_num) hN)
  have h2 := wtail_le hS
  rw [wtail_vertex] at h1
  have heq : wtail S = (*@∑@*) g, wm g * wphi (min (wcb g) (9 / 16)) := le_antisymm h2 h1
  have hD : (*@∀@*) g, 0 (*@≤@*) (*@∑@*) p (*@∈@*) (S g).support, S g p * (wphi (min (wcb g) (9 / 16)) - wphi p) :=
    fun g => Finset.sum_nonneg fun p hp => mul_nonneg ((hS g).1 p hp).1.le
      (sub_nonneg.2 (wphi_le ((hS g).1 p hp).2))
  have hform : (*@∀@*) g, (*@∑@*) p (*@∈@*) (S g).support, S g p * (wphi (min (wcb g) (9 / 16)) - wphi p)
      = wm g * wphi (min (wcb g) (9 / 16)) - (*@∑@*) p (*@∈@*) (S g).support, S g p * wphi p := by
    intro g
    have e : (*@∑@*) p (*@∈@*) (S g).support, S g p * (wphi (min (wcb g) (9 / 16)) - wphi p)
        = (*@∑@*) p (*@∈@*) (S g).support, S g p * wphi (min (wcb g) (9 / 16))
          - (*@∑@*) p (*@∈@*) (S g).support, S g p * wphi p := by
      rw [(*@←@*) Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun p _ => by ring
    rw [e, (*@←@*) Finset.sum_mul, (hS g).2.1]
  have hDsum : (*@∑@*) g, (*@∑@*) p (*@∈@*) (S g).support, S g p * (wphi (min (wcb g) (9 / 16)) - wphi p) = 0 := by
    simp only [hform, Finset.sum_sub_distrib]
    unfold wtail at heq
    linarith
  intro g p hp
  have hDg := (Finset.sum_eq_zero_iff_of_nonneg (fun g _ => hD g)).mp hDsum g (Finset.mem_univ g)
  have hterm := (Finset.sum_eq_zero_iff_of_nonneg (fun p hp => mul_nonneg ((hS g).1 p hp).1.le
      (sub_nonneg.2 (wphi_le ((hS g).1 p hp).2)))).mp hDg p hp
  have hpos := ((hS g).1 p hp).1
  have : wphi (min (wcb g) (9 / 16)) - wphi p = 0 := by
    rcases mul_eq_zero.mp hterm with h | h
    · linarith
    · exact h
  exact wphi_eq ((hS g).1 p hp).2 (by linarith)

lemma wphi_quasi : QuasiconcaveOn (*@ℝ@*) (Set.Ici 0) wphi := by
  intro r
  refine convex_iff_ordConnected.mpr (*@⟨@*)fun x hx z hz y hy => (*@⟨@*)hx.1.trans hy.1, ?_(*@⟩⟩@*)
  obtain (*@⟨@*)hx1, hx2(*@⟩@*) := hx
  obtain (*@⟨@*)hz1, hz2(*@⟩@*) := hz
  simp only [wphi] at hx2 hz2 (*@⊢@*)
  rcases le_total y (9 / 16) with h | h
  · nlinarith [mul_nonneg (sub_nonneg.2 hy.1) (by linarith [hy.1] : 0 (*@≤@*) (9 / 16 - x) + (9 / 16 - y))]
  · nlinarith [mul_nonneg (sub_nonneg.2 hy.2) (by linarith [hy.2] : 0 (*@≤@*) (z - 9 / 16) + (y - 9 / 16))]

lemma wphi_unique (c0 : (*@ℝ@*)) (hc0 : 0 < c0) :
    (*@∃@*)! s, s (*@∈@*) Set.Icc 0 c0 (*@∧@*) (*@∀@*) c (*@∈@*) Set.Icc 0 c0, wphi c (*@≤@*) wphi s := by
  have hmem : min c0 (9 / 16) (*@∈@*) Set.Icc 0 c0 := (*@⟨@*)le_min hc0.le (by norm_num), min_le_left _ _(*@⟩@*)
  refine (*@⟨@*)min c0 (9 / 16), (*@⟨@*)hmem, fun c hc => wphi_le hc(*@⟩@*), ?_(*@⟩@*)
  rintro s (*@⟨@*)hs, hsm(*@⟩@*)
  exact wphi_eq hs (le_antisymm (wphi_le hs) (hsm _ hmem))

lemma wphi_deriv (p : (*@ℝ@*)) : HasDerivAt wphi (-(2 * (p - 9 / 16))) p := by
  have := (((hasDerivAt_id p).sub_const (9 / 16)).pow 2).const_sub (81 / 256)
  unfold wphi
  exact this.congr_deriv (by simp only [id]; norm_num)

lemma wphi_shape_a (P : Finset (*@ℝ@*)) (v : (*@ℝ@*)) (hP : (*@∀@*) p (*@∈@*) P, wphi p = v) :
    (*@∑@*) p (*@∈@*) P, zmult wphi p (*@≤@*) 2 := by
  by_cases hd : (*@∃@*) p (*@∈@*) P, HasDerivAt wphi 0 p
  · obtain (*@⟨@*)p, hp, hpd(*@⟩@*) := hd
    have hp0 : p = 9 / 16 := by
      have := (wphi_deriv p).unique hpd
      linarith
    have hv : v = 81 / 256 := by rw [(*@←@*) hP p hp, hp0]; unfold wphi; norm_num
    have hsub : P (*@⊆@*) {9 / 16} := by
      intro q hq
      rw [Finset.mem_singleton]
      have := hP q hq
      unfold wphi at this
      rw [hv] at this
      have h0 : (q - 9 / 16) ^ 2 = 0 := by linarith
      have := pow_eq_zero_iff (two_ne_zero) |>.mp h0
      linarith
    calc (*@∑@*) p (*@∈@*) P, zmult wphi p (*@≤@*) (*@∑@*) p (*@∈@*) ({9 / 16} : Finset (*@ℝ@*)), zmult wphi p :=
          Finset.sum_le_sum_of_subset hsub
      _ = 2 := by
          rw [Finset.sum_singleton]
          have : HasDerivAt wphi 0 (9 / 16) := by simpa using wphi_deriv (9 / 16)
          simp [zmult, this]
  · push Not at hd
    have h1 : (*@∀@*) p (*@∈@*) P, zmult wphi p = 1 := fun p hp => by simp [zmult, hd p hp]
    rw [Finset.sum_congr rfl h1]
    simp only [Finset.sum_const, smul_eq_mul, mul_one]
    by_contra hcon
    obtain (*@⟨@*)a, ha, b, hb, c, hc, hab, hac, hbc(*@⟩@*) := Finset.two_lt_card.mp (not_le.mp hcon)
    have key : (*@∀@*) x (*@∈@*) P, (*@∀@*) y (*@∈@*) P, x (*@≠@*) y (*@→@*) x + y = 9 / 8 := by
      intro x hx y hy hxy
      have e := (hP x hx).trans (hP y hy).symm
      unfold wphi at e
      have : (x - y) * (x + y - 9 / 8) = 0 := by nlinarith
      rcases mul_eq_zero.mp this with h | h
      · exact absurd (sub_eq_zero.mp h) hxy
      · linarith
    have e1 := key a ha b hb hab
    have e2 := key a ha c hc hac
    exact hbc (by linarith)

lemma wvertex_ne : (0 : (*@ℝ@*)) < (*@∑@*) g, wm g * wphi (min (1 : (*@ℝ@*)) (wcb g)) := by
  simp only [Fin.sum_univ_two, wm, wcb, wphi]
  norm_num

/-- The hypotheses `GroupFacts` hold in the model. -/
theorem wfacts : GroupFacts wcb wm 1 wtail womega where
  tail_le_one N S hS := by
    refine (wtail_le hS).trans ?_
    calc (*@∑@*) g, wm g * wphi (min (wcb g) (9 / 16)) (*@≤@*) (*@∑@*) g, wm g * 1 :=
          Finset.sum_le_sum fun g _ => mul_le_mul_of_nonneg_left
            (by unfold wphi; nlinarith [sq_nonneg (min (wcb g) (9 / 16) - 9 / 16)]) (wm_nonneg g)
      _ (*@≤@*) 1 := by simp [Fin.sum_univ_two, wm]; norm_num
  exists_max N hN :=
    (*@⟨@*)merged wcb wm (9 / 16),
      merged_isElem wcb wm wcb_caps.nonneg wm_nonneg (by norm_num) (by omega),
      fun S' hS' => (wtail_le hS').trans (wtail_vertex.symm.le)(*@⟩@*)
  foc_move N hN S hS hmax _ g p hp c hc _ := by
    have := wmax_atoms (by omega) hS hmax g p hp
    simp only [womega]
    rw [this]; exact wphi_le hc
  foc_scale N hN S hS hmax _ g p hp hp' := by
    have := wmax_atoms (by omega) hS hmax g p hp
    have hp9 : p = 9 / 16 := by
      rcases le_total (wcb g) (9 / 16) with h | h
      · rw [min_eq_left h] at this; linarith [hp'.2]
      · rw [min_eq_right h] at this; exact this
    have hd : HasDerivAt wphi 0 p := by simpa [hp9] using wphi_deriv p
    exact hd
  shape_a N S _ _ v P hP := by
    refine wphi_shape_a P v fun p hp => ?_
    exact (hP p hp).2
  shape_b N S _ _ := wphi_quasi
  shape_c N S _ _ c0 hc0 := wphi_unique c0 hc0
  tail_const _ N S hS hnT := by
    unfold wtail
    refine Finset.sum_eq_zero fun g _ => Finset.sum_eq_zero fun p hp => ?_
    have hp0 : p = 0 := by
      have h1 := ((hS g).1 p hp).2.1
      have h2 : ¬ 0 < p := fun h => hnT (*@⟨@*)g, p, hp, h(*@⟩@*)
      linarith [not_lt.mp h2]
    have hw : wphi 0 = 0 := by norm_num [wphi]
    rw [hp0, hw, mul_zero]
  tail_merged_pos _ _ := by
    rw [wtail_merged]; exact wvertex_ne

/-- Non-vacuity of Theorem thm:gamma_groups: a concrete `G = 2` instance (caps `(1, 1/2)`, means
`(1/8, 1/8)`, `t = 1`) satisfies every hypothesis of `thm_gamma_groups`, including `GroupFacts`. -/
theorem witness_thm_gamma_groups :
    (*@∃@*) (cbar m : Fin 2 (*@→@*) (*@ℝ@*)) (t : (*@ℝ@*)) (tail : Elem 2 (*@→@*) (*@ℝ@*)) (omega : Elem 2 (*@→@*) (*@ℝ@*) (*@→@*) (*@ℝ@*)),
      IsCaps cbar (*@∧@*) ((*@∀@*) g, 0 (*@≤@*) m g) (*@∧@*) 0 < (*@∑@*) g, m g (*@∧@*) (*@∑@*) g, m g < t (*@∧@*) ((*@∃@*) h, 0 < m h (*@∧@*) 0 < cbar h) (*@∧@*)
      GroupFacts cbar m t tail omega := by
  refine (*@⟨@*)wcb, wm, 1, wtail, womega, wcb_caps, wm_nonneg, ?_, ?_, (*@⟨@*)0, ?_, ?_(*@⟩@*), wfacts(*@⟩@*)
  · simp [Fin.sum_univ_two, wm]
  · simp [Fin.sum_univ_two, wm]; norm_num
  · simp [wm]
  · simp [wcb]

/-- The conclusion of Theorem thm:gamma_groups in the witness model. -/
theorem witness_thm_gamma_groups_concl :
    Wcls wcb wm wtail = sSup (Tm wcb wm wtail '' Set.Ioc 0 1) (*@∧@*)
      (*@∃@*) c (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, Wcls wcb wm wtail = Tm wcb wm wtail c (*@∧@*)
        (*@∀@*) c' (*@∈@*) Set.Ioc (0 : (*@ℝ@*)) 1, Tm wcb wm wtail c' (*@≤@*) Tm wcb wm wtail c :=
  thm_gamma_groups wcb wm 1 wtail womega wcb_caps wm_nonneg
    (by simp [Fin.sum_univ_two, wm]) (by simp [Fin.sum_univ_two, wm]; norm_num)
    (*@⟨@*)0, by simp [wm], by simp [wcb](*@⟩@*) wfacts

/-! ## Part 2: Findings
No result is refuted and no step of a proof fails in Lean.  Two findings concern the paper's text only: the
domain of omega (scoping.tex) and the sign of omega^g(c*_g) for g != 1 (hypothesis `0 < omg cstar` of
`prop_weights_lower_b`).  See the report. -/

/-! ## Part 3: Corrected results
`prop_weights_lower_b` is the corrected result for the sign finding (with the assumption added); `shape_b`
of `GroupFacts` already uses the corrected domain `[0, infinity)` of omega. -/

/-! ## Part 4: Shorter proofs
None.  No shorter path than the paper's proofs was found (see shorter_proofs.md). -/

end GammaGroups
