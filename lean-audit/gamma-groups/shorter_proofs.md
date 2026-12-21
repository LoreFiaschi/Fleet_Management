# Shorter proofs: Gamma cap with several rate groups

Verdict: no shorter proof found, for every proof in scope. Part 4 of `PaperFormalization.lean` is empty.

The paper gives a proof for five items of the scope. Each line compares the paper's proof with the Lean proof.

| Item (Lean name) | Paper's proof | Verdict |
|---|---|---|
| Step 3 and step 4 of Theorem thm:gamma_groups (`one_atom_of_multiplicity`, `argmax_under_cap`, `maximiser_eq_merged`, `thm_gamma_groups`) | steps 1 to 4 and the closing chain | no shorter path. Every step of the paper is used by the Lean proof. The multiplicity count (step 3) is needed only to leave room for a new atom (`card < N`); no direct argument gives condition (iii) without it. |
| Proposition prop:gamma_weights_lower (a) (`prop_weights_lower_a`) | one paragraph | no shorter path. |
| Proposition prop:gamma_weights_lower (b) (`prop_weights_lower_b`, `tangent_nonpos`) | one paragraph | no shorter path. The assumption $h \ne g$ is not used by the Lean proof (the proof holds for $h = g$ as well). This is a remark, not a shortening: the statement keeps $h \ne g$. |
| Proposition prop:gamma_weights_test (`prop_weights_test`) | only if / if | no shorter path. Every step is used. |
| Proposition prop:gamma_weights_build (a), (b), (c) (`prop_weights_build_a`, `_b`, `_c`) | three short chains | no shorter path. In (c) the assumptions $k \in \{1,\dots,G-1\}$ and $v \in (0,1]$ are not used by the Lean proof: they only fix which rows the paper means. |
| Proposition prop:gamma_groups_safe (`prop_groups_safe`) | two lines | no shorter path. The sign of the weights is not used. |

Other facts found while proving (no change of the text is needed):

- Theorem thm:gamma_groups: the hypothesis $0 < \sum_g m_g$ follows from $m_h > 0$ and $m \ge 0$. The Lean proof does not use it (`_hpos`).
- Proposition prop:gamma_weights_lower (b): the paper divides by $\omega^g(c^*_g)$ and states $\omega^1 > 0$ only for $g = 1$. For $g \neq 1$ the sign is needed (hypothesis `hωc`). It follows from the integral formula of Lemma lem:gamma_rates when $S^g$ has positive probability on every interval $(t-y, t]$, but this is an analytic fact that Lean did not settle (open item 5 of the report).
