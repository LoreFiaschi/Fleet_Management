Status: done (21 Dec 2026). Read in full: BVW1984; PW2006 chapters 4, 7, 9, 11, 12 (front matter too); Almgren2012; Gustavsson2014; ATW2009. Read in part: Bienkowski2014 (Sections 1-3, 6); Peschiera2021 Section 5.3 (rest in `reading_fleet_methods.md`). Not reached: Atamtürk-Küçükyavuz 2005, Eppen-Martin 1987 (INFORMS, HTTP 403); their key statements carried by PW2006. Answers to Q1-Q5 at the end. Downloads copied on 21 Dec 2026 to the git-ignored `literature/`: one PDF per paper, named by authors and year; the chapters of PW2006 in `literature/PochetWolsey2006/chNN.pdf` (NN = chapter number).

# Reading records: lot-sizing inequalities for the renewal rows of a cell

Topic: the literature behind the candidate inequality of a cell (window rows on wear and renewals), and the strongest known alternatives. Acronyms: ULS = uncapacitated lot sizing; LP = linear programming (relaxation); JRP = joint replenishment problem; MIP = mixed-integer program.

## Project records checked (21 Dec 2026)

- `records/reading_fleet_methods.md`, `reading_fleet_applications.md`, `reading_symmetry.md`, `gurobi13_reading.md`, `papers_2026-12-21.md`, `symmetry_options.md`, `scoping_bib.bib`, `spec/references.bib`, `scoping.tex`, `reports/*.tex`: grep for "lot siz", "Wolsey", "Pochet", "Barany", "Atamt", "Eppen", "opportunistic", "Patriksson", "joint replenish", "Wagner", "Whitin". Only hit: "opportunistic" in the entry CrespoDelCastillo2024 (maintenance only at fixed stoppages). No lot-sizing work is read or cited in the project.

## Works read

(one entry per work, appended before the next work is opened)

### BVW1984: Barany, Van Roy, Wolsey 1984

- **Reference.** I. Barany, T. J. Van Roy, L. A. Wolsey. Uncapacitated lot-sizing: the convex hull of solutions. *Mathematical Programming Study* 22 (1984) 32-43. DOI 10.1007/BFb0121006 (Springer, ETH licence, 21 Dec 2026; 409,828 B; scratchpad copy only).
- **Evidence basis.** Read in full: pp. 32-43 (text layer; pp. 33-35 rendered, because the text layer garbles the formulas).
- **Problem** (p. 32). Economic lot sizing (Wagner-Whitin): periods i = 1..n, production x_i, stock s_i, setup y_i ∈ {0,1} with y_i = 1 if x_i > 0, flow balance x_i + s_{i−1} = d_i + s_i, s_0 = s_n = 0, demand d_i > 0. No capacity, no stock bound.
- **Notation** (p. 33). d_{il} = Σ_{t=i}^{l} d_t. After elimination of s: Σ_{i=1}^{t} x_i ≥ d_{1t} for all t, Σ_{i=1}^{n} x_i = d_{1n}.
- **(S, l) inequality** (p. 33, eq. (2)). For l ∈ N and S ⊆ L = {1..l}: Σ_{i∈S} x_i + Σ_{i∈L∖S} d_{il} y_i ≥ d_{1l}. Valid; "under mild assumptions defines a facet" (p. 33). The validity and facet proof are in the companion paper [1] (CORE DP 8312, 1983; not read).
- **Theorem 1** (p. 34). The (S, l) inequalities plus x ≥ 0, 1 ≥ y ≥ 0, y_1 = 1, Σ x_i = d_{1n} describe the convex hull of X* (the special-structure solutions; X* contains an optimum for every objective, p. 33).
- **Theorem 2** (p. 34). Facets of conv X*: the (S, l) inequalities with l < n and l ∈ S ⊆ L; −x_i + d_{in} y_i ≥ 0 (eq. (3)); x_i ≥ 0; y_i ≤ 1 (i = 2..n). Every facet is one of them.
- **Extended formulation (R)** (p. 35). q_{il} = production in period i for the demand of period l: Σ_{i≤l} q_{il} = d_l; x_i = Σ_{l≥i} q_{il}; d_l y_i − q_{il} ≥ 0 (i ≤ l). **Theorem 3** (p. 35): for all c and f, the LP relaxation of (R) has an optimal solution with (x, y) ∈ X* (essentially Krarup and Bilde 1977, for the plant location form (PL), p. 34; also via a totally balanced matrix, Kolen 1981). **Proposition 4** (p. 35): conv X* is the projection of the LP feasible set of (R) on (x, y).
- **Plant location form (PL)** (p. 34): x_{il} = fraction of demand l produced in i; y_i − x_{il} ≥ 0. Its LP has vertices with fractional y; the added constraints x_{il} − x_{i,l+1} ≥ 0 (i ≤ l < n) make every vertex integral (p. 36; Theorem 6, p. 37, for a rooted tree).
- **Separation.** "A simple separation algorithm for conv X* is presented" in the companion paper [1], with computations on multi-item capacitated lot sizing (p. 33). Not read.
- **Our mapping** (our reasoning, not the paper's). The paper's form is in production x, not in the initial stock. Its window form with an initial stock and S = ∅ (s_{k−1} ≥ d_{kl} − Σ_{v=k}^{l} d_{vl} y_v) is not printed here; see the entry for Pochet and Wolsey 2006.

### PW2006: Pochet and Wolsey 2006, the book (one entry per chapter read)

- **Reference.** Y. Pochet, L. A. Wolsey. *Production Planning by Mixed Integer Programming*. Springer Series in Operations Research and Financial Engineering, Springer, New York, 2006. ISBN 978-0-387-29959-4. DOI 10.1007/0-387-33477-7. Chapters downloaded one by one from Springer (ETH licence, 21 Dec 2026). The chapter DOI suffix _k holds chapter k − 1 (for example _8 is chapter 7).
- **Front matter** (pp. i-xxiii): preface and contents read in full. Relevant chapters: 3 (3.4.3 "A priori reformulation"), 4 (classification, a priori reformulation against cutting planes), 7 (ULS), 9 (capacities), 11 (11.1 sales or variable demand; 11.7 upper bounds on stocks), 12 (12.2-12.3 production modes; 12.5 family setups).

#### PW2006 chapter 4: Classification and reformulation (pp. 115-153)

- **Evidence basis.** Read in full, pp. 115-153 (text layer; tables read from the text layer, whose columns are partly scrambled; the numbers quoted below are those whose column is unambiguous).
- **Tight bounds against big-M** (p. 118, Observation 4.1). In the bike example (8 periods), x_t ≤ (Σ_{k≥t} d_k) y_t gives LP 712,189 and 29 nodes; the big-M row x_t ≤ M y_t with M = 10,000 gives LP 703,500 and 51 nodes (optimum 736,000).
- **Multi-commodity extended formulation** (pp. 119-121, (4.6)-(4.11), Theorem 4.1). Tight for LS-U; O(n²) × O(n²). With 32 periods it has "over a thousand variables and a thousand constraints", which "may be too large" if applied to every item (p. 121). Proposed by Rardin and Choe (Notes, p. 153).
- **Cutting planes on the toy example** (p. 125, Table 4.3): (l, S) separation needs 6 passes and 21 cuts to solve the instance without branching.
- **Decomposition bound** (pp. 126-128). For a multi-item model with item sets Y^i and linking sets Z_t: LR ≤ LB^item ≤ LB^{item,time} ≤ W, where LB^item replaces each Y^i by conv(Y^i) (p. 128). It can be obtained by an a priori compact reformulation or by branch-and-cut (p. 127).
- **WW-C formulation** (pp. 131-132, (4.27)): s_{k−1} + Σ_{u=k}^{t} C_u y_u ≥ d_{kt} for 1 ≤ k ≤ t ≤ n (capacity C_u per setup).
- **Remark 1** (p. 132): "Whether the Wagner-Whitin cost condition is satisfied or not, the WW relaxation consisting of the constraints (4.27) is valid for problem LS, and often provides a very good approximation to the convex hull of solutions for problem LS."
- **Remarks 2-3** (pp. 132-133). Multi-item budget or storage constraints destroy the stock-minimal property, so items are better classified LS. If the linking constraints involve only setup or start-up variables (class PM, Section 12.1), the stock-minimal property is preserved, and items with WW costs can be classified WW.
- **Classification fields** (pp. 129-139). PROB ∈ {LS, WW, DLSI, DLS}; CAP ∈ {C, CC, U}; VAR ⊆ {B, SC, ST, LB, SL, SS}. SL = sales: extra demand up to u_t sold at price c_t, (4.52)-(4.56), p. 139. PROB-C (varying capacity) is NP-hard (Observation 4.2, p. 134).
- **Reformulation tables** (pp. 141-143, Tables 4.4-4.6). LS-U: SP O(n) × O(n²), FL and MC O(n²) × O(n²), (l, S) separation O(n log n); WW-U: O(n²) × O(n) (Section 7.5), separation O(n). No complete results for varying capacity (p. 140). No table for the variants other than B and SC; only "a few results" (p. 140).
- **Reformulation procedure** (pp. 143-145, Rules 1-3). Allowed moves: CC → U and LS → WW to reduce size; WW → LS when linking constraints destroy the stock-minimal structure (p. 144).
- **MPS example: a priori against cuts** (pp. 145-151; 12 items, 15 periods, Xpress-MP 15.30, 600 s runs, Notes p. 153).
  - Basic formulation without solver cuts: LP 2,893, gap 47.92 % (Table 4.7, p. 147).
  - Basic formulation with the Xpress-MP cuts: LP 2,893, root bound after cuts 5,481 (239 cuts), best bound 5,614, best solution 5,746, gap 2.30 % (Table 4.7, p. 147). Added 21 Dec 2026 after a check of the rendered page: the solver's own cuts already close most of the root gap in this example.
  - WW-U a priori rows (4.65), s_{t−1} ≥ Σ_{j=t}^{l} ND_j (1 − Σ_{u=t}^{j} y_u): 1,845 rows, LP 5,395, root bound after Xpress-MP cuts 5,496 (18 cuts), best bound 5,652, best solution 5,732, gap 1.40 % (Table 4.7, p. 147).
  - LS-U extended formulations, same LP 5,395: FL 0.49 %, SP 1.01 %, MC 1.13 % (Table 4.8, p. 149). "The LS-U reformulations tend to lead to (slightly) better lower bounds than the WW-U reformulation" (p. 149). The FL formulation proves optimality in 1,195 s and 386,700 nodes (p. 149).
  - (l, S) cuts at the root only (cut-and-branch): 14 passes, 933 cuts in about 20 s, 458 kept; root bound 5,395, the same as the extended formulations; gap 1.01 % (Table 4.9, p. 150). The bound after 600 s is not better than with the extended formulations, possibly "because we do not generate additional violated (l, S) inequalities in the branch-and-bound tree" (p. 151).
- **Relax-and-fix needs a good formulation** (p. 152). On the basic formulation, relax-and-fix found no feasible solution; with WW-U or WW-CC it did (Table 4.10).

#### PW2006 chapter 6: MIP algorithms and decomposition approaches (pp. 185-206), read in part

- **Evidence basis.** Read in part on 22 Dec 2026 (main session): p. 187 (Section 6.1) and pp. 195-201 (Sections 6.2 to 6.3.2), text layer; the Notes, p. 205.
- **Convex hull** (p. 187): "For IPs and rational MIPs, conv(X) is a polyhedron."
- **Decomposition** (pp. 195-196): X = Y ∩ Z; improved formulations conv(Y) ∩ P_Z, conv(Y) ∩ P̃_Z; for Y = Y^1 × ... × Y^m, conv(Y) = conv(Y^1) × ... × conv(Y^m).
- **Lagrangian relaxation and column generation** (pp. 198-201). Linking rows Dx ≥ d; L(λ) = min{(c − λD)x + λd : x ∈ Y} ≤ w for every λ ≥ 0 (p. 199), w = min{cx : x ∈ conv(Y) ∩ P_Z}. Column generation: master over convex combinations of proposals x^1..x^{t−1} with a convexity row; pricing min{(c − λ^t D)x − π_0^t : x ∈ Y}; stops when the reduced cost is ≥ 0, then w = L(λ^t) (p. 200). The subgradient method gives in general only a lower bound on w (pp. 200-201). Both need branch-and-bound around them; the convexity variables are not good objects for branching (p. 201).
- **Theorem 6.5** (p. 201): w = max_{λ ≥ 0} L(λ) = min{cx : x ∈ conv(Y) ∩ P_Z}. "So the outcome of both these algorithms is to convexify the set Y while leaving the formulation of Z unchanged."
- **Lagrangian decomposition** (Section 6.3.3, p. 201; read 22 Dec 2026): when OPT(Y, c) and OPT(Z, c) are both tractable, reformulate as min α c y + (1 − α) c z, y − z = 0, y ∈ Y, z ∈ Z (0 ≤ α ≤ 1), and dualize y − z = 0; by Theorem 6.5 the bound is w = min{cx : x ∈ conv(Y) ∩ conv(Z)}.
- **Notes** (p. 205): Lagrangian relaxation first applied by Held and Karp; "a fundamental paper" for integer programming is Geoffrion [73] (not read).
- **Our use** (our reasoning): Y = the product of the vehicle sets X_i, Z = the coverage rows (equalities, so λ is free); w = z_DW of the note `results/notes/gap_blending_2026-12-22.tex` (git-ignored).

#### PW2006 chapter 7: Single-item uncapacitated lot-sizing (pp. 207-234)

- **Evidence basis.** Read in full, pp. 207-234 (text layer; pp. 218, 219, 221, 225 rendered).
- **Model LS-U** (p. 208, (7.1)-(7.6)). Stock s_t, production x_t, setup y_t ∈ {0,1}; s_{t−1} + x_t = d_t + s_t (7.2); x_t ≤ M y_t (7.3); s_0, s_n fixed (7.6), taken as 0 (Observation 7.1, p. 209: fixed initial stock and stock lower bounds are removed by modified demands).
- **Basic inequality** (p. 218, (7.9)): x_t ≤ d_t y_t + s_t, equivalently s_{t−1} ≥ d_t (1 − y_t).
- **(l, S) inequality** (p. 218, Proposition 7.4, (7.10)): for L = {1..l}, S ⊆ L: Σ_{j∈S} x_j ≤ Σ_{j∈S} d_{jl} y_j + s_l, with d_{jl} = Σ_{u=j}^{l} d_u (notation p. 211).
- **Convex hull** (p. 218, Theorem 7.5): with s_0 = s_n = 0, (7.2)-(7.4) plus all (l, S) inequalities describe conv(X^{LS-U}). Proof pp. 228-230.
- **Window forms** (pp. 218-219). With k = min S: (7.12) s_{k−1} + Σ_{j∈{k..l}∖S} x_j + Σ_{j∈S} d_{jl} y_j ≥ d_{kl}; equivalently (7.13) s_{k−1} + Σ_{j∈{k..l}∖S} x_j ≥ Σ_{j=k}^{l} d_j (1 − Σ_{t∈S, t≤j} y_t).
- **(l, S, WW) inequality** (p. 225, (7.30) and Observation 7.12): s_{k−1} ≥ Σ_{j=k}^{l} d_j (1 − y_k − ... − y_j), 1 ≤ k ≤ l ≤ n; equivalently s_{k−1} + Σ_{j=k}^{l} d_{jl} y_j ≥ d_{kl}. It is the (7.12) form with S = {k..l}. This is the form quoted in the brief.
- **Wagner-Whitin (WW) costs** (p. 224, Definition 7.1): p_t + h_t ≥ p_{t+1} for all t; in the form min Σ h_t s_t + Σ q_t y_t, it means h_t ≥ 0. **Theorem 7.10** (p. 225): with WW costs, the n(n+1)/2 inequalities (7.30) plus s ≥ 0, y ∈ [0,1]^n give conv(X^{WW-U}); every optimal extreme point of the LP solves WW-U. The formulation is "useless when the costs are not Wagner-Whitin", because the objective can be unbounded if some h_t < 0 (p. 225). Source: Pochet and Wolsey [140] (Notes, p. 233).
- **Why they hold** (p. 224, Observation 7.11): with WW costs it is optimal to produce as late as possible; s_{k−1} holds d_j (j ≥ k) only if no setup occurs in [k, j].
- **Facility location extended formulation** (p. 221, (7.14)-(7.19)): w_{ut} = amount produced in u for the demand of t; Σ_{u≤t} w_{ut} = d_t (7.15); w_{ut} ≤ d_t y_u (7.16); x_u linked to w (7.17; as printed "x_u = Σ_t d_t w_{ut}", which treats w as a fraction). O(n²) rows and variables (p. 222). **Theorem 7.6** (p. 221): its LP has an optimal solution with y integer. **Theorem 7.7** (p. 222): its projection on (x, y) is conv(X^{LS-U}). First proposed by Krarup and Bilde (Notes, p. 233).
- **Shortest path extended formulation** (pp. 222-223, (7.21)-(7.27)): φ_{ut} = 1 if the regeneration interval [u, t] is used; flow conservation (7.22)-(7.24); Σ_{l≥t, d_{tl}>0} φ_{tl} ≤ y_t (7.25); x_t = Σ_{l≥t} d_{tl} φ_{tl} (7.26). O(n) rows apart from bounds. **Theorems 7.8, 7.9** (p. 223-224): LP integral in y; projection equals conv(X^{LS-U}). Due to Eppen and Martin [61] (Notes, p. 233); their proof converts a dynamic programming recursion into an extended formulation (p. 234).
- **A priori against cuts** (p. 219). There are exponentially many (l, S) inequalities, so "it is impossible to add all of them to the formulation a priori. The alternative is either to choose a small subset to be added a priori (which inequalities?), or to generate them as cutting planes". Separation of (l, S) in O(n log n) (pp. 219-220). For (l, S, WW): "there appears to be little need for a separation algorithm", but for large problems "we may wish to add them as cuts" (p. 226); separation in O(n) (p. 226). Table 7.1 (p. 226): sizes SP O(n) × O(n²), FL O(n²) × O(n²), WW O(n²) × O(n).
- **Short windows** (p. 232, Exercise 7.4): "It is effective computationally to add violated inequalities with l − k as small as possible" (the (k, l, S) form).
- **Partial formulations** (pp. 226-228, Section 7.6): an approximate shortest path formulation X^k_SP with O(nk) variables and O(n) rows (Van Vyve and Wolsey [181]). **Proposition 7.12** (p. 228): it is equivalent to adding all (t, l, S) inequalities with l ≤ t + k. Every facet of conv(X^{LS-U}) is a (t, l, S) inequality, printed as Σ_{j∈[1,t−1]∪S} x_j + Σ_{j∈[t,l]∖S} d_{jl} y_j ≥ d_{tl} with S ⊆ [t+1, l] (p. 228, checked on the rendered page). Our reading: the right side should be d_{1l} for this x-form (with s_{t−1} in place of Σ_{j<t} x_j it is d_{tl}, as in (7.12)); the printed right side is likely a typo.

#### PW2006 chapter 9: Lot-sizing with capacities (pp. 273-302)

- **Evidence basis.** Read in full, pp. 273-302 (text layer; the inequalities are read from the text layer and cross-checked with the worked examples on pp. 293-300).
- **Model LS-C** (p. 273): as LS-U, with x_t ≤ C_t y_t. Preprocessing d_t ≤ C_t without loss of generality (p. 273).
- **Complexity** (p. 274, Proposition 9.1): DLS-C, DLSI-C, WW-C and LS-C (varying capacities) are NP-hard (reduction from the 0-1 knapsack problem). Constant capacity problems are polynomial (p. 274; Table 9.1, p. 290).
- **WW-CC** (constant capacity C, WW costs; p. 281, (9.5)): s_{k−1} + C Σ_{u=k}^{t} y_u ≥ d_{kt}. Convex hull: intersection of n mixing sets (Theorem 9.8, p. 283); facets (9.11)-(9.12) are mixing inequalities with fractional parts f_i^k of d_{ki}/C (Corollary 9.1, pp. 283-284); separation O(n² log n) (Corollary 9.2, p. 284); tight extended formulation O(n²) × O(n²) (Corollary 9.3, p. 284). Source: Pochet and Wolsey [140] (Notes, p. 302).
- **LS-CC** (pp. 284-290): optimisation O(n³) (Van Hoesel and Wagelmans); a tight extended formulation O(n³) × O(n³) (9.15)-(9.25), pp. 288-289; mixing-type valid inequalities (Proposition 9.10, pp. 287-288) that do not give the convex hull, and no combinatorial separation is known for them (p. 288).
- **Closest printed form of our row** (Section 9.7.2, pp. 292-293). Aggregating the balance rows over k..l gives s_{k−1} + Σ_{j=k}^{l} x_j = d_{kl} + s_l (9.27). "Relaxation 1: a continuous 0-1 knapsack set" (p. 293): X̃_1 = {s_{k−1} ≥ 0, y ∈ {0,1}: s_{k−1} + Σ_{j=k}^{l} min[C_j, d_{jl}] y_j ≥ d_{kl}}. Valid inequalities for it (mixed integer rounding, MIR) are in Section 8.8. Example 9.10 (pp. 293-294): MIR on X̃_1 cuts a fractional point.
- **Relaxation 2** (p. 293, (9.30)-(9.32)): single-node flow set Σ x_j ≥ d_{kl}, x_j ≤ min[C_j, d_{jl}] y_j; flow cover inequalities lift to LS-C (Proposition 9.13, p. 293).
- **WW-C inequalities** (Section 9.7.1, pp. 290-292): s_{t−1} + C̄_t Σ_{u=t}^{l} y_u ≥ σ_{tl} (Observation 9.5), with σ_{tl} computable in polynomial time for nondecreasing capacities (Proposition 9.12); then mixing inequalities.
- **Submodular and lifted inequalities for LS-C** (Section 9.7.3, pp. 294-298; Atamtürk and Muñoz [15]) and **lifted (l, S) inequalities for DLSI-C** (Section 9.7.4, pp. 298-300, Theorem 9.16, facet-defining; Loparic et al. [106]). The DLSI-C starting formulation is s_0 + Σ_{j=1}^{t} min[C_j, d_{jt}] y_j ≥ d_{1t} (p. 298).

#### PW2006 chapter 11: Single-item variants (pp. 335-365)

- **Evidence basis.** Read in full, pp. 335-365 (text layer). Chapter 10 (backlogging, start-ups) was opened by mistake and read only pp. 303-320; nothing from it is used.
- **Sales or variable demand SL** (Section 11.1, pp. 336-339). Balance s_{t−1} + x_t = d_t + v_t + s_t, sales v_t ≤ u_t are decisions with price (p. 336). With L = {1..l}, R, S ⊆ L and modified demands d^R (the demand when v_t = u_t for t ∈ L∖R and v_t free for t ∈ R; definition p. 337): the **(l, S, R) inequality** Σ_{j∈L∖S} x_j + Σ_{j∈S} d^R_{jl} y_j ≥ Σ_{j∈R} v_j + d_{1l} (11.5), valid (Proposition 11.1, p. 337). d^R_{jl} is "the maximum of the demands ... and sales ... that can be satisfied from production in j" (p. 337). **Theorem 11.2** (p. 337): with them, conv(X^{LS-U-SL}) is described. No fast combinatorial separation is known in general (p. 338); with nonnegative demands it reduces to a maximum flow (Notes, p. 363, Loparic et al. [107]). A facility location extended formulation is tight for nonnegative demands (Theorem 11.4, p. 338).
- **Piecewise concave production costs CP** (Section 11.5, pp. 344-345). K production types per period, x_t^k ≤ C_t y_t^k, Σ_k y_t^k ≤ 1 (11.14)-(11.17). **Proposition 11.6** (p. 345): the generalized (l, S) inequalities Σ_k Σ_{j∈S_k} x_j^k + Σ_k Σ_{j∈L∖S_k} d_{jl} y_j^k ≥ d_{1l} are valid for LS-U-CP and give its convex hull (Aghezzaf and Wolsey [5], Notes p. 364).
- **Upper bounds on stocks SUB** (Section 11.7, pp. 351-353). s_t ≤ S_t, S_n = 0. LS-U-SUB is equivalent to lot sizing with indistinguishable production time windows and is solved by the dynamic program (11.40)-(11.41) in O(n²) (p. 351; Wolsey [195]); Love [111] gave O(n³) (Notes, p. 364). Valid inequalities: Σ_{u=k}^{t} y_u ≥ 1 when S_{k−1} < d_{kt} (p. 352); **VUB (11.49)** x_t ≤ (d_t + S_t) y_t; **Proposition 11.9** (p. 352): s_{k−1} + Σ_{u∈S} x_u ≤ S_{k−1} + Σ_{u∈S} [d_{ku} + S_u − S_{k−1}] y_u (11.50) and s_{k−1} + Σ_{u∈S} x_u ≤ S_{k−1} + Σ_{u∈S} min[d_{ku} + S_u − S_{k−1}, d_{kl} − S_{k−1}, d_{ul}] y_u + s_l (11.51), due to Atamtürk and Küçükyavuz [14] (Notes, p. 364). **Proposition 11.10** (p. 353): conv(X^{WW-CC-SUB}) = conv(X^{WW-CC}) plus the Chvátal-Gomory cuts Σ_{u=k}^{t} y_u ≥ ⌈(d_{kt} − S_{k−1})/C⌉ (Pochet and Wolsey [140]). LS-CC-SUB: polynomial by regeneration intervals with s ∈ {0, S̄}, and a tight extended formulation exists (Exercise 11.8, p. 362).
- **Safety stocks SS** (Section 11.8, pp. 353-355): mixing-set relaxations "appear to provide very good dual bounds" for LS-CC-SS (p. 354).
- **No variant with demand driven by another binary decision** (an assignment) is treated in chapter 11; the closest is SL, where the extra demand v_t is a continuous decision with a price (pp. 336-339).

#### PW2006 chapter 12: Multi-item single-level problems (pp. 369-393)

- **Evidence basis.** Read in full, pp. 369-393 (text layer).
- **Structure** (pp. 369-370). Feasible set Z^MI = ∩_i X_i^{LS-C} ∩ Y^L; the linking set Y^L splits into production mode constraints Y^PM (on setups and start-ups) and production quantity constraints Y^PQ (on amounts).
- **PC-FAM** (p. 373): family setup Y_t with Σ_i a^i x_t^i ≤ L_t Y_t.
- **Linking only through setups is benign** (p. 376): "in practice the reformulation of PROB-CAP-VAR/M1 obtained by intersecting an exact or approximate formulation for conv(X^i) for each item i with Y^{M1}_t = {y_t : Σ_i y^i_t ≤ 1} for all periods t is typically very strong. A partial explanation is that the latter constraints do not destroy the structure of the optimal solutions" of the single items. Theorems 12.1-12.2 (pp. 375-376): tight formulations for DLS-CC/M1 and DLS-CC-B/M1 (network matrices).
- **Production quantity constraints** (Section 12.4, pp. 383-386): already the single-period set is NP-hard; flow cover (12.21)-(12.22) and reverse flow cover (12.23) inequalities, the latter combined with (l, S) slacks of each item (Propositions 12.9-12.11).
- **Family setups** (Section 12.5, pp. 386-387). Model LS-C, PC-FAM: s^i_{t−1} + x^i_t = d^i_t + s^i_t; Σ_i x^i_t ≤ L_t Y_t; x^i_t ≤ C^i_t y^i_t; costs h^i_t s^i_t + q^i_t y^i_t + Q_t Y_t. Variant LS-U, PC-FAM: no item setups, constant L. Relaxation: aggregated products S^i_t = Σ_{j≥i} s^j_t, D^i_t = Σ_{j≥i} d^j_t, and (S^i, Y) ∈ conv(X^{WW-CC}) for all i (12.24), s^i_t = S^i_t − S^{i+1}_t (12.25). **Theorem 12.12** (p. 387): this polyhedron is integral; with WW costs (h^i_t ≥ 0) and ordered storage costs (H^i_t = h^i_t − h^{i−1}_t ≥ 0) its LP solves WW-U, PC-FAM. Source: Anily, Tzur and Wolsey [10] (Notes, p. 393).
- **Joint replenishment problem (JRP)** (Notes, p. 392). JRP = family setup with unrestricted item capacities and unrestricted family budget, with both family and item setup costs. NP-hard (Arkin et al. [11]). Federgrün and Tzur [64]: partitioning heuristic (a relax-and-fix variant) with ε-optimal solutions, plus branch-and-bound. Levi et al. [105]: a primal-dual 2-approximation. No LP-gap figures are given in the chapter.

### Almgren2012: the opportunistic replacement problem

- **Reference.** T. Almgren, N. Andréasson, M. Patriksson, A.-B. Strömberg, A. Wojciechowski, M. Önnheim. The opportunistic replacement problem: theoretical analyses and numerical tests. *Mathematical Methods of Operations Research* 76 (2012) 289-319. DOI 10.1007/s00186-012-0400-y (Springer, ETH licence, 21 Dec 2026; 556,477 B; scratchpad copy only).
- **Evidence basis.** Read in full, pp. 289-319 (text layer; the tables of pp. 310-315 are partly scrambled in the text layer; only Table 1 is quoted).
- **Model (1)** (p. 293). Components i ∈ N, times t ∈ T = {1..T}; maximum replacement interval T_i (life limit); z_t = 1 if a maintenance occasion at t (fixed cost d_t, "independent of the number of components replaced"); x_{it} = 1 if component i is replaced at t (cost c_{it}). Rows: (1b) Σ_{t=ℓ+1}^{ℓ+T_i} x_{it} ≥ 1 for ℓ = 0..T − T_i (one replacement in every window of length T_i); (1c) x_{it} ≤ z_t; (1d)-(1g) bounds and integrality. (1c) replaces the weaker Σ_i x_{it} ≤ N z_t of Dickman et al. 1991 (p. 294).
- **Complexity** (p. 295, Theorem 1): set covering reduces to it, so it is NP-hard. The case with costs constant in time is open (p. 295).
- **Fixed occasions** (pp. 296-299). For fixed z, the x-polyhedron is integral (Proposition 1, consecutive-ones matrix); a dual greedy algorithm solves it (Algorithm 1, Proposition 2); for costs nonincreasing in time, replace at the latest allowed occasion (Algorithm 2, Proposition 4). Suggested use: Benders decomposition with z in the master (pp. 296, 314).
- **Elimination constraints** (p. 298, (9), Proposition 3): z_t ≤ Σ_i x_{i,t−T_i} (an occasion only when some component reaches its limit); valid for some optimum when costs are nonincreasing in time; they remove multiple optima, compared to symmetry-breaking rows (p. 298).
- **Polyhedral results** (pp. 299-305). conv S is full-dimensional if T_i ≥ 2 (Proposition 5). Every row (1b)-(1e) defines a facet (Propositions 6-9). These rows do not describe conv S (p. 302). **New facets** (pp. 302-303, (13)-(14), Proposition 10): a {0, ½}-Chvátal-Gomory (zero-half) cut combining the windows (1b) of two components p, q (T_p ≥ T_q + 1) and the links (1c) at two times: Σ_{t∈T^p} x_{pt} + Σ_{t∈T^q} x_{qt} + Σ_{t∈T^z} z_t ≥ 2. The rows (9) define facets of the modified polytope (Proposition 11, p. 304).
- **Computation** (pp. 305-315; Gurobi 4.5.0, Python). Facets (14) separated in a branch-and-cut callback: added if violated by at least 0.3, separation every 100 nodes, at most 10 cuts per node (p. 309). Table 1 (p. 310, read on the rendered page), test instance T (N = 4, T = 100, d = 10): only the four settings with the facets (14) prove optimality within 2 h: F 2,960.51 s, GF 2,457.38 s, FE 4,933.52 s, GFE 5,554.59 s; no cuts, E, G and GE stop at 7,200 s. For the case-study instances LPT and HPT the elimination rows E alone are fastest (18.88 s and 0.33 s). Random instances with time-dependent costs: facets reduce nodes; "Facets (F) seem to be more efficient than gurobi cuts (G)" (p. 312). Time-independent costs: facets help little, probably because many optima exist (p. 312).
- **LP-gap closure**: not reported. The paper reports CPU time, nodes and simplex iterations only.
- **Case study** (pp. 305-309): aircraft engine modules (Volvo Aero RM12): 34 % (LPT) and 9 % (HPT) lower cost than replacing each component at its limit (pp. 307-308).
- **Bearing on our model** (our reading). Model (1) is our structure with deterministic, usage-free wear: the depot day is z_t, the renewal is x_{it} ≤ z_t, and (1b) is a covering row on renewals in every window of length T_i. Our window row with fixed demand reduces to such a covering row when the window demand exceeds the capacity (cap); the paper has no partial repair, no state variable and no usage decision.

### Gustavsson2014: preventive maintenance scheduling with interval costs

- **Reference.** E. Gustavsson, M. Patriksson, A.-B. Strömberg, A. Wojciechowski, M. Önnheim. Preventive maintenance scheduling of multi-component systems with interval costs. *Computers & Industrial Engineering* 76 (2014) 390-400. DOI 10.1016/j.cie.2014.02.009. Copy read: the publisher's PDF in the University of Gothenburg repository, https://gup.ub.gu.se/file/194165 (685,283 B, 11 pages, journal layout; found through the Chalmers record https://research.chalmers.se/en/publication/194793); scratchpad copy only.
- **Evidence basis.** Read in full, pp. 390-400 (text layer; two-column text partly interleaved; Tables 1-4 read from the text layer).
- **Problem PMSPIC** (p. 392, Definition 1). Components N, times T; a maintenance occasion at t costs d_t (shared); an interval [s, t] between two consecutive PMs of component i costs c^i_{st} (any function of the interval). All components get PM at 0 and T + 1.
- **Special cases** (p. 392). The dynamic joint replenishment problem (DJRP) is a special case, with c^i_{st} = ordering cost of item i at s plus the holding cost of the demand of [s, t−1]; so PMSPIC is NP-hard (Arkin, Joneja, Roundy 1989). The opportunistic replacement problem of Almgren2012 is a special case (an interval longer than T_i gets a prohibitive cost). "The maximum replacement interval T_i corresponds to a maximum inventory capacity for the DJRP; hence, capacitated versions of the DJRP are special cases" (p. 392).
- **0-1 model (1)** (p. 392). x^i_{st} = 1 if component i gets PM at s and t and not in between; z_t = 1 if an occasion at t. (1b) Σ_{s<t} x^i_{st} ≤ z_t; (1c) flow conservation Σ_{s<t} x^i_{st} = Σ_{r>t} x^i_{tr}; (1d) Σ_t x^i_{0t} = 1. It is a fixed-charge multi-commodity network design model, one commodity per component, with the fixed charge on nodes (p. 393). For |N| = 1 it is Fulkerson's 1966 replacement model (p. 393).
- **Origin** (p. 393). Model (1) is Joneja's (1990) model of the DJRP; Joneja solved only its continuous relaxation, "to obtain a lower bound for the evaluation of the heuristics". Narayanan and Robinson (2006) strengthened the model of Boctor et al. (2004) "to a model equivalent to (1)", used for heuristics and lower bounds (p. 393).
- **Properties** (p. 393). Proposition 1: for fixed binary z, the x-polyhedron is integral (one network flow per component). Proposition 2: each row (1b) defines a facet of the convex hull. No statement that (1) gives the convex hull, and no LP bound or gap is reported.
- **Periodicity** (pp. 393-394, (4a)-(4c)): rows that force periodic replacements or periodic occasions; with (4b)-(4c) the problem becomes polynomial (p. 394).
- **Computation** (CPLEX 12.1, AMPL; p. 392). Rail grinding, 5 sections, T = 100 (Table 1, p. 395): model (1) up to 10 % cheaper than the age policy (p. 395). Aircraft LPT, 10 components, T = 100 (Table 2, p. 397): 225.22 s for model (1) at c = 0.0586 (optimum found after 60 s; proving optimality is "quite time consuming"), 2.19 s with periodicity rows; under 10 s in the expected-cost case (p. 398). Wind farm with two setup tiers (turbine visit z^m_t ≤ farm visit y_t, model (10), p. 399): 6 % cheaper than the constant-interval policy (Table 4).
- **Bearing on our model** (our reading). The interval variables x^i_{st} are the shortest-path (Eppen-Martin) variables of each component, with the shared occasion z_t as the joint setup. In our model, the cost and feasibility of an interval depend on the missions served inside it (the wear is a decision), and a repair is a partial renewal; so an interval cost c^i_{st} is not a constant. The paper states the limit of separate interval costs when unexpected events are frequent (p. 399).

### ATW2009: Anily, Tzur, Wolsey 2009, multi-item lot sizing with joint setup costs

- **Reference.** S. Anily, M. Tzur, L. A. Wolsey. Multi-item lot-sizing with joint set-up costs. *Mathematical Programming, Series A* 119 (2009) 79-94. DOI 10.1007/s10107-007-0202-9 (Springer, ETH licence, 21 Dec 2026; 204,065 B; scratchpad copy only). Earlier version: CORE Discussion Paper 2005/70 (not read).
- **Evidence basis.** Read in full, pp. 79-94 (text layer; Table 1, p. 91, read on the rendered page; Table 2, p. 92, from the text layer, whose rows are unambiguous).
- **Problem FAM** (p. 82, (1)-(5)). Items i = 1..m, a joint setup y_t ∈ Z_+ (number of batches, at most v_t), batch capacity C: Σ_i x^i_t ≤ C y_t (3). No individual item setups. It is the PC-FAM class of PW2006 chapter 12.
- **Surrogate items** (pp. 82-83). Order items by storage cost; S^i = Σ_{j≤i} s^j, D^i = Σ_{j≤i} d^j; dropping (9) and aggregating gives X^FAM: S^i_{t−1} + C Σ_{u=t}^{l} y_u ≥ D^i_{tl} (18), one WW-CC set per surrogate item, all sharing y.
- **Theorem 2** (p. 84): the relaxation over X^FAM solves FAM if and only if H ≥ 0 (nonspeculative and dominance storage costs). **Theorem 3** (p. 85): a compact extended formulation Q^FAM with O(mT²) rows and variables gives conv(X^FAM) (TU matrix). **Corollary 5** (p. 87): conv(X^FAM) = ∩_i conv(X^{WW-CC}(S^i, y)), separation O(mT² log T).
- **Corollary 6** (pp. 87-88), uncapacitated case FAM-U: the LP with rows S^i_{t−1} + Σ_{u=t}^{l} D^i_{ul} y_u ≥ D^i_{tl} (27), y_t ≤ 1, solves FAM-U. These are the (l, S, WW) rows of each surrogate item, written on the joint setup y.
- **Computation** (Section 4, pp. 90-92; Xpress-MP 16.01, 300 s; 30 items, 50 periods). "Extended formulations can be used directly with a standard mixed integer programming solver, and do not require the development of special separation routine or branch-and-cut software" (p. 90). Table 1 (p. 91), instances meeting the cost conditions, LP/IP in %:
  | C | original O | uncapacitated U (27) | constant capacity CC |
  |---|---|---|---|
  | 50 | 97.6 | 97.8 | 100 |
  | 120 | 81.5 | 95.8 | 100 |
  | 250 | 49.3 | 100.0 | 100 |
  Sizes: O 1,550 rows × 3,050 columns; U 39,697 × 3,050; CC 42,800 × 42,800 (Table 1).
- **When the cost conditions fail** (Section 4.2, p. 92, Table 2). Every subset of items is a potential surrogate; the authors use the m single items and m nested surrogates, and approximate formulations limited to windows l − t ≤ TK (TK = 10 to 30), after Van Vyve and Wolsey. LP/IP rises from 98.0 to 99.4 % (C = 50), 85.2 to 99.2 % (C = 120), 54.3 to 99.6 % (C = 250, uncapacitated rows "because it has no additional variables").
- **Remarks** (pp. 92-93). Cuts in the original space are an alternative (separation per surrogate item). The JRP, "involving both joint and individual item fixed costs", is "a more complicated problem whose formulation might also benefit from the results of this paper" (p. 93).

### Bienkowski2014: integrality gap of the natural LP of the JRP

- **Reference.** M. Bienkowski, J. Byrka, M. Chrobak, Ł. Jeż, J. Sgall. Better approximation bounds for the joint replenishment problem. arXiv:1307.2531v1 [cs.DS], 9 Jul 2013 (later at SODA 2014; journal status not checked). https://arxiv.org/abs/1307.2531 (474,734 B; scratchpad copy only).
- **Evidence basis.** Read in part: Sections 1-3 and 6 (pp. 1-8 and the final comments). Sections 4-5 and the appendix (online lower bounds) not read.
- **Natural LP** (p. 4, (1)-(4)). x_a = joint shipment at time a, x_{ρ,a} = shipment to retailer ρ at a, y_{σ,t} = order σ served at t: x_a ≥ x_{ρ,a} (1); x_{ρ,a} ≥ y_{σ,a} (2); Σ_{t≥a} y_{σ,t} ≥ 1 (3). It is the facility-location form with a joint setup (our reading).
- **Integrality gap.** The gap of this LP is at least 1.245, even with deadlines (p. 2, citing [3], Bienkowski et al., ICALP 2013, not read; carried by this paper). Theorem 3 (p. 8): a 1.791-approximation that rounds the optimal fractional solution, "a (R, R, R)-approximation (of the fractional optimal solution)", R ≈ 1.790713 (p. 8); so the worst-case ratio IP/LP is at most 1.791. Earlier: 2 (Levi, Roundy, Shmoys), then 1.8 (Levi et al.) (p. 2). The problem is strongly NP-hard and APX-hard (p. 2).
- **Meaning for us** (our reading). These are worst-case ratios over all instances, not measured gaps: on the worst instances the LP bound of the facility-location JRP formulation can be at least 19.7 % below the optimum (1 − 1/1.245) and never more than 44.2 % below (1 − 1/1.791).

### Peschiera2021, Section 5.3 only (usage-dependent maintenance limits)

- **Reference and record.** Peschiera et al. 2021, *OR Spectrum* 43:635-664, DOI 10.1007/s00291-020-00591-z; full entry in `records/reading_fleet_methods.md` (read in full there). File `literature/fleet_methods/Peschiera2021_ORSpectrum.pdf`.
- **Evidence basis here.** Section 5.3 "Deterministic bounds and valid cuts" re-opened, pp. 646-647 (text layer), because the record does not describe the cuts.
- **Cuts** (p. 646-647, (21)-(22)). From the initial remaining flight time and calendar time of each aircraft, the authors compute the minimum and maximum number of checks that can have started by each period; cuts (21) bound the number of finished checks per aircraft type and period, and (22) the total per period, using the maintenance capacity. They are counting bounds from initial states and fixed limits; no cut uses the mission-dependent flight hours as coefficients.

## Not reached

- **Atamtürk, Küçükyavuz 2005.** Lot sizing with inventory bounds and fixed costs: polyhedral study and computation. *Operations Research* 53(4):711-730. DOI 10.1287/opre.1050.0223. INFORMS answered HTTP 403 to https://pubsonline.informs.org/doi/pdf/10.1287/opre.1050.0223 (21 Dec 2026); the Optimization Online entry https://optimization-online.org/?p=9382 has no file link (page source checked); no other open copy found (two searches). Worthwhile because, per its abstract (reconnaissance only), it gives facet-defining inequalities that use the inventory bounds explicitly, exact separation, and computations on LP strength. **Carriage:** PW2006, Section 11.7, p. 352, states two of its inequality families, (11.50)-(11.51), and attributes them to it (Notes, p. 364); facet and separation claims are not carried.
- **Eppen, Martin 1987.** Solving multi-item capacitated lot-sizing problems using variable redefinition. *Operations Research* 35(6):832-848. DOI 10.1287/opre.35.6.832. INFORMS answered HTTP 403 (21 Dec 2026). **Carriage:** PW2006 chapter 7 states the shortest path formulation (7.21)-(7.27) and its tightness for LS-U (Theorems 7.8-7.9, pp. 223-224) and attributes both the formulation and the first proof to it (Notes, pp. 233-234). What the paper reports for multi-item capacitated instances is not carried.
- **Joneja 1990** (*Operations Research* 38(4):711-723), **Federgrün and Tzur 1994**, **Boctor, Laporte, Renaud 2004** and **Narayanan, Robinson 2006** (*International Journal of Production Research* 44(2):383-397): not attempted (INFORMS refuses; Taylor & Francis answered with bot checks in earlier sessions, `records/reading_fleet_methods.md`). Known here only through Gustavsson2014, p. 393, and Bienkowski2014, p. 2.
- **Atamtürk, Muñoz 2002/2004** (A study of the lot-sizing polytope): a copy was fetched by mistake (eScholarship, https://escholarship.org/uc/item/9gx170tx, 23 pages); only its title page was seen; not used.
- **Van den Heuvel et al. 2012** (Integrated market selection and production planning, *Mathematical Programming* 134(2):395-424, DOI 10.1007/s10107-011-0441-7): found while searching for Q4, not opened; per its abstract (reconnaissance only) it treats complexity and algorithms, not valid inequalities.

## Answers

Notation of the brief: cell state μ_u, cap, inc_u(x), δ̂_v, renewals r_u (replacement) and m_u (repair), window W = k..e. Lot-sizing notation: stock s, setup y, production x, demand d, d_{jl} = Σ_{u=j}^{l} d_u.

### Q1. Is the row a known family?

**Verdict.** Yes for fixed demand: it is a known family, the window form of the (l, S) inequalities with S equal to the whole window, with each setup coefficient cut at the setup's capacity. The version with variable demand bounded by δ̂ was not found in any source read; the closest is the (l, S, R) family for sales (Q4).

**Exact statements in the sources.**

| Form | Statement | Location |
|---|---|---|
| (S, l), production form | Σ_{i∈S} x_i + Σ_{i∈L∖S} d_{il} y_i ≥ d_{1l} | BVW1984, p. 33, eq. (2) |
| (k, l, S), stock form | s_{k−1} + Σ_{j∈{k..l}∖S} x_j + Σ_{j∈S} d_{jl} y_j ≥ d_{kl} | PW2006, p. 218, (7.12) |
| (l, S, WW), S = whole window | s_{k−1} ≥ Σ_{j=k}^{l} d_j (1 − y_k − ... − y_j) ⇔ s_{k−1} + Σ_{j=k}^{l} d_{jl} y_j ≥ d_{kl} | PW2006, p. 225, (7.30), Observation 7.12 |
| one day | s_{t−1} ≥ d_t (1 − y_t) | PW2006, p. 218, (7.9) |
| capacitated window, setup capacity C_j | s_{k−1} + Σ_{j=k}^{l} min[C_j, d_{jl}] y_j ≥ d_{kl} ("Relaxation 1: a continuous 0-1 knapsack set") | PW2006, p. 293, Section 9.7.2 |
| capacity from a stock bound S_t | x_t ≤ (d_t + S_t) y_t | PW2006, p. 352, (11.49) |
| several setup types k (repair, replacement) | Σ_k Σ_{j∈S_k} x^k_j + Σ_k Σ_{j∈L∖S_k} d_{jl} y^k_j ≥ d_{1l} | PW2006, p. 345, Proposition 11.6 |

**Mapping** (our reading, following the brief).

| Our model | Lot sizing |
|---|---|
| remaining life L_u = cap − μ_u | stock s_u |
| wear inc_u(x) | demand d_u (here a decision, bounded by δ̂_u; off_u on a depot day) |
| r_u, m_u | setups of two production types (PW2006, Section 11.5) |
| μ_u ≥ s_new after a replacement, μ_u ≤ cap | stock upper bound s_u ≤ cap − s_new (SUB, PW2006, Section 11.7) |
| life restored by a replacement ≤ off_u + B; by a repair ≤ off_u + (1 − a)B | production capacity C_u (PW2006 (11.49): d_t + S_t) |
| big-M rows | x_t ≤ M y_t (PW2006, (7.3)) |
| γ^r_u = min(off_u + Σ_{v∈W,v>u} δ̂_v, off_u + B) | min[d_{ul}, C_u] with d replaced by its bound |
| window row | s_{k−1} + Σ_{u=k}^{l} (min[C^r_u, d̂_{ul}] y^r_u + min[C^m_u, d̂_{ul}] y^m_u) ≥ Σ_{u=k}^{l} d_u(x) |
| W = {k}: μ_{k−1} + Σ_j δ_{jk} x_{ijk} ≤ cap | (7.9) on a mission day, where no renewal is possible |

**Validity with variable demand** (our reasoning, not from a source). Take the first renewal t in W. No renewal before t gives L_{k−1} ≥ Σ_{u=k}^{t−1} inc_u. Each renewal j restores at most C_j and serves at most the remaining window wear Σ_{v=j}^{e} inc_v ≤ d̂_{je}. So the proof of PW2006, Proposition 7.4 (p. 218), with the capacity argument of p. 293, goes through with d̂ in the coefficients and the true inc on the other side. The one-sided dynamics (free disposal of life) do not break it.

**Strength.**
- With fixed demand and no capacity, the (l, S) family gives the convex hull of ULS (BVW1984, Theorem 1, p. 34; PW2006, Theorem 7.5, p. 218). The subset with S = whole window, (l, S, WW), suffices only under Wagner-Whitin costs (PW2006, Theorem 7.10, p. 225). It is valid for LS whatever the costs, and "often provides a very good approximation" (PW2006, Remark 1, p. 132).
- With capacities (our case: one renewal restores at most cap), the capacitated window rows are relaxation rows, not facets. Known stronger rows: mixed integer rounding on X̃_1 (PW2006, Example 9.10, p. 293); flow covers (Proposition 9.13, p. 293); for constant capacity, mixing inequalities (9.11)-(9.12), which give conv(WW-CC) (Theorem 9.8, Corollary 9.1, pp. 283-284); with stock bounds, the rounding cuts Σ_{u=k}^{t} y_u ≥ ⌈(d_{kt} − S_{k−1})/C⌉ (PW2006, Proposition 11.10, p. 353) and the SUB inequalities (11.50)-(11.51) (p. 352; Atamtürk and Küçükyavuz 2005, carried).
- Our reading: the window rows use only S = whole window. The other (k, l, S) rows need the amount produced at a renewal, x_j = L_j − L_{j−1} + inc_j, which the model has. Linking rows on the vehicle level (coverage of missions) can destroy the stock-minimal structure, so the WW subset may not be enough (PW2006, Remarks 2-3, pp. 132-133).

### Q2. Extended formulations

**Verdict.** For ULS, both the facility location and the shortest path (Eppen-Martin) formulations give the convex hull. With stock bounds or constant capacities, tight extended formulations exist but are larger. With a joint setup, a tight formulation is known only under cost conditions and without item setups; the joint replenishment problem itself is NP-hard. Eppen and Martin 1987 was not read (Not reached); its results are carried by PW2006.

| Setting | Result | Location |
|---|---|---|
| ULS, facility location (FL), O(n²) × O(n²) | LP has an optimum with y integer; projection = conv | BVW1984, Theorem 3 and Proposition 4, p. 35; PW2006, Theorems 7.6-7.7, pp. 221-222 (Krarup and Bilde) |
| ULS, shortest path (SP), O(n) rows × O(n²) variables | same | PW2006, Theorems 7.8-7.9, pp. 223-224 (Eppen and Martin, carried, Notes pp. 233-234) |
| ULS, multi-commodity | same | PW2006, Theorem 4.1, p. 121 |
| ULS, windows of length ≤ k only | approximate SP with O(nk) variables ⇔ all (t, l, S) with l ≤ t + k | PW2006, Proposition 7.12, p. 228 |
| WW-U | (7.30), O(n²) rows, n variables, is the convex hull | PW2006, Theorem 7.10, p. 225 |
| ULS with stock bounds (LS-U-SUB) | equivalent to production time windows with indistinguishable orders; O(n²) dynamic program | PW2006, p. 351 |
| same | tight extended formulation of LS-U-TWP(I) | PW2006, Theorem 11.8, p. 351; that it transfers to LS-U-SUB is our inference from the equivalence on p. 351 |
| WW-CC with stock bounds | conv(WW-CC) + rounding cuts | PW2006, Proposition 11.10, p. 353 |
| LS-CC with stock bounds | polynomial; a tight extended formulation can be derived (stated as an exercise, no proof in the book) | PW2006, Exercise 11.8, p. 362 |
| WW-CC | tight, O(n²) × O(n²) | PW2006, Corollary 9.3, p. 284 |
| LS-CC | tight, O(n³) × O(n³) | PW2006, (9.15)-(9.25), pp. 288-289 |
| varying capacities | NP-hard | PW2006, Proposition 9.1, p. 274 |
| joint setup, no item setups (FAM) | tight, O(mT²), if storage costs are nonspeculative and ordered | ATW2009, Theorems 2-3, pp. 84-85; PW2006, Theorem 12.12, p. 387 |
| joint setup, uncapacitated | (l, S, WW) rows of each nested surrogate item on the joint setup, (27) | ATW2009, Corollary 6, pp. 87-88 |
| joint and item setups (JRP) | NP-hard; Joneja's model = one SP flow per item plus the joint setup (model (1)); integral for fixed joint setups; linking rows are facets; no convex hull | Gustavsson2014, pp. 392-393, Propositions 1-2 |
| JRP, natural LP | worst-case IP/LP ratio ≥ 1.245 and ≤ 1.791 | Bienkowski2014, pp. 2 and 8 |

**For our model** (our reasoning, not from a source, not tested). A facility location form per cell would carry all window rows at once: variables w_{ut} ≥ 0 (wear of day t served by the renewal on day u, or by the initial life for u = 0); Σ_{u≤t} w_{ut} = inc_t(x); w_{ut} ≤ δ̂_t (r_u + m_u); Σ_t w_{ut} ≤ C^r_u r_u + C^m_u m_u; L_{k−1} ≥ Σ_{u<k≤t} w_{ut}. Its projection implies every window row with the same bounds. Size O(T²) variables per cell. Two features have no counterpart in the sources: the demand inc_t(x) is set by the assignment, and a repair restores an amount that depends on the state.

### Q3. Shared setups: multi-component maintenance and joint setups

**Verdict.** Our depot day is the shared maintenance occasion of Almgren2012 and Gustavsson2014 and the family setup of PW2006, Section 12.5. Both maintenance papers give facets and integrality results, but neither reports an LP-gap closure. The only measured LP/IP figures with a joint setup come from ATW2009 (family setup, no item setups).

- **Almgren2012** (opportunistic replacement). Rows: windows Σ_{t=ℓ+1}^{ℓ+T_i} x_{it} ≥ 1 and links x_{it} ≤ z_t (p. 293). All rows are facets (Propositions 6-9, pp. 300-302). New facets: zero-half cuts (14), which combine the windows of two components through the occasion variables (Proposition 10, pp. 302-303). Elimination rows (9) (p. 298). NP-hard (Theorem 1, p. 295). Measured: CPU time, nodes, iterations (Tables 1-3); the facets (14) were needed to solve the hard instance T in 2 h (Table 1, p. 310). No LP bound reported.
- **Gustavsson2014** (interval costs). Joneja's JRP model: one shortest path flow per component plus the occasion variables (p. 392). Linking rows are facets (Proposition 2, p. 393); integral for fixed occasions (Proposition 1). No LP bound reported; Joneja used the LP only as a lower bound for heuristics (p. 393).
- **ATW2009** (family setup FAM, 30 items, 50 periods). LP/IP of the original formulation 97.6 %, 81.5 %, 49.3 % for C = 50, 120, 250; with the surrogate-item rows, 97.8 %, 95.8 %, 100 % (uncapacitated rows) and 100 % (constant capacity formulation) (Table 1, p. 91). With the cost conditions violated, 98.0 → 99.4 %, 85.2 → 99.2 %, 54.3 → 99.6 % (Table 2, p. 92).
- **JRP** (family and item setups): NP-hard (PW2006, Notes p. 392; Gustavsson2014, p. 392); natural LP with worst-case IP/LP in [1.245, 1.791] (Bienkowski2014). Measured gaps of the JRP formulations of Joneja 1990, Boctor et al. 2004 and Narayanan and Robinson 2006 were not read (Not reached).
- **Linking through setups only** keeps single-item reformulations strong: "typically very strong" (PW2006, p. 376); stock-minimal property preserved (PW2006, Remark 3, p. 133). Linking through quantities destroys it (Remark 2, pp. 132-133; Section 12.4, single period already NP-hard, p. 383).
- **Our reading.** Each cell is an item; r_u + m_u ≤ x_{i0u} is the link (1c) of Almgren2012; C_M is the occasion cost d_t. The analogue of the zero-half cut (14) would combine two cells of the same vehicle through x_{i0u}. In our model the vehicles are also linked through the mission coverage rows, which act on the demands; none of the sources treats this.

### Q4. Usage-based life: demand that depends on another decision

**Verdict.** Nothing found where lot-sizing or replacement inequalities are derived with demand set by a binary assignment. The closest is lot sizing with sales (SL), where extra demand is a continuous, priced decision.

- **PW2006, Section 11.1** (pp. 336-339). (l, S, R) inequalities (11.5): the chosen sales Σ_{j∈R} v_j enter with their actual value, and each setup coefficient d^R_{jl} is "the maximum of the demands ... and sales ... that can be satisfied from production in j" (p. 337). They give conv(X^{LS-U-SL}) (Theorem 11.2); no fast separation in general (p. 338); a facility location formulation is tight for nonnegative demands (Theorem 11.4). Our δ̂ bounds are the same device: true demand on one side, its largest value in the setup coefficients (our reading).
- **Fleet works read** (this record and `records/reading_fleet_methods.md`, `reading_fleet_applications.md`). Peschiera2021: counting cuts from initial states (Section 5.3, pp. 646-647), not wear-weighted. Herr2017, Lin2017, Wang2019, Zhong2019: big-M rows or removal of infeasible sequences (records). Almgren2012 and Gustavsson2014: wear does not depend on use.
- **Searches** (21 Dec 2026, reconnaissance only): "polyhedral study valid inequalities lot-sizing with order selection OR demand selection binary order acceptance (l,S) inequalities"; "dynamic joint replenishment problem facility location formulation LP relaxation gap ...". No such work surfaced. This absence claim covers only these searches and the sources read.

### Q5. A priori rows or separated cuts

**Verdict.** The sources support adding a polynomial subset a priori, above all short windows, or a compact extended formulation, passed to a standard solver. Separation is the alternative only for exponential families. Our rule (rows defined beforehand from the instance data) matches the approach of PW2006, chapter 4 and ATW2009.

| Source | What it says | Sizes |
|---|---|---|
| PW2006, p. 219 | (l, S) is exponential: add "a small subset ... a priori" or generate cuts | — |
| PW2006, p. 226 | (l, S, WW) is O(n²): "little need for a separation algorithm"; for large problems "we may wish to add them as cuts" | n(n+1)/2 rows |
| PW2006, Exercise 7.4, p. 232 | short windows: "effective computationally to add violated inequalities with l − k as small as possible" | — |
| PW2006, Proposition 7.12, p. 228 | a priori approximate formulation = all windows of length ≤ k | O(nk) variables |
| PW2006, Table 4.7, p. 147 | WW-U rows a priori: LP 2,893 → 5,395; gap at 600 s 2.30 % (basic formulation with the solver's cuts, root bound 5,481) → 1.40 % (47.92 % without any cuts) | 12 items × 15 periods, 1,845 rows |
| PW2006, Tables 4.8-4.9, pp. 149-150 | FL a priori: gap 0.49 %; (l, S) cuts at the root only: same root bound with 458 cuts, final bound not better, probably because no cuts in the tree (p. 151) | FL 1,665 rows × 1,620 columns |
| ATW2009, p. 90 and Table 2, p. 92 | extended formulations "can be used directly with a standard mixed integer programming solver"; approximate versions limited to windows of length TK = 10-30 | up to 51,650 columns; rows printed as "5,3150" (likely 53,150), checked on the rendered page |
| Almgren2012, p. 309 | zero-half facets separated in a callback: violation ≥ 0.3, every 100 nodes, ≤ 10 cuts per node | N = 4, T = 100 to 200 |
| `records/gurobi13_reading.md`, section on decomposition | a row with attribute Lazy = −1 is a user cut kept in a pool; user cuts may not cut off integer-feasible solutions | — |

**Our reading.** The window rows can be generated before the solve from the instance data and either added as rows or given the attribute Lazy = −1, so Gurobi pulls them in when violated; neither needs our own branch-and-cut. Whether Gurobi re-applies pooled user cuts at the nodes of the tree is not stated in our Gurobi record (unverified).
