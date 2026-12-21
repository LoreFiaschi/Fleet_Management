# Symmetries of the schedule and ways to break them

Status: notes for the scoping document (user, 13 Dec 2026: *"take notes of all the options, we will write them in
scoping later"*). Decision of 13 Dec 2026: implement O1 and O2 (user: *"go with O1 and O2"*).
Written into `scoping.tex`, subsubsection "Symmetries of the schedule" (21 Dec 2026), which holds the current text. The
14 corrections of these notes found then (labels of the options, statuses, the orbitope option, the literature) are in
`records/reading_symmetry.md`, section "Corrections to symmetry_options.md".

## Symmetries

| Kind | What it is | Instance `week65d` (weekly, 65 buses) |
|---|---|---|
| Exact: identical buses | Two buses with equal data in every bus-indexed input (type, component data, eligibility, initial states, flags, costs, cycles) can swap their whole schedules; no row and no cost changes. | 15 classes (bus type x initial tire level), sizes 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3; group order about 10^24.9 |
| Exact, already removed: identical vehicles of a line | A line needs d_jk buses; the formulation has one mission per line with demand d_jk, not one binary per vehicle slot. | none |
| Near-symmetry: which bus serves and which stays in the depot (user's observation) | Buses of one type in different states; swapping their roles changes the cost and the feasibility only a little. Not a symmetry in the exact sense, so no exact cut removes it. | all buses of a type |
| Ties of the cost (dual degeneracy) | Many schedules with exactly equal cost, for example a replacement (cost C_rep) moved to another depot week of the same bus without breaking a row. | wherever replacement weeks can move |
| Time shifts | None exact: the seasons and the link to the transitory phase break them. | none |

- **Initial conditions** (user's question): equal initial states within a type merge the 15 classes into 3 classes
  (15, 22, 28 buses), group order about 10^62.7. A small perturbation of the data does not help: the copies'
  LP bounds then differ only by O(perturbation), below the gap tolerance, so the search still explores them, and the
  exact reductions below no longer apply. Keep realistic initial states (fleet records when available).
- Counted by `case_study/scripts/instance/symmetry_classes.py` (13 Dec 2026): buses compared over 51 bus-indexed
  arrays of the loaded configuration.

## Options

| Option | Exact | Idea | Cost | Status |
|---|---|---|---|---|
| O1. Gurobi's symmetry handling | yes | Parameter `Symmetry` = 2 (aggressive): Gurobi detects permutations of the model and fixes variables along their orbits. The log of job 24568474 reports an "LP symmetric solution", so Gurobi already sees some symmetry. | run option | chosen |
| O2. Ordering rows inside each class of identical buses | yes | For buses i_1 < i_2 < ... of a class: f(i_1) >= f(i_2) >= ..., with f(i) = sum_k w_k x_{i0k} (weighted depot days, w_k = T + 1 - k). Valid: any schedule can be sorted inside a class by swapping identical buses, so one optimal schedule always satisfies the rows. Keeps 1 of the n! copies when the f values differ. | 50 rows in the instance (65 buses - 15 classes); spec change | chosen |
| O3. Lexicographic order of whole depot vectors (orbitopes) | yes | The strongest form of O2. | more rows, more design | not chosen |
| O4. Hierarchical objective for the ties | yes | First the real cost; then, among its optima only, a preference (for example interventions as early as possible). Gurobi's multi-objective with priorities. | run options | not chosen |
| O5. Exploit the near-symmetry through structure | not a symmetry cut | Branching priority on the depot and intervention binaries; with them fixed, the mission assignment is close to a weekly matching. Further: decomposition, an assignment master with one subproblem per component (research direction of the to-do list). | small (priorities) to large (decomposition) | not chosen |
| Perturbation of the data | no | See "Initial conditions". | none | rejected |

- **Warm starts with O2:** a start must satisfy the ordering rows; sort the start inside each class by f (a relabelling
  of identical buses, which keeps its cost and its feasibility).
- **O1 with O2:** the ordering rows reduce the symmetry that Gurobi can detect; the two are compatible.

## Sources

- Literature on symmetry in integer programming, cited from memory and **not read in this session** (to verify before
  the scoping text): F. Margot, "Symmetry in integer linear programming", in *50 Years of Integer Programming
  1958-2008*, Springer, 2010; V. Kaibel, M. Pfetsch, "Packing and partitioning orbitopes", *Mathematical Programming*
  114 (2008); J. Ostrowski, J. Linderoth, F. Rossi, S. Smriglio, "Orbital branching", *Mathematical Programming* 126
  (2011).
- The analysis of the instance, the choice of f and the argument against perturbation: main session, 13 Dec 2026.
