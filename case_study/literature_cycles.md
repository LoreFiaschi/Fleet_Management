# Literature check: several cycles of the operating phase for long-lived components

Status: done (11 Dec 2026). Entries S1–S8, verdict, items to fetch, searches. Next, if wanted:
read the four items under "To fetch" and revise the verdict.

## The construction checked

- The schedule is a mixed-integer program (MIP) over `T = H1 + H2` periods. The operating phase of
  `H2` periods repeats forever.
- A loop constraint asks that every degradation state at the end of the operating phase is no
  worse than at its start. Then every repetition stays reliable.
- A long-lived component (a life of several repetitions) would need a replacement in every
  repetition under this loop constraint.
- The construction: the component runs over `C` repetitions ("cycles") of the operating phase.
  - Shared by every cycle (one copy): the assignment of vehicles to missions and the repairs.
  - One copy per cycle, chained (cycle `c+1` starts where cycle `c` ends): the degradation
    states of the long-lived component and its replacement decisions.
  - The loop constraint compares the end of cycle `C` with the start of cycle 1.
- So the schedule has period `H2`, and the state and the replacements of the long-lived
  component have period `C·H2`. A replacement may fall in any of the `C` cycles.

## Terms used

- **Cyclic (periodic) schedule**: a schedule repeated with a fixed period.
- **Nested periods**: periods where each period is an integer multiple of a smaller one, for
  example `H2` and `C·H2`.
- **Loop constraint (cyclic condition)**: the state at the end of a periodic horizon is no worse
  than (or, in S1 and S3, equal to or derived from) the state at its start.
- **Shared decisions**: decisions with one copy for all cycles.
- **Per-cycle copies**: decisions or states with one copy per cycle of the long period.
- **Typical (representative) period; inter-period and intra-period state** (S1): a few typical
  days stand for all days of a year; the intra-period state is the path inside a typical day, the
  inter-period state is the level at the start of each real day.
- **Rotation** (S2): one cycle through all flights of a daily repeated schedule, which every
  aircraft follows in turn.
- **Periodic maintenance problem (PMP)** (S3): a cyclic service schedule of given length `T` for
  `m` machines, at most one service per period, operating cost growing with the time since the
  last service.
- **Indirect grouping; joint-overhaul problem (JOP)** (S6): component `i` maintained every
  `k_i·T` for a basis interval `T`; or all components overhauled every `T` and component `i`
  receiving a minor overhaul every `T/k_i`.
- **Joint replenishment problem (JRP); power-of-two policy** (S6): the inventory problem from
  which indirect grouping comes; the restriction of the multiples `k_i` (and of `T`) to powers of
  two.
- **K-periodic schedule** (S8): each task `t` repeats a block of its first `K_t` executions
  periodically; `K_t = 1` for every task gives an ordinary periodic schedule.

## Sources

(One entry per work: reference, what it does, location of each claim, how it differs, whether
its construction gives the same model, evidence basis.)

### S1. Kotzur, Markewitz, Robinius, Stolten 2018: inter-period and intra-period states

- **Reference.** L. Kotzur, P. Markewitz, M. Robinius, D. Stolten. Time series aggregation for
  energy system design: Modeling seasonal storage. *Applied Energy* 213 (2018) 123–135,
  doi:10.1016/j.apenergy.2018.01.023. Read as arXiv:1710.07593v2 (31 Jan 2018), 26 pp.
- **Evidence basis.** Read in full (arXiv v2, all 26 pages, 11 Dec 2026). Page numbers below are
  those of the arXiv version.
- **What it does.**
  - Setting: design of energy systems as a MILP over one year, with the year reduced to a few
    "typical periods" (typical days) found by clustering (§1.1, pp. 2–3).
  - The usual model puts a cyclic condition on each typical period: storage at the end of the
    period equals storage at its start. Then no energy moves between periods, so seasonal
    storage is lost (§1.2, p. 3; §2.1, eq. (2) and the text after eq. (3), p. 5).
  - The fix: each state is the sum of an inter-period state (one per original period `i`, the
    level at the start of period `i`) and an intra-period state (one per typical period `k`,
    zero at the start of the period): eqs. (6)–(8), p. 6.
  - The intra-period state and all inputs (the operation decisions) have one copy per typical
    period, shared by every original period that the typical period represents: eq. (9), p. 6,
    and §2.3, eq. (13), p. 7.
  - The inter-period states are chained: `x_{i+1}^inter = (∏_g A_{i,g}) x_i^inter +
    x_{k=f(i),N_g+1}^intra`, eq. (13), p. 7.
  - The bounds hold on the sum of the two layers, for every original period and step: eq. (14),
    p. 8; for storage, eq. (20), p. 9.
  - For storage the chain is closed by a cyclic condition over the whole year:
    `SOC_{N_i+1}^inter = SOC_1^inter`, eq. (19), p. 9.
  - The superposition needs linear state dynamics (§1.3, p. 4).
  - The authors say that the method also applies to "linking typical weeks across a decade"
    and propose more than two time layers as future work (§4, p. 16; §2.3, p. 8).
  - Appendix B (p. 18): a conservative reduction of the bound rows with the maximum and minimum
    intra-period state.
- **Relation to the construction.**
  - The same pattern: short-period decisions with one copy (the typical period's operation,
    here the mission assignment and the repairs), a long-lived state with one copy per
    occurrence of the short period, chained, and a cyclic condition between the end of the
    last occurrence and the start of the first.
  - With one typical period repeated `N_i = C` times, eq. (13) and eq. (19) give a state that
    returns to its start after `C` repetitions, while every decision repeats each period.
  - Differences:
    - Kotzur has no decision with one copy per occurrence: the inter-period state is fully
      determined by the shared operation (eq. (13)). Our construction has a replacement
      decision per cycle, which resets the state.
    - The superposition requires linear dynamics (§1.3, p. 4). A replacement is a reset (a
      big-M or indicator row), which the superposition cannot express; our construction keeps
      full per-cycle state copies instead of a sum of two layers.
    - In Kotzur, each original period has one inter-period variable (its start level); the path
      inside the period is the shared intra-period path plus that offset (eqs. (6), (14)). Our
      construction copies the whole state path per cycle. This is closer to method M1 of
      Gabrielli et al. as Kotzur reports it (§1.2, p. 4): the storage equations hold on the
      whole original time grid, the other equations on typical days. In method M2, also as
      reported there, every equation not directly related to a binary or integer variable is
      on the full grid. Our reading (not checked in Gabrielli et al. itself, see "To fetch"):
      the continuous decisions get one copy per day and the binaries stay on typical days, the
      opposite split to ours (our per-cycle replacements are binary).
    - Deterministic dynamics and bounds; no stochastic degradation and no reliability row.
    - Kotzur uses an equality cyclic condition; our loop row is one-sided (no worse at the end).
  - **Verdict for this work:** related, and the closest structural analogue found so far, but
    not the same model: it has no per-cycle decisions and needs linear dynamics.

### S2. Clarke, Johnson, Nemhauser, Zhu 1997: the aircraft rotation problem

- **Reference.** L. Clarke, E. Johnson, G. Nemhauser, Z. Zhu. The aircraft rotation problem.
  *Annals of Operations Research* 69 (1997) 33–46, doi:10.1023/A:1018945415148.
- **Evidence basis.** Read in full (publisher PDF, pp. 33–46, 11 Dec 2026).
- **What it does.**
  - The flight schedule is daily and repeats every day (§1.1, p. 35).
  - A rotation is one cycle that covers every flight of the fleet. Each aircraft follows the
    same rotation; the number of overnights in it equals the number of aircraft (p. 35, the
    example of Figure 1). So the daily schedule has period one day, and each aircraft's route
    has period `n` days, with `n` the number of aircraft.
  - Maintenance: a routine check every three days and an avionics check every four days
    (p. 36). A rotation is feasible if its longest "service break" is below the given period
    (pp. 36–37).
  - Model: an Euler tour in the time-line network (eqs. (1)–(4), pp. 38–39) with "service
    violation path" constraints (eq. (5), pp. 39–40); solved by Lagrangian relaxation
    (§3.2, p. 42).
  - The paper cites Gopalan and Talluri, who treat a daily schedule as a "static infinite
    horizon model" (§1.2, p. 38).
- **Relation to the construction.**
  - The same separation of periods: one shared short-period schedule, and an individual
    vehicle state that repeats only after several short periods.
  - Differences:
    - The long period comes from a vehicle that moves to another daily route each day. In our
      construction a vehicle serves the same missions in every cycle; only the long-lived
      component's state and replacements differ between cycles.
    - There is no copy of any decision per day: the whole solution is one rotation (one set of
      connections), and maintenance happens at fixed service opportunities in the network.
    - Maintenance is a deterministic interval limit (a path constraint), not a degradation state
      with stochastic increments and a reliability row; there is no replacement decision.
  - **Verdict for this work:** related, not equivalent.

### S3. Grigoriev, van de Klundert, Spieksma: the periodic maintenance problem

- **Reference.** A. Grigoriev, J. van de Klundert, F. C. R. Spieksma. Modeling and solving the
  periodic maintenance problem. *European Journal of Operational Research* 172(3) (2006)
  783–797. Read as the working paper: METEOR Research Memorandum RM/04/027, Maastricht
  University, 2004, doi:10.26481/umamet.2004027 (26 pp. plus a repository cover page).
- **Evidence basis.** Working paper read in full (11 Dec 2026). The journal version is not read;
  page numbers below are those of the working paper. The journal reference is from search
  results (metadata only).
- **What it does.**
  - `m` machines, a cycle of `T` unit periods, at most one service per period. The operating
    cost of a machine grows linearly with the periods since its last service (§1.1, p. 2).
  - The schedule is cyclic: it is repeated forever, and the cost counts the time since the last
    service "in a previous execution" of the schedule (§1.1, p. 3).
  - `T` is an input (the PMP); the free variant with `T` as a decision is the FPMP (p. 4). The
    authors fix `T` because practice uses natural cycle lengths (365, 52, 7, ...) and because
    the optimal free cycle length can be large (p. 4).
  - Formulations: a linearised model with a state `x_{i,t}` (periods since the last service), a
    big-`N` reset when the machine is serviced, and a wrap-around row
    `x_{i,1} ≥ x_{i,T} + 1 − N·y_{i,1}` (eqs. (6)–(11), p. 7); a flow formulation (eqs.
    (12)–(20), pp. 8–10); a set-partitioning formulation (eqs. (21)–(24), pp. 10–11) solved by
    branch and price (§4, pp. 11–15).
  - Deterministic: the authors state that they take "a different, completely deterministic,
    approach" from the stochastic maintenance literature (§1, p. 2).
- **Relation to the construction.**
  - The wrap-around row (8) is the same idea as our loop row: the state at the start of the
    cycle follows from the state at its end.
  - There is only one cycle length: every decision and every state has period `T`. A machine
    that needs a long interval is simply serviced less often inside the one cycle; there are no
    shared short-period decisions and no per-cycle copies.
  - In our terms, PMP corresponds to setting the operating phase to `C·H2` and copying every
    decision (assignment, repairs, replacements) `C` times. Our construction is a restriction
    of that model: assignment and repairs are forced to repeat with period `H2`.
  - **Verdict for this work:** related (cyclic maintenance MIP with a wrap-around row), not
    equivalent (one period only, deterministic costs, no reliability constraint).

### S4. Vescovi et al. 2026: multi-year flight and maintenance planning with a cyclic inspection scheme

- **Reference.** M. Vescovi, R. G. Cestari, R. Valdambrini, A. Mercurio, V. Breschi, M. Tanelli.
  Mixed-integer optimization for multi-year military aircraft fleet management.
  arXiv:2609.11710v1 (10 Sep 2026), 30 pp. Preprint, not peer-reviewed.
- **Evidence basis.** Read in full (text pp. 1–24; the reference list skimmed), 11 Dec 2026.
- **What it does.**
  - A fleet of aircraft over a finite horizon of `T` months, with dock capacity (§3, pp. 7–13).
  - "Cyclic inspection scheme": a fixed sequence of four inspections per aircraft, the fourth a
    major inspection that needs special docks (§1.1, p. 5; §2.2, p. 7).
  - Two residual quantities with nested resets: the flight hours to the next inspection `z`
    (eq. (8), p. 9) and to the next major inspection `y` (eq. (16), p. 11); a maintenance index
    `s ∈ {0,1,2,3}` counts the position in the sequence (eqs. (6)–(7), p. 9).
  - The full horizon is too large, so the authors solve it with a receding horizon (§4.1,
    pp. 15–16; §5, p. 20).
  - The authors list acyclic and calendar-dependent inspections as future work (§6, p. 24).
- **Relation to the construction.**
  - It has the nested intervals (a frequent minor reset and a rare major reset), as our repairs
    and replacements.
  - It has no periodic time structure: "cyclic" names the order of the inspection types, not a
    repeated schedule. There is no loop row, no shared short-period decision and no per-cycle
    copy.
  - Deterministic flight-hour budgets; no stochastic degradation.
  - **Verdict for this work:** related (nested check intervals), not equivalent.

### S5. Wu 2021 (thesis), Chapter 3: long-horizon condition-based maintenance on a coarse time grid

- **Reference.** Y. Wu. *Optimization Methods for Maintenance and Operation Scheduling*. PhD
  thesis (Chemical Engineering), University of Wisconsin–Madison, 2021, 174 pp. Chapter 3 is
  stated to appear as Wu and Maravelias, "Piecewise Linear Trees as Surrogate Models for System
  Design and Planning under High-frequency Temporal Variability", in preparation (p. 41).
- **Evidence basis.** Read in part: Chapter 3 in full (pp. 41–72), the title page, and the review
  of condition-based maintenance in Chapter 1 (p. 4), 11 Dec 2026. The rest is not read.
- **What it does.**
  - A five-year (and a ten-year) maintenance schedule of a cooling system with three degrading
    components on a coarse grid of days, weeks or months; the operation in each coarse period is
    replaced by a piecewise-linear surrogate fitted to simulations (§3.3, pp. 50–57; §3.5,
    pp. 61–72).
  - Degradation state per component and period, with a reset by a maintenance binary (eqs.
    (3.6)–(3.9), pp. 64–65). Components with slow degradation are not maintained within the
    horizon (§3.5.4, p. 70).
  - The horizon is finite; there is no periodic schedule and no loop row.
- **Relation to the construction.** It treats components with very different lives in one MIP,
  but on a finite horizon with a coarse grid, not with a repeated operating phase.
  **Verdict for this work:** related only by topic, not equivalent.

### S6. Dekker, Wildeman, van der Duyn Schouten 1997: indirect grouping and the joint-overhaul problem

- **Reference.** R. Dekker, R. E. Wildeman, F. A. van der Duyn Schouten. A review of
  multi-component maintenance models with economic dependence. *Mathematical Methods of
  Operations Research* 45 (1997) 411–435, doi:10.1007/BF01194788.
- **Evidence basis.** Read in full (publisher PDF; text pp. 411–432, reference list skimmed),
  11 Dec 2026. Works cited in it (Goyal and Kusy 1985, Hariga 1994a, 1994b, Gertsbakh 1977) are
  not read; what is said of them below is the review's account, with its page.
- **What it does.**
  - "Stationary" models assume a long-term stable situation and an infinite horizon (§1,
    p. 413), the setting of our loop row.
  - **Standard indirect grouping** (§2.2.2, pp. 418–421): an occasion for preventive maintenance
    every basis interval `T`; component `i` is maintained every `k_i·T`, `k_i ∈ ℕ`; average
    cost `(S + Σ_i (s_i + M_i(k_i T))/k_i)/T`, eq. (1), p. 419. The idea comes from the joint
    replenishment problem of inventory theory (p. 419; p. 420, Goyal 1973).
  - **Joint-overhaul problem** (pp. 419, 421–422): a major overhaul of all components every `T`
    and a minor overhaul of component `i` every `T/k_i`; cost eq. (2), p. 421. In Hariga
    (1994b), as reported on p. 422, a minor overhaul only reduces the age (imperfect), and only
    the major overhaul renews.
  - A power-of-two restriction of `k_i` and of `T` gives a worst-case bound (Hariga 1994a, as
    reported on p. 421).
  - Gertsbakh (1977), as reported on p. 423: intervals restricted to the nested set
    `{T, a_1 T, a_1 a_2 T, ...}`, so that each interval is a multiple of the shorter ones.
  - The cost functions `M_i` come from lifetime distributions (failures, minimal repairs), so
    the models are stochastic in the renewal-theory sense (p. 419).
- **Relation to the construction.**
  - The same idea of nested periods: a short base period shared by all components, and a long
    activity at an integer multiple of it. The joint-overhaul problem with imperfect minor
    overhauls (Hariga 1994b) has the same two levels as our repairs and replacements.
  - Differences:
    - Analytic long-run average cost over fixed intervals; the decisions are only `T` and the
      `k_i`. There is no MIP, no time-indexed state, no loop row and no copy of a state per
      cycle.
    - The intervals are fixed and equally spaced; in our construction a replacement may fall on
      any day of any of the `C` cycles, and the repairs need not be periodic within a cycle.
    - No mission assignment or other shared operational decision; no reliability constraint on
      a degradation state.
  - **Verdict for this work:** related (the nested-period idea, and its origin in the joint
    replenishment problem), not equivalent.

### S7. Sayfutdinov, Vorobev 2022: one daily schedule per lifetime year, degradation chained across years

- **Reference.** T. Sayfutdinov, P. Vorobev. Optimal utilization strategy of the LiFePO4 battery
  storage. arXiv:2101.11659v2 (15 Mar 2022), 35 pp., "submitted to Applied Energy". Whether
  and where it was published is not checked.
- **Evidence basis.** Read in full (text pp. 1–30; the reference list not read), 11 Dec 2026.
- **What it does.**
  - MILP for sizing and scheduling a battery over its whole life. The index `y` is a lifetime
    period (a year); for each `y` there is one daily schedule `t ∈ T`, and the objective counts
    it 365 times per year (eq. (8), p. 13).
  - The charge has a daily cyclic condition `e_{y,1} = e_{y,T+1}` (eq. (12), p. 14): the day
    repeats within the year.
  - The capacity fade is one variable per year, chained: `δ_{y+1} = δ_y +` the fade caused by
    365 repetitions of year `y`'s day (eq. (31), p. 16). The available capacity of year `y` is
    `Ē(1 − δ_y)` (eq. (15), p. 14), and an end-of-life limit bounds `δ_y` (eq. (16), p. 14).
  - The authors' claimed novelty: a separate operation strategy for each lifetime period,
    against one strategy for the whole life in earlier work (§1, p. 4; §6, p. 30).
- **Relation to the construction.**
  - The same two time scales: a short schedule repeated many times, and a slow state with one
    copy per long period, chained from one copy to the next.
  - Differences:
    - The roles are reversed. Here the short schedule differs between long periods (one per
      year) and is repeated inside a year; in our construction the short schedule is one copy
      shared by all `C` cycles, and the per-cycle copies are the state and the replacements.
    - The horizon is finite (the battery life); there is no cyclic closure over the years and no
      replacement decision. The results map the objective over capacity and life length
      (§4.2, pp. 20–22, Fig. 8).
    - The slow state is updated once per year from aggregated quantities, not day by day.
  - **Verdict for this work:** related (multi-time-scale degradation with repeated short
    schedules), not equivalent.

### S8. Bodin, Munier-Kordon, Dupont de Dinechin 2016: K-periodic schedules with one periodicity factor per task

- **Reference.** B. Bodin, A. Munier-Kordon, B. Dupont de Dinechin. Optimal and fast throughput
  evaluation of CSDF. In *DAC '16: 53rd Annual Design Automation Conference*, 2016,
  doi:10.1145/2897937.2898056. Read as the peer-reviewed version in the Edinburgh Research
  Explorer (a cover page plus 6 pp.).
- **Evidence basis.** Read in full (11 Dec 2026). The paper has no printed page numbers; the
  locations below are sections and pages of the PDF file (cover page = p. 1).
- **What it does.**
  - Setting: cyclo-static dataflow graphs, tasks that repeat forever and exchange data through
    buffers; the goal is the maximum throughput (§1, §2, pp. 2–3).
  - A periodic schedule fixes a first start time and a period per task. A K-periodic schedule
    fixes the first `K_t` executions of task `t` and repeats them with period `μ_t`; a periodic
    schedule is the case `K_t = 1` for every task (§1, p. 2; §2.4, p. 3).
  - The periodicity vector `K = (K_1, ..., K_|T|)` may mix values: tasks with `K_t = 1` and
    tasks with `K_t > 1` in one schedule (§2.4, p. 3, Figure 4, `K = [2,1,1,1]`).
  - Technique: duplicate the phase vectors of each task `K_t` times, solve a 1-periodic problem
    on the expanded graph, and read the result as a K-periodic schedule of the original graph;
    the periods differ by the factor `lcm(K)` (§3.2, p. 4; Theorem 3, p. 5).
- **Relation to the construction.**
  - Abstractly, our construction is a K-periodic schedule with `K = 1` for the mission
    assignment and the repairs, and `K = C` for the states and replacements of the long-lived
    component. The device is the same: one copy for the 1-periodic quantities, `C` copies for
    the others, and one periodic problem over `lcm(K)` = `C` base periods.
  - Differences: the objects are task start times under precedence and buffer constraints,
    solved as a linear program on a graph. There are no degradation states, no replacement
    decisions, no reliability constraint and no MIP. The paper does not discuss maintenance.
  - **Verdict for this work:** the same structural device (mixed periodicity factors realised by
    copies) is published in a different field; the maintenance model itself is not.

## Verdict

**Related but not equivalent.** No published work was found that has this construction for
maintenance or fleet scheduling (searches and documents below, 11 Dec 2026). The structural
device itself is published in two other fields (S1, S8), and these should be cited as
precedents.

Five features define the construction: (a) short-period decisions shared by all repetitions;
(b) a long-lived state with one copy per repetition, chained; (c) a decision with one copy per
repetition (the replacement); (d) a closure between the end of the last repetition and the start
of the first; (e) a degradation state with a reliability bound, in a MIP.

| Work | (a) | (b) | (c) | (d) | (e) |
|---|---|---|---|---|---|
| S1 Kotzur et al. 2018 (energy) | yes | yes, a start level per period | no | yes, equality | no |
| S8 Bodin et al. 2016 (dataflow) | yes, tasks with `K_t = 1` | no state; copies of start times | yes, tasks with `K_t > 1` | yes, period `lcm(K)` | no |
| S2 Clarke et al. 1997 (airline) | yes, daily schedule | implicit, along the rotation | no | yes, the rotation is a cycle | no, interval limit |
| S6 Dekker et al. 1997 (maintenance review) | in part, base interval | no, analytic cost | no, fixed multiples `k_i` | yes, stationary | in part, lifetimes; no state |
| S3 Grigoriev et al. (maintenance) | no, one period | – | every decision per period | yes, wrap-around row | no, deterministic |
| S7 Sayfutdinov, Vorobev (battery) | yes, within a year | yes, per year | no | no, finite life | in part, fade and end-of-life bound |
| S4 Vescovi et al. 2026 (aircraft) | no | no | no | no | no, flight-hour budgets |

Reasons:

1. **No work has (a)–(d) together in maintenance or fleet scheduling.** The maintenance works
   either have one period for everything (S3), nested multiples in an analytic stationary model
   (S6), or no periodic structure (S4, S5).
2. **S1 has (a), (b) and (d).** One typical period repeated `C` times, with an inter-period state
   chained over the `C` occurrences and a cyclic condition over the sequence (eqs. (13), (19)),
   is our construction without replacements. Kotzur's superposition cannot add a per-period
   reset decision, because it needs linear dynamics (§1.3, p. 4).
3. **S8 has the device in general form.** A schedule where some tasks are 1-periodic and others
   `K`-periodic, realised by `K_t` copies of a task and one periodic problem over `lcm(K)` base
   periods (§2.4, §3.2, Theorem 3). Our construction is the case `K = 1` for assignment and
   repairs and `K = C` for the long-lived component. S8 has no states and no maintenance.
4. **Equivalent to a restriction of a known model.** Our construction is the periodic model with
   operating phase `C·H2` (the setting of S3) in which assignment and repairs are forced to
   repeat every `H2`. Stated this way, it needs no new theory; what is new is the application.
5. **What we did not find:** per-cycle replacement decisions and per-cycle copies of a
   degradation state, chained, with a one-sided loop row over `C` cycles and a reliability
   constraint, in a fleet MIP with a shared mission assignment.

Suggested wording for the scoping document (our suggestion, not from a source): present the
construction as a `C·H2`-periodic schedule whose assignment and repairs are restricted to be
`H2`-periodic, cite S8 for mixed periodicity factors and S1 for chained inter-period states
with a cyclic closure, and claim as ours only the combination with per-cycle replacements and
the degradation and reliability rows.

Residual risk: the items under "To fetch" are not read. Item 2 (a MIP for the extended basic
period of the lot-scheduling problem) is the one most likely to be a closer analogue.

## To fetch

Not read; no claim in this file rests on them, except the account of item 1 that S1 carries
(§1.2, p. 4 of S1).

1. **P. Gabrielli, M. Gazzani, E. Martelli, M. Mazzotti. Optimal design of multi-energy systems
   with seasonal storage. *Applied Energy* 219 (2018) 408–424, doi:10.1016/j.apenergy.2017.07.142**
   (metadata from RePEc). The open copy in the Politecnico di Milano repository answered with a
   Cloudflare human-verification page; ScienceDirect uses CAPTCHAs. Why it matters: its methods
   M1 and M2 put some equations on the full time grid and the rest on typical days (as S1
   reports). It is the nearest energy analogue of per-occurrence copies, and it may already have
   per-day decisions next to shared ones.
2. **Kaczmarczyk (2025; initials not checked). Optimal schedule for extended basic period
   approach of economic lot scheduling problem. *Archives of Control Sciences*,
   doi:10.24425/acs.2025.155392** (title and DOI from search results only).
   The publisher page answered with a browser-verification page. Why it matters: items produced
   every `k_i` basic periods, with a choice of the basic period in which each lot falls. This is
   the closest candidate to "a replacement in any of the `C` cycles" with shared short-period
   decisions, and it is a MIP.
3. **R. Borndörfer, M. Reuther, T. Schlechte, S. Weider. Vehicle rotation planning for intercity
   railways. ZIB-Report 12-11 (2012)**, and a later journal paper **"Integrated optimization of
   rolling stock rotations for intercity railways", *Transportation Science* 50(3) (2016)
   863–877** (authors and the link between the two not checked; metadata from search results). The
   ZIB server answered with a bot-check page; the journal is not tried. Why it matters: the
   railway analogue of S2, with a cyclic standard week and maintenance as resource constraints;
   it may handle maintenance intervals longer than the week.
4. **C. Hanen, A. Munier. A study of the cyclic scheduling problem on parallel processors.
   *Discrete Applied Mathematics* 57 (1995)** (dblp record seen in a search result; pages not
   checked). ScienceDirect uses CAPTCHAs. Why it matters: the origin of K-periodic schedules,
   the general form of the device in S8.

## Searches run

All on 11 Dec 2026, with the web search tool; results used only as leads.

| Query (short form) | Outcome |
|---|---|
| periodic maintenance scheduling MIP, cyclic schedule, component lives over several cycles | leads only; no match |
| "periodic maintenance problem" Grigoriev van de Klundert Spieksma | S3 found and read |
| cyclic maintenance, "multiple of the cycle", long-life components, MILP | Chalmers interval-cost models (finite horizon), not read |
| Kotzur, time series aggregation, seasonal storage, inter-period linking | S1 found and read |
| cyclic rolling stock rostering with maintenance levels | ZIB reports, Roma Tre thesis; ZIB blocked (To fetch 3) |
| periodic maintenance with harmonic periods, integer multiples of a base period | PMP formulations, harmonic real-time scheduling; leads only |
| Gabrielli et al., seasonal storage (twice) | blocked (To fetch 1) |
| aircraft rotation problem, Clarke et al. 1997 | S2 found and read |
| indirect grouping, basic interval, Goyal and Kusy, Dekker review | S6 found and read |
| cyclic maintenance schedule fleet degradation, steady state, long-lived components | S4 and the Wu thesis found; read (S4, S5) |
| "K-periodic", "multi-cycle", maintenance variables copied per cycle | K-periodic leads; no maintenance match |
| vehicle rotation planning with maintenance, ZIB | To fetch 3 |
| battery sizing, representative days, state of health per year, replacement | S7 found and read |
| representative periods, inter-period linking, binary decisions, degradation | energy leads only; no maintenance match |
| cyclic or periodic schedule, component life longer than the planning period, railway | a Springer paper on cyclic railway maintenance windows (search snippet only, not read); no match |
| economic lot scheduling, extended basic period, MILP | To fetch 2 |
| "K-periodic" schedules, Hanen, Munier | S8 found and read; To fetch 4 |

Documents opened and read: S1–S4, S6–S8 in full; S5 in part (Chapter 3). Documents opened but not
read in full and not cited: none. Blocked by human-verification or bot checks (not passed):
re.public.polimi.it, czasopisma.pan.pl, opus4.kobv.de, core.ac.uk.
