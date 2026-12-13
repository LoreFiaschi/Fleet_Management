# Gurobi 13: user-guided search, decomposition, parallelism, symmetry (reading record)

Status: done (13 Dec 2026). All six questions answered; one source not read (the 13.0 slide deck, see "Evidence basis and pages not read").

Source: the official Gurobi documentation, https://docs.gurobi.com, reference manual of the Optimizer, version 13.0. Read on 13 Dec 2026.

Abbreviations: VA = Variable Attributes page, https://docs.gurobi.com/projects/optimizer/en/13.0/reference/attributes/variable.html ; PR = Parameter Reference page, https://docs.gurobi.com/projects/optimizer/en/13.0/reference/parameters.html (one entry per parameter, anchor `#parameter<name>` in lower case, for example `#parameterpartitionplace`) ; PG = Parameter Guidelines page, https://docs.gurobi.com/projects/optimizer/en/13.0/concepts/parameters/guidelines.html ; WS = Warm Start Options page, https://docs.gurobi.com/projects/optimizer/en/13.0/features/warmstart.html .

Every page below exists for version 13.0 (URL segment `/en/13.0/`); none had to be replaced by "current" or 12.0.

## 1. BranchPriority

- **Type and default.** `int`, modifiable, default 0. VA, entry "BranchPriority": "The default variable branch priority value is zero."
- **Meaning.** The priority is the primary criterion for choosing which fractional variable to branch on. VA, "BranchPriority": "used as the primary criterion for selecting a fractional variable for branching".
- **Order.** Larger values first, always. VA, "BranchPriority": "Variables with larger values always take priority over those with smaller values."
- **Ties.** Broken by Gurobi's normal rule. VA, "BranchPriority": "Ties are broken using the standard branch variable selection criteria." The normal rule is set by the parameter VarBranch (PR, entry "VarBranch": `int`, default -1 automatic; 0 pseudo reduced cost, 1 pseudo shadow price, 2 maximum infeasibility, 3 strong branching; "rarely produces a significant benefit"; PG, section "Additional Parameters": the default "is usually the best choice").
- **Continuous variables.** The text speaks only of "a fractional variable" chosen for branching, so in a MIP only integer variables are candidates; a priority on a continuous variable has no stated effect. This is our reading: the page has no sentence on continuous variables.
- **Scope.** "Only affects MIP models." (VA, "BranchPriority"). Deleting variables can discard the attribute; the program must set it again after the next model update (VA, "BranchPriority").
- **Presolve.** No statement on how BranchPriority interacts with presolve in VA, PR or PG (searched 13 Dec 2026). The only presolve remark near branching is for user cuts (PreCrush, Section 4).

## 2. Partition heuristic: Partition and PartitionPlace

**The attribute Partition** (VA, entry "Partition"; type `int`, modifiable):

- **Purpose.** "a solution improvement heuristic using user-provided partition information" (VA, "Partition"). PR, entry "PartitionPlace", adds that the heuristic "uses large-neighborhood search to try to improve the current incumbent solution."
- **Values.**
  - positive k: the variable is free in sub-MIP number k ("included when the correspondingly numbered sub-MIP is solved");
  - 0: the variable is free "in every sub-MIP";
  - -1: the variable is "not included in any sub-MIP".
- **Default.** -1: "By default, all variables start with a value of -1." (VA, "Partition").
- **Variables outside a sub-MIP.** "fixed to their values in the current incumbent solution" (VA, "Partition"). So the heuristic needs an incumbent.
- **Example on the page.** 400 variables; Partition = -1 for 0-99, 0 for 100-199, 1 for 200-299, 2 for 300-399. Two sub-MIPs: sub-MIP 1 fixes 0-99 and 300-399; sub-MIP 2 fixes 0-99 and 200-299 (VA, "Partition").
- **Activation.** Setting Partition on at least one variable "enables the partitioning heuristic" (PR, "PartitionPlace").
- **Scope.** "Only affects MIP models." Deleting variables can discard the attribute (VA, "Partition").

**The parameter PartitionPlace** (PR, entry "PartitionPlace"): `int`, default 15, minimum 0, maximum 31. A bit vector; each bit switches the heuristic on at one place.

| Bit | Place where the heuristic runs (PR, "PartitionPlace") |
|---|---|
| 16 | before the root relaxation is solved |
| 8 | at the start of the root cut loop |
| 4 | at the end of the root cut loop |
| 2 | at the nodes of the branch-and-cut search |
| 1 | when the branch-and-cut search terminates |

- **Default 15** = 8 + 4 + 2 + 1: every place except "before the root relaxation" (PR: "we enable every option except the first one listed above").
- **Example on the page.** Value 12 = start and end of the root cut loop only.
- **Limits.** The pages state no limit on the number of parts, no frequency at the nodes, and no node limit of the sub-MIPs. The general sub-MIP node limit SubMIPNodes (default 500) is stated for "MIP-based heuristics (such as RINS)" (PR, "SubMIPNodes"); the page does not say whether it also bounds the partition sub-MIPs.

## 3. Other user-guided search controls

**Hints and starts**

- **VarHintVal** (`double`, VA, "VarHintVal"): a value that a variable "is likely to take" in good solutions. WS, section "Variable Hints (Heuristic Guidance)": hints "affect the entire solution process", they "will affect the heuristics", and they also guide branching; low-quality hints cause "some wasted effort" but no "dramatic performance degradations".
- **VarHintPri** (`int`, default 0, VA, "VarHintPri"): relative confidence in a hint; larger means more confident. "Hint priorities are relative."
- **Start** (`double`, VA, "Start"): the MIP start; it "can be partially populated" and the solver tries to fill the missing values. WS, section "Providing a Feasible Solution (MIP Start)": a feasible start is accepted at once; an infeasible one is repaired if possible, else discarded. Several starts through NumStart and StartNumber. The recommended practice is to give values for integer and binary variables only (WS, "Best Practices").
- **Start vs hint.** WS: a MIP start gives "a single feasible solution"; hints are guidance for the whole search. Rule of thumb on the page: a known solution goes in Start, expected values go in hints.
- **StartNodeLimit** (PR, `int`, default -1, minimum -3): node limit for completing a partial start. -1 uses SubMIPNodes; -2 checks only full starts and ignores partial ones; -3 "shuts off MIP start processing entirely". **StartTimeLimit** and **StartWorkLimit** (PR, both `double`, default Infinity): limit the time or the work (deterministic) spent completing a partial start.

**Strategy parameters** (all PR, "Only affects mixed integer programming (MIP) models")

- **MIPFocus** (`int`, default 0, 0-3): 1 = find feasible solutions quickly; 2 = prove optimality; 3 = move a slow best bound.
- **Heuristics** (`double`, default 0.05, 0-1): fraction of runtime in MIP heuristics, "(so by default, we aim to spend 5% of runtime on heuristics)".
- **NoRelHeurTime / NoRelHeurWork** (`double`, default 0 each): time or work in the NoRel heuristic, which "searches for high-quality feasible solutions before solving the root relaxation". The time version is non-deterministic; the work version is deterministic. PG, section "Difficult Relaxations": NoRel "won't provide good lower bounds".
- **RINS** (`int`, default -1): frequency of RINS (Relaxation Induced Neighbourhood Search); 0 = off; n = every n-th node. PR advises trying MIPFocus and the ImproveStart parameters "before experimenting with this parameter".
- **ImproveStartTime / ImproveStartWork / ImproveStartNodes / ImproveStartGap** (`double`; defaults Infinity, Infinity, Infinity, 0.0): the moment (seconds, work units, nodes, relative gap) at which the solver "gives up on moving the best bound" and only seeks better solutions. For time, work and nodes the switch waits for a first feasible solution.
- **SubMIPNodes** (`int`, default 500): node limit of MIP-based heuristics such as RINS.
- **Cuts** (`int`, default -1, -1 to 3): global cut aggressiveness; 0 = off, 1 moderate, 2 aggressive, 3 very aggressive. Overridden by the parameters of single cut types.
- **CutPasses** (`int`, default -1): maximum number of root cut passes. Each pass "also applies heuristics and node probing" and "may launch parallel root helper threads"; with Cuts = 0 one cut loop iteration still runs, with probing, heuristics and root helpers. PR advises experimenting with this parameter when root cut passes take much time but have "little impact on the objective bound." **Not documented** as a way to start branching earlier: neither PR nor PG says so (PG does not mention CutPasses at all). That limiting it moves branching earlier is our inference from the definition.
- **MinRelNodes, PumpPasses, ZeroObjNodes**: PG, section "Heuristics": expensive heuristics "invoked at the end of the MIP root node", usually only when no feasible solution exists yet.
- **DegenMoves** (`int`, default -1): PR: set it to 0 if much time passes after the root relaxation and before the cuts or root heuristics start.
- **BranchDir** (`int`, default 0): which child first; PR: "rarely produces a significant benefit."

## 4. Decomposition

**Answer: the 13.0 manual offers no automatic Benders or Dantzig-Wolfe decomposition. It offers the means to build one (lazy constraints, user cuts, heuristic solutions from callbacks), plus automatic handling of independent sub-models (Disconnected).**

Where the words "decomposition", "Benders" and "Dantzig" were looked for, all for version 13.0 (13 Dec 2026), with no occurrence:

- the manual's table of contents (https://docs.gurobi.com/projects/optimizer/en/13.0/index.html): no page on decomposition;
- PR, all three parts of the page (258,922 characters);
- the Callbacks page, https://docs.gurobi.com/projects/optimizer/en/13.0/features/callbacks.html ;
- the Linear Constraint Attributes page, https://docs.gurobi.com/projects/optimizer/en/13.0/reference/attributes/constraintlinear.html ;
- the Distributed Optimization page, https://docs.gurobi.com/projects/optimizer/en/13.0/features/distributed.html ;
- the release notes, https://docs.gurobi.com/projects/optimizer/en/13.0/reference/releasenotes.html and its page "Additions, Changes and Removals", https://docs.gurobi.com/projects/optimizer/en/13.0/reference/releasenotes/changes.html ;
- the FAQ "Gurobi 13.0", https://www.gurobi.com/resources/faq/gurobi-13-0 .

Gurobi staff confirm the absence on the community forum (not the manual): "Gurobi currently does not support automatic Benders decomposition." (reply of 13 Feb 2025, https://support.gurobi.com/hc/en-us/community/posts/32566569511057-Gurobi-Built-in-Function-for-Bender-s-Decomposition); and "not a feature that we have chosen to implement" (reply of 15 Dec 2023, https://support.gurobi.com/hc/en-us/community/posts/20901834045585-Automatic-Benders-Decomposition-in-Gurobi).

**What Gurobi does decompose automatically**

- **Disconnected** (PR, `int`, default -1, -1 to 2): a model can be "made up of multiple, completely independent sub-models"; the parameter sets how hard Gurobi exploits this; 0 ignores it.
- **Distributed MIP** (Distributed Optimization page, section "Distributed MIP"): several machines "explore different parts of the tree"; this splits the search tree, not the model. Needs Remote Services or Instant Cloud.

**The means to build a decomposition**

- **Model.cbLazy** (Python Model page, https://docs.gurobi.com/projects/optimizer/en/13.0/reference/python/model.html , entry "Model.cbLazy"): only at `where` = MIPNODE or MIPSOL; meant for when the full constraint set is "too large to represent explicitly"; any call rejects the current solution; requires the parameter LazyConstraints = 1.
- **LazyConstraints** (PR, `int`, default 0): must be 1 for lazy constraints added in a callback; it makes Gurobi "avoid certain reductions and transformations"; not needed for the attribute Lazy.
- **Lazy attribute of a linear constraint** (Linear Constraint Attributes page, entry "Lazy", `int`, default 0): 1, 2, 3 = lazy constraint kept in a pool and pulled in when a feasible solution violates it (3 also at the root relaxation); -1 = user cut. User cuts "are not allowed to cut off integer-feasible solutions".
- **Model.cbCut** (Python Model page, entry "Model.cbCut"): only at `where` = MIPNODE; cuts "should be added sparingly"; set PreCrush = 1, else a cut may be "silently ignored".
- **PreCrush** (PR, `int`, default 0): shuts off a few presolve reductions so that user cuts can be moved to the presolved model.
- **Model.cbSetSolution / Model.cbUseSolution** (Python Model page): inject a (partial) heuristic solution from a callback; Gurobi completes the missing values.
- **Limit with concurrent MIP.** "Lazy constraints are not supported with concurrent MIP." (Concurrent Optimization page, section "Callbacks", https://docs.gurobi.com/projects/optimizer/en/13.0/features/concurrent.html).

**New in 13.0 that bears on our search** ("Additions, Changes and Removals", section "New Features" unless stated)

- NoRel now uses the variable hints, which may find solutions faster "in the neighborhood of the variable hint values."
- New parameter NoRelHeurSolutions (PR, `int`, default 0): NoRel stops after this many solutions.
- New parameters StartTimeLimit, StartWorkLimit, ImproveStartWork (section "Other Notable Changes").
- If ImproveStartTime or ImproveStartWork is reached during root processing, Gurobi "will now interrupt the root node processing" and goes to solution improvement (section "Other Notable Changes").
- The tuner now considers branching priorities and all given MIP starts.
- Threads accepts -1 (see Section 5).
- Release highlights: performance improvements "notably on MIP and MINLP", with no parameter change needed; no percentage on that page. The FAQ gives "~16% faster solves on difficult MIP models (>100s)".
- No new heuristic for partitions, no decomposition, nothing on symmetry in these pages.

## 5. Parallelism and the Threads parameter

**The parameter Threads** (PR, entry "Threads"): `int`, default 0, minimum -1, maximum 1024.

- It controls "parallel algorithms (concurrent LP, parallel barrier, parallel MIP, etc.)".
- 0 (automatic) uses about as many threads as virtual processors, with "a soft limit of 32 threads"; -1 uses all virtual processors, even beyond 32 (new in 13.0, release notes, "Additional Option for Thread Usage").
- **Guidance in PR.** Use all cores unless the machine is shared; then do not oversubscribe. Some MIP classes do better with fewer threads, "often all the way down to one thread": where the first solution found is almost always optimal "and that solution isn't found at the root". Fewer threads also when memory is tight: "Each thread can consume a significant amount of memory." More than 32 threads "may even hurt performance" (memory system saturation).
- **ThreadLimit** (PR, `int`, default 0 = no limit): an environment-level cap; it must be set in a `gurobi.env` file or on an empty environment.

**(a) Simplex.** Single-threaded. PG, section "Parallel solution" (continuous models): "Note that the simplex solvers can only use one thread". The knowledge-base article "Does using more threads make Gurobi faster?" (updated 27 Jun 2026, https://support.gurobi.com/hc/en-us/articles/360013419951-Does-using-more-threads-make-Gurobi-faster): "more threads will not make the simplex method any faster."

**(b) Barrier.** Parallel. PG, section "Parallel solution": Threads controls "the concurrent and parallel barrier algorithms"; by default they use all cores up to 32. The same knowledge-base article: "the matrix operation (ordering and factorization) is faster with more threads." The Barrier Logging page (https://docs.gurobi.com/projects/optimizer/en/13.0/concepts/logging/barrier.html) shows the thread count in the log but states no scaling.

**(c) Concurrent LP.** Concurrent Optimization page, section "Controlling Concurrent Optimization": with ConcurrentMethod = -1, thread 1 runs dual simplex, threads 2-4 run "a single parallel barrier solve", thread 5 runs primal simplex, and further threads go to barrier. With 4 threads: 1 for dual simplex and 3 for barrier. Gurobi reserves "the right to change our choices in the future".
- ConcurrentMethod (PR, `int`, default -1): 0 = barrier, dual and primal; 1 = barrier and dual; 2 = barrier and primal; 3 = dual and primal; evaluated only with Method = 3 or 4.
- Method (PR, `int`, default -1): -1 automatic, 0 primal, 1 dual, 2 barrier, 3 concurrent, 4 deterministic concurrent, 5 deterministic concurrent simplex (deprecated), 6 PDHG (new in 13.0). **For the MIP root relaxation the automatic choice is dual simplex**: "dual (Method=1) for the MIP root relaxation"; for a large root it "will often select deterministic concurrent (Method=4)". So, by default, the root LP of a MIP is not concurrent unless it is large.
- Determinism: Method = 3 is non-deterministic; Method = 4 is deterministic, "typically increases runtimes slightly" (Concurrent Optimization page, section "Determinism").
- NodeMethod (PR, `int`, default -1): algorithm for node relaxations; PG: changing it from dual simplex "is rarely beneficial".

**(d) MIP branch-and-bound.**
- Parallel tree search: PG, section "Most Important Parameters": "The Threads parameter controls the number of threads used by the parallel MIP solver." Each thread holds "a copy of the model" (PG, section "Reducing Memory Usage"; PR, entry "NodefileStart").
- Deterministic: the knowledge-base article "Is Gurobi deterministic?" (updated 1 Dec 2025, https://support.gurobi.com/hc/en-us/articles/360031636051-Is-Gurobi-deterministic): "you always get the same results with multiple threads", for the same model, parameters, version and computer. Exceptions: time limits, NoRelHeurTime, Method = -1 when it picks concurrent, and ConcurrentMIP. The 13.0 manual pages read state no such sentence for parallel MIP itself; the deterministic alternatives WorkLimit, NoRelHeurWork and StartWorkLimit are in PR.
- ConcurrentMIP (PR, `int`, default 1, max 64): n independent MIP solves with different settings; threads divided evenly (6 threads, ConcurrentMIP = 2: 3 each); "Concurrent MIP is not deterministic." No lazy constraints with it.
- Knowledge-base article "Does using more threads make Gurobi faster?": threads help when many nodes are needed; for a MIP solved at or near the root "more threads generally will not help much."
- Knowledge-base article "How does the Threads parameter affect memory usage in Gurobi?" (updated 19 Nov 2026, https://support.gurobi.com/hc/en-us/articles/42058344459409-Managing-Threads-and-Memory-Usage-in-Gurobi): one full model copy per worker thread; "performance gains frequently level off at far fewer than 32 threads"; "The optimal number of threads is highly model-dependent."

**(e) The root node of a MIP.**
- Root LP: dual simplex by default, so one thread, unless the root is large and Gurobi picks deterministic concurrent (see (c)).
- Root cut loop: each cut pass applies heuristics and node probing, and "may launch parallel root helper threads" (PR, "CutPasses"). This is the only statement in the 13.0 manual pages read on parallel work at the root besides the root LP. How many helper threads, and what they do, is not stated.
- NoRel: runs "before solving the root relaxation" (PR, "NoRelHeurTime"). The knowledge-base article "How do I use the No Relaxation (NoRel) heuristic?" (updated 16 Nov 2026, https://support.gurobi.com/hc/en-us/articles/30992739009553-How-do-I-use-the-No-Relaxation-NoRel-heuristic) says "Sub-MIPs can be solved in parallel", so NoRel scales with threads. The article is written for Gurobi 14 (it describes the Gurobi 14 parameter NoRelTreeHeur); whether the parallel sub-MIPs hold in 13.0 is not stated there.
- Root heuristics: PG, section "Heuristics": MinRelNodes, PumpPasses and ZeroObjNodes run at the end of the root. No thread count is stated for root heuristics.

## 6. Symmetry

- **The parameter Symmetry** (PR, entry "Symmetry"): `int`, default -1, -1 to 2. "Controls symmetry detection." -1 automatic, 0 off, 1 conservative, 2 aggressive. It acts on "presolve, the MIP tree search, and the LP solution process". PR: changing it "rarely produces a significant benefit". PG, section "Additional Parameters": "The default value usually works well."
- **What "aggressive" does.** Not stated in the 13.0 manual. A Gurobi staff reply on the community forum (3 Sep 2019, https://support.gurobi.com/hc/en-us/community/posts/360050295511-Symmetry-Breaking-Algorithm-in-Gurobi; marked as possibly out of date by staff in 2025): "We use orbital fixing plus orbital probing."; the parameter adjusts limits on the effort for detecting symmetries, and decides whether "at local nodes we just use the stabilizer or calculate the symmetries from scratch"; the latter "is very expensive" but sometimes helps on massively symmetric models. This is a forum account for an old version, not documentation.
- **Interaction with user symmetry-breaking constraints.** No statement in PR, PG or the release notes of 13.0 (searched 13 Dec 2026). The manual does not say whether user constraints reduce the detected symmetry group, or whether Symmetry should be changed when such constraints are added.

## Evidence basis and pages not read

- **How the pages were read.** With the fetch tool, which passes each page through an extraction model. The quotes above are verbatim as that model returned them, in fragments under 15 words or so; the long pages were read by targeted passes, entry by entry, not as one raw text.
- **Read in full (for the entries named above):** VA (entries BranchPriority, Partition, Start, VarHintVal, VarHintPri); PR, all three parts (characters 0-258,922), for every entry cited and for the search of the words "Benders", "decomposition", "Dantzig", "partition", "symmetry" and for thread-related entries; PG; WS (sections on the MIP start and on hints); the Concurrent Optimization, Callbacks, Distributed Optimization, Linear Constraint Attributes (entry Lazy), MIP Logging and Barrier Logging pages; the release notes and "Additions, Changes and Removals"; the FAQ "Gurobi 13.0".
- **Read in part:** the Python Model page, characters 0-200,000 of 247,022 (the entries cbCut, cbLazy, cbSetSolution, cbUseSolution are inside this part).
- **Not the manual:** four knowledge-base articles of support.gurobi.com (official Gurobi pages, not versioned; cited with their update dates) and three community-forum threads with Gurobi staff replies (cited as forum statements only).
- **Version.** All manual pages are the 13.0 pages. The "current" manual now documents 14.0 ("This is the manual for version 14.0", https://docs.gurobi.com/projects/optimizer/en/current/index.html, 13 Dec 2026), so "current" links must not be used for 13.0 facts.
- **Not read: the slide deck "What's New in Gurobi 13.0"** (PDF, https://cdn.gurobi.com/wp-content/uploads/2512-Whats-New-in-V13-English.pdf and a dated variant 2025-11-25_Whats-New-in-V13.pdf). A search summary claims that it says 13.0 lets improvement heuristics (RINS, NoRel and the partition heuristic) start from infeasible integer solutions when no incumbent exists. This is a lead only: no page read here states it. It matters for Section 2, because the partition heuristic fixes variables at the incumbent. Not opened because it is a PDF file download, outside this brief.
- **Not read:** the report page "What's New in Gurobi 13.0", https://www.gurobi.com/resources/reports/what-s-new-in-gurobi-13-0 (seen only as a search result).

## What this means for our model (our reading)

These bullets are our reading of the facts above, not statements of the documentation.

- **(i) Depot and intervention binaries first.** Set BranchPriority higher on these binaries than on every other integer variable (for example 2 for intervention binaries, 1 for depot binaries, 0 elsewhere). Only the order matters ("larger values always take priority"); ties fall back to VarBranch. Gurobi says nothing on presolve: a binary that presolve removes or aggregates may lose its priority, so check the effect in the log (node count, bound) rather than assume it.
- **(i, continued) Use the feasible start twice.** Give the feasible schedule as Start (accepted at once if feasible) and its binary values as VarHintVal, with higher VarHintPri on the depot and intervention binaries. Hints act on heuristics and branching for the whole search, and in 13.0 also on NoRel. A start and hints serve different purposes, so both can be set.
- **(ii) Partition by bus class or by quarter.** Set Partition = k on the integer variables of part k (bus class k, or quarter k = 1..4). Leave -1 only on variables that must stay at the incumbent. Set 0 on the continuous variables (states, flows), because a variable outside a sub-MIP is fixed to its incumbent value, and fixed states at a quarter boundary would leave little room to change. The documentation does not restrict Partition to integer variables.
- **(ii, continued) Where to run it.** The heuristic needs an incumbent, and our model has a feasible start. So set PartitionPlace = 31 (default 15 plus 16, "before the root relaxation") to improve the start before the root LP, or 16 + 8 + 4 = 28 to keep it at the root only. The node limit of each sub-MIP is not documented; SubMIPNodes (500) is stated only for "MIP-based heuristics (such as RINS)".
- **(iii) Threads at the root.** No parameter sets one thread count for the root and another for the tree: Threads applies to the whole solve. With the default Method, the root LP of a MIP is dual simplex, which uses one thread, unless the root is large. If the root LP is slow, set Method = 2 (parallel barrier) or Method = 4 (deterministic concurrent; with the default ConcurrentMethod, thread 1 runs dual simplex and threads 2-4 and beyond run barrier), so that the other threads work at the root.
- **(iii, continued) Threads in the tree.** Parallel tree search uses all Threads, with one model copy per thread. Gurobi's own guidance points to a moderate count: gains "level off at far fewer than 32 threads". For a model whose start is already good and whose search is long, compare a few counts (for example 8, 16, 32) on a short deterministic run (WorkLimit) before a long one.
- **Root length.** Limiting CutPasses is not documented as a way to branch earlier; PR only advises trying it when cut passes barely move the bound. 13.0 adds a documented route: ImproveStartTime or ImproveStartWork, if reached during the root, interrupts the root and moves to solution improvement (but then the bound stops moving).
- **Determinism and symmetry.** For reproducible runs, avoid Method = 3, ConcurrentMIP and time limits; use Method = 4, WorkLimit, NoRelHeurWork and StartWorkLimit. Keep Symmetry at -1 with our symmetry rows, since Gurobi documents no interaction with user symmetry-breaking constraints; try Symmetry = 0 only as a measured experiment.
