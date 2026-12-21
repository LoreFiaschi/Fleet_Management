# CLAUDE.md

Overview for Claude Code (claude.ai/code). The long instructions of earlier sessions, with the architecture of the code, are in `records/project_history.md`.

## What this project is

- A Python library, `fleet_management`, that schedules a fleet of vehicles (for example city buses) over a time horizon. Each vehicle has `L` components that degrade stochastically and can be repaired or replaced. The schedule is a mixed-integer program built and solved with Gurobi (`gurobipy`).
- Details: `records/project_history.md`, section "Architecture" (pipeline, shared model, the five models, the rows, tools, how to add a model).
- **Scope of the case study:** battery-electric city buses of the VBZ garage Hardau, eight lines (31, 89, 70, 67, 83, 99, 76, 42), three components (traction battery, tires, inverter). See `scoping.tex`, paragraph "Choice of the case study", and `case_study/zurich_depot_and_lines.md`, section 8. A simulator that validates a schedule exists: package `simulator/` (see `scoping.tex`, subsection "Simulation for validation", and `simulator/README.md`).

## Standing instructions

- **Spec and scoping hold different things; each piece of information lives in exactly one of them** (user, 26 Oct 2026: *"spec.tex must contain only exactly what is implemented (or going to be implemented). It is not verbose, there are no long explanations, no theorems, etc. All these stuff must belong to scoping file. There the aim of the project is given, and all the background info and choice explanations are provided."*). `spec/spec.tex` is the Software Design Document (what the code does); `scoping.tex` holds the aim, background, literature, derivations and reasons. Edit the two together. Details: `records/project_history.md`, section "What this project is".
- **Euler:** read `EULER.md` before any work on Euler (user's workflow, 7 Nov 2026). Sonnet agents do the work there; the main session plans, submits jobs and checks results. The workstation has no Gurobi: tests run on Euler.
- **Agents:** the global rule `~/.claude/rules/subagents.md` holds the choice of models, the briefs and the limits (Sonnet for work on code with a detailed brief; never Haiku or a Fable model; no sub-agents of sub-agents).
- **Removals** go to the Recycle Bin, never a hard delete (global rules `~/.claude/rules/documents.md` and `windows-workstation.md`).
- **Confidential data of the Zurich digital twin** (user, 13 Dec 2026: *"no information about the data can be shared publicly, not even with GitHub [...] Use the proper measure to avoid sharing that info (still use it for the study)"*; data agreement of 2 Dec 2026). The model files stay in the twin repository's git-ignored data folder and are read in place; their path goes only into a git-ignored `*.local.yaml`. Everything derived from them goes only into the git-ignored `confidential/`, whose `REGISTER.md` holds the agreement's terms, the measures and the list of every copy (to delete or return at the end). Committed files hold rules and results, never values of the model; tests use synthetic data. Claude and its subagents may read the data (user, 13 Dec 2026: *"Nothing must leave me and you publicly (through github for instance)"*); nothing of the data goes into a web request, a public post or a commit. A copy on Euler goes into a folder readable by the owner only (`chmod 700`) and into the register.
- **To-do list:** `Things to change.txt`.

## Commands

```bash
pip install -e ".[dev]"                 # editable install with pytest (needs a Gurobi licence to solve)
pip install -e ".[dev,dashboard]"       # also streamlit, for the dashboards
python -m pytest tests -v               # full suite
python -m pytest tests/<file>.py::<test_name> -v    # one test
python remote_smoke_test.py [--no-pytest] [--dry-run] [--out-dir DIR]
python -m streamlit run src/fleet_management/validator_dashboard.py     # a dashboard
```

Details: `records/project_history.md`, section "Commands".

## Current state

| Item | State |
|---|---|
| Specification | `spec/spec.tex`, version 2.4 |
| Scoping document | `scoping.tex`, restructured in the project-scoping layout; removed parts in `scoping_archive.tex` |
| Case study | the VBZ garage Hardau (see above); dossiers, line tables and scripts in `case_study/`. A weekly instance (`case_study/scripts/instance/`, design in `case_study/instance_design.md`) has linear rows (inverter Chernoff row), damage in percent of its limit, and a rotation schedule as a feasible start; runs in `results/case_runs/` (git-ignored). Solver state (overnight campaign of 14-15 Dec 2026, `experiments/campaign_2026-12-14/campaign_plan.tex`, runs in `EULER.md`): with the cost tie-break between identical buses, the root LP of the strong rows (V3+) solves, the search leaves the root after about 4 hours, and with the feasibility focus (`--fast`) the best gap is about 16 % (15.8 % with the ordering rows O1, follow-up runs of 15 Dec 2026); the tree is slow (a few nodes per hour); the best schedule costs about 6 % less than the start. Open points: `Things to change.txt`, item "Gap of the weekly case-study solve". Since 21 Dec 2026 the generator applies the heating rule of the MAN types (no electric heating below 7 C): base instance `week65f.h5` (`week65e.h5` kept for the solver results above), and calibrated instances `week65f_cal_{mean,quantile,max}.h5` in the confidential folder on Euler (`EULER.md`) |
| Simulator for validating a schedule | exists: `simulator/`, `spec/simulator_spec.tex` version 0.17, steps 1-10 (blocks to degradation calibration); runs on the eight lines in `EULER.md` |
| Merge of the branches `lore` and `main` | done; records in `archive/merge-2026/`, not a guide to the current code |

## Folders and files

| Path | Content |
|---|---|
| `src/fleet_management/` | the package; dashboards in `validator_dashboard.py` and in `validation/` (`dashboard_inspector.py`, `dashboard_gamma.py`) |
| `tests/` | the pytest suite; `tests/data/` fixtures; `tests/reference_model.py` is the reference model (oracle) |
| `remote_smoke_test.py`, `examples/smoke/` | the smoke test and the inputs of its 12 scenarios |
| `examples/regression/` | six check scripts, reference inputs, `RegressionREADME.md` |
| `experiments/` | experiments: inputs, runners, job scripts; `campaign_2026-12-14/` holds the overnight campaign (plan, scripts, test data) |
| `euler/`, `EULER.md` | Slurm jobs and environment scripts; the user's guide to the cluster |
| `input/` | one Euler input, `gamma_horizon_euler_convergence.yaml` |
| `results/` | git-ignored outputs; `validator_tests/` holds test fixtures |
| `scoping.tex`, `scoping.pdf`, `scoping_bib.bib` | the research scoping document |
| `scoping_archive.tex` | the parts removed from the scoping document |
| `spec/` | `spec.tex` (the library), `simulator_spec.tex` (the simulator, version 0.17), `references.bib` |
| `simulator/` | the simulator package (steps 1-10 of the simulation chain), its README, tests and Euler jobs |
| `reports/` | `solver_improvements.tex`: the improvements to the solve of the weekly instance, why and what they gave |
| `case_study/` | the case study: dossiers, line tables, `scripts/` with its README |
| `literature/` | local PDFs, git-ignored |
| `records/` | the log of the polish (`polish_2026-12-15.md`), the log of the work without supervision of 21 Dec 2026 (`autonomous_2026-12-21.md`), `project_history.md`, `symmetry_options.md` (notes on the symmetries of the schedule; the scoping document holds the current text, the corrections are in `reading_symmetry.md`), reading records (`gurobi13_reading.md`: Gurobi 13; `reading_fleet_methods.md`, `reading_fleet_applications.md`: degradation-aware fleets; `reading_symmetry.md`: symmetry in integer programming; `reading_gamma_tails.md`: tail bounds of weighted sums of Gamma variables), and `gamma_groups/` (the Gamma cap with several rate groups: plan, results, numerical checks) |
| `lean-audit/gamma-groups/` | the Lean 4 audit of the Gamma cap with several rate groups (skill `lean-audit`): the checked Lean file, `lean_check.json`, the report in `report/`, the working notes |
| `archive/merge-2026/` | records of the merge of `lore` and `main` |
| `Things to change.txt` | the to-do list |
