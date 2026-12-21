# Records of the merge of `lore` and `main` (2026)

This folder records the merge of the branches `lore` and `main`. The merge was finished on 8 Nov 2026.
The files are kept for reference. They do not describe the current code.

## Content

| Path | What it holds |
|---|---|
| `lore-vs-main.md` | the comparison of the two branches (30 Sep 2026) |
| `decisions.md` | the user's choice for each difference between the branches |
| `code_plan.md` | the plan for the code of the merged package |
| `documents_plan.md` | the plan for the spec, the scoping document and the README |
| `spec_scoping_map.md` | the map of the 145 blocks moved from the spec to `scoping.tex` |
| `wp1_removals.md` | the removals and the repository hygiene of work packages 1 and 2 |
| `wp8_legacy_inventory.md` | the inventory of the earlier tests and scripts, work package 8 |
| `wp8_defects.md` | the defects found in work package 8 |
| `tightness_check.md` | the check of the tightness of the one-sided rows by full enumeration of schedules (8 Nov 2026) |
| `style_reference_spec_v03.tex` | version 0.3 of the spec, the style model for `spec/spec.tex` |
| `reports/` | four detailed comparison reports of the branches (areas A to D), cited by file and line |
| `reports/A_core.md` | area A: the core pipeline and the optimisation formulation |
| `reports/B_models.md` | area B: the degradation models |
| `reports/C_tooling.md` | area C: tooling, plotting, validation, tests, experiments and data files |
| `reports/D_documents.md` | area D: the documents (spec, scoping, README) |
| `analysis/` | the analyses of the Gamma and inverse Gaussian models, and `scripts/scoping_checks`, the scripts cited in `scoping.tex` |
| `analysis/gamma.md` | is the Gamma formulation of `lore` and of `main` safe: checks S1 to S5 |
| `analysis/gamma_literature.md` | the literature on extremal tails of weighted sums of independent Gamma variables |
| `analysis/gamma_sharp.md` | the sharp safe cap over the class of weighted Gamma sums (checks T1 to T4) |
| `analysis/gamma_unimodal.md` | the literature check on the unimodality of sums of independent Gamma variables |
| `analysis/inverse_gaussian.md` | is the inverse Gaussian formulation safe: checks S1 to S4 |
| `analysis/scripts/gamma/` | the scripts of `gamma.md`: `gamma_lib.py` (tail library), `main_base.py`, `main_calibration.py` and `main_config.py` (replicas of `main`), `s0_lib_check.py`, `s1_common_rate.py`, `s2_main_calibration.py`, `s2b_mix_within_mstar.py`, `s3_ardinf.py`, `s3b_periodic.py`, `s3c_main_same_example.py`, `s4_ard1.py`, `s5_icx_proposal.py` (checks S0 to S5), and `prof2.py`, `prof_s2.py` (timing); each check writes its `s*_output.txt` (`s0_output.txt`, `s1_output.txt`, `s2_output.txt`, `s2b_output.txt`, `s3_output.txt`, `s3b_output.txt`, `s3c_output.txt`, `s4_output.txt`, `s5_output.txt`) |
| `analysis/scripts/gamma_lit/check_mapping.py` | the check of the reading of Theorem 1 of Roosta-Khorasani and Székely (2015) |
| `analysis/scripts/gamma_sharp/` | the scripts of `gamma_sharp.md`: `gamma_lib.py`, `sharp_lib.py` (libraries), `t0_lib_check.py`, `t1a_first_order.py`, `t1b_global_search.py`, `t1c_one_term.py`, `t1d_unimodal.py`, `t2_table.py` (checks T0 to T2); the outputs are `t0_output.txt`, `t1a_output.txt`, `t1b_output_0.001.txt`, `t1b_output_0.01.txt`, `t1b_output_0.1.txt`, `t1c_output.txt`, `t1d_output.txt`, `t2_output.txt` |
| `analysis/scripts/ig/` | the scripts of `inverse_gaussian.md`: `iglib.py` (library), `s0_selftest.py`, `s1_accumulation.py`, `s1b_threshold.py`, `s1c_eta_threshold.py`, `s2_fixed_xi.py`, `s2b_fixed_xi_scan.py`, `s2c_counterexample.py`, `s3_monotone_loop.py`, `s4_safe_caps.py`, `s4b_extra.py`; the outputs are `s0_out.txt`, `s1_out.txt`, `s1b_out.txt`, `s1c_out.txt`, `s2_out.txt`, `s2b_out.txt`, `s2c_out.txt`, `s3_out.txt`, `s4_out.txt`, `s4b_out.txt` |
| `analysis/scripts/scoping_checks/` | the checks of numerical claims of `scoping.tex` (Route-I bounds), with its own `README.md`: `loop_routeI_instance.py`, `refine_pwl_tightening.py`, `refine_schedule_support.py`, `tail_experiment.py` and their outputs `loop_routeI_instance_output.txt`, `refine_pwl_tightening_output.txt`, `refine_schedule_support_output.txt`, `tail_experiment_output.txt` |
| `analysis/scripts/scoping_checks/miner/` | the checks of the random fatigue life in the Palmgren-Miner rule: `miner_a_inverse_moments.py`, `miner_b_schedule_loop.py`, `miner_c_dichotomy.py` and their outputs `miner_a_inverse_moments_output.txt`, `miner_b_schedule_loop_output.txt`, `miner_c_dichotomy_output.txt`, with its own `README.md` |
| `analysis/scripts/verify_gamma/check.py` | the cap and the Monte Carlo checks of the worked examples S2 and S3 of `gamma.md` |
| `analysis/scripts/verify_gamma_sharp/` | Claude's independent checks of `gamma_sharp.md`: `check.py`, `above_t1_check.py`, `single_peak_check.py`, `two_rates.py` and their outputs `check_output.txt`, `above_t1_check_output.txt`, `single_peak_check_output.txt`, `two_rates_output.txt` |
| `analysis/scripts/verify_ig/check.py` | the check of the caps of `lore` against the true tail for inverse Gaussian laws (S1, S4 of `inverse_gaussian.md`) |
| `step3/` | the merged review of the code against the spec (step 3) and the plan for the tighter loop rows |
| `step3/merged_review.md` | the merged review of the code against the spec, with the user's decisions (8 Nov 2026) |
| `step3/start_of_repetition_plan.md` | the plan for the tighter loop rows (start of the repetition) |

## What is not here

The working records of the merge were removed. They are the plans of work packages 4 to 8, the progress
files and scripts of the agents, the spec fragments and builds, and the reports of steps 3 and 4.
They are in git history at commit 18c8a64 (branch `lore`).
