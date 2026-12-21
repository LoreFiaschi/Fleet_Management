"""Periodic depot-rotation schedule for the weekly case-study instance, written as a warm-start source.

Usage: python rotation_start.py INPUT [--out SOURCE.npz] [--report REPORT.md] [--no-gamma-tail]
                                [--policy default|repairs-as-needed] [--visits equal|by-need] [--improve]
                                [--mission-weight W] [--tire-share S]

A command-line wrapper of the library module ``fleet_management.rotation_warm_start`` (the construction, its policies and
the improvement step are described there). Needs numpy and scipy only (no Gurobi). The source holds H1, H2, x, m, r,
r_cycles and the request complete_binary_start; solve_case.py --start reads it (mode "start"), and
solve_case.py --rotation-start builds the same start (with the improvement step) from the input. The checks reuse the
reference trajectory of the library (greedy_warm_start) and the structural validator (validation.validator.check_result).

The wrapper writes the source and a report with the construction, the structure, the interventions, the objective and the
checks of the case study. Without --improve the schedule is the construction alone (the default policy gives the schedule
of the first version of this script); with --improve the improvement step follows.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
try:
    import fleet_management  # noqa: F401
except ImportError:
    sys.path.insert(0, str(REPO / "src"))

from fleet_management.config import load_config, read_input
from fleet_management.greedy_warm_start import _profiles
from fleet_management.rotation_warm_start import (  # noqa: F401  (re-exported: the tests and simulator/plot.py use them)
    IMPROVE_TIME_LIMIT, POLICIES, SAFETY, THETA, VISITS, PENALTY, Intervention, build_rotation, check_schedule, component_init,
    component_ratios, component_split, cost_breakdown, counts, improve_schedule, library_loop_excess, mode_weights,
    result_from_schedule, run_cell, structure_checks, visit_weeks, y_rise)


# ===========================================================================
# Output and command line
# ===========================================================================
def write_source(path: Path, sched) -> None:
    """The warm-start source as a .npz (keys of the spec: H1, H2, x, m, r, r_cycles, complete_binary_start)."""
    source = sched.source()
    np.savez(path, **{k: np.asarray(v) for k, v in source.items()})


def gamma_checks(cfg, result, tail: bool) -> list[str]:
    """The Gamma replay validator (and, if ``tail``, the exact tail-bound validator); no Gurobi needed."""
    lines = []
    try:
        from fleet_management.degradation_model.gamma_utils.gamma_replay_validator import (
            validate_gamma_replay_schedule)
        replay = validate_gamma_replay_schedule(cfg, result, tolerance=1e-6)
        lines.append(f"Gamma replay validator: valid = {replay['valid']}, repairs {replay['repairs']}, "
                     f"replacements {replay['replacements']}, global violations {list(replay['global_violations'])}, "
                     f"violations {len(replay['violations'])}, maximum errors {dict(replay['maximum_errors'])}")
        if tail:
            from fleet_management.degradation_model.gamma_utils.gamma_tail_validator import (
                validate_gamma_tail_bound_schedule)
            exact = validate_gamma_tail_bound_schedule(cfg, result, tolerance=1e-6, include_steps=False)
            keys = {k: exact[k] for k in exact if not isinstance(exact[k], (list, dict, np.ndarray))}
            lines.append(f"Gamma exact tail validator: {keys}")
    except Exception as exc:                      # report, do not stop
        lines.append(f"Gamma validators did not run: {type(exc).__name__}: {exc}")
    return lines


def report_text(cfg, input_path, source_path, sched, info, runs, notes, result, validator, profiles, tail_lines,
                policy="default", mission_weight=0.0, tire_share=1.0, visits="equal") -> str:
    F, H1 = cfg.F, cfg.H1
    geo = info["geometry"]
    st = structure_checks(cfg, sched, info)
    cost = cost_breakdown(cfg, result)
    cnt = counts(cfg, sched)
    ratios = component_ratios(cfg, runs)
    rises = y_rise(cfg, runs, profiles)
    lib_loop = library_loop_excess(cfg, sched, profiles)
    c_cycles = int(np.max(cfg.cycles))
    items = ["b"] + [f"b + {geo.spacing * q}" for q in range(1, geo.visits)]
    places = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
    out = []
    w = out.append
    w("# Depot-rotation start for the weekly case study")
    w("")
    w(f"Input `{Path(input_path).name}` (F = {F}, M = {cfg.M}, L = {cfg.L}, H1 = {H1}, H2 = {cfg.H2}). "
      f"Source `{Path(source_path).name}` (keys H1, H2, x, m, r, r_cycles, complete_binary_start). "
      "Built by `case_study/scripts/instance/rotation_start.py` with `fleet_management.rotation_warm_start`; "
      "no Gurobi is used.")
    w("")
    w("## 1. Construction")
    w("")
    if visits == "equal":
        w(f"- Lanes: the {geo.lanes} free slots of a week (F minus the demand) are {geo.lanes} lanes of {geo.period} weeks. "
          f"Place b of a lane visits at the weeks {places} of the cycle that starts at the first transitory "
          f"week (week k = 0); the transitory week t is the week {geo.period} - {H1} + t of the year, so the visits repeat with "
          f"the period {geo.period}.")
        w("- Order: rank by time to cap = (cap - state at start) / (largest weekly increment over the eligible lines), "
          f"the smallest first (over the cells with a cap row). Rank r goes to lane r mod {geo.lanes}, place r div {geo.lanes}.")
    else:
        w(f"- Visits by need (option --visits by-need): {geo.lanes} lanes of {geo.period} weeks, {geo.lanes * geo.period} depot "
          "weeks a year. The need of a bus is the visits per year that its binding cell needs (renewed cell: H2 x increment / "
          "(cap - new state); repairable cell: H2 x increment / (cap x (1 - repair factor)), or with the replacement if "
          "that is longer; the increment is the weekly mean over the lines that the bus may serve, weighted by their "
          "demand). The depot weeks are shared in proportion to the needs: from one visit each, every further visit goes "
          "to the bus with the largest need per visit. The visits of a bus are spread evenly over the year (target gap H2 / visits), each at the nearest free "
          "lane-week, the buses with the most visits first.")
    w("- Missions: a minimum-cost assignment per week (0 for keeping the line, 1 for a change, 0.5 after a depot or "
      f"idle week) plus {PENALTY:g} x max(0, projected state of the cells renewed at every visit at the next visit / cap "
      f"- {THETA:g}).")
    w("- Interventions: every cell with one cycle that may be replaced (the tires) is replaced at every visit; every other "
      "cell that may be repaired (the battery) is repaired at every visit (shared by the cycles); a cell with several "
      "cycles that may be replaced (the inverter, and the battery) is replaced at the last visit before the cap "
      f"({SAFETY:g} x cap), by a forward simulation of the {c_cycles} chained cycles; where that plan does not close "
      "the loop row, also at the last visit of the last cycle (listed under the adjustments).")
    w("- Start of the repetitions: the loop rows are y >= s_H1 and s_T <= y (spec, Loop Constraint). The operating "
      "phase is run from y, the smallest value with y >= s_H1 and s_T(y) <= y (a fixed point), with the library's "
      "reference trajectory on the operating weeks.")
    if policy != "default":
        w(f"- Policy `{policy}` (option --policy; the default policy is the construction above). For every cell that is "
          "renewed at every visit and every repairable cell with several cycles, the actions at the operating visits "
          "(nothing, a repair, a replacement; the repairable cell only nothing or a repair) are searched exhaustively; "
          f"the cell is run with the reference trajectory and the cheapest plan whose states stay below {SAFETY:g} x cap, "
          "with a settled loop, is kept (cost = C_R x mean removed + C_rep x replacements, mean over the cycles). The "
          "transitory visits keep the default plan.")
        if mission_weight > 0.0:
            w(f"- Missions: the cost of a pair also has {mission_weight:g} x the damage cost of the week (repairable cell: "
              f"C_R x increment; other cells: C_rep / cap x increment, renewed cells x {tire_share:g}).")
    if info.get("improvement") is not None:
        imp = info["improvement"]
        w("- Improvement step (option --improve): one pass over the interventions of every cell. Each is removed, or moved to "
          "a later visit of the same bus, if the cell then settles, its reliability row holds and its cost in the "
          f"objective decreases: {imp['trials']} trials, {imp['removed']} interventions removed, {imp['moved']} moved, "
          f"cost down by {imp['gain']:,.0f} in {imp['seconds']:.1f} s.")
    w("")
    w("### Visits per class of buses (a class: equal eligibility, costs and need)")
    w("")
    w("| Class | Buses | Need (visits per year) | Visits per year | Shortfall (sum over the buses) | Largest gap (weeks) |")
    w("|---|---|---|---|---|---|")
    for c in info["visit_summary"]:
        w(f"| {c['class']} | {c['buses']} | {c['need']:.2f} | {c['visits']:.2f} | {c['shortfall']:.2f} | {c['largest_gap']} |")
    w("")
    if visits == "equal":
        w("### Lanes (bus numbers 1-based; place = b; first visit = week k + 1)")
        w("")
        w("| Lane | Buses | Places | Spare weeks (slots without a bus) |")
        w("|---|---|---|---|")
        for a, buses in enumerate(info["lanes"]):
            used = set()
            for b in range(len(buses)):
                used |= set(visit_weeks(b, geo))
            spare = [k + 1 for k in range(geo.period) if k not in used]
            w(f"| {a + 1} | {len(buses)} | 0-{len(buses) - 1} | {', '.join(map(str, spare))} |")
        w("")
        w("| Lane | Place order of the buses (bus: first visit week) |")
        w("|---|---|")
        for a, buses in enumerate(info["lanes"]):
            w(f"| {a + 1} | " + ", ".join(f"{i + 1}: {b + 1}" for b, i in enumerate(buses)) + " |")
        w("")
    else:
        w("### Calendar (bus numbers 1-based; the weeks of the visits, with the lane in brackets)")
        w("")
        w("| Bus | Visits | Weeks (lane) |")
        w("|---|---|---|")
        for i, calendar in enumerate(info["calendar"]):
            w(f"| {i + 1} | {len(calendar)} | " + ", ".join(f"{k + 1} ({a + 1})" for k, a in calendar) + " |")
        w("")
    w("### Adjustments")
    w("")
    if notes:
        for n in notes:
            w(f"- {n}")
    else:
        w("- none")
    w("")
    w("## 2. Structure")
    w("")
    w("| Check | Value |")
    w("|---|---|")
    w(f"| demand of every mission met in every week | {st['demand_met_every_week']} |")
    w(f"| buses in the depot per week (min, max) | {st['min_depot_per_week']}, {st['max_depot_per_week']} |")
    w(f"| buses not on a mission per week (min, max) | {st['free_buses_per_week_min_max']} |")
    w(f"| visits per bus and year (min, max) | {st['min_visits_per_year']}, {st['max_visits_per_year']} |")
    w(f"| largest cyclic gap between two visits of a bus (weeks) | {st['max_cyclic_gap']} |")
    w("")
    w("## 3. Interventions")
    w("")
    w("| Component | Repairs transitory | Repairs per year | Replacements transitory | Replacements cycle 1 | "
      "Replacements, all cycles | Cycles |")
    w("|---|---|---|---|---|---|---|")
    for name, c in cnt.items():
        w(f"| {name} | {c['repairs_transitory']} | {c['repairs_year']} | {c['replacements_transitory']} | "
          f"{c['replacements_year_cycle1']} | {c['replacements_all_cycles']} | {c['cycles']} |")
    w("")
    w("## 4. Objective (spec Eqs. a_daycost, cy_cost, a_objective)")
    w("")
    mode = cfg.options["objective_mode"]
    E = cost["E"]
    if mode == "evaluation_total":
        w(f"Mode `{mode}`, E = {E}: J = J_init + (E - H1) / H2 x J_op = {result['objective']:,.0f} EUR over E weeks "
          f"(recomputed by the validator); **{cost['per_week_E']:.2f} EUR per week** (J / E). "
          f"J_init = {cost['init']:,.0f}, (E - H1) / H2 x J_op = {(E - H1) / cfg.H2 * cost['year']:,.0f}.")
    else:
        w(f"Mode `{mode}`: objective = {result['objective']:.2f} (recomputed by the validator).")
    w("")
    w("One operating year (J_op, the mean cost of one repetition) and the transitory phase (J_init):")
    w("")
    w("| Term | EUR per operating year | EUR in the transitory phase |")
    w("|---|---|---|")
    w(f"| depot weeks (C_M = {cfg.C_M:g} x {int(sched.x[:, 0, H1:].sum())} operating, "
      f"{int(sched.x[:, 0, :H1].sum())} transitory) | {cost['depot']:,.0f} | {cost['init_depot']:,.0f} |")
    w(f"| repairs (C_R x mean removed, mean over the cycles in the year) | {cost['repair']:,.0f} | {cost['init_repair']:,.0f} |")
    w(f"| replacements (C_rep x number, mean over the cycles in the year) | {cost['replacement']:,.0f} | "
      f"{cost['init_replacement']:,.0f} |")
    w(f"| total | {cost['year']:,.0f} | {cost['init']:,.0f} |")
    w("")
    if policy != "default" or info.get("improvement") is not None:
        split = component_split(cfg, result)
        init = component_init(cfg, result)
        if mode == "evaluation_total":
            f_op = (E - H1) / cfg.H2 / E          # EUR per operating year -> EUR per week of E
            f_in = 1.0 / E
            w("The same terms in EUR per week of the evaluation horizon (operating terms x (E - H1) / H2 / E, "
              "transitory terms / E; the depot weeks are not split by component); the rows add up to J / E:")
            w("")
            w("| Term | EUR per week |")
            w("|---|---|")
            w(f"| operating: depot weeks | {cost['depot'] * f_op:,.0f} |")
            for l in range(cfg.L):
                w(f"| operating, {cfg.component_names[l]}: repairs | {split[l, 0] * cfg.H2 * f_op:,.0f} |")
                w(f"| operating, {cfg.component_names[l]}: replacements | {split[l, 1] * cfg.H2 * f_op:,.0f} |")
            w(f"| transitory: depot weeks | {cost['init_depot'] * f_in:,.0f} |")
            for l in range(cfg.L):
                w(f"| transitory, {cfg.component_names[l]}: repairs | {init[l, 0] * f_in:,.0f} |")
                w(f"| transitory, {cfg.component_names[l]}: replacements | {init[l, 1] * f_in:,.0f} |")
            w(f"| total | {cost['per_week_E']:,.0f} |")
        else:
            w("The same terms per week and per component (the depot weeks are not split):")
            w("")
            w("| Term | EUR per week |")
            w("|---|---|")
            w(f"| depot weeks | {cost['depot'] / cfg.H2:,.0f} |")
            for l in range(cfg.L):
                w(f"| {cfg.component_names[l]}: repairs | {split[l, 0]:,.0f} |")
                w(f"| {cfg.component_names[l]}: replacements | {split[l, 1]:,.0f} |")
            w(f"| total | {cost['per_week']:,.0f} |")
        w("")
    w("## 5. Reliability and loop (reference trajectory)")
    w("")
    w("| Component | Largest state / cap | Bus | Cells above 1 | Cells not settled | Cells with y above s_H1 | "
      "Largest rise of y |")
    w("|---|---|---|---|---|---|---|")
    for r, s in zip(ratios, rises):
        w(f"| {r['component']} | {r['max_ratio']:.4f} | {r['bus']} | {r['cells_above_1']} | {r['not_converged']} | "
          f"{s['cells_with_y_above_s_H1']} | {s['largest_rise']:.3f} |")
    w("")
    w("The ratio is the largest value of the row quantity (the mean for the battery and the tires, K for the "
      "inverter Chernoff row) over the transitory phase and all cycles, divided by the cap of the row. A rise of "
      f"y is the amount by which the start of the repetitions lies above the state of day H1. With y = s_H1 in place of the "
      f"fixed point, the library's loop excess (`_cell_excess`) would be {lib_loop:.4f} (largest s_T - s_H1).")
    w("")
    w("## 6. Validators")
    w("")
    w(f"Structural validator (`check_result`) on the result built from the reference trajectory, with the saved "
      f"start values y_mu and y_K: passed = {validator['passed']}, max violation {validator['max_violation']:.3g}.")
    w("")
    w("| Check | Passed | Violation | Tolerance |")
    w("|---|---|---|---|")
    for c in validator["checks"]:
        w(f"| {c['name']} | {c['passed']} | {c['violation']:.3g} | {c['tolerance']:.3g} |")
    w("")
    for line in tail_lines:
        w(f"- {line}")
    w("")
    return "\n".join(out) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Periodic depot-rotation warm-start source for the weekly case study.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5) of the weekly instance")
    parser.add_argument("--out", default=None, help="source file (.npz); default <input stem>_rotation.npz beside the input")
    parser.add_argument("--report", default=None, help="report (.md); default <input stem>_rotation_report.md")
    parser.add_argument("--no-gamma-tail", action="store_true", help="skip the exact Gamma tail validator (slow)")
    parser.add_argument("--policy", default="default", choices=sorted(POLICIES),
                        help="interventions of the renewed and the repaired cells (default: every tire replaced and the "
                             "battery repaired at every visit; see POLICIES in fleet_management.rotation_warm_start)")
    parser.add_argument("--visits", default="equal", choices=list(VISITS),
                        help="calendar of the depot visits: every bus the same number of visits (default), or the visits "
                             "shared by the need of the buses (see VISITS in fleet_management.rotation_warm_start)")
    parser.add_argument("--improve", action="store_true",
                        help="run the cost-aware improvement step after the construction (one pass over the interventions)")
    parser.add_argument("--improve-time-limit", type=float, default=IMPROVE_TIME_LIMIT,
                        help="seconds of the improvement step (default %(default)s)")
    parser.add_argument("--mission-weight", type=float, default=0.0,
                        help="weight of the damage cost in the cost of a mission pair (0: the plain missions)")
    parser.add_argument("--tire-share", type=float, default=1.0,
                        help="factor of the weights of the cells renewed at every visit (the tires) in the damage cost")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input).resolve()
    out = Path(args.out) if args.out else input_path.with_name(input_path.stem + "_rotation.npz")
    report_path = Path(args.report) if args.report else input_path.with_name(input_path.stem + "_rotation_report.md")
    cfg = load_config(read_input(input_path))
    profiles = _profiles(cfg)
    sched, info, runs, notes = build_rotation(cfg, policy=args.policy, mission_weight=args.mission_weight,
                                              renewed_share=args.tire_share, improve=args.improve,
                                              improve_time_limit=args.improve_time_limit, visits=args.visits)
    result = result_from_schedule(cfg, sched, profiles, runs)
    validator = check_schedule(cfg, result)
    tail_lines = gamma_checks(cfg, result, tail=not args.no_gamma_tail)
    write_source(out, sched)
    report_path.write_text(report_text(cfg, input_path, out, sched, info, runs, notes, result, validator, profiles,
                                       tail_lines, args.policy, args.mission_weight, args.tire_share, args.visits),
                           encoding="utf-8")
    ratios = component_ratios(cfg, runs)
    print(f"source: {out}\nreport: {report_path}")
    print(f"visits {args.visits}: shortfall {sum(c['shortfall'] for c in info['visit_summary']):.2f}")
    for c in info["visit_summary"]:
        print(f"  class {c['class']}: {c['buses']} buses, need {c['need']:.2f}, visits {c['visits']:.2f}, "
              f"shortfall {c['shortfall']:.2f}, largest gap {c['largest_gap']} weeks")
    for r in ratios:
        print(f"{r['component']:14s} max state/cap {r['max_ratio']:.4f} (bus {r['bus']}), cells above 1: {r['cells_above_1']}")
    print(f"validator passed: {validator['passed']} (max violation {validator['max_violation']:.3g}); "
          f"objective {result['objective']:.2f}"
          + (f" EUR over E = {cfg.options['evaluation_horizon']} weeks, {result['objective'] / cfg.options['evaluation_horizon']:.2f} per week"
             if cfg.options["objective_mode"] == "evaluation_total" else " per week"))
    ok = validator["passed"] and all(r["cells_above_1"] == 0 and r["not_converged"] == 0 for r in ratios)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
