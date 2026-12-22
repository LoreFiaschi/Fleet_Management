"""Yearly wear rows: a balance row and a rounding cut per cell, over the operating days of the repetition (a prototype).

The rows are added to a built model by the case-study scripts (solve_case.py, gap_split.py, lagrange_bound.py,
vehicle_trace.py: --yearly-rows, --yearly-components); the library is not changed. Use:
add_yearly_rows(ctx, kind, components=None, names=None), kind in {"balance", "smir", "both"}.

Notation for one cell (vehicle i, component l) and its mean mu. K = the operating days of the cell's virtual axis,
H1 .. Tv - 1 (all cycles for a cell with C > 1). On day k:

  inc_k(x)  = off_k + sum_j (delta_jk - off_k) x[i, j, vday(k)]            the day increment of the carry rows
  dhat_k    = max(off_k, delta_jk over the eligible missions j)
  M_k, Mm_k = the coefficients of the replacement binary xr(i,l,k) and of the repair binary xm(i,l,k) in the day's
              carry row. They are read from the built model: from the row v1_mu_{i}_{l}_{k} if it exists (with the V3
              "plus" form it is written on the removed degradation r_k = mu_{k-1} + inc_k - mu_k, r_k <= Mm xm + M xr),
              else from mu_carry_{i}_{l}_{k}, else (removal form) from rm_wm_{i}_{l}_{k} (xm) and rm_v_{i}_{l}_{k} (xr).
              xm is shared by the cycles, so its coefficients add up per real day; xr has one copy per cycle.

Balance row yb_{i}_{l}. Summing the carry rows over K telescopes from y (the start of the repetition, read by day H1)
to mu on the last day; the loop row mu_last <= y closes it:

  sum_K M_k xr + sum_K Mm_k xm  >=  sum_K inc_k(x).

It is implied by the LP rows (it cuts no LP point); it exists so that Gurobi's rounding cuts can use it.

Rounding cut ys_{i}_{l} (simple mixed-integer rounding, Pochet and Wolsey 2006, Proposition 8.1, p. 237: for s + y >= b,
s >= 0, y integer: s >= f (ceil(b) - y), f = b - floor(b)). With M = max_K M_k, W = sum_K dhat_k, s_k(x) = dhat_k -
inc_k(x), R = sum_K xr and S(x) = sum_K Mm_k xm + sum_K s_k(x):

  S(x) >= M f (ceil(b) - R),   b = W / M,   f = b - floor(b),

added only when f >= 1e-6 and the cell has replacement binaries. For a cell without them, the repair count N = sum_K xm
takes the place of R and Mm that of M, with S(x) = sum_K s_k(x), only if all Mm_k are equal; else the cut is skipped and
counted. Why it is valid: at every binary point R is an integer; at every point where the day increments obey
inc_k <= dhat_k (a day has at most one mission, and only an eligible one), S(x) >= 0; and the balance row, with M in place
of each M_k (valid because M >= M_k and xr >= 0), reads R + S(x)/M >= W/M = b. So the cut is Proposition 8.1 with
s = S(x)/M and y = R (or y = N, s = S(x)/Mm).

Both rows hold variables of one vehicle only (its x, xm, xr), so a vehicle block of dw_core.split_by_vehicle contains
them. A cell gets rows only if H1 >= 1 (with H1 = 0 day 0 reads the initial value, not y), it has a mean mu and allows a
repair or a replacement, and every operating day has a carry row in a form above whose x coefficients and right-hand
side agree with the configuration (x coefficient -(delta_jk - off_k), right-hand side off_k). Every other cell is
skipped, and the skipped cells are counted by reason.

The module needs gurobipy only inside add_yearly_rows, so the option parsers load without it.
"""
import math
import re

TIGHT = 1e-7
KINDS = ("balance", "smir", "both")
PREFIX = {"balance": "yb_", "smir": "ys_"}
ROW_NAME = re.compile(r"^(yb|ys)_\d+_\d+$")
MIN_FRACTION = 1e-6
SAME = 1e-9


def parse_yearly_components(text):
    """Parse "tire,batt" into the list of lower-case substrings of the component names; None for None."""
    if text is None:
        return None
    values = [t.strip().lower() for t in text.split(",") if t.strip()]
    if not values:
        raise SystemExit(f"--yearly-components: '{text}' holds no substring")
    return values


def add_arguments(parser):
    """Add --yearly-rows and --yearly-components to an argparse parser."""
    parser.add_argument("--yearly-rows", choices=KINDS, default=None,
                        help="add the yearly wear rows of yearly_rows.py after the build, before the solve: the balance "
                             "row, the rounding cut, or both")
    parser.add_argument("--yearly-components", metavar="SUBSTRINGS", default=None,
                        help="with --yearly-rows: only the components whose name contains one of these substrings "
                             "(comma list, case-insensitive; default all)")


def check_arguments(parser, args):
    """Parse the options of add_arguments: returns (kind, components); parser.error for a component list without a kind."""
    components = parse_yearly_components(args.yearly_components)
    if args.yearly_rows is None and components is not None:
        parser.error("--yearly-components needs --yearly-rows")
    return args.yearly_rows, components


def _row(ctx, name):
    """(constraint, {variable name: coefficient}) of the row `name`, or None if the model has no such row."""
    constr = ctx.model.getConstrByName(name)
    if constr is None:
        return None
    row = ctx.model.getRow(constr)
    return constr, {row.getVar(t).VarName: row.getCoeff(t) for t in range(row.size())}


def _varname(var):
    return None if isinstance(var, float) else var.VarName


def _agrees(ctx, i, l, k, name, expected, off):
    """True if the row `name` holds the x coefficients `expected` (variable name -> value) and no other x[...] variable,
    and its right-hand side is off."""
    found = _row(ctx, name)
    if found is None:
        return False
    constr, coefs = found
    if abs(constr.RHS - off) > 1e-9 * (1.0 + abs(off)):
        return False
    for vname, c in coefs.items():
        if vname.startswith("x[") and abs(c - expected.get(vname, 0.0)) > 1e-9 * (1.0 + abs(c)):
            return False
    return all(vname in coefs for vname in expected)


def _day_coefficients(ctx, i, l, k, expected, off):
    """(M_k, Mm_k) of the day, read from the built rows, or None if the day has no row in a known form that agrees with
    the configuration (expected: x variable name -> -(delta - off))."""
    xm, xr = _varname(ctx.xm(i, l, k)), _varname(ctx.xr(i, l, k))

    def pick(coefs, sense):
        sign = 1.0 if sense == ">" else -1.0
        return sign * coefs.get(xr, 0.0), sign * coefs.get(xm, 0.0)

    v1 = _row(ctx, f"v1_mu_{i}_{l}_{k}")
    if v1 is not None:
        constr, coefs = v1
        check = f"v1_mu_{i}_{l}_{k}" if constr.Sense == ">" else f"rdef_{i}_{l}_{k}"
        return pick(coefs, constr.Sense) if _agrees(ctx, i, l, k, check, expected, off) else None
    carry = _row(ctx, f"mu_carry_{i}_{l}_{k}")
    if carry is not None:
        constr, coefs = carry
        return pick(coefs, constr.Sense) if constr.Sense == ">" and _agrees(
            ctx, i, l, k, f"mu_carry_{i}_{l}_{k}", expected, off) else None
    wm = _row(ctx, f"rm_wm_{i}_{l}_{k}")
    if wm is not None and _agrees(ctx, i, l, k, f"rm_state_{i}_{l}_{k}", expected, off):
        v = _row(ctx, f"rm_v_{i}_{l}_{k}")
        m_repl = 0.0 if v is None else pick(v[1], v[0].Sense)[0]
        return m_repl, pick(wm[1], wm[0].Sense)[1]
    return None


def _skip_reason(ctx, i, l):
    """Why the cell gets no yearly rows before its rows are read (a short text), or None."""
    if ctx.H1 < 1:
        return "H1 = 0"
    if (i, l, 0) not in ctx.state_vars.get("mu", {}) or (i, l) not in ctx.start_vars.get("mu", {}) \
            or "mu" not in ctx.profiles:
        return "no mean"
    if not (bool(ctx.allow_repair[i, l]) or bool(ctx.allow_replacement[i, l])):
        return "no repair and no replacement allowed"
    return None


def _cell_data(ctx, i, l):
    """The data of the cell over K, or a reason (str) why it gets no rows.

    Returns a dict: K (virtual days), off, dhat, xcoef (x variable -> sum of -(delta - off)), xr (list of (variable,
    M_k) with M_k > 0), xm (variable -> sum of Mm_k), mm (list of Mm_k, one per day of K, 0 where no xm), W, off_sum."""
    Tv, M = ctx.Tv(i, l), ctx.M
    days = list(range(ctx.H1, Tv))
    xcoef, xm, xr, mm = {}, {}, [], []
    W = off_sum = 0.0
    for k in days:
        off = ctx.off_increment("mu", i, l, k)
        deltas = {j: ctx.increment("mu", i, j, l, k) for j in range(1, M + 1)}
        if not all(math.isfinite(v) for v in [off] + list(deltas.values())):
            return "an increment is not finite"
        xvars = {ctx.x[i, j, ctx.vday(k)]: -(d - off) for j, d in deltas.items() if d - off != 0.0}
        got = _day_coefficients(ctx, i, l, k, {v.VarName: c for v, c in xvars.items()}, off)
        if got is None:
            return "a carry row is missing, or differs from the configuration"
        m_k, mm_k = got
        if m_k < 0.0 or mm_k < 0.0:
            return "a carry row has a negative coefficient on a binary"
        for v, c in xvars.items():
            xcoef[v] = xcoef.get(v, 0.0) + c
        var_r, var_m = ctx.xr(i, l, k), ctx.xm(i, l, k)
        if not isinstance(var_r, float) and m_k > 0.0:
            xr.append((var_r, m_k))
        if not isinstance(var_m, float) and mm_k > 0.0:
            xm[var_m] = xm.get(var_m, 0.0) + mm_k
        mm.append(mm_k if not isinstance(var_m, float) else 0.0)
        dhat = max([off] + [d for j, d in deltas.items() if ctx.eligible[i, j - 1]])
        W += dhat
        off_sum += off
    if not xr and not xm:
        return "no repair or replacement binary on the operating days"
    return {"days": days, "xcoef": xcoef, "xr": xr, "xm": xm, "mm": mm, "W": W, "off_sum": off_sum}


def _add_row(ctx, coef, rhs, name, stats, kind):
    import gurobipy as gp

    items = [(v, c) for v, c in coef.items() if c != 0.0]
    ctx.model.addLConstr(gp.LinExpr([c for v, c in items], [v for v, c in items]), gp.GRB.GREATER_EQUAL, rhs,
                         name=name)
    stats["rows"][kind] += 1
    stats["nonzeros"][kind] += len(items)


def _add_cell_rows(ctx, i, l, data, kind, stats):
    """Add the balance row and the rounding cut of the cell, and record b and f."""
    xr, xm, xcoef, W, off_sum = data["xr"], data["xm"], data["xcoef"], data["W"], data["off_sum"]
    if kind in ("balance", "both"):
        coef = dict(xcoef)
        for v, m_k in xr:
            coef[v] = coef.get(v, 0.0) + m_k
        for v, c in xm.items():
            coef[v] = coef.get(v, 0.0) + c
        _add_row(ctx, coef, off_sum, f"yb_{i}_{l}", stats, "balance")
    record = {"i": i, "l": l, "b": None, "f": None, "cut": False, "why": None}
    stats["cells"].append(record)
    if kind not in ("smir", "both"):
        return
    coef = dict(xcoef)
    if xr:
        big = max(m_k for v, m_k in xr)
        for v, c in xm.items():
            coef[v] = coef.get(v, 0.0) + c
    else:
        values = data["mm"]
        big = max(values)
        if min(values) < big - SAME * max(1.0, big):
            record["why"] = "repair coefficients differ"
            stats["cuts_skipped"][record["why"]] = stats["cuts_skipped"].get(record["why"], 0) + 1
            return
    b = W / big
    f = b - math.floor(b)
    record["b"], record["f"] = b, f
    if abs(b - round(b)) < MIN_FRACTION or f < MIN_FRACTION:
        record["why"] = "f below 1e-6"
        stats["cuts_skipped"][record["why"]] = stats["cuts_skipped"].get(record["why"], 0) + 1
        return
    if xr:
        for v, m_k in xr:
            coef[v] = coef.get(v, 0.0) + big * f
    else:
        for k in data["days"]:                               # N counts xm once per virtual day
            v = ctx.xm(i, l, k)
            if not isinstance(v, float):
                coef[v] = coef.get(v, 0.0) + big * f
    _add_row(ctx, coef, big * f * math.ceil(b) - (W - off_sum), f"ys_{i}_{l}", stats, "smir")
    record["cut"] = True


def add_yearly_rows(ctx, kind, components=None, names=None):
    """Add the yearly rows of every qualifying cell to ctx.model, update it and return the statistics.

    `kind`: "balance", "smir" or "both"; `components`: substrings of the component names, compared in lower case (None:
    all components; `names` gives the component names); the rows are named yb_{i}_{l} and ys_{i}_{l}.
    Statistics: {"kind", "components", "rows": {"balance": n, "smir": n}, "nonzeros": {...}, "cells_used": n,
    "cells_not_selected": n, "cells_skipped": {reason: count}, "cuts_skipped": {reason: count}, "cells": [{"i", "l", "b",
    "f", "cut", "why"}]} (b and f of the cut of each used cell)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    components = None if components is None else [c.lower() for c in components]
    stats = {"kind": kind, "components": components, "rows": {"balance": 0, "smir": 0},
             "nonzeros": {"balance": 0, "smir": 0}, "cells_used": 0, "cells_not_selected": 0, "cells_skipped": {},
             "cuts_skipped": {}, "cells": []}
    if components is not None and names is None:
        raise ValueError("components are substrings of the component names: give names")
    ctx.model.update()
    for i in range(ctx.F):
        for l in range(ctx.L):
            if components is not None:
                name = (names[l] if l < len(names) else f"component {l}").lower()
                if not any(sub in name for sub in components):
                    stats["cells_not_selected"] += 1
                    continue
            data = _skip_reason(ctx, i, l) or _cell_data(ctx, i, l)
            if isinstance(data, str):
                stats["cells_skipped"][data] = stats["cells_skipped"].get(data, 0) + 1
                continue
            _add_cell_rows(ctx, i, l, data, kind, stats)
            stats["cells_used"] += 1
    ctx.model.update()
    return stats


def stats_lines(stats):
    """The statistics as short text lines for a log."""
    out = [f"yearly rows: kind {stats['kind']}, components "
           f"{'all' if stats['components'] is None else stats['components']}; cells used {stats['cells_used']}, "
           f"not selected {stats['cells_not_selected']}, skipped {sum(stats['cells_skipped'].values())}"]
    for reason, n in sorted(stats["cells_skipped"].items()):
        out.append(f"  skipped cells ({reason}): {n}")
    for kind in ("balance", "smir"):
        if stats["rows"][kind] or (stats["kind"] in ("both", kind)):
            out.append(f"  {kind}: rows {stats['rows'][kind]}, nonzeros {stats['nonzeros'][kind]}")
    cuts = [c for c in stats["cells"] if c["cut"]]
    if stats["kind"] in ("smir", "both"):
        fs = sorted(c["f"] for c in cuts)
        bs = [c["b"] for c in cuts]
        out.append(f"  rounding cuts added {len(cuts)}, skipped {sum(stats['cuts_skipped'].values())}"
                   + (f"; f min {fs[0]:.4g}, median {fs[len(fs) // 2]:.4g}, max {fs[-1]:.4g}; b min {min(bs):.4g}, "
                      f"max {max(bs):.4g}" if cuts else ""))
        for reason, n in sorted(stats["cuts_skipped"].items()):
            out.append(f"  cuts skipped ({reason}): {n}")
    return out


def cell_lines(stats):
    """Per cell b and f of the rounding cut, as Markdown table lines (empty if there is no cut data)."""
    cells = [c for c in stats["cells"] if c["b"] is not None]
    if not cells:
        return []
    out = ["| vehicle | component | b | f | cut |", "|---:|---:|---:|---:|---|"]
    for c in cells:
        out.append(f"| {c['i']} | {c['l']} | {c['b']:.6g} | {c['f']:.6g} | {'added' if c['cut'] else c['why']} |")
    return out


def yearly_row_slack(model):
    """After a solve: per kind {"balance", "smir"}, {"rows", "tight", "max_violation"} of the yearly rows of `model`.

    A row is tight when its activity is within 1e-7 of its right-hand side; the violation is max(0, rhs - activity)."""
    result = {}
    for constr in model.getConstrs():
        m = ROW_NAME.match(constr.ConstrName)
        if m is None:
            continue
        kind = "balance" if m.group(1) == "yb" else "smir"
        row = model.getRow(constr)
        activity = sum(row.getCoeff(t) * row.getVar(t).X for t in range(row.size()))
        slack = activity - constr.RHS
        entry = result.setdefault(kind, {"rows": 0, "tight": 0, "max_violation": 0.0})
        entry["rows"] += 1
        entry["tight"] += abs(slack) < TIGHT
        entry["max_violation"] = max(entry["max_violation"], -slack)
    return result


def install_yearly_rows(base, kind, components, names):
    """Add the yearly rows to the model that base.solve_mixed builds, after the build and before the solve.

    Wraps base.apply_search_controls (called after the build); prints the statistics to the log."""
    original = base.apply_search_controls

    def controls(ctx):
        result = original(ctx)
        for line in stats_lines(add_yearly_rows(ctx, kind, components, names)):
            print(line, flush=True)
        return result

    base.apply_search_controls = controls


def presolve_counts(model):
    """Presolve a copy of `model` (a gurobipy Model) and count: rows and columns before and after, and the rows named
    yb_* and ys_* in the model and still present by name after presolve.

    Gurobi keeps the names of the rows it does not change: a name that is missing after presolve means that the row was
    removed or rewritten, not that it was proven redundant."""
    model.update()
    names = set(model.getAttr("ConstrName", model.getConstrs()))
    copy = model.copy()
    copy.Params.OutputFlag = 0
    pre = copy.presolve()
    pre.update()
    kept = set(pre.getAttr("ConstrName", pre.getConstrs()))
    out = {"rows_before": model.NumConstrs, "cols_before": model.NumVars, "rows_after": pre.NumConstrs,
           "cols_after": pre.NumVars}
    for kind, prefix in PREFIX.items():
        out[kind] = sum(1 for n in names if n.startswith(prefix))
        out[kind + "_kept"] = sum(1 for n in kept if n.startswith(prefix))
    pre.dispose()
    copy.dispose()
    return out


def presolve_lines(rows):
    """The presolve check as Markdown lines. rows: list of (label, counts with, counts without the yearly rows or None)."""
    out = ["| vehicle problem | version | rows before | columns before | rows after | columns after | yb rows (before / "
           "after, by name) | ys rows (before / after, by name) |", "|---|---|---:|---:|---:|---:|---|---|"]
    for label, with_rows, without in rows:
        for version, c in (("with the yearly rows", with_rows), ("without the yearly rows", without)):
            if c is None:
                continue
            out.append(f"| {label} | {version} | {c['rows_before']} | {c['cols_before']} | {c['rows_after']} | "
                       f"{c['cols_after']} | {c['balance']} / {c['balance_kept']} | {c['smir']} / {c['smir_kept']} |")
    out += ["", "Gurobi keeps the names of the rows it does not change. A name that is missing after presolve means that "
            "the row was removed or rewritten, not that it was proven removed."]
    return out
