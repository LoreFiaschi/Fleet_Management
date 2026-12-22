"""Window rows: valid rows for the mean of a cell over a window of consecutive days (a prototype).

The rows are added to a built model by the case-study scripts (solve_case.py, gap_split.py: --window-rows,
--window-components); the library is not changed. Use: add_window_rows(ctx, lengths, components=None, names=None).

Notation for one cell (vehicle i, component l) and its mean mu on the cell's virtual days k = 0 .. Tv - 1. The
successor of day k is k + 1, except the last day Tv - 1, whose successor is H1 (the loop row gives mu_{Tv-1} <= y and
day H1 reads the start of the repetition y). prev(k) is the previous state that the rows of day k read: the initial
value (k = 0), y (k = H1), else mu_{k-1}. A window W = (u_0 = k, ..., u_{h-1}) is h consecutive days along the
successors; e is its last day.

  inc_u(x)  = off_u + sum_j (delta_{j,u} - off_u) x[i, j, vday(u)]       the day increment of the carry rows
  dhat_u    = max(off_u, delta_{j,u} over the eligible missions j)
  cap_e     = right-hand side of the cap row (rel_i_l_e: mu <= cap_e) of day e
  B_u       = upper bound of prev(u): the initial value; y.UB; else min(cap_{u-1}, UB of mu_{u-1})
  a         = repair factor 1 - rho (also minus the coefficient of prev in the row mu_repair_i_l_k)
  alpha_u   = max(0, B_u - cap_e) + off_u + sum of dhat_v over the days v of W after u
  beta^r_u  = off_u + B_u,    beta^m_u = off_u + (1 - a) B_u
  gamma^r_u = min(alpha_u, beta^r_u),    gamma^m_u = min(alpha_u, beta^m_u)

Row win_{i}_{l}_{k}_{h}, one per cell, start day k and length h:

  prev(k) + sum_{u in W} inc_u(x)  <=  cap_e + sum_{u in W} (gamma^r_u xr(i,l,u) + gamma^m_u xm(i,l,u)).

Why the rows are valid. At a binary point an intervention day is a depot day, so it has no mission and inc_u = off_u.
Without an intervention in W the carry rows chain prev(k) + sum inc <= mu_e <= cap_e (the start row y >= mu_{H1-1}
and the loop row mu_{Tv-1} <= y keep the chain across H1 and across the wrap). With interventions at
u_1 < ... < u_p in W: between them the carry rows chain; a repair gives mu_u >= a prev(u) (ardinf: psi = a s;
ard1: psi = a s + (1 - a) g with g >= 0), a replacement gives mu_u = s_new >= 0; so the left side is at most
cap_e + sum_q beta_{u_q}. Stopping at any intervention u_q and bounding all later increments by dhat gives at most
cap_e + sum_{q' < q} beta_{u_q'} + alpha_{u_q}. With q the first intervention where alpha <= beta, the left side is
at most cap_e + sum_q gamma_{u_q}.

A cell gets rows only if the cap row of every day is a single-variable row 1 * mu <= rhs, its only tracked quantity
is the mean mu (no v, R, K), its repair law is ardinf or ard1 (when repair is allowed), and it allows a repair or a
replacement (without one, the rows are implied by the carry rows). With H1 = 0 no window crosses the wrap (day 0
then reads the initial value, not y). Every other cell is skipped, and the skipped cells are counted by reason.

The module needs gurobipy only inside add_window_rows, so the option parsers load without it.
"""
import re

TIGHT = 1e-7
ROW_NAME = re.compile(r"^win_\d+_\d+_\d+_(\d+)$")
REPAIR_LAWS = ("ardinf", "ard1")


def parse_window_lengths(text):
    """Parse "1,2,4,8" into the sorted list of distinct window lengths (integers >= 1); None for None."""
    if text is None:
        return None
    try:
        values = [int(t) for t in text.split(",") if t.strip()]
    except ValueError:
        raise SystemExit(f"--window-rows: '{text}' is not a comma list of integers")
    if not values or any(v < 1 for v in values):
        raise SystemExit(f"--window-rows: '{text}' must hold at least one length, each an integer >= 1")
    return sorted(set(values))


def parse_window_components(text):
    """Parse "tire,batt" into the list of lower-case substrings of the component names; None for None."""
    if text is None:
        return None
    values = [t.strip().lower() for t in text.split(",") if t.strip()]
    if not values:
        raise SystemExit(f"--window-components: '{text}' holds no substring")
    return values


def _cap_rhs(ctx, i, l, k):
    """Right-hand side of the cap row of day k if it is a single-variable row 1 * mu <= rhs, else None."""
    constr = ctx.model.getConstrByName(f"rel_{i}_{l}_{k}")
    if constr is None or constr.Sense != "<":
        return None
    row = ctx.model.getRow(constr)
    if row.size() != 1 or row.getVar(0).VarName != ctx.state_vars["mu"][i, l, k].VarName \
            or abs(row.getCoeff(0) - 1.0) > 1e-12:
        return None
    return float(constr.RHS)


def _skip_reason(ctx, i, l):
    """Why the cell gets no window rows (a short text), or None."""
    if any((i, l, 0) in ctx.state_vars[q] for q in ("v", "R", "K")):
        return "tracks a quantity besides the mean"
    if (i, l, 0) not in ctx.state_vars["mu"]:
        return "no mean"
    can_repair, can_replace = bool(ctx.allow_repair[i, l]), bool(ctx.allow_replacement[i, l])
    if can_repair and str(ctx.repair_of[i, l]) not in REPAIR_LAWS:
        return "repair law is not ardinf or ard1"
    if not (can_repair or can_replace):
        return "no repair and no replacement allowed"
    return None


def _repair_factor(ctx, i, l, prev_vars):
    """The repair factor a = 1 - rho; where the model has a row mu_repair, minus the coefficient of the previous
    state in it, which must agree (ValueError otherwise). prev_vars[k] is the previous-state variable of day k."""
    a = 1.0 - float(ctx.rho[i, l])
    for k in range(1, ctx.Tv(i, l)):
        constr = ctx.model.getConstrByName(f"mu_repair_{i}_{l}_{k}")
        if constr is None:
            continue
        row = ctx.model.getRow(constr)
        coeffs = {row.getVar(t).VarName: row.getCoeff(t) for t in range(row.size())}
        name = prev_vars[k].VarName
        if name in coeffs:
            if abs(-coeffs[name] - a) > 1e-9:
                raise ValueError(f"cell ({i},{l}): the repair factor of the row is {-coeffs[name]}, 1 - rho is {a}")
            break
    return a


def _cell_arrays(ctx, i, l):
    """The per-day data of the cell, or None if a cap row is not a single-variable row."""
    import math

    Tv, H1, M = ctx.Tv(i, l), ctx.H1, ctx.M
    S, y = ctx.state_vars["mu"], ctx.start_vars["mu"][i, l]
    caps = []
    for k in range(Tv):
        cap = _cap_rhs(ctx, i, l, k)
        if cap is None:
            return None
        caps.append(cap)
    initial = float(ctx.initial["mu"][i, l])
    prev_vars, bound = [None] * Tv, [initial] * Tv                   # day 0 reads the initial value
    for k in range(1, Tv):
        if k == H1:
            prev_vars[k], bound[k] = y, float(y.UB)
        else:
            prev_vars[k] = S[i, l, k - 1]
            bound[k] = min(caps[k - 1], float(S[i, l, k - 1].UB))
    off, coefs, dhat = [], [], []
    for u in range(Tv):
        o = ctx.off_increment("mu", i, l, u)
        deltas = {j: ctx.increment("mu", i, j, l, u) for j in range(1, M + 1)}
        for value in [o] + list(deltas.values()):
            if not math.isfinite(value):
                raise ValueError(f"cell ({i},{l}), day {u}: an increment is not finite")
        off.append(o)
        coefs.append([(ctx.x[i, j, ctx.vday(u)], d - o) for j, d in deltas.items() if d - o != 0.0])
        dhat.append(max([o] + [d for j, d in deltas.items() if ctx.eligible[i, j - 1]]))
    return {"Tv": Tv, "caps": caps, "initial": initial, "prev_vars": prev_vars, "bound": bound, "off": off,
            "coefs": coefs, "dhat": dhat, "a": _repair_factor(ctx, i, l, prev_vars)}


def _add_cell_rows(ctx, i, l, data, lengths, stats):
    """Add the rows of the cell for every start day and every length."""
    import gurobipy as gp

    Tv, H1 = data["Tv"], ctx.H1
    a, caps, bound, off, dhat = data["a"], data["caps"], data["bound"], data["off"], data["dhat"]
    longest = min(max(lengths), Tv)
    for k in range(Tv):
        days = [k]
        while len(days) < longest:
            nxt = days[-1] + 1 if days[-1] < Tv - 1 else H1
            if days[-1] == Tv - 1 and H1 == 0:                       # day 0 reads the initial value, not y
                break
            days.append(nxt)
        for h in lengths:
            if h > Tv or h > len(days):
                continue
            window = days[:h]
            cap_e = caps[window[-1]]
            coef, rhs = {}, cap_e
            if data["prev_vars"][k] is None:
                rhs -= data["initial"]
            else:
                coef[data["prev_vars"][k]] = 1.0
            after = 0.0
            for u in reversed(window):                               # after = sum of dhat over the later days
                rhs -= off[u]
                for var, c in data["coefs"][u]:
                    coef[var] = coef.get(var, 0.0) + c
                alpha = max(0.0, bound[u] - cap_e) + off[u] + after
                for var, beta in ((ctx.xr(i, l, u), off[u] + bound[u]),
                                  (ctx.xm(i, l, u), off[u] + (1.0 - a) * bound[u])):
                    if not isinstance(var, float):
                        gam = min(alpha, beta)
                        if gam != 0.0:
                            coef[var] = coef.get(var, 0.0) - gam
                after += dhat[u]
            items = [(v, c) for v, c in coef.items() if c != 0.0]
            ctx.model.addLConstr(gp.LinExpr([c for v, c in items], [v for v, c in items]), gp.GRB.LESS_EQUAL, rhs,
                                 name=f"win_{i}_{l}_{k}_{h}")
            stats["rows"][h] += 1
            stats["nonzeros"][h] += len(items)


def add_window_rows(ctx, lengths, components=None, names=None):
    """Add the window rows of every qualifying cell to ctx.model, update it and return the statistics.

    `lengths`: window lengths; `components`: substrings of the component names, compared in lower case (None: all
    components; `names` gives the component names); the rows are named win_{i}_{l}_{k}_{h}.
    Statistics: {"lengths", "components", "rows": {h: n}, "nonzeros": {h: n}, "cells_used": n,
    "cells_not_selected": n, "cells_skipped": {reason: count}}."""
    lengths = sorted(set(int(h) for h in lengths))
    components = None if components is None else [c.lower() for c in components]
    stats = {"lengths": lengths, "components": components, "rows": {h: 0 for h in lengths},
             "nonzeros": {h: 0 for h in lengths}, "cells_used": 0, "cells_not_selected": 0, "cells_skipped": {}}
    if not lengths:
        return stats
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
            reason = _skip_reason(ctx, i, l)
            data = None if reason else _cell_arrays(ctx, i, l)
            if reason is None and data is None:
                reason = "a cap row is not a single-variable row"
            if reason:
                stats["cells_skipped"][reason] = stats["cells_skipped"].get(reason, 0) + 1
                continue
            _add_cell_rows(ctx, i, l, data, lengths, stats)
            stats["cells_used"] += 1
    ctx.model.update()
    return stats


def stats_lines(stats):
    """The statistics as short text lines for a log."""
    out = [f"window rows: lengths {stats['lengths']}, components "
           f"{'all' if stats['components'] is None else stats['components']}; cells used {stats['cells_used']}, "
           f"not selected {stats['cells_not_selected']}, skipped {sum(stats['cells_skipped'].values())}"]
    for reason, n in sorted(stats["cells_skipped"].items()):
        out.append(f"  skipped cells ({reason}): {n}")
    for h in stats["lengths"]:
        out.append(f"  length {h}: rows {stats['rows'][h]}, nonzeros {stats['nonzeros'][h]}")
    return out


def window_row_slack(model):
    """After a solve: per length h of the window rows of `model`, {"rows", "tight", "max_violation"}.

    A row is tight when its slack is below 1e-7; the violation of a row is max(0, -slack)."""
    constrs = [c for c in model.getConstrs() if c.ConstrName.startswith("win_")]
    result = {}
    if not constrs:
        return result
    names = model.getAttr("ConstrName", constrs)
    slacks = model.getAttr("Slack", constrs)
    for name, slack in zip(names, slacks):
        m = ROW_NAME.match(name)
        if m is None:
            continue
        entry = result.setdefault(int(m.group(1)), {"rows": 0, "tight": 0, "max_violation": 0.0})
        entry["rows"] += 1
        entry["tight"] += slack < TIGHT
        entry["max_violation"] = max(entry["max_violation"], -slack)
    return result


def install_window_rows(base, lengths, components, names):
    """Add the window rows to the model that base.solve_mixed builds, after the build and before the solve.

    Wraps base.apply_search_controls (called after the build); prints the statistics to the log."""
    original = base.apply_search_controls

    def controls(ctx):
        result = original(ctx)
        stats = add_window_rows(ctx, lengths, components, names)
        for line in stats_lines(stats):
            print(line, flush=True)
        return result

    base.apply_search_controls = controls
