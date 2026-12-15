"""Find the columns and rows that make the optimal LP basis of the model nearly singular.

Usage: python basis_nullvector.py INPUT.h5 [--relaxation-rows] [--v3-form plus|drop] [--threads N]
                                  [--time-limit S] [--k 5] [--top 40] [--out-csv PATH]

The script builds the model as solve_case.py does with --lp-only (without --presolve-first), relaxes it,
solves the LP (default Method, crossover on) and reads the optimal basis (VBasis, CBasis). It forms the basis
matrix B (columns: the basic structural columns of A and the unit columns of the basic slacks), computes the k
smallest singular values of B with their right vectors v (entries = basis columns) and left vectors
u = B v / ||B v|| (entries = rows), and prints where the mass of v^2 and u^2 sits: the largest entries, the
share by name prefix, by component and by day, and the number of entries that hold 90 % of the mass.

The linear algebra (smallest_singular) needs numpy and scipy only. The LP needs Gurobi (gurobipy).
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def largest_singular(B, iters=300, tol=1e-10):
    """The largest singular value of B: svds, with a power iteration on B^T B as a fallback."""
    try:
        return float(spla.svds(B, k=1, which="LM", return_singular_vectors=False)[0])
    except Exception:
        rng = np.random.default_rng(1)
        x = rng.standard_normal(B.shape[1])
        x /= np.linalg.norm(x)
        value = 0.0
        for _ in range(iters):
            y = B.T @ (B @ x)
            new = float(np.linalg.norm(y))
            if new == 0.0:
                return 0.0
            x = y / new
            if abs(new - value) <= tol * new:
                value = new
                break
            value = new
        return float(np.sqrt(value))


def smallest_singular(B, k=5, iters=200, tol=1e-8, extra=3, seed=0):
    """The k smallest singular values of the square sparse matrix B, with their vectors.

    LU of B (scipy.sparse.linalg.splu), then subspace inverse iteration on (B^T B)^-1 = B^-1 B^-T with a
    QR step and a Rayleigh-Ritz step each iteration; the block has k + extra vectors, and the iteration stops
    when the Rayleigh quotients of the k wanted vectors change by less than tol (relative) or after `iters`.

    Returns a dict: sigma (k, ascending), V (n, k, right vectors), U (n, k, left vectors B v / ||B v||),
    sigma_max, kappa2 = sigma_max / sigma_min, iterations, converged.
    If B is exactly singular for the LU, the dict has "singular": True and "error" with the message of SuperLU
    (it names the failing column when SuperLU gives it).
    """
    B = sp.csc_matrix(B, dtype=float)
    n = B.shape[0]
    if B.shape[1] != n:
        raise ValueError(f"B must be square, got {B.shape}")
    sigma_max = largest_singular(B) if n > 1 else float(abs(B[0, 0]))
    try:
        lu = spla.splu(B)
    except RuntimeError as exc:
        return {"singular": True, "error": str(exc), "sigma_max": sigma_max}
    k = min(k, n)
    p = min(n, k + extra)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, p)))

    def inverse_gram(V):
        return lu.solve(lu.solve(V, trans="T"))

    theta_old = None
    converged = False
    count = 0
    for count in range(1, iters + 1):
        Y = inverse_gram(Q)
        Q, _ = np.linalg.qr(Y)
        W = inverse_gram(Q)
        T = Q.T @ W
        T = 0.5 * (T + T.T)
        theta, S = np.linalg.eigh(T)
        order = np.argsort(theta)[::-1]
        theta, S = theta[order], S[:, order]
        Q = Q @ S
        if theta_old is not None and np.all(np.abs(theta[:k] - theta_old[:k]) <= tol * np.abs(theta[:k])):
            converged = True
            break
        theta_old = theta
    sigma = 1.0 / np.sqrt(np.maximum(theta[:k], np.finfo(float).tiny))
    V = Q[:, :k]
    BV = B @ V
    norms = np.linalg.norm(BV, axis=0)
    U = BV / np.where(norms > 0, norms, 1.0)
    return {"singular": False, "sigma": sigma, "V": V, "U": U, "sigma_max": sigma_max,
            "kappa2": sigma_max / sigma[0], "iterations": count, "converged": converged}


def mass_summary(vec, fraction=0.9):
    """(order of the entries by decreasing |vec|, number of entries that hold `fraction` of sum vec^2)."""
    sq = np.asarray(vec) ** 2
    order = np.argsort(-sq)
    total = sq.sum()
    if total == 0:
        return order, 0
    cum = np.cumsum(sq[order]) / total
    return order, int(np.searchsorted(cum, fraction) + 1)


def shares(vec, keys):
    """The share of sum vec^2 for every key of `keys` (a list parallel to vec), as a sorted list of (key, share)."""
    sq = np.asarray(vec) ** 2
    total = sq.sum() or 1.0
    acc = defaultdict(float)
    for key, value in zip(keys, sq):
        acc[key] += value
    return sorted(((key, value / total) for key, value in acc.items()), key=lambda kv: -kv[1])


# ---------------------------------------------------------------- the Gurobi part

def build_relaxed(path, args):
    """The relaxed model of the input, built as the --lp-only path of solve_case.py does."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, os.getcwd())
    from solve_case import name_prefix, name_indices      # noqa: F401  (checked early)
    from fleet_management.config import load_config, read_input
    from fleet_management.degradation_model import base

    data = read_input(Path(path).resolve())
    data["time_limit"] = float(args.time_limit)
    data["mip_gap"] = 0.05
    data["verbose"] = 1
    params = dict(data.get("gurobi_params") or {})
    params["Threads"] = args.threads
    data["gurobi_params"] = params
    if args.relaxation_rows:
        data["relaxation_rows"] = True
    if args.v3_form is not None:
        data["v3_form"] = args.v3_form
    cfg = load_config(data)
    t0 = time.perf_counter()
    ctx = base.build_fleet(cfg, base.resolve_run_options(cfg))
    ctx.model.update()
    print(f"model built in {time.perf_counter() - t0:.1f} s", flush=True)
    relaxed = ctx.model.relax()
    relaxed.Params.TimeLimit = float(args.time_limit)
    relaxed.Params.Threads = int(args.threads)
    relaxed.update()
    return relaxed


def basis_matrix(model):
    """B and the labels of its columns and rows: (B, column labels, row labels, row names, counts).

    A column label is (name, is_slack, row name or None). Basic slack of a row = the unit column of that row."""
    from gurobipy import GRB
    A = sp.csc_matrix(model.getA())
    m = A.shape[0]
    variables = model.getVars()
    constrs = model.getConstrs()
    vnames = model.getAttr("VarName", variables)
    cnames = model.getAttr("ConstrName", constrs)
    vbasis = np.array(model.getAttr("VBasis", variables))
    cbasis = np.array(model.getAttr("CBasis", constrs))
    struct = np.flatnonzero(vbasis == 0)
    slack = np.flatnonzero(cbasis == 0)
    print(f"basis: {len(struct)} basic structural columns + {len(slack)} basic slacks = {len(struct) + len(slack)} "
          f"(rows m = {m})", flush=True)
    if len(struct) + len(slack) != m:
        raise SystemExit(f"the basis has {len(struct) + len(slack)} columns, not m = {m}: no square basis matrix")
    unit = sp.csc_matrix((np.ones(len(slack)), (slack, np.arange(len(slack)))), shape=(m, len(slack)))
    B = sp.hstack([A[:, struct], unit], format="csc")
    columns = [(vnames[j], False, None) for j in struct] + [(f"slack of {cnames[r]}", True, cnames[r]) for r in slack]
    return B, columns, list(cnames), {"structural": len(struct), "slack": len(slack), "m": m}


def column_key_parts(label):
    """(prefix, component, day) of a column label; a slack takes the parts of its row name, with prefix 'slack:'."""
    from solve_case import name_prefix, name_indices
    name, is_slack, row = label
    base_name = row if is_slack else name
    prefix = name_prefix(base_name)
    _, _, comp, day = name_indices(base_name)
    return ("slack:" + prefix if is_slack else prefix), comp, day


def report_vector(title, vec, labels, parts, top, writer, tag):
    """Print and write the tables of one vector: the top entries, the shares and the localisation."""
    order, n90 = mass_summary(vec)
    print(f"-- {title}: {n90} entries hold 90 % of the mass ({len(vec)} entries)")
    print(f"   top {top} entries by |value|:")
    for rank, idx in enumerate(order[:top], 1):
        print(f"   {rank:3d}  {vec[idx]:+.6e}  {labels[idx]}")
        if writer:
            writer.writerow([tag, title, "entry", rank, labels[idx], f"{vec[idx]:.9e}"])
    for what, pos in (("prefix", 0), ("component", 1), ("day", 2)):
        table = shares(vec, [p[pos] for p in parts])
        text = ", ".join(f"{('-' if key is None else key)}: {100 * s:.1f}%" for key, s in table[:12])
        print(f"   share of {what}: {text}")
        if writer:
            for key, s in table:
                writer.writerow([tag, title, f"share_{what}", "", "-" if key is None else key, f"{s:.6f}"])
    if writer:
        writer.writerow([tag, title, "n90", "", "", n90])


def main():
    parser = argparse.ArgumentParser(description="Locate the near-dependency in the optimal LP basis.")
    parser.add_argument("input", help="input file (.yaml, .json, .h5)")
    parser.add_argument("--relaxation-rows", action="store_true", help="set the run option relaxation_rows = true")
    parser.add_argument("--v3-form", choices=("plus", "drop"), default=None, help="set the run option v3_form")
    parser.add_argument("--threads", type=int, default=None,
                        help="Gurobi threads (default: SLURM_CPUS_PER_TASK, else the CPU count)")
    parser.add_argument("--time-limit", type=float, default=600.0, help="Gurobi time limit of the LP in seconds")
    parser.add_argument("--k", type=int, default=5, help="number of smallest singular values")
    parser.add_argument("--top", type=int, default=40, help="entries printed per vector")
    parser.add_argument("--out-csv", default=None, help="write the tables to this CSV file")
    args = parser.parse_args()
    args.threads = args.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    print(f"input={args.input} relaxation_rows={args.relaxation_rows} v3_form={args.v3_form} "
          f"threads={args.threads} time_limit={args.time_limit} k={args.k}", flush=True)

    from gurobipy import GRB
    relaxed = build_relaxed(args.input, args)
    if relaxed.NumGenConstrs or relaxed.NumQConstrs:
        print(f"WARNING: the relaxed model has {relaxed.NumGenConstrs} general and {relaxed.NumQConstrs} "
              f"quadratic constraints; the basis refers to the linear rows only", flush=True)
    t0 = time.perf_counter()
    relaxed.optimize()
    print(f"LP solve time {time.perf_counter() - t0:.1f} s, status {relaxed.Status} (2 is optimal), "
          f"IterCount {relaxed.IterCount}", flush=True)
    if relaxed.Status != GRB.OPTIMAL:
        raise SystemExit("the LP is not optimal: no basis to analyse")
    print(f"Kappa (Gurobi estimate): {relaxed.Kappa:.6g}", flush=True)
    try:
        print(f"KappaExact (Gurobi)    : {relaxed.KappaExact:.6g}", flush=True)
    except Exception as exc:
        print(f"KappaExact not available: {exc}", flush=True)

    B, columns, rows, counts = basis_matrix(relaxed)
    row_labels = [f"row {r}" for r in rows]
    col_labels = [c[0] for c in columns]
    col_parts = [column_key_parts(c) for c in columns]
    from solve_case import name_prefix, name_indices
    row_parts = []
    for r in rows:
        _, _, comp, day = name_indices(r)
        row_parts.append((name_prefix(r), comp, day))

    t1 = time.perf_counter()
    res = smallest_singular(B, k=args.k)
    print(f"linear algebra {time.perf_counter() - t1:.1f} s", flush=True)
    if res["singular"]:
        print(f"B is singular for the LU: {res['error']}; sigma_max {res['sigma_max']:.6g}")
        return
    sigma = res["sigma"]
    print(f"sigma_max {res['sigma_max']:.6e}; sigma_min {sigma[0]:.6e}; kappa_2 {res['kappa2']:.6e} "
          f"({res['iterations']} iterations, converged {res['converged']})")
    print("smallest singular values: " + ", ".join(f"{s:.4e}" for s in sigma))

    out = open(args.out_csv, "w", newline="", encoding="utf-8") if args.out_csv else None
    writer = csv.writer(out) if out else None
    if writer:
        writer.writerow(["vector", "side", "table", "rank", "name", "value"])
        for i, s in enumerate(sigma):
            writer.writerow([i, "sigma", "singular_value", "", "", f"{s:.9e}"])
    for i in range(len(sigma)):
        v, u = res["V"][:, i], res["U"][:, i]
        if i == 0:
            print(f"=== smallest singular vector, sigma = {sigma[i]:.4e}")
            report_vector("right vector v (basis columns)", v, col_labels, col_parts, args.top, writer, i)
            report_vector("left vector u (rows)", u, row_labels, row_parts, args.top, writer, i)
        else:
            ov, nv = mass_summary(v)
            ou, nu = mass_summary(u)
            print(f"=== vector {i}, sigma = {sigma[i]:.4e}: v: {nv} entries hold 90 %, largest "
                  f"{col_labels[ov[0]]} ({v[ov[0]]:+.3e}); u: {nu} entries hold 90 %, largest "
                  f"{row_labels[ou[0]]} ({u[ou[0]]:+.3e})")
            if writer:
                report_vector("right vector v (basis columns)", v, col_labels, col_parts, 5, writer, i)
                report_vector("left vector u (rows)", u, row_labels, row_parts, 5, writer, i)
    if out:
        out.close()
        print(f"tables written to {args.out_csv}")


if __name__ == "__main__":
    main()
