"""Primal: minimize u with u - p_H - sum_t <M_t(H),X_t> >= 0, X_t PSD."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Sequence

import cvxpy as cp
import mpmath as mp
import numpy as np
from scipy import sparse

from .flag_engine import FlagData, compute_target_densities
from .graphon_exact import CASES, evaluate, polynomial

F2 = ((0, 1), (0, 4))
F7 = ((0, 2), (0, 4), (1, 5))


@dataclass
class SDPResult:
    mode: str
    status: str
    upper_bound: float | None = None
    dual_bound: float | None = None
    gap_to_lower: float | None = None
    X_blocks: dict = field(default_factory=dict)
    Y_blocks: dict = field(default_factory=dict)
    slacks: np.ndarray | None = None
    split_max_abs_slack: float | None = None
    nonsplit_min_slack: float | None = None
    min_nonzero_eig_per_block: dict = field(default_factory=dict)
    extra_null_dim_per_block: dict = field(default_factory=dict)
    dual_y: np.ndarray | None = None
    min_eig_per_block: dict = field(default_factory=dict)
    dual_checks: dict = field(default_factory=dict)
    eigenvalue_threshold: float | None = None
    solver: str = ""
    tol: float = 0.0
    attempts: list = field(default_factory=list)


def _basis(rows, d):
    """Pivoted Householder QR of K^T. Apply reflectors backwards to the last axes."""
    if rows is None or len(rows) == 0:
        return None
    with mp.workdps(60):
        rows = np.asarray(rows, dtype=object)
        if rows.ndim != 2 or rows.shape[1] != d:
            raise ValueError("Kernel vectors must be rows of length equal to flag count")
        columns = [[mp.mpf(x) for x in row] for row in rows]
        refs = []
        for k in range(min(d, len(columns))):
            norms = [mp.fdot(c[k:], c[k:]) for c in columns[k:]]
            pivot = k + max(range(len(norms)), key=norms.__getitem__)
            norm = mp.sqrt(norms[pivot-k])
            if norm < mp.mpf("1e-48"):
                break
            columns[k], columns[pivot] = columns[pivot], columns[k]
            u = columns[k][k:].copy()
            u[0] += norm if u[0] >= 0 else -norm
            scale = 2/mp.fdot(u, u)
            for c in columns[k+1:]:
                v = scale * mp.fdot(u, c[k:])
                for j, uj in enumerate(u, k):
                    c[j] -= v * uj
            refs.append((u, scale))
        rank = len(refs)
        B = np.empty((d, d-rank))
        for i in range(rank, d):
            col = [mp.mpf(int(j == i)) for j in range(d)]
            for k in reversed(range(rank)):
                u, scale = refs[k]
                v = scale * mp.fdot(u, col[k:])
                for j, uj in enumerate(u, k):
                    col[j] -= uj*v
            B[:, i-rank] = [float(x) for x in col]
    return B


def _known_lower(data, targets):
    if data.N < 6:
        return None
    for name, edges in [("F2", F2), ("F7", F7)] + [(k, v[0]) for k, v in CASES.items()]:
        if list(targets) == compute_target_densities(data, edges):
            if name == "F2":
                return 0.24175467962291095767
            if name == "F7":
                return 160/729
            _, mod, guess, _, coeff = CASES[name]
            with mp.workdps(60):
                a = mp.findroot(lambda x: mp.polyval(mod, x), mp.mpf(guess))
                return float(evaluate(polynomial(coeff), a))
    return None


def solve_flag_sdp(flag_data: FlagData, target_densities: Sequence[Fraction],
                   forced_nullspace: dict[int, np.ndarray] | None = None,
                   is_split_mask: Sequence[bool] | None = None,
                   fix_split_slacks_zero: bool = False, solver: str = "CLARABEL",
                   tol: float = 1e-11) -> SDPResult:
    p = np.asarray(target_densities, dtype=float)
    n = len(flag_data.graphs_N)
    if p.shape != (n,) or tol <= 0:
        raise ValueError("Invalid objective or tolerance")
    mask = None if is_split_mask is None else np.asarray(is_split_mask, dtype=bool)
    if (mask is not None and mask.shape != (n,)) or (fix_split_slacks_zero and mask is None):
        raise ValueError("Expected a split mask in graph order")
    solver = solver.upper()
    if solver not in ("CLARABEL", "SCS"):
        raise ValueError("Expected CLARABEL or SCS")
    mode = "free" if forced_nullspace is None else "reduced"
    if fix_split_slacks_zero:
        mode += "_split_equalities"
    lower = _known_lower(flag_data, target_densities)
    u = cp.Variable()
    bases, maps, variables = {}, {}, {}
    terms, constraints = [], []
    for t, prod in flag_data.products.items():
        d = len(flag_data.flags_by_type[t])
        A = prod.numerators.astype(float)/prod.denominator
        maps[t] = A
        basis = _basis(None if forced_nullspace is None else forced_nullspace.get(t), d)
        bases[t] = basis
        r = d if basis is None else basis.shape[1]
        if r == 0:
            continue
        Y = cp.Variable((r, r), symmetric=True)
        variables[t] = Y
        constraints.append(Y >> 0)
        if basis is None:
            terms.append(A @ cp.reshape(Y, (d*d,), order="C"))
        else:
            # Compress B^T M_H B directly. Building B kron B can exceed RAM.
            i, j = np.triu_indices(r)
            multiplicity = 1 + (i != j).astype(int)
            chunks = []
            for start in range(0, n, 32):
                batch = A[start:start+32].toarray().reshape(-1, d, d)
                reduced = basis.T @ (batch @ basis)
                chunks.append(sparse.csr_matrix(reduced[:, i, j]*multiplicity))
            terms.append(sparse.vstack(chunks, format="csr") @ Y[i, j])
    residual = u - p - sum(terms)
    eq = np.zeros(n, dtype=bool) if not fix_split_slacks_zero else mask
    rows = []
    for select, equality in ((~eq, False), (eq, True)):
        if select.any():
            # Lagrangian uses +y*(p+A(X)-u) for both constraint groups.
            c = -residual[select] == 0 if equality else residual[select] >= 0
            constraints.append(c)
            rows.append((select, c))
    problem = cp.Problem(cp.Minimize(u), constraints)

    def run(name, eps):
        result = SDPResult(mode, "unknown", solver=name, tol=eps)
        if name == "CLARABEL":
            opts = dict(tol_gap_abs=eps, tol_gap_rel=eps, tol_feas=eps, max_iter=500)
        else:
            opts = dict(eps_abs=eps, eps_rel=eps, max_iters=150000)
        try:
            try:
                problem.solve(solver=name, warm_start=False, **opts)
            except (TypeError, AttributeError, ValueError):
                if name == "SCS":
                    problem.solve(solver=name, eps=eps, max_iters=150000, warm_start=False)
                else:
                    # Query the installed settings class before dropping optional keywords.
                    import clarabel
                    settings = clarabel.DefaultSettings()
                    supported = {k: v for k, v in opts.items() if hasattr(settings, k)}
                    if not {"tol_gap_abs", "tol_gap_rel", "tol_feas"} <= supported.keys():
                        raise
                    problem.solve(solver=name, warm_start=False, **supported)
        except (cp.error.SolverError, TypeError, ValueError, AttributeError) as exc:
            result.status = f"solver_error: {exc}"
            return result
        result.status = str(problem.status)
        if u.value is None or any(v.value is None for v in variables.values()):
            return result
        if any(c.dual_value is None for _, c in rows):
            result.status += "_missing_dual"
            return result
        if (not np.isfinite(u.value) or
                any(not np.isfinite(v.value).all() for v in variables.values()) or
                any(not np.isfinite(c.dual_value).all() for _, c in rows)):
            result.status += "_nonfinite_iterate"
            return result
        result.upper_bound = float(u.value)
        result.gap_to_lower = None if lower is None else result.upper_bound-lower
        y = np.zeros(n)
        for select, c in rows:
            y[select] = c.dual_value
        result.dual_y = y
        result.dual_bound = float(y @ p)
        slack = result.upper_bound-p
        full_min, reduced_min = {}, {}
        result.eigenvalue_threshold = max(1e-9, 10*eps)
        for t, A in maps.items():
            d = len(flag_data.flags_by_type[t])
            B = bases[t]
            Y = np.asarray(variables[t].value) if t in variables else np.empty((0, 0))
            Y = (Y+Y.T)/2
            X = Y if B is None else B @ Y @ B.T
            result.X_blocks[t], result.Y_blocks[t] = X, Y
            slack -= A @ X.ravel()
            eig = np.linalg.eigvalsh(Y)
            nonzero = eig[abs(eig) > result.eigenvalue_threshold]
            result.min_nonzero_eig_per_block[t] = float(nonzero[0]) if nonzero.size else None
            result.min_eig_per_block[t] = float(eig[0]) if eig.size else None
            result.extra_null_dim_per_block[t] = int(np.count_nonzero(abs(eig) <= result.eigenvalue_threshold))
            moment = np.asarray(A.T @ y).reshape(d, d)
            moment = (moment+moment.T)/2
            full_min[t] = float(np.linalg.eigvalsh(moment)[0])
            reduced = moment if B is None else B.T @ moment @ B
            if reduced.size:
                reduced_min[t] = float(np.linalg.eigvalsh(reduced)[0])
        result.slacks = slack
        if mask is not None and mask.any():
            result.split_max_abs_slack = float(max(abs(slack[mask])))
        if mask is not None and (~mask).any():
            result.nonsplit_min_slack = float(min(slack[~mask]))
        threshold = max(10*eps, 1e-10)
        norm_error = abs(float(sum(y))-1)
        eigmin = min(full_min.values(), default=0.)
        reduced_eigmin = min(reduced_min.values(), default=0.)
        result.dual_checks = dict(min_y=float(y.min()), normalization_error=norm_error,
                                  full_min_eig=eigmin, projected_min_eig=reduced_eigmin,
                                  full_min_eig_per_block=full_min, objective=result.dual_bound,
                                  tolerance=threshold,
                                  free_feasible_within_tol=min(y.min(), eigmin) >= -threshold
                                  and norm_error <= threshold,
                                  model_feasible_within_tol=reduced_eigmin >= -threshold
                                  and (eq.all() or min(y[~eq]) >= -threshold)
                                  and norm_error <= threshold)
        return result

    schedule = [(solver, tol)]
    if solver == "CLARABEL":
        if tol < 1e-10:
            schedule.append((solver, 1e-10))
        schedule.append(("SCS", max(tol, 1e-8)))
    results = []
    def violation(r):
        if r.upper_bound is None:
            return float("inf")
        eig = min((x for x in r.min_eig_per_block.values() if x is not None), default=0.)
        dc = r.dual_checks
        return max(0., -eig, -min(r.slacks), max(abs(r.slacks[eq])) if eq.any() else 0.,
                   dc["normalization_error"], -dc["projected_min_eig"],
                   -min(r.dual_y[~eq]) if (~eq).any() else 0.,
                   abs(r.upper_bound-r.dual_bound))
    for name, eps in schedule:
        r = run(name, eps)
        results.append(r)
        if r.status == "optimal" and violation(r) <= max(10*eps, 1e-10):
            break
    best = min(results, key=violation)
    best.attempts = [dict(solver=r.solver, tol=r.tol, status=r.status,
                          upper_bound=r.upper_bound, dual_objective=r.dual_bound,
                          max_violation=violation(r) if r.upper_bound is not None else None)
                     for r in results]
    return best

