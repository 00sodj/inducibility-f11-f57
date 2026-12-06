"""Maximum-margin seeds and exact N=7 certificates in the power basis of alpha."""

from __future__ import annotations

import json
import math
import os
import tempfile
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import mpmath as mp
import numpy as np
import sympy as sp
from scipy import linalg, sparse
from sympy.polys.matrices import DomainMatrix
from sympy.polys.polyclasses import ANP

from .flag_engine import bit, compute_target_densities
from .graphon_exact import polynomial
from .sdp_solver import SDPResult, _basis

ROOT = Path(__file__).resolve().parents[1]
CAP = {"F11": 50000.0, "F57": 500.0}
RANK = 161


def _operator(data, bases, rows):
    """Row-major symmetric packing; both off-diagonal orientations contribute."""
    blocks = []
    for t, B in enumerate(bases):
        prod = data.products[t]
        m = prod.numerators[rows]
        d, r = B.shape
        i, j = np.triu_indices(r)
        chunks = []
        for start in range(0, m.shape[0], 24):
            batch = m[start : start + 24].toarray().astype(float).reshape(-1, d, d)
            reduced = B.T @ (batch @ B)
            chunks.append(
                sparse.csr_matrix(reduced[:, i, j] * (1 + (i != j).astype(int)) / prod.denominator)
            )
        blocks.append(sparse.vstack(chunks))
    return sparse.hstack(blocks, format="csr")


def _independent(A):
    _, R, piv = linalg.qr(A.T, pivoting=True, mode="economic")
    diag = abs(np.diag(R))
    rank = np.count_nonzero(diag > diag[0] * 1e-10)
    if rank != RANK:
        raise ArithmeticError(f"split row rank {rank}, expected {RANK}")
    return piv[:rank]


def _orth_bases(data, profile):
    orth = []
    for t in range(len(data.types)):
        flags = data.flags_by_type[t]
        B = _basis(profile.forced_nullspace_mp[t], len(flags))
        orth.append(np.eye(len(flags)) if B is None else B)
    return orth


def solve_max_margin_reduced(flag_data, profile, trace_cap=None, tol=1e-10):
    """Return (orthonormal bases, reduced symmetric blocks), both in type-id order."""
    data = flag_data
    cap = CAP[profile.case_id] if trace_cap is None else float(trace_cap)
    orth = _orth_bases(data, profile)
    cache = ROOT / "cache" / f"{profile.case_id}_maxmargin.npz"
    A = _operator(data, orth, slice(None))
    target = compute_target_densities(data, profile.target_edges)
    rhs = float(profile.lambda_mp) - np.asarray(target, dtype=float)
    mask = np.asarray(profile.is_split_N)
    if (len(orth), mask.sum(), (~mask).sum()) != (39, 164, 880):
        raise ValueError("Unexpected N=7 dimensions")

    def acceptable(Y, status):
        if len(Y) != len(orth) or any(
            y.shape != (b.shape[1], b.shape[1])
            or not np.isfinite(y).all()
            or not np.array_equal(y, y.T)
            for b, y in zip(orth, Y, strict=True)
        ):
            return False
        vector = np.concatenate([y[np.triu_indices(len(y))] for y in Y])
        slack = rhs - A @ vector
        eig = min(np.linalg.eigvalsh(y)[0] for y in Y if y.size)
        error = max(abs(slack[mask]))
        margin = min(slack[~mask])
        trace = sum(y.trace() for y in Y)
        print(
            f"{profile.case_id} {status=} {cap=} {trace=:.9g} min_eig={eig:.8g} "
            f"nonsplit_min={margin:.8g} split_error={error:.3g}",
            flush=True,
        )
        return (
            eig > 0 and margin > 0 and error <= max(1e-8, 100 * tol) and trace <= cap * (1 + 1e-7)
        )

    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if (
                "version" in z
                and z["version"].item() == 1
                and z["cap"].item() == cap
                and z["tol"].item() == tol
                and all(np.array_equal(b, z[f"B{t}"]) for t, b in enumerate(orth))
            ):
                Y = [z[f"Y{t}"] for t in range(len(orth))]
                if acceptable(Y, z["status"].item()):
                    return orth, Y

    split = np.flatnonzero(mask)
    rows = split[_independent(A[mask].toarray())]
    margin = cp.Variable()
    variables = [cp.Variable((b.shape[1], b.shape[1]), symmetric=True) for b in orth]
    v = cp.hstack([y[np.triu_indices(y.shape[0])] for y in variables])
    constraints = [
        A[rows] @ v == rhs[rows],
        A[~mask] @ v + margin <= rhs[~mask],
        sum(cp.trace(y) for y in variables) <= cap,
    ]
    constraints.extend(y >> margin * np.eye(y.shape[0]) for y in variables)
    problem = cp.Problem(cp.Maximize(margin), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol, max_iter=500)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise ArithmeticError(f"Maximum-margin SDP: {problem.status}")
    Y = [(y.value + y.value.T) / 2 for y in variables]
    if not acceptable(Y, problem.status):
        raise ArithmeticError("Maximum-margin iterate failed the interior checks")
    cache.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        path = Path(tmp) / cache.name
        arrays = {f"B{t}": b for t, b in enumerate(orth)}
        arrays.update({f"Y{t}": y for t, y in enumerate(Y)})
        np.savez(path, version=1, cap=cap, tol=tol, status=problem.status, **arrays)
        os.replace(path, cache)
    return orth, Y


class Field:
    def __init__(self, profile):
        self.poly = polynomial(profile.min_poly_coeffs)
        self.mod = [sp.QQ.convert(c) for c in profile.min_poly_coeffs]
        self.zero = self.make([])
        self.one = self.make([1])
        self.alpha = profile.alpha_mp
        # Specify the selected real root by a rational neighbourhood; prove uniqueness.
        guess = sp.Rational(str(profile.alpha_approx))
        self.window = (guess - sp.Rational(1, 10**10), guess + sp.Rational(1, 10**10))
        if self.poly.count_roots(*self.window) != 1:
            raise ArithmeticError("Ambiguous real embedding")

    def make(self, descending):
        return ANP([sp.QQ.convert(c) for c in descending], self.mod, sp.QQ)

    def scalar(self, p, q=1):
        return self.make([sp.QQ(int(p), int(q))])

    def real(self, x):
        return mp.polyval(
            [mp.mpf(int(c.numerator)) / int(c.denominator) for c in x.to_list()] or [0], self.alpha
        )

    def interval(self, bits):
        a, b = self.poly.refine_root(*self.window, eps=sp.Rational(1, 1 << (bits + 8)))
        if self.poly.eval(a) * self.poly.eval(b) >= 0:
            raise ArithmeticError("Invalid root isolation")
        return Fraction(int(a.p), int(a.q)), Fraction(int(b.p), int(b.q))


def _exact_basis(F, rows, d):
    """Sparse columns, with one unit entry on distinct free coordinates."""
    K = [[F.make(x.all_coeffs()) for x in row] for row in rows]
    A = [row.copy() for row in K]
    free = list(range(d))
    pivots = []
    for k in range(len(A)):
        candidates = ((i, j) for i in range(k, len(A)) for j in free if A[i][j])
        pair = max(candidates, key=lambda ij: abs(F.real(A[ij[0]][ij[1]])), default=None)
        if pair is None:
            break
        i, j = pair
        A[k], A[i] = A[i], A[k]
        pivot = A[k][j]
        A[k] = [x / pivot for x in A[k]]
        for i in range(len(A)):
            if i != k and A[i][j]:
                factor = A[i][j]
                A[i] = [x - factor * y for x, y in zip(A[i], A[k], strict=True)]
        free.remove(j)
        pivots.append(j)
    cols = []
    for j in free:
        col = {j: F.one}
        col.update({p: -A[k][j] for k, p in enumerate(pivots) if A[k][j]})
        if any(sum((row[i] * v for i, v in col.items()), F.zero) for row in K):
            raise ArithmeticError("K B != 0")
        cols.append(col)
    return cols


def _coordinates(x):
    return [Fraction(int(c.numerator), int(c.denominator)) for c in reversed(x.to_list())]


def _cleared(values):
    coords = [_coordinates(v) for v in values]
    den = math.lcm(*(c.denominator for row in coords for c in row))
    out = np.zeros((len(values), 5), dtype=object)
    for i, row in enumerate(coords):
        for j, c in enumerate(row):
            out[i, j] = c.numerator * (den // c.denominator)
    return out, den


def _slacks(F, data, bases, matrices, rows, rhs):
    """Lift Y to X using sparse basis rows. Contract integer CSR rows on five QQ coordinates."""
    result = [rhs[h] for h in rows]
    for t, (cols, Y) in enumerate(zip(bases, matrices, strict=True)):
        d = len(data.flags_by_type[t])
        by_row = [[] for _ in range(d)]
        for j, col in enumerate(cols):
            for a, v in col.items():
                by_row[a].append((j, v))

        def dot(entries, vals):
            if len(entries) == 1 and entries[0][1] == F.one:
                return vals[entries[0][0]]
            return sum((c * vals[j] for j, c in entries), F.zero)

        BY = [[dot(entry, y) for y in Y] for entry in by_row]  # Y symmetric
        raw, den = _cleared([dot(entry, row) for row in BY for entry in by_row])
        prod = data.products[t]
        m = prod.numerators[rows]
        scale = den * prod.denominator
        for i in range(len(rows)):
            sl = slice(m.indptr[i], m.indptr[i + 1])
            if sl.start != sl.stop:
                coeffs = m.data[sl].astype(object) @ raw[m.indices[sl]]
                result[i] -= F.make([sp.QQ(int(c), scale) for c in reversed(coeffs)])
    return result


def _pivot_column(F, m, den, cols, ij, n):
    """Use at most (rank(K)+1)^2 original CSC columns of the flag product."""
    i, j = ij
    factor = F.scalar(1 if i == j else 2, den)
    d = math.isqrt(m.shape[1])
    out = [F.zero] * n
    for a, x in cols[i].items():
        for b, y in cols[j].items():
            k = a * d + b
            value = x * y * factor
            multiples = {}
            for p in range(m.indptr[k], m.indptr[k + 1]):
                count = int(m.data[p])
                if count not in multiples:
                    multiples[count] = value * F.scalar(count)
                out[m.indices[p]] += multiples[count]
    return out


def _select_pivots(A):
    rows = _independent(A)
    a = A[rows]
    # Whitening balances the 161 equality directions. Compare candidates in
    # the original coordinates, where the rounding errors must be corrected.
    u, s, _ = linalg.svd(a, full_matrices=False)
    whitened = (u.T @ a) / s[:, None]
    best, condition = None, math.inf
    for candidate in (
        a,
        whitened,
        whitened / np.maximum(linalg.norm(whitened, axis=0), 1e-8) ** 0.5,
    ):
        _, R, order = linalg.qr(candidate, mode="economic", pivoting=True)
        del R
        ids = order[:RANK]
        cond = np.linalg.cond(a[:, ids])
        if cond < condition:
            best, condition = ids, cond
        if condition < 1e6:
            break
    if best is None:
        raise ArithmeticError("No finite split pivot system")
    print(f"split projection: {len(rows)} rows, cond_2={condition:.5g}", flush=True)
    return rows, best


def _mod_inverse(matrix, prime):
    """Invert the coefficient matrix once modulo a small prime for Dixon lifting."""
    n = len(matrix)
    a = np.zeros((n, 2 * n), dtype=np.int64)
    a[:, n:] = np.eye(n, dtype=np.int64)
    for i, row in enumerate(matrix):
        for j, v in row.items():
            a[i, j] = v % prime
    for k in range(n):
        nonzero = np.flatnonzero(a[k:, k])
        if not nonzero.size:
            return None
        p = k + nonzero[0]
        a[[k, p]] = a[[p, k]]
        a[k, k:] = a[k, k:] * pow(int(a[k, k]), -1, prime) % prime
        pivot = a[k, k:].copy()
        active = np.flatnonzero(a[:, k])
        active = active[active != k]
        a[active, k:] = (a[active, k:] - a[active, k, None] * pivot) % prime
    return a[:, n:]


def _reconstruct(x, mod, bound):
    a, b, s, t = mod, x, 0, 1
    while b > bound:
        q, r = divmod(a, b)
        a, b, s, t = b, r, t, s - q * t
    if abs(t) > bound or not t or math.gcd(b, t) != 1:
        return None
    return Fraction(b, t)


def _rational_solve(rows, rhs):
    """Row-cleared sparse QQ solve. Rational reconstruction is checked against A x=b."""
    n = len(rows)
    integers, right = [], []
    for row, v in zip(rows, rhs, strict=True):
        den = math.lcm(v.denominator, *(f.denominator for f in row.values()))
        integers.append({j: f.numerator * (den // f.denominator) for j, f in row.items() if f})
        right.append(v.numerator * (den // v.denominator))
    if n <= 35:
        A = DomainMatrix(
            {i: {j: sp.QQ(c) for j, c in row.items()} for i, row in enumerate(integers)},
            (n, n),
            sp.QQ,
        )
        b = DomainMatrix({i: {0: sp.QQ(c)} for i, c in enumerate(right) if c}, (n, 1), sp.QQ)
        vals = A.lu_solve(b).to_list()
        return [Fraction(int(v.numerator), int(v.denominator)) for (v,) in vals]

    # Hadamard bounds all Cramer numerators and denominators, including a replaced column.
    height = sum(
        max(1, math.isqrt(sum(c * c for c in row.values()) + v * v) + 1).bit_length()
        for row, v in zip(integers, right, strict=True)
    )
    prime = 65521
    inverse = _mod_inverse(integers, prime)
    while inverse is None:
        prime = int(sp.nextprime(prime))
        # A rational singular system stays singular for every prime.
        if prime > 66000:
            raise ArithmeticError("No invertible modular image of the selected pivot system")
        inverse = _mod_inverse(integers, prime)
    entries = [
        (np.fromiter(row, dtype=int), np.array(list(row.values()), dtype=object))
        for row in integers
    ]
    remainder = right.copy()
    residues = [0] * n
    modulus, step, next_check = 1, 0, 1
    while True:
        digit = inverse @ np.array([v % prime for v in remainder], dtype=np.int64) % prime
        z = digit.astype(object)
        remainder = [
            (v - int(values @ z[indices])) // prime
            for v, (indices, values) in zip(remainder, entries, strict=True)
        ]
        residues = [v + modulus * int(c) for v, c in zip(residues, digit, strict=True)]
        modulus *= prime
        step += 1
        if step < next_check and modulus.bit_length() < 2 * height + 3:
            continue
        bound = math.isqrt(modulus // 2)
        trial = []
        for v in residues:
            f = _reconstruct(v, modulus, bound)
            if f is None:
                break
            trial.append(f)
        if len(trial) == n:
            den = math.lcm(*(v.denominator for v in trial))
            num = [v.numerator * (den // v.denominator) for v in trial]
            if all(
                sum(c * num[j] for j, c in row.items()) == b * den
                for row, b in zip(integers, right, strict=True)
            ):
                return trial
        if modulus.bit_length() >= 2 * height + 3:
            raise ArithmeticError("Exact rational reconstruction failed its residual check")
        next_check = 2 * step


def _field_solve(F, columns, rhs):
    """Permute to diagonal matching, solve coupled components over the power basis."""
    from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

    n = len(rhs)
    pattern = sparse.csr_matrix([[bool(col[i]) for col in columns] for i in range(n)])
    perm = maximum_bipartite_matching(pattern, perm_type="column")
    if min(perm) < 0:
        raise ArithmeticError("Structurally singular split pivot system")
    ncomp, comp = connected_components(pattern[:, perm], directed=True, connection="strong")
    solution = [None] * n
    pending = set(range(ncomp))
    generator = F.make([1, 0])
    while pending:
        for group in sorted(pending):
            ids = np.flatnonzero(comp == group)
            deps = set(pattern[ids].indices) - set(perm[ids])
            if all(solution[j] is not None for j in deps):
                break
        else:
            raise ArithmeticError("Invalid split block dependency order")
        b = [
            rhs[i] - sum((columns[j][i] * solution[j] for j in deps if columns[j][i]), F.zero)
            for i in ids
        ]
        if len(ids) == 1:
            j = perm[ids[0]]
            solution[j] = b[0] / columns[j][ids[0]]
        else:
            m = 5 * len(ids)
            rows = [{} for _ in range(m)]
            for i, h in enumerate(ids):
                for k, j in enumerate(perm[ids]):
                    v = columns[j][h]
                    if v:
                        for power in range(5):
                            for l, c in enumerate(_coordinates(v)):
                                if c:
                                    rows[5 * i + l][5 * k + power] = c
                            v *= generator
            vec = []
            for value in b:
                coords = _coordinates(value)
                vec.extend(coords + [Fraction()] * (5 - len(coords)))
            sol = _rational_solve(rows, vec)
            for k, j in enumerate(perm[ids]):
                solution[j] = F.make(
                    [sp.QQ(c.numerator, c.denominator) for c in reversed(sol[5 * k : 5 * k + 5])]
                )
        pending.remove(group)
    return solution


class _Precision(Exception):
    """An interval meets zero and must be refined."""


class _Nonpositive(Exception):
    """The current rounding is unsuitable for a strict certificate."""


def _display(num, den, rounding=ROUND_FLOOR):
    return Context(prec=9, rounding=rounding).divide(Decimal(num), Decimal(den))


class Balls:
    """Closed intervals [a,b]/S with outward rounding, using Python integers."""

    def __init__(self, F, bits):
        self.scale = 1 << bits
        self.root = F.interval(bits)
        self.x = (self.rational(self.root[0])[0], self.rational(self.root[1])[1])

    def rational(self, q):
        p = q.numerator * self.scale
        return p // q.denominator, -((-p) // q.denominator)

    def mul(self, a, b):
        products = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
        return min(products) // self.scale, -((-max(products)) // self.scale)

    def eval(self, a):
        v = (0, 0)
        for c in reversed(_coordinates(a)):
            lo, hi = self.mul(v, self.x)
            l, h = self.rational(c)
            v = (lo + l, hi + h)
        return v

    def positive(self, v, label):
        if v[0] <= 0:
            msg = f"{label}: lower={_display(v[0], self.scale)}"
            if v[1] <= 0:
                raise _Nonpositive(msg)
            raise _Precision(msg)

    def pivots(self, Y, t):
        A = [[self.eval(x) for x in row] for row in Y]
        for k in range(len(A)):
            p = A[k][k]
            self.positive(p, f"type {t}, LDL pivot {k}")
            yield p[0]
            inv = (self.scale**2 // p[1], -((-(self.scale**2)) // p[0]))
            for i in range(k + 1, len(A)):
                factor = self.mul(A[k][i], inv)
                for j in range(i, len(A)):
                    lo, hi = self.mul(factor, A[k][j])
                    a, b = A[i][j]
                    A[i][j] = (a - hi, b - lo)


def _certify(F, matrices, slack, mask, correction):
    for i in np.flatnonzero(mask):
        if slack[i]:
            raise ArithmeticError(f"Nonzero exact split residual in graph {i}")
    bits = 160
    # Include coefficient heights in the precision budget for cancellation in Horner's rule.
    magnitudes = (
        abs(c.numerator).bit_length() - c.denominator.bit_length()
        for a in list(slack) + list(correction)
        for c in _coordinates(a)
    )
    limit = max(bits, max(magnitudes, default=0) + 8192)
    while True:
        balls = Balls(F, bits)
        corr = max(max(abs(v) for v in balls.eval(c)) for c in correction)
        print(
            f"bits={bits} correction_inf <= {_display(corr, balls.scale, ROUND_CEILING)}",
            flush=True,
        )
        try:
            minimum = min(p for t, Y in enumerate(matrices) for p in balls.pivots(Y, t))
            print(f"certified minimum LDL pivot >= {_display(minimum, balls.scale)}", flush=True)
            for i in np.flatnonzero(~mask):
                balls.positive(balls.eval(slack[i]), f"non-split graph {i}")
            return balls.root
        except _Precision as exc:
            if bits >= limit:
                raise _Nonpositive(f"Could not separate from zero: {exc}") from exc
            bits = min(2 * bits, limit)


def _asc(value):
    # Decimal(int) is exact even for coefficients above Python's int-to-string limit.
    return [
        str(Decimal(c.numerator))
        if c.denominator == 1
        else f"{Decimal(c.numerator)}/{Decimal(c.denominator)}"
        for c in _coordinates(value)
    ] or ["0"]


def _edges(mask, n):
    return [[i, j] for i in range(n) for j in range(i + 1, n) if mask & bit(i, j)]


def _export(data, profile, F, bases, matrices, root):
    blocks = []
    for t, block in enumerate(data.types):
        flags = data.flags_by_type[t]
        cols, Y = bases[t], matrices[t]
        basis = None
        if profile.forced_nullspace_poly[t]:
            basis = [[_asc(col.get(i, F.zero)) for col in cols] for i in range(len(flags))]
        blocks.append(
            {
                "type_id": t,
                "q": block.q,
                "s": block.s,
                "type_edges": _edges(block.mask, block.q),
                "flags": [_edges(f, block.s) for f in flags],
                "basis_B_asc": basis,
                "Y_triu_asc": [_asc(Y[i][j]) for i in range(len(Y)) for j in range(i, len(Y))],
            }
        )
    obj = {
        "format_version": 1,
        "case_id": profile.case_id,
        "N": data.N,
        "target_k": 6,
        "target_edges": profile.target_edges,
        "field": {
            "min_poly_desc": list(profile.min_poly_coeffs),
            "root_interval": list(map(str, root)),
        },
        "bound_poly_asc": _asc(F.make(profile.lambda_poly.all_coeffs())),
        "construction": {
            "beta_poly_asc": _asc(F.make(profile.beta_poly.all_coeffs())),
            "E00": 1,
            "E01": "alpha",
            "E11": 0,
        },
        "blocks": blocks,
    }
    path = ROOT / "certs" / f"{profile.case_id}_N7_exact.json"
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp) / path.name
        with dest.open("w", encoding="utf8") as f:
            json.dump(obj, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
        os.replace(dest, path)
    return path


def round_certificate(flag_data, profile, sdp_result=None) -> Path:
    """Round a maximum-margin (bases, blocks) pair; obtain it on demand if omitted."""
    data = flag_data
    mask = np.asarray(profile.is_split_N, dtype=bool)
    if data.N != 7 or len(data.types) != 39 or mask.sum() != 164 or (~mask).sum() != 880:
        raise ValueError("Expected the locked N=7 flag data")
    if isinstance(sdp_result, SDPResult):
        orth = _orth_bases(data, profile)
        seed = [sdp_result.Y_blocks[t] for t in range(len(orth))]
    else:
        orth, seed = solve_max_margin_reduced(data, profile) if sdp_result is None else sdp_result
    F = Field(profile)
    bases, approx, initial, variables = [], [], [], []
    for t in range(len(data.types)):
        flags = data.flags_by_type[t]
        cols = _exact_basis(F, profile.forced_nullspace_poly[t], len(flags))
        b = np.zeros((len(flags), len(cols)))
        for j, col in enumerate(cols):
            for i, v in col.items():
                b[i, j] = float(F.real(v))
        if b.shape != orth[t].shape:
            raise ArithmeticError(f"Type {t}: numerical/exact nullities disagree")
        transform = linalg.lstsq(b, orth[t])[0]
        y = transform @ seed[t] @ transform.T
        y = (y + y.T) / 2
        if not np.isfinite(y).all() or np.linalg.eigvalsh(y)[0] <= 0:
            raise ArithmeticError(f"Type {t}: basis change lost positive definiteness")
        bases.append(cols)
        approx.append(b)
        initial.append(y)
        variables.extend((t, i, j) for i in range(len(cols)) for j in range(i, len(cols)))
    split = np.flatnonzero(mask)
    local, pivots = _select_pivots(_operator(data, approx, split).toarray())
    selected = split[local]
    pivot_vars = [variables[k] for k in pivots]
    columns = [None] * len(pivots)
    for t, prod in data.products.items():
        m = prod.numerators[selected].tocsc()
        for k, (block, i, j) in enumerate(pivot_vars):
            if t == block:
                columns[k] = _pivot_column(F, m, prod.denominator, bases[t], (i, j), len(selected))
    bound = F.make(profile.lambda_poly.all_coeffs())
    rhs = [
        bound - F.scalar(p.numerator, p.denominator)
        for p in compute_target_densities(data, profile.target_edges)
    ]
    for bits in (32, 40, 48):
        print(f"{profile.case_id}: rounding denominator 2^{bits}", flush=True)
        D = 1 << bits
        matrices = [[[F.scalar(round(float(x) * D), D) for x in row] for row in y] for y in initial]
        residual = _slacks(F, data, bases, matrices, selected, rhs)
        delta = _field_solve(F, columns, residual)
        for (t, i, j), correction in zip(pivot_vars, delta, strict=True):
            matrices[t][i][j] += correction
            matrices[t][j][i] = matrices[t][i][j]
        slacks = _slacks(F, data, bases, matrices, np.arange(len(mask)), rhs)
        try:
            root = _certify(F, matrices, slacks, mask, delta)
        except _Nonpositive as exc:
            print(f"2^{bits}: {exc}", flush=True)
            if bits == 48:
                raise
        else:
            return _export(data, profile, F, bases, matrices, root)
    raise ArithmeticError("No certified rounding")
