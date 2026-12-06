r"""Independent rigorous verifier for the uniqueness and vertex-level stability
algebraic lemmas of F11 (Conjecture 4.2) and F57 (Conjecture 4.9).

Precondition:
  Each certificate JSON passed to this script MUST first pass `src/verify_cert.py`
  with `--expected-case` (which certifies the complete N=7 graph universe, external
  theorem binding, root isolation, all 39 reduced PSD blocks, and all 1,044 slacks).

Verifies from first principles (exact Q(alpha) arithmetic + 90-digit outward-rounded
mpmath.iv interval arithmetic, ZERO floating-point heuristics or grid sampling):
  1. Exact co-rank 2 of block 0 (tau_1 = (1, empty), q=1, s=4) in the certified
     N=7 flag algebra certificate:
       - Independently computes v_{W,{0}} and v_{W,empty} in Q(alpha)^20 in the
         certificate's own flag ordering;
       - Certifies K^0 has exact rank 2 and K^0 @ B^0 == 0 identically in Q(alpha);
       - Certifies J1 = K1 u K3 (isolated root) has strictly positive density at V1
         and J2 = K_{1,2} u K1 (center root) has strictly positive density at V0.
  2. Exact global maximum of the vertex-contribution polynomial q_F(x0, x1) on
     [0, beta] x [0, 1-beta]:
       - Verifies q_F(P0) == lambda_F, dq/dx1(P0) == 0, q_F(P1) == lambda_F,
         dq/dx0(P1) == 0 EXACTLY in Q(alpha);
       - Certifies via interval arithmetic that on explicit neighborhoods U0, U1:
           * dq/dx0 > 0 on U0 and d^2q/dx1^2 < 0 on U0 (unique max on U0 is P0),
           * dq/dx1 < 0 on U1 and d^2q/dx0^2 < 0 on U1 (unique max on U1 is P1);
       - Certifies via adaptive interval branch-and-bound (mean-value form) that
         lambda_F - q_F(x0, x1) > 0 everywhere on ([0,beta] x [0,1-beta]) \ (U0 U U1).
  3. Exact positivity of the clique-part edge-addition polynomial d_{F,0}(q) > 0
     for all q in [0, alpha] (proving G[V0] is an exact clique for all large
     extremal graphs), and positivity of d_{F,1}(alpha) > 0 (remark on V1).

Usage:
    python src/verify_stability.py certs/F11_N7_exact.json certs/F57_N7_exact.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path

import mpmath as mp
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import verify_cert as vc


# ---------------------------------------------------------------------------
# Exact Q(alpha) helpers
# ---------------------------------------------------------------------------

def nf_pow(nf: vc.NumberFieldRing, base: tuple[Fraction, ...], e: int) -> tuple[Fraction, ...]:
    res = nf.from_fraction(Fraction(1))
    for _ in range(e):
        res = nf.mul(res, base)
    return res


def nf_alpha(nf: vc.NumberFieldRing) -> tuple[Fraction, ...]:
    return (Fraction(0), Fraction(1)) + (Fraction(0),) * (nf.deg - 2)


# ---------------------------------------------------------------------------
# 1. Exact co-rank 2 verification of block 0 (tau_1, q=1, s=4)
# ---------------------------------------------------------------------------

def rooted_orbit_size(mask: int, q: int, s: int) -> int:
    """Number of distinct labelled s-vertex extensions isomorphic to (mask, roots=[0..q-1])."""
    roots = tuple(range(q))
    aut = sum(1 for tail in permutations(range(q, s)) if vc.permute_mask(mask, s, roots + tail) == mask)
    return math.factorial(s - q) // aut


def compute_tau1_kernel_vectors(
    nf: vc.NumberFieldRing,
    beta_elem: tuple[Fraction, ...],
    flags_edges: list[list[list[int]]],
) -> tuple[list[tuple[Fraction, ...]], list[tuple[Fraction, ...]]]:
    """Compute exact v^{\tau_1, 4}_{(W, {0})} and v^{\tau_1, 4}_{(W, empty)} in Q(alpha)^20."""
    one = nf.from_fraction(Fraction(1))
    alpha = nf_alpha(nf)
    oma = nf.sub(one, alpha)
    omb = nf.sub(one, beta_elem)
    b_pows = [nf_pow(nf, beta_elem, i) for i in range(5)]
    omb_pows = [nf_pow(nf, omb, i) for i in range(5)]
    a_pows = [nf_pow(nf, alpha, i) for i in range(7)]
    oma_pows = [nf_pow(nf, oma, i) for i in range(7)]

    v_V0: list[tuple[Fraction, ...]] = []
    v_V1: list[tuple[Fraction, ...]] = []
    for f_edges in flags_edges:
        fm = vc.edges_to_mask(f_edges, 4)
        orb = rooted_orbit_size(fm, 1, 4)
        for root_side, out_vec in ((0, v_V0), (1, v_V1)):
            acc = nf.zero()
            for assign_free in product((0, 1), repeat=3):
                assign = (root_side,) + assign_free
                ok = True
                ce = 0
                cne = 0
                for j in range(4):
                    for i in range(j):
                        has_e = bool(fm & vc.edge_bit(i, j))
                        ai, aj = assign[i], assign[j]
                        if ai == 0 and aj == 0:
                            if not has_e:
                                ok = False
                                break
                        elif ai == 1 and aj == 1:
                            if has_e:
                                ok = False
                                break
                        else:
                            if has_e:
                                ce += 1
                            else:
                                cne += 1
                    if not ok:
                        break
                if ok:
                    n0 = sum(1 for x in assign_free if x == 0)
                    n1 = 3 - n0
                    term = nf.mul(b_pows[n0], omb_pows[n1])
                    term = nf.mul(term, a_pows[ce])
                    term = nf.mul(term, oma_pows[cne])
                    acc = nf.add(acc, term)
            out_vec.append(nf.scale(acc, Fraction(orb)))
    return v_V0, v_V1


def verify_block0_corank2(
    nf: vc.NumberFieldRing,
    beta_elem: tuple[Fraction, ...],
    block0: dict,
    alpha_powers_iv: list[mp.iv.mpf],
) -> None:
    if block0["q"] != 1 or block0["s"] != 4:
        raise AssertionError(f"Expected block 0 to be (q=1, s=4), got ({block0['q']}, {block0['s']})")
    flags_edges = block0["flags"]
    d = len(flags_edges)
    if d != 20:
        raise AssertionError(f"Expected 20 1-rooted 4-flags, got {d}")
    B_raw = block0["basis_B_asc"]
    if B_raw is None:
        raise AssertionError("Block 0 must have an explicit basis_B_asc")
    r = len(B_raw[0])
    if r != 18:
        raise AssertionError(f"Expected block 0 reduced dimension r=18 (corank 2), got r={r}")
    B_exact = [[nf.parse(cell) for cell in row] for row in B_raw]

    v0, v1 = compute_tau1_kernel_vectors(nf, beta_elem, flags_edges)
    # 1a. Verify probability sums == 1 exactly in Q(alpha)
    one = nf.from_fraction(Fraction(1))
    s0 = nf.zero()
    s1 = nf.zero()
    for a, b in zip(v0, v1):
        s0 = nf.add(s0, a)
        s1 = nf.add(s1, b)
    if s0 != one or s1 != one:
        raise AssertionError("Rooted 4-flag density vectors do not sum to 1 exactly")

    # 1b. Verify K^0 @ B^0 == 0 EXACTLY in Q(alpha)
    z = nf.zero()
    for vec_name, vec in (("v_{W,{0}}", v0), ("v_{W,empty}", v1)):
        for col in range(r):
            dot = z
            for row in range(d):
                if B_exact[row][col] != z and vec[row] != z:
                    dot = nf.add(dot, nf.mul(vec[row], B_exact[row][col]))
            if dot != z:
                raise AssertionError(f"Block 0 kernel mismatch: {vec_name} . B[:, {col}] != 0")

    # 1c. Verify B^0 has full column rank 18 and Y^0_reduced is strictly positive definite
    # (so rank(X^0) == 18 and ker(X^0) == span(v0, v1) of dimension EXACTLY 2)
    B_iv = [[vc.eval_nf_iv(B_exact[i][j], alpha_powers_iv) for j in range(r)] for i in range(d)]
    BtB_iv = [[sum(B_iv[k_][i] * B_iv[k_][j] for k_ in range(d)) for j in range(r)] for i in range(r)]
    ok_b, min_bpiv = vc.verify_iv_spd(BtB_iv)
    if not ok_b:
        raise AssertionError(f"Block 0 B^T B not full rank! min pivot={min_bpiv}")
    Y_triu = block0["Y_triu_asc"]
    if len(Y_triu) != r * (r + 1) // 2:
        raise AssertionError("Block 0 Y_triu_asc length mismatch")
    Y_iv = [[mp.iv.mpf(0)] * r for _ in range(r)]
    pos = 0
    for i in range(r):
        for j in range(i, r):
            v_iv = vc.eval_nf_iv(nf.parse(Y_triu[pos]), alpha_powers_iv)
            Y_iv[i][j] = Y_iv[j][i] = v_iv
            pos += 1
    ok_y, min_ypiv = vc.verify_iv_spd(Y_iv)
    if not ok_y:
        raise AssertionError(f"Block 0 Y_reduced not SPD! min pivot={min_ypiv}")

    # 1d. Verify J1 = K1 u K3 (root 0 isolated, 1-2-3 triangle) and J2 = K_{1,2} u K1 (root 0 center of cherry)
    # Specifically: v0[J1] == 0, v1[J1] > 0; v1[J2] == 0, v0[J2] > 0.
    j1_canon = vc.canonical_rooted_flag(vc.edges_to_mask([[1, 2], [1, 3], [2, 3]], 4), 1, 4)
    j2_canon = vc.canonical_rooted_flag(vc.edges_to_mask([[0, 1], [0, 2]], 4), 1, 4)
    idx_j1 = idx_j2 = None
    for fi, fe in enumerate(flags_edges):
        cf = vc.canonical_rooted_flag(vc.edges_to_mask(fe, 4), 1, 4)
        if cf == j1_canon:
            idx_j1 = fi
        if cf == j2_canon:
            idx_j2 = fi
    if idx_j1 is None or idx_j2 is None:
        raise AssertionError("Could not locate separating flags J1, J2 in block 0")
    if v0[idx_j1] != z or v1[idx_j2] != z:
        raise AssertionError("Separating flags J1, J2 do not vanish on expected side")
    val_v1_j1 = vc.eval_nf_iv(v1[idx_j1], alpha_powers_iv)
    val_v0_j2 = vc.eval_nf_iv(v0[idx_j2], alpha_powers_iv)
    if not (val_v1_j1.a > 0 and val_v0_j2.a > 0):
        raise AssertionError("Separating flags J1, J2 not strictly positive on opposite side")
    # This 2x2 submatrix [[0, >0], [>0, 0]] also proves linear independence of (v0, v1)!


# ---------------------------------------------------------------------------
# 2. Exact q_F(x0, x1) computation and interval branch-and-bound proof
# ---------------------------------------------------------------------------

def build_exact_qF_monomials(
    nf: vc.NumberFieldRing,
    beta_elem: tuple[Fraction, ...],
    target_edges: list[list[int]],
    k: int = 6,
) -> dict[tuple[int, int], tuple[Fraction, ...]]:
    """Return exact coefficients c_{i,j} in Q(alpha) of q_F(x0, x1) = sum c_{i,j} x0^i x1^j."""
    t_mask = vc.edges_to_mask(target_edges, k)
    _, aut = vc.canonical_unlabelled(t_mask, k)
    one = nf.from_fraction(Fraction(1))
    alpha = nf_alpha(nf)
    oma = nf.sub(one, alpha)
    omb = nf.sub(one, beta_elem)
    a_pows = [nf_pow(nf, alpha, i) for i in range(16)]
    oma_pows = [nf_pow(nf, oma, i) for i in range(16)]

    # Represent bivariate poly as dict[(i, j)] -> nf element
    def poly_mul(p1, p2):
        out: dict[tuple[int, int], tuple[Fraction, ...]] = {}
        for (i1, j1), c1 in p1.items():
            for (i2, j2), c2 in p2.items():
                key = (i1 + i2, j1 + j2)
                prod = nf.mul(c1, c2)
                out[key] = nf.add(out[key], prod) if key in out else prod
        return out

    lin_x0 = {(1, 0): one}
    lin_b_minus_x0 = {(0, 0): beta_elem, (1, 0): nf.from_fraction(Fraction(-1))}
    lin_x1 = {(0, 1): one}
    lin_omb_minus_x1 = {(0, 0): omb, (0, 1): nf.from_fraction(Fraction(-1))}

    total: dict[tuple[int, int], tuple[Fraction, ...]] = {}
    for root in range(k):
        others = [v for v in range(k) if v != root]
        for assign in product((0, 1), repeat=k - 1):
            ok = True
            ce = cne = 0
            for i in range(k - 1):
                for j in range(i + 1, k - 1):
                    has_e = bool(t_mask & vc.edge_bit(others[i], others[j]))
                    ai, aj = assign[i], assign[j]
                    if ai == 0 and aj == 0:
                        if not has_e:
                            ok = False
                            break
                    elif ai == 1 and aj == 1:
                        if has_e:
                            ok = False
                            break
                    else:
                        if has_e:
                            ce += 1
                        else:
                            cne += 1
                if not ok:
                    break
            if not ok:
                continue
            term = {(0, 0): nf.mul(a_pows[ce], oma_pows[cne])}
            for i in range(k - 1):
                has_e = bool(t_mask & vc.edge_bit(root, others[i]))
                if assign[i] == 0:
                    term = poly_mul(term, lin_x0 if has_e else lin_b_minus_x0)
                else:
                    term = poly_mul(term, lin_x1 if has_e else lin_omb_minus_x1)
            for key, val in term.items():
                total[key] = nf.add(total[key], val) if key in total else val

    scale = Fraction(math.factorial(k - 1), aut)
    return {key: nf.scale(val, scale) for key, val in total.items() if val != nf.zero()}


def diff_biv(poly: dict[tuple[int, int], tuple[Fraction, ...]], var: int, nf: vc.NumberFieldRing):
    out = {}
    for (i, j), c in poly.items():
        if var == 0 and i > 0:
            out[(i - 1, j)] = nf.scale(c, Fraction(i))
        elif var == 1 and j > 0:
            out[(i, j - 1)] = nf.scale(c, Fraction(j))
    return out


def eval_biv_nf(poly, x0_elem, x1_elem, nf: vc.NumberFieldRing):
    x0_p = [nf_pow(nf, x0_elem, i) for i in range(7)]
    x1_p = [nf_pow(nf, x1_elem, i) for i in range(7)]
    acc = nf.zero()
    for (i, j), c in poly.items():
        acc = nf.add(acc, nf.mul(c, nf.mul(x0_p[i], x1_p[j])))
    return acc


def eval_biv_iv(poly_iv: dict[tuple[int, int], mp.iv.mpf], x0: mp.iv.mpf, x1: mp.iv.mpf) -> mp.iv.mpf:
    x0_p = [mp.iv.mpf(1)]
    x1_p = [mp.iv.mpf(1)]
    for _ in range(6):
        x0_p.append(x0_p[-1] * x0)
        x1_p.append(x1_p[-1] * x1)
    acc = mp.iv.mpf(0)
    for (i, j), c in poly_iv.items():
        acc += c * x0_p[i] * x1_p[j]
    return acc


def verify_qF_global_max(
    case_id: str,
    nf: vc.NumberFieldRing,
    beta_elem: tuple[Fraction, ...],
    bound_elem: tuple[Fraction, ...],
    target_edges: list[list[int]],
    alpha_iv: mp.iv.mpf,
    alpha_powers_iv: list[mp.iv.mpf],
) -> dict:
    qF = build_exact_qF_monomials(nf, beta_elem, target_edges)
    dq0 = diff_biv(qF, 0, nf)
    dq1 = diff_biv(qF, 1, nf)
    d2q00 = diff_biv(dq0, 0, nf)
    d2q11 = diff_biv(dq1, 1, nf)

    one = nf.from_fraction(Fraction(1))
    alpha = nf_alpha(nf)
    omb = nf.sub(one, beta_elem)
    zero = nf.zero()

    # P0 = (beta, (1-beta)*alpha), P1 = (beta*alpha, 0)
    p0_x0, p0_x1 = beta_elem, nf.mul(omb, alpha)
    p1_x0, p1_x1 = nf.mul(beta_elem, alpha), zero

    # 2a. Exact Q(alpha) identities at P0 and P1
    if eval_biv_nf(qF, p0_x0, p0_x1, nf) != bound_elem:
        raise AssertionError(f"{case_id}: qF(P0) != lambda_F in Q(alpha)")
    if eval_biv_nf(dq1, p0_x0, p0_x1, nf) != zero:
        raise AssertionError(f"{case_id}: dqF/dx1(P0) != 0 in Q(alpha)")
    if eval_biv_nf(qF, p1_x0, p1_x1, nf) != bound_elem:
        raise AssertionError(f"{case_id}: qF(P1) != lambda_F in Q(alpha)")
    if eval_biv_nf(dq0, p1_x0, p1_x1, nf) != zero:
        raise AssertionError(f"{case_id}: dqF/dx0(P1) != 0 in Q(alpha)")

    # Convert polynomial coefficients to rigorous intervals
    to_iv = lambda poly: {k: vc.eval_nf_iv(v, alpha_powers_iv) for k, v in poly.items()}
    qF_iv = to_iv(qF)
    dq0_iv = to_iv(dq0)
    dq1_iv = to_iv(dq1)
    d2q00_iv = to_iv(d2q00)
    d2q11_iv = to_iv(d2q11)
    lam_iv = vc.eval_nf_iv(bound_elem, alpha_powers_iv)
    beta_iv = vc.eval_nf_iv(beta_elem, alpha_powers_iv)
    omb_iv = mp.iv.mpf(1) - beta_iv
    p0_x1_iv = omb_iv * alpha_iv
    p1_x0_iv = beta_iv * alpha_iv

    # Use rational outer endpoints for domain covering [0, beta] x [0, 1-beta]:
    # Cover [0, beta_hi] x [0, omb_hi] where beta_hi = upper endpoint of beta_iv (Wait:
    # actually x0 <= beta and x1 <= 1-beta! For U0 we use [beta_lo - delta, beta_hi] x ...
    # and check dq0 > 0 on ALL of [beta_lo - delta, beta_hi] x [p0_x1_lo - delta, p0_x1_hi + delta],
    # which guarantees for ANY true beta in [beta_lo, beta_hi] and x0 <= beta, qF(x0, x1) <= qF(beta, x1)!).
    delta = mp.mpf("0.005")
    u0_x0 = mp.iv.mpf([beta_iv.a - delta, beta_iv.b])
    u0_x1 = mp.iv.mpf([p0_x1_iv.a - delta, p0_x1_iv.b + delta])
    if not (u0_x0.a > 0 and u0_x1.a > 0 and u0_x1.b < omb_iv.a):
        raise AssertionError(f"{case_id}: U0 box out of domain")
    dq0_u0 = eval_biv_iv(dq0_iv, u0_x0, u0_x1)
    d2q11_u0 = eval_biv_iv(d2q11_iv, beta_iv, u0_x1)
    if not (dq0_u0.a > 0 and d2q11_u0.b < 0):
        raise AssertionError(f"{case_id}: U0 local uniqueness check failed: dq0={dq0_u0}, d2q11={d2q11_u0}")

    u1_x0 = mp.iv.mpf([p1_x0_iv.a - delta, p1_x0_iv.b + delta])
    u1_x1 = mp.iv.mpf([mp.mpf(0), delta])
    if not (u1_x0.a > 0 and u1_x0.b < beta_iv.a and u1_x1.b < omb_iv.a):
        raise AssertionError(f"{case_id}: U1 box out of domain")
    dq1_u1 = eval_biv_iv(dq1_iv, u1_x0, u1_x1)
    d2q00_u1 = eval_biv_iv(d2q00_iv, u1_x0, mp.iv.mpf(0))
    if not (dq1_u1.b < 0 and d2q00_u1.b < 0):
        raise AssertionError(f"{case_id}: U1 local uniqueness check failed: dq1={dq1_u1}, d2q00={d2q00_u1}")

    # 2b. Rigorous adaptive interval branch-and-bound on ([0, beta_hi] x [0, omb_hi]) \ (U0 U U1)
    # Note: a box B = [a0, b0] x [a1, b1] is strictly inside U0 if a0 >= u0_x0.a and a1 >= u0_x1.a and b1 <= u0_x1.b
    # (since b0 <= beta_iv.b always). Similarly for U1 if a0 >= u1_x0.a and b0 <= u1_x0.b and b1 <= u1_x1.b.
    # For tighter bounds, use centered mean-value form:
    #   qF(B) subset qF(c) + dq0(B)*(B0 - c0) + dq1(B)*(B1 - c1)
    stack = [(mp.mpf(0), beta_iv.b, mp.mpf(0), omb_iv.b, 0)]
    boxes_visited = 0
    leaf_boxes_certified = 0
    min_gap_rem = float("inf")
    while stack:
        a0, b0, a1, b1, depth = stack.pop()
        # Covered completely by U0 or U1?
        if a0 >= u0_x0.a and a1 >= u0_x1.a and b1 <= u0_x1.b:
            continue
        if a0 >= u1_x0.a and b0 <= u1_x0.b and b1 <= u1_x1.b:
            continue
        boxes_visited += 1
        I0 = mp.iv.mpf([a0, b0])
        I1 = mp.iv.mpf([a1, b1])
        c0 = mp.iv.mpf((a0 + b0) / 2)
        c1 = mp.iv.mpf((a1 + b1) / 2)
        # Intersect direct evaluation and mean-value form
        val_direct = eval_biv_iv(qF_iv, I0, I1)
        val_mv = eval_biv_iv(qF_iv, c0, c1) + eval_biv_iv(dq0_iv, I0, I1) * (I0 - c0) + eval_biv_iv(dq1_iv, I0, I1) * (I1 - c1)
        # Rigorous outward-rounded lower bound on (lambda_F - q_F(B))
        gap_direct = lam_iv - val_direct
        gap_mv = lam_iv - val_mv
        best_gap_iv = gap_direct if gap_direct.a >= gap_mv.a else gap_mv
        if best_gap_iv.a > 0:
            leaf_boxes_certified += 1
            gap_lo = float(best_gap_iv.a.a)
            if gap_lo < min_gap_rem:
                min_gap_rem = gap_lo
            continue
        if depth >= 22:
            raise AssertionError(
                f"{case_id}: branch-and-bound failed to separate box [{a0},{b0}]x[{a1},{b1}] (gap_iv={best_gap_iv})"
            )
        # Bisect along longer side
        if (b0 - a0) >= (b1 - a1):
            m = (a0 + b0) / 2
            stack.append((a0, m, a1, b1, depth + 1))
            stack.append((m, b0, a1, b1, depth + 1))
        else:
            m = (a1 + b1) / 2
            stack.append((a0, b0, a1, m, depth + 1))
            stack.append((a0, b0, m, b1, depth + 1))

    return {
        "delta": float(delta),
        "U0_dq0_lo": float(dq0_u0.a),
        "U0_d2q11_hi": float(d2q11_u0.b),
        "U1_dq1_hi": float(dq1_u1.b),
        "U1_d2q00_hi": float(d2q00_u1.b),
        "remainder_boxes_visited": boxes_visited,
        "remainder_leaf_boxes_certified": leaf_boxes_certified,
        "remainder_min_gap_lo": min_gap_rem,
    }


# ---------------------------------------------------------------------------
# 3. Exact edge-flip polynomials d_{F,0}(q) > 0 on [0, alpha] and d_{F,1}(alpha) > 0
# ---------------------------------------------------------------------------

def build_exact_edge_flip_poly(
    nf: vc.NumberFieldRing,
    beta_elem: tuple[Fraction, ...],
    target_edges: list[list[int]],
    side: int,
    k: int = 6,
) -> list[tuple[Fraction, ...]]:
    """Return exact ascending coefficients [c0, c1, ..., c4] in Q(alpha) of d_{F,side}(q)."""
    t_mask = vc.edges_to_mask(target_edges, k)
    _, aut = vc.canonical_unlabelled(t_mask, k)
    one = nf.from_fraction(Fraction(1))
    alpha = nf_alpha(nf)
    oma = nf.sub(one, alpha)
    omb = nf.sub(one, beta_elem)
    a_pows = [nf_pow(nf, alpha, i) for i in range(16)]
    oma_pows = [nf_pow(nf, oma, i) for i in range(16)]

    m_same = beta_elem if side == 0 else omb
    m_other = omb if side == 0 else beta_elem
    # Linear polynomials in q: [const, q_coeff]
    one_minus_2a = nf.sub(one, nf.scale(alpha, Fraction(2)))
    w_other = {
        (1, 1): [nf.zero(), m_other],
        (1, 0): [nf.mul(m_other, alpha), nf.scale(m_other, Fraction(-1))],
        (0, 1): [nf.mul(m_other, alpha), nf.scale(m_other, Fraction(-1))],
        (0, 0): [nf.mul(m_other, one_minus_2a), m_other],
    }

    def uni_mul(p1, p2):
        out = [nf.zero()] * (len(p1) + len(p2) - 1)
        for i, c1 in enumerate(p1):
            for j, c2 in enumerate(p2):
                out[i + j] = nf.add(out[i + j], nf.mul(c1, c2))
        return out

    total = [nf.zero()] * (k - 1)
    for iu in range(k):
        for iv in range(k):
            if iu == iv:
                continue
            sign = Fraction(1) if (t_mask & vc.edge_bit(iu, iv)) else Fraction(-1)
            others = [v for v in range(k) if v not in (iu, iv)]
            for assign in product((0, 1), repeat=k - 2):
                ok = True
                ce = cne = 0
                for i in range(k - 2):
                    for j in range(i + 1, k - 2):
                        has_e = bool(t_mask & vc.edge_bit(others[i], others[j]))
                        ai, aj = assign[i], assign[j]
                        if ai == 0 and aj == 0:
                            if not has_e:
                                ok = False
                                break
                        elif ai == 1 and aj == 1:
                            if has_e:
                                ok = False
                                break
                        else:
                            if has_e:
                                ce += 1
                            else:
                                cne += 1
                    if not ok:
                        break
                if not ok:
                    continue
                term = [nf.scale(nf.mul(a_pows[ce], oma_pows[cne]), sign)]
                for i in range(k - 2):
                    eu = 1 if (t_mask & vc.edge_bit(iu, others[i])) else 0
                    ev = 1 if (t_mask & vc.edge_bit(iv, others[i])) else 0
                    if assign[i] == side:
                        req = 1 if side == 0 else 0
                        if eu != req or ev != req:
                            ok = False
                            break
                        term = [nf.mul(c, m_same) for c in term]
                    else:
                        term = uni_mul(term, w_other[(eu, ev)])
                if ok:
                    for idx, c in enumerate(term):
                        total[idx] = nf.add(total[idx], c)

    scale = Fraction(math.factorial(k - 2), aut)
    return [nf.scale(c, scale) for c in total]


def eval_uni_iv(coeffs_iv: list[mp.iv.mpf], q: mp.iv.mpf) -> mp.iv.mpf:
    acc = mp.iv.mpf(0)
    for c in reversed(coeffs_iv):
        acc = acc * q + c
    return acc


def verify_dF0_positive(
    case_id: str,
    nf: vc.NumberFieldRing,
    beta_elem: tuple[Fraction, ...],
    target_edges: list[list[int]],
    alpha_iv: mp.iv.mpf,
    alpha_powers_iv: list[mp.iv.mpf],
) -> dict:
    d0 = build_exact_edge_flip_poly(nf, beta_elem, target_edges, side=0)
    d1 = build_exact_edge_flip_poly(nf, beta_elem, target_edges, side=1)
    d0_iv = [vc.eval_nf_iv(c, alpha_powers_iv) for c in d0]
    d1_iv = [vc.eval_nf_iv(c, alpha_powers_iv) for c in d1]

    # Certify d_{F,0}(q) > 0 on [0, alpha_hi + 0.005] (slightly beyond alpha to absorb o(1) slack in q <= alpha + o(1))
    q_hi = alpha_iv.b + mp.mpf("0.005")
    n_sub = 64
    step = q_hi / n_sub
    min_lo = float("inf")
    for k_i in range(n_sub):
        Iq = mp.iv.mpf([k_i * step, (k_i + 1) * step])
        val = eval_uni_iv(d0_iv, Iq)
        if not (val.a > 0):
            raise AssertionError(f"{case_id}: d_{{F,0}} not strictly positive on {Iq}: {val}")
        min_lo = min(min_lo, float(val.a))

    # Also certify d_{F,1}(alpha) > 0 (for the remark on V1)
    d1_at_alpha = eval_uni_iv(d1_iv, alpha_iv)
    if not (d1_at_alpha.a > 0):
        raise AssertionError(f"{case_id}: expected d_{{F,1}}(alpha) > 0, got {d1_at_alpha}")

    return {
        "dF0_min_on_0_to_alpha_plus_0.005_lo": min_lo,
        "dF1_at_alpha_lo": float(d1_at_alpha.a),
    }


def verify_stability_for_cert(cert_path: Path, expected_case: str | None = None) -> dict:
    t0 = time.perf_counter()
    cert = json.loads(cert_path.read_text(encoding="utf8"))
    case_id = expected_case or cert["case_id"]
    spec = vc.EXPECTED_THEOREMS[case_id]

    nf = vc.NumberFieldRing(spec["min_poly_desc"])
    lo_in = Fraction(cert["field"]["root_interval"][0])
    hi_in = Fraction(cert["field"]["root_interval"][1])
    lo, hi = nf.isolate_and_refine_root(lo_in, hi_in, target_bits=240)
    win_lo, win_hi = spec["alpha_window"]
    if not (win_lo <= lo and hi <= win_hi):
        raise ValueError(f"{case_id}: root outside expected window")

    mp.iv.dps = 90
    alpha_iv = mp.iv.mpf([vc.frac_to_iv(lo).a, vc.frac_to_iv(hi).b])
    alpha_powers_iv = [mp.iv.mpf(1)]
    for _ in range(1, nf.deg):
        alpha_powers_iv.append(alpha_powers_iv[-1] * alpha_iv)

    beta_elem = nf.parse(spec["beta_poly_asc"])
    bound_elem = nf.parse(spec["bound_poly_asc"])
    target_edges = spec["target_edges"]

    # 1. Verify exact co-rank 2 of block 0
    verify_block0_corank2(nf, beta_elem, cert["blocks"][0], alpha_powers_iv)

    # 2. Rigorously certify q_F(x0, x1) <= lambda_F with unique maxima at P0, P1
    qF_info = verify_qF_global_max(case_id, nf, beta_elem, bound_elem, target_edges, alpha_iv, alpha_powers_iv)

    # 3. Rigorously certify d_{F,0}(q) > 0 on [0, alpha + 0.005] and d_{F,1}(alpha) > 0
    dF_info = verify_dF0_positive(case_id, nf, beta_elem, target_edges, alpha_iv, alpha_powers_iv)

    dt = time.perf_counter() - t0
    def floor_sig(val: float, digits: int = 5) -> str:
        # Conservative downward-rounded display so printed lower bounds never round upward
        if val <= 0:
            return f"{val:.{digits}e}"
        exp = math.floor(math.log10(val))
        scale = 10 ** (digits - 1 - exp)
        floored = math.floor(val * scale) / scale
        return f"{floored:.{digits - 1}e}"

    print(
        f"[{case_id}] STABILITY PASS in {dt:.2f}s! "
        f"block0 corank=2 (K0*B0==0 exact), "
        f"qF certified unique max at P0/P1 ({qF_info['remainder_leaf_boxes_certified']} leaf / {qF_info['remainder_boxes_visited']} visited boxes, "
        f"min_rem_gap>={floor_sig(qF_info['remainder_min_gap_lo'])}), "
        f"dF0>={floor_sig(dF_info['dF0_min_on_0_to_alpha_plus_0.005_lo'])} on [0, alpha+0.005], "
        f"dF1(alpha)>={floor_sig(dF_info['dF1_at_alpha_lo'])}"
    )
    return {"case_id": case_id, "status": "PASS", "seconds": dt, "qF": qF_info, "dF": dF_info}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python src/verify_stability.py <cert1.json> [cert2.json ...]")
        return 2
    for arg in argv[1:]:
        p = Path(arg)
        prefix = p.name.split("_", 1)[0]
        verify_stability_for_cert(p, expected_case=prefix if prefix in vc.EXPECTED_THEOREMS else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
