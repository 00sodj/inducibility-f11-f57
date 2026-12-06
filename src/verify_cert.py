"""Independent, zero-trust verifier for exact N=7 flag algebra certificates in Q(alpha).

This module deliberately imports NOTHING from flag_engine, graphon_exact,
sdp_solver, or exact_round. It relies only on Python stdlib, numpy, networkx
(graph atlas, whose completeness is independently proven via orbit-size sum
sum(N! / |Aut(H)|) == 2^(N*(N-1)/2)), sympy (Sturm root counting), and
mpmath.iv (rigorous outward-rounded interval arithmetic).

Usage:
    python src/verify_cert.py certs/F11_N7_exact.json
    python src/verify_cert.py certs/F57_N7_exact.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

import mpmath as mp
import networkx as nx
import sympy as sp

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


# ---------------------------------------------------------------------------
# Exact arithmetic in Q[x] / (min_poly(x)) using Python Fraction
# ---------------------------------------------------------------------------

class NumberFieldRing:
    """Exact polynomial arithmetic modulo an integer polynomial m(x)."""

    def __init__(self, min_poly_desc: list[int]) -> None:
        if len(min_poly_desc) < 2 or min_poly_desc[0] == 0:
            raise ValueError("Invalid minimal polynomial")
        self.min_poly_desc = [int(c) for c in min_poly_desc]
        self.deg = len(min_poly_desc) - 1
        lead = Fraction(self.min_poly_desc[0])
        # Store monic polynomial in ascending order: x^deg + sum_{i<deg} m[i] x^i
        self.monic_asc = [Fraction(c) / lead for c in reversed(self.min_poly_desc)]
        # Precompute x^k mod m(x) for k = 0 .. 2*deg - 2
        self.red_table: list[tuple[Fraction, ...]] = []
        cur = [Fraction(0)] * self.deg
        cur[0] = Fraction(1)
        for _ in range(2 * self.deg):
            self.red_table.append(tuple(cur))
            # Multiply cur by x and reduce
            nxt = [Fraction(0)] + cur[:-1]
            top = cur[-1]
            if top:
                for i in range(self.deg):
                    nxt[i] -= top * self.monic_asc[i]
            cur = nxt

    def parse(self, coeffs_asc: list[str]) -> tuple[Fraction, ...]:
        if not isinstance(coeffs_asc, list) or not (1 <= len(coeffs_asc) <= self.deg):
            raise ValueError(f"Expected 1..{self.deg} ascending rational strings, got {coeffs_asc!r}")
        out = [Fraction(0)] * self.deg
        for i, s in enumerate(coeffs_asc):
            out[i] = Fraction(s)
        return tuple(out)

    def zero(self) -> tuple[Fraction, ...]:
        return (Fraction(0),) * self.deg

    def from_fraction(self, q: Fraction) -> tuple[Fraction, ...]:
        out = [Fraction(0)] * self.deg
        out[0] = q
        return tuple(out)

    def add(self, a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        return tuple(x + y for x, y in zip(a, b))

    def sub(self, a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        return tuple(x - y for x, y in zip(a, b))

    def scale(self, a: tuple[Fraction, ...], s: Fraction) -> tuple[Fraction, ...]:
        if s == 0:
            return self.zero()
        return tuple(x * s for x in a)

    def mul(self, a: tuple[Fraction, ...], b: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
        prod = [Fraction(0)] * (2 * self.deg - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    if bj:
                        prod[i + j] += ai * bj
        out = [Fraction(0)] * self.deg
        for k, ck in enumerate(prod):
            if ck:
                rk = self.red_table[k]
                for i in range(self.deg):
                    if rk[i]:
                        out[i] += ck * rk[i]
        return tuple(out)

    def eval_exact_at_fraction(self, coeffs_asc: list[Fraction] | tuple[Fraction, ...], x: Fraction) -> Fraction:
        acc = Fraction(0)
        for c in reversed(coeffs_asc):
            acc = acc * x + c
        return acc

    def isolate_and_refine_root(self, lo: Fraction, hi: Fraction, target_bits: int = 200) -> tuple[Fraction, Fraction]:
        if not (lo < hi):
            raise ValueError("root_interval must satisfy lo < hi")
        x = sp.Symbol("x")
        poly = sp.Poly.from_list([sp.Integer(c) for c in self.min_poly_desc], x, domain=sp.ZZ)
        # Verify irreducible over QQ (implies square-free) & unique real root in [lo, hi]
        if not poly.is_irreducible:
            raise ValueError("Minimal polynomial is not irreducible over QQ")
        if sp.gcd(poly, poly.diff()).degree() > 0:
            raise ValueError("Minimal polynomial is not square-free")
        n_roots = poly.count_roots(sp.Rational(lo.numerator, lo.denominator),
                                   sp.Rational(hi.numerator, hi.denominator))
        if n_roots != 1:
            raise ValueError(f"Expected exactly 1 real root in [{lo}, {hi}], found {n_roots}")

        m_asc = [Fraction(c) for c in reversed(self.min_poly_desc)]
        f_lo = self.eval_exact_at_fraction(m_asc, lo)
        f_hi = self.eval_exact_at_fraction(m_asc, hi)
        if f_lo == 0 or f_hi == 0 or (f_lo > 0) == (f_hi > 0):
            raise ValueError("Minimal polynomial does not strictly change sign across root_interval")

        # Exact rational bisection until hi - lo < 2^(-target_bits)
        a, b = lo, hi
        fa = f_lo
        while (b - a) * (1 << target_bits) > 1:
            mid = (a + b) / 2
            fm = self.eval_exact_at_fraction(m_asc, mid)
            if fm == 0:
                return mid, mid
            if (fa > 0) == (fm > 0):
                a, fa = mid, fm
            else:
                b = mid
        return a, b


def frac_to_iv(q: Fraction) -> mp.iv.mpf:
    """Rigorous outward-rounded interval enclosure of an exact Fraction."""
    return mp.iv.mpf(q.numerator) / mp.iv.mpf(q.denominator)


def eval_nf_iv(elem: tuple[Fraction, ...], alpha_powers_iv: list[mp.iv.mpf]) -> mp.iv.mpf:
    acc = mp.iv.mpf(0)
    for c, ap in zip(elem, alpha_powers_iv):
        if c:
            acc += frac_to_iv(c) * ap
    return acc


def verify_iv_spd(mat_iv: list[list[mp.iv.mpf]]) -> tuple[bool, float]:
    """Rigorous interval LDL^T check proving symmetric positive definiteness.

    Returns (is_spd, min_pivot_lower_bound).
    """
    r = len(mat_iv)
    if r == 0:
        return True, float("inf")
    L = [[mp.iv.mpf(0)] * r for _ in range(r)]
    D = [mp.iv.mpf(0)] * r
    min_lower = float("inf")
    for k in range(r):
        s = mat_iv[k][k]
        for p in range(k):
            s -= (L[k][p] ** 2) * D[p]
        lo = float(s.a)
        if not (s.a > 0):
            return False, lo
        if lo < min_lower:
            min_lower = lo
        D[k] = s
        L[k][k] = mp.iv.mpf(1)
        for i in range(k + 1, r):
            val = mat_iv[i][k]
            for p in range(k):
                val -= L[i][p] * L[k][p] * D[p]
            L[i][k] = val / s
    return True, min_lower


# ---------------------------------------------------------------------------
# Independent graph & flag combinatorics (zero imports from M1-M4)
# ---------------------------------------------------------------------------

def edge_bit(u: int, v: int) -> int:
    if u > v:
        u, v = v, u
    return 1 << (v * (v - 1) // 2 + u)


def edges_to_mask(edges: list[list[int]] | list[tuple[int, int]], n: int) -> int:
    mask = 0
    seen = set()
    for e in edges:
        if len(e) != 2:
            raise ValueError(f"Bad edge: {e}")
        u, v = int(e[0]), int(e[1])
        if not (0 <= u < n and 0 <= v < n) or u == v:
            raise ValueError(f"Out-of-range edge: {e} for n={n}")
        key = (u, v) if u < v else (v, u)
        if key in seen:
            raise ValueError(f"Duplicate edge: {e}")
        seen.add(key)
        mask |= edge_bit(u, v)
    return mask


def permute_mask(mask: int, n: int, order: tuple[int, ...]) -> int:
    out = 0
    for j in range(len(order)):
        vj = order[j]
        for i in range(j):
            if mask & edge_bit(order[i], vj):
                out |= edge_bit(i, j)
    return out


def canonical_unlabelled(mask: int, n: int) -> tuple[int, int]:
    """Return (canonical_mask, |Aut(G)|) for an unlabelled graph on n vertices."""
    degs = [sum(1 for j in range(n) if j != i and (mask & edge_bit(i, j))) for i in range(n)]
    sig = [(degs[i], tuple(sorted(degs[j] for j in range(n) if j != i and (mask & edge_bit(i, j)))))
           for i in range(n)]
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i, s in enumerate(sig):
        buckets[s].append(i)
    groups = [buckets[k] for k in sorted(buckets)]
    # Enumerate permutations respecting degree+neighbor-degree partition
    best = None
    aut = 0

    def rec(idx: int, prefix: list[int]) -> None:
        nonlocal best, aut
        if idx == len(groups):
            m = permute_mask(mask, n, tuple(prefix))
            if best is None or m < best:
                best = m
                aut = 1
            elif m == best:
                aut += 1
            return
        for p in permutations(groups[idx]):
            rec(idx + 1, prefix + list(p))

    rec(0, [])
    assert best is not None
    return best, aut


def canonical_rooted_flag(mask: int, q: int, s: int) -> int:
    """Canonical bitmask of an s-vertex flag with roots 0..q-1 fixed."""
    roots = tuple(range(q))
    return min(permute_mask(mask, s, roots + tail) for tail in permutations(range(q, s)))


def is_split_graph(mask: int, n: int) -> bool:
    """Exact definition check: exists A subset [n] with A clique and [n]\\A independent."""
    for a_mask in range(1 << n):
        ok = True
        for j in range(n):
            aj = bool(a_mask & (1 << j))
            for i in range(j):
                ai = bool(a_mask & (1 << i))
                has_e = bool(mask & edge_bit(i, j))
                if ai and aj and not has_e:
                    ok = False
                    break
                if (not ai) and (not aj) and has_e:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return True
    return False


def build_verified_graph_universe(N: int) -> list[int]:
    """Enumerate all unlabelled N-vertex graphs and PROVE completeness via orbit sum."""
    atlas = [g for g in nx.graph_atlas_g() if len(g) == N]
    seen: dict[int, int] = {}
    for g in atlas:
        m = edges_to_mask(list(g.edges()), N)
        cm, aut = canonical_unlabelled(m, N)
        if cm in seen:
            raise AssertionError("Duplicate isomorphism class in graph universe")
        seen[cm] = aut
    orbit_sum = sum(math.factorial(N) // aut for aut in seen.values())
    expected = 1 << (N * (N - 1) // 2)
    if orbit_sum != expected:
        raise AssertionError(f"Graph universe incomplete: orbit sum {orbit_sum} != {expected}")
    return sorted(seen.keys())


def verify_construction_lower_bound(
    nf: NumberFieldRing,
    target_edges: list[list[int]],
    k: int,
    beta_elem: tuple[Fraction, ...],
    bound_elem: tuple[Fraction, ...],
) -> None:
    """Independently compute p(F, W(beta, alpha)) in Q(alpha) and assert equality with bound_elem."""
    t_mask = edges_to_mask(target_edges, k)
    _, aut = canonical_unlabelled(t_mask, k)
    one = nf.from_fraction(Fraction(1))
    if nf.deg == 1:
        # Linear modulus a*x + b = 0 -> alpha = -b/a
        alpha = nf.from_fraction(-nf.monic_asc[0])
    else:
        alpha = (Fraction(0), Fraction(1)) + (Fraction(0),) * (nf.deg - 2)
    one_minus_alpha = nf.sub(one, alpha)
    one_minus_beta = nf.sub(one, beta_elem)

    # Precompute small powers
    def pow_elem(base: tuple[Fraction, ...], e: int) -> tuple[Fraction, ...]:
        res = one
        for _ in range(e):
            res = nf.mul(res, base)
        return res

    beta_pows = [pow_elem(beta_elem, i) for i in range(k + 1)]
    omb_pows = [pow_elem(one_minus_beta, i) for i in range(k + 1)]
    max_pairs = k * (k - 1) // 2
    alpha_pows = [pow_elem(alpha, i) for i in range(max_pairs + 1)]
    oma_pows = [pow_elem(one_minus_alpha, i) for i in range(max_pairs + 1)]

    emb_density = nf.zero()
    for assign in range(1 << k):
        ok = True
        cross_e = 0
        cross_ne = 0
        for j in range(k):
            aj = bool(assign & (1 << j))
            for i in range(j):
                ai = bool(assign & (1 << i))
                has_e = bool(t_mask & edge_bit(i, j))
                if ai and aj:
                    if not has_e:
                        ok = False
                        break
                elif (not ai) and (not aj):
                    if has_e:
                        ok = False
                        break
                else:
                    if has_e:
                        cross_e += 1
                    else:
                        cross_ne += 1
            if not ok:
                break
        if ok:
            a_cnt = assign.bit_count()
            term = nf.mul(beta_pows[a_cnt], omb_pows[k - a_cnt])
            term = nf.mul(term, alpha_pows[cross_e])
            term = nf.mul(term, oma_pows[cross_ne])
            emb_density = nf.add(emb_density, term)

    # p(F, W) = (k! / |Aut(F)|) * t(F, W)
    induced_density = nf.scale(emb_density, Fraction(math.factorial(k), aut))
    if induced_density != bound_elem:
        raise AssertionError(
            f"Construction density mismatch!\n  computed: {induced_density}\n  claimed:  {bound_elem}"
        )


# Authoritative external theorem statements from Bodnar et al. (arXiv:2606.00290v4)
EXPECTED_THEOREMS: dict[str, dict] = {
    "F11": {
        "N": 7,
        "target_k": 6,
        "target_edges": [[0, 1], [0, 3], [0, 5], [1, 5]],
        "min_poly_desc": [54, -39, 384, -312, 90, -7],
        "alpha_window": (Fraction(121150, 1000000), Fraction(121151, 1000000)),
        "beta_poly_asc": ["210/361", "-278/361", "113/361", "-49/722", "9/361"],
        "bound_poly_asc": [
            "3253746756658615/3704016302892",
            "-2304679050460405/205778683494",
            "11676184155575045/308668025241",
            "-26188848008374735/617336050482",
            "-1762538900422265/308668025241",
        ],
    },
    "F57": {
        "N": 7,
        "target_k": 6,
        "target_edges": [[0, 1], [0, 3], [0, 4], [0, 5], [1, 4], [1, 5], [4, 5]],
        "min_poly_desc": [162, -33, 248, -341, 142, -13],
        "alpha_window": (Fraction(126425, 1000000), Fraction(126426, 1000000)),
        "beta_poly_asc": ["3835/5313", "-320/759", "-1607/10626", "-151/3542", "-27/1771"],
        "bound_poly_asc": [
            "-10122272828133955255/2382149507122472472",
            "4815168475066367665/85076768111516874",
            "-505067184288007657625/2382149507122472472",
            "97077727483421103955/297768688390309059",
            "-36031628837696693165/198512458926872706",
        ],
    },
}


def verify_certificate(cert_path: Path, expected_case: str | None = None, allow_custom: bool = False) -> dict:
    t0 = time.perf_counter()
    cert = json.loads(cert_path.read_text(encoding="utf8"))

    if cert.get("format_version") != 1:
        raise ValueError(f"Unsupported format_version: {cert.get('format_version')}")
    case_id = cert["case_id"]
    N = int(cert["N"])
    k = int(cert["target_k"])
    target_edges = cert["target_edges"]

    # 0. External theorem binding (prevents certificate from forging the theorem it claims to prove)
    if expected_case is not None and case_id != expected_case:
        raise ValueError(f"Certificate case_id={case_id!r} does not match expected_case={expected_case!r}")
    spec = EXPECTED_THEOREMS.get(expected_case or case_id)
    if spec is None and not allow_custom:
        raise ValueError(f"Unknown case_id={case_id!r}; must match EXPECTED_THEOREMS {sorted(EXPECTED_THEOREMS)}")
    if spec is not None:
        if N != spec["N"] or k != spec["target_k"]:
            raise ValueError(f"{case_id}: (N, k)=({N}, {k}) does not match expected ({spec['N']}, {spec['target_k']})")
        got_canon, _ = canonical_unlabelled(edges_to_mask(target_edges, k), k)
        exp_canon, _ = canonical_unlabelled(edges_to_mask(spec["target_edges"], k), k)
        if got_canon != exp_canon:
            raise ValueError(f"{case_id}: target_edges is not isomorphic to the expected theorem graph")
        if [int(c) for c in cert["field"]["min_poly_desc"]] != spec["min_poly_desc"]:
            raise ValueError(f"{case_id}: min_poly_desc does not match expected theorem polynomial")

    # 1. Field & root isolation
    nf = NumberFieldRing(cert["field"]["min_poly_desc"])
    lo_in = Fraction(cert["field"]["root_interval"][0])
    hi_in = Fraction(cert["field"]["root_interval"][1])
    lo, hi = nf.isolate_and_refine_root(lo_in, hi_in, target_bits=240)
    if spec is not None:
        win_lo, win_hi = spec["alpha_window"]
        if not (win_lo <= lo and hi <= win_hi):
            raise ValueError(f"{case_id}: isolated root [{lo}, {hi}] outside expected root window [{win_lo}, {win_hi}]")

    mp.iv.dps = 90
    alpha_iv = mp.iv.mpf([frac_to_iv(lo).a, frac_to_iv(hi).b])
    alpha_powers_iv = [mp.iv.mpf(1)]
    for _ in range(1, nf.deg):
        alpha_powers_iv.append(alpha_powers_iv[-1] * alpha_iv)

    bound_elem = nf.parse(cert["bound_poly_asc"])
    cons = cert["construction"]
    if cons["E00"] != 1 or cons["E01"] != "alpha" or cons["E11"] != 0:
        raise ValueError(f"Unexpected construction template: {cons}")
    beta_elem = nf.parse(cons["beta_poly_asc"])

    if spec is not None:
        if beta_elem != nf.parse(spec["beta_poly_asc"]):
            raise ValueError(f"{case_id}: beta_poly_asc does not match expected theorem expression")
        if bound_elem != nf.parse(spec["bound_poly_asc"]):
            raise ValueError(f"{case_id}: bound_poly_asc does not match expected theorem expression")

    # 1b. Strictly verify graphon parameters lie in [0, 1] (in fact (0, 1)) via rigorous intervals
    beta_iv = eval_nf_iv(beta_elem, alpha_powers_iv)
    if not (alpha_iv.a > 0 and alpha_iv.b < 1):
        raise ValueError(f"Invalid graphon edge density alpha not strictly in (0, 1): [{alpha_iv.a}, {alpha_iv.b}]")
    if not (beta_iv.a > 0 and beta_iv.b < 1):
        raise ValueError(f"Invalid graphon part measure beta not strictly in (0, 1): [{beta_iv.a}, {beta_iv.b}]")

    # 2. Verify lower bound matches claimed bound_poly_asc exactly in Q(alpha)
    verify_construction_lower_bound(nf, target_edges, k, beta_elem, bound_elem)
    bound_iv = eval_nf_iv(bound_elem, alpha_powers_iv)
    print(f"[{case_id}] Root isolated to width < 2^-240; alpha in [{mp.nstr(alpha_iv.a, 22)}, {mp.nstr(alpha_iv.b, 22)}]")
    print(f"[{case_id}] Construction lower bound EXACTLY equals claimed bound: {mp.nstr(bound_iv.a, 22)}")

    # 3. Independently enumerate & certify completeness of N-vertex graph universe
    graphs_N = build_verified_graph_universe(N)
    n_graphs = len(graphs_N)
    split_flags = [is_split_graph(h, N) for h in graphs_N]
    print(f"[{case_id}] Verified complete N={N} graph universe: {n_graphs} graphs "
          f"({sum(split_flags)} split, {n_graphs - sum(split_flags)} non-split)")

    # Independently compute exact target densities p(F, H) for all N-vertex graphs H
    t_mask = edges_to_mask(target_edges, k)
    t_canon, _ = canonical_unlabelled(t_mask, k)
    t_orbit = {permute_mask(t_mask, k, p) for p in permutations(range(k))}
    k_subsets = list(combinations(range(N), k))
    n_k_sub = len(k_subsets)
    p_target = []
    for h in graphs_N:
        cnt = sum(1 for sub in k_subsets if permute_mask(h, N, sub) in t_orbit)
        p_target.append(Fraction(cnt, n_k_sub))

    # Accumulator for sum_tau Tr(X^tau M^tau(H)) in Q(alpha) for each H
    # Store as list of [c0, ..., c_{deg-1}] per H
    total_sos = [[Fraction(0)] * nf.deg for _ in range(n_graphs)]

    # 4. Verify each block: distinct unlabelled types, valid flags, SPD Y_reduced, exact X = B Y B^T
    seen_types: set[tuple[int, int]] = set()
    min_y_pivot_overall = float("inf")
    min_b_gram_pivot_overall = float("inf")
    total_corank = 0
    # Group verified block data by q so each (q, h) injection pass runs only once
    blocks_by_q: dict[int, dict[int, tuple[int, int, dict[int, int], list[list[tuple[Fraction, ...]]]]]] = defaultdict(dict)

    for b_idx, blk in enumerate(cert["blocks"]):
        q = int(blk["q"])
        s = int(blk["s"])
        if not (1 <= q <= N - 2 and (N + q) % 2 == 0 and s == (N + q) // 2):
            raise ValueError(f"Block {b_idx}: invalid (q, s) = ({q}, {s}) for N={N}")
        tau_mask = edges_to_mask(blk["type_edges"], q)
        tau_canon, _ = canonical_unlabelled(tau_mask, q)
        if (q, tau_canon) in seen_types:
            raise ValueError(f"Block {b_idx}: duplicate unlabelled type (q={q}, canon={tau_canon})")
        seen_types.add((q, tau_canon))

        # Validate flags
        flags_raw = blk["flags"]
        d = len(flags_raw)
        flag_map: dict[int, int] = {}
        roots_bitmask = (1 << (q * (q - 1) // 2)) - 1
        for fi, f_edges in enumerate(flags_raw):
            fm = edges_to_mask(f_edges, s)
            if (fm & roots_bitmask) != tau_mask:
                raise ValueError(f"Block {b_idx}, flag {fi}: roots do not induce type_edges")
            cf = canonical_rooted_flag(fm, q, s)
            if cf in flag_map:
                raise ValueError(f"Block {b_idx}, flag {fi}: duplicate rooted flag")
            flag_map[cf] = fi

        # Parse basis B
        B_raw = blk["basis_B_asc"]
        if B_raw is None:
            r = d
            B_exact = None
        else:
            if len(B_raw) != d:
                raise ValueError(f"Block {b_idx}: basis_B_asc row count {len(B_raw)} != {d}")
            r = len(B_raw[0]) if d > 0 else 0
            B_exact = [[nf.parse(cell) for cell in row] for row in B_raw]
            if any(len(row) != r for row in B_exact):
                raise ValueError(f"Block {b_idx}: ragged basis_B_asc")
        total_corank += d - r

        # Parse Y_triu_asc
        Y_triu = blk["Y_triu_asc"]
        if len(Y_triu) != r * (r + 1) // 2:
            raise ValueError(f"Block {b_idx}: Y_triu_asc length {len(Y_triu)} != {r*(r+1)//2}")
        Y_exact: list[list[tuple[Fraction, ...]]] = [[nf.zero()] * r for _ in range(r)]
        pos = 0
        for i in range(r):
            for j in range(i, r):
                val = nf.parse(Y_triu[pos])
                Y_exact[i][j] = val
                Y_exact[j][i] = val
                pos += 1

        # 4a. Rigorous interval SPD check on Y_reduced(alpha)
        Y_iv = [[eval_nf_iv(Y_exact[i][j], alpha_powers_iv) for j in range(r)] for i in range(r)]
        ok_y, min_piv = verify_iv_spd(Y_iv)
        if not ok_y:
            raise AssertionError(f"Block {b_idx} (q={q}): Y_reduced FAILS interval SPD check! min pivot={min_piv}")
        min_y_pivot_overall = min(min_y_pivot_overall, min_piv)

        # 4b. If B is present, verify B has full column rank via interval SPD of B^T B (for exact co-rank)
        if B_exact is not None and r > 0:
            B_iv = [[eval_nf_iv(B_exact[i][j], alpha_powers_iv) for j in range(r)] for i in range(d)]
            BtB_iv = [
                [sum(B_iv[k_][i] * B_iv[k_][j] for k_ in range(d)) for j in range(r)]
                for i in range(r)
            ]
            ok_b, min_bpiv = verify_iv_spd(BtB_iv)
            if not ok_b:
                raise AssertionError(f"Block {b_idx}: B^T B not full rank! min pivot={min_bpiv}")
            min_b_gram_pivot_overall = min(min_b_gram_pivot_overall, min_bpiv)

        # 4c. Compute exact X = B Y B^T in Q(alpha)
        if B_exact is None:
            X_exact = Y_exact
        else:
            z = nf.zero()
            B_nz_rows = [[(c, B_exact[i][c]) for c in range(r) if B_exact[i][c] != z] for i in range(d)]
            BY = [[z] * r for _ in range(d)]
            for i in range(d):
                nz = B_nz_rows[i]
                if not nz:
                    continue
                for j in range(r):
                    acc = z
                    for c, bic in nz:
                        ycj = Y_exact[c][j]
                        if ycj != z:
                            acc = nf.add(acc, nf.mul(bic, ycj))
                    BY[i][j] = acc
            X_exact = [[z] * d for _ in range(d)]
            for i in range(d):
                for j in range(i, d):
                    nz_j = B_nz_rows[j]
                    if not nz_j:
                        continue
                    acc = z
                    for c, bjc in nz_j:
                        byic = BY[i][c]
                        if byic != z:
                            acc = nf.add(acc, nf.mul(byic, bjc))
                    X_exact[i][j] = acc
                    X_exact[j][i] = acc

        blocks_by_q[q][tau_mask] = (b_idx, s, flag_map, X_exact)

    # 4d. Independently compute flag product counts grouped by q (one pass per q over all H)
    v_all = list(range(N))
    for q, tau_dict in sorted(blocks_by_q.items()):
        s = (N + q) // 2
        r_free = s - q
        den = math.perm(N, q) * math.comb(N - q, r_free)
        root_perms = list(permutations(v_all, q))
        # Precompute (rest, list of (sub_a, sub_b)) per root tuple
        root_splits = []
        for roots in root_perms:
            rset = set(roots)
            rest = [v for v in v_all if v not in rset]
            subs = list(combinations(rest, r_free))
            pairs = [(a, tuple(v for v in rest if v not in a)) for a in subs]
            root_splits.append((roots, subs, pairs))
        for h_idx, h in enumerate(graphs_N):
            block_counts: dict[int, dict[tuple[int, int], int]] = {}
            for roots, subs, pairs in root_splits:
                tm = permute_mask(h, N, roots)
                info = tau_dict.get(tm)
                if info is None:
                    continue
                b_idx, _, flag_map, _ = info
                sub_flag = {}
                for sub in subs:
                    fm = permute_mask(h, N, roots + sub)
                    cf = canonical_rooted_flag(fm, q, s)
                    if cf not in flag_map:
                        raise AssertionError(f"Block {b_idx}: missing rooted flag {cf} in certificate")
                    sub_flag[sub] = flag_map[cf]
                pc = block_counts.get(tm)
                if pc is None:
                    pc = defaultdict(int)
                    block_counts[tm] = pc
                for sub_a, sub_b in pairs:
                    pc[(sub_flag[sub_a], sub_flag[sub_b])] += 1
            if block_counts:
                row_acc = total_sos[h_idx]
                for tm, pc in block_counts.items():
                    X_exact = tau_dict[tm][3]
                    for (fa, fb), mult in pc.items():
                        xval = X_exact[fa][fb]
                        w = Fraction(mult, den)
                        for deg_i in range(nf.deg):
                            if xval[deg_i]:
                                row_acc[deg_i] += xval[deg_i] * w

    # 5. Verify exact slacks c_H = bound - p(F, H) - sum_tau Tr(X^tau M^tau(H)) for ALL 1,044 graphs
    zero_elem = nf.zero()
    exact_zero_slacks = 0
    split_zero_slacks = 0
    nonsplit_min_slack_lo = float("inf")
    nonsplit_positive_count = 0

    for h_idx, is_sp in enumerate(split_flags):
        rhs_h = nf.sub(bound_elem, nf.from_fraction(p_target[h_idx]))
        sos_h = tuple(total_sos[h_idx])
        c_h = nf.sub(rhs_h, sos_h)
        if c_h == zero_elem:
            exact_zero_slacks += 1
            if is_sp:
                split_zero_slacks += 1
            else:
                # Non-split with exact zero slack is still valid (>= 0), record it
                nonsplit_min_slack_lo = min(nonsplit_min_slack_lo, 0.0)
        else:
            c_iv = eval_nf_iv(c_h, alpha_powers_iv)
            lo_val = float(c_iv.a)
            if not (c_iv.a > 0):
                raise AssertionError(
                    f"Graph index {h_idx} (split={is_sp}) FAILS non-negative slack check! "
                    f"interval=[{c_iv.a}, {c_iv.b}]"
                )
            if is_sp:
                raise AssertionError(
                    f"Split graph index {h_idx} has strictly positive slack {lo_val} — impossible if bound is sharp!"
                )
            nonsplit_positive_count += 1
            nonsplit_min_slack_lo = min(nonsplit_min_slack_lo, lo_val)

    dt = time.perf_counter() - t0
    summary = {
        "status": "PASS",
        "case_id": case_id,
        "N": N,
        "graph_count": n_graphs,
        "block_count": len(cert["blocks"]),
        "total_corank": total_corank,
        "min_Y_ldl_pivot_lower_bound": min_y_pivot_overall,
        "min_BtB_ldl_pivot_lower_bound": min_b_gram_pivot_overall,
        "split_exact_zero_slacks": split_zero_slacks,
        "nonsplit_strictly_positive_slacks": nonsplit_positive_count,
        "nonsplit_min_slack_lower_bound": nonsplit_min_slack_lo,
        "exact_zero_slacks_total": exact_zero_slacks,
        "verified_bound_approx": float(bound_iv.a),
        "seconds": dt,
    }
    print(f"[{case_id}] PASS in {dt:.2f}s! "
          f"blocks={len(cert['blocks'])}, min_Y_pivot>={min_y_pivot_overall:.3e}, "
          f"split_exact_zero={split_zero_slacks}/{sum(split_flags)}, "
          f"nonsplit_strict_pos={nonsplit_positive_count}/{n_graphs - sum(split_flags)} "
          f"(min>={nonsplit_min_slack_lo:.3e})")
    return summary


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python src/verify_cert.py --expected-case <F11|F57> <cert.json>")
        return 2
    expected_case: str | None = None
    paths: list[str] = []
    i = 1
    while i < len(argv):
        if argv[i] == "--expected-case":
            if expected_case is not None:
                print("Error: duplicate --expected-case flag is not allowed.")
                return 2
            if i + 1 >= len(argv):
                print("Error: --expected-case requires a value.")
                return 2
            expected_case = argv[i + 1]
            i += 2
        else:
            paths.append(argv[i])
            i += 1
    if not paths:
        print("No certificate paths supplied.")
        return 2
    if expected_case is not None and len(paths) != 1:
        print("Error: --expected-case must be paired with exactly one certificate path.")
        return 2
    for arg in paths:
        p = Path(arg)
        bound = expected_case
        if bound is None:
            prefix = p.name.split("_", 1)[0]
            if prefix in EXPECTED_THEOREMS:
                bound = prefix
            else:
                print("Error: must supply --expected-case <F11|F57> (or use filename prefix F11_/F57_).")
                return 2
        verify_certificate(p, expected_case=bound)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
