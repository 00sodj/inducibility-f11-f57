"""Exact conditional and unlabelled densities of the two split graphons."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import factorial
from typing import Literal

import mpmath as mp
import numpy as np
import sympy as sp
from sympy.polys.polyclasses import ANP

from .flag_engine import FlagData, bit, edges_mask, induced

X = sp.Symbol("x")
# Coefficient lists run from highest degree to constant.
CASES = {
    "F11": (((0, 1), (0, 3), (0, 5), (1, 5)), (54, -39, 384, -312, 90, -7),
            "0.1211501382247659124554351",
            ("9/361", "-49/722", "113/361", "-278/361", "210/361"),
            ("-1762538900422265/308668025241", "-26188848008374735/617336050482",
             "11676184155575045/308668025241", "-2304679050460405/205778683494",
             "3253746756658615/3704016302892")),
    "F57": (((0, 1), (0, 3), (0, 4), (0, 5), (1, 4), (1, 5), (4, 5)),
            (162, -33, 248, -341, 142, -13), "0.1264252471575079556057810",
            ("-27/1771", "-151/3542", "-1607/10626", "-320/759", "3835/5313"),
            ("-36031628837696693165/198512458926872706", "97077727483421103955/297768688390309059",
             "-505067184288007657625/2382149507122472472", "4815168475066367665/85076768111516874",
             "-10122272828133955255/2382149507122472472")),
}


def polynomial(coeffs):
    return sp.Poly.from_list([sp.Rational(c) for c in coeffs] or [0], X, domain=sp.QQ)


def evaluate(poly, alpha):
    return mp.polyval([mp.mpf(int(c.p))/int(c.q) for c in poly.all_coeffs()], alpha)


@dataclass
class GraphonProfile:
    case_id: str
    target_edges: tuple
    min_poly_coeffs: tuple
    alpha_approx: float
    alpha_mp: mp.mpf
    beta_poly: sp.Poly
    lambda_poly: sp.Poly
    lambda_mp: mp.mpf
    is_split_N: tuple[bool, ...]
    graph_densities_N_poly: tuple[sp.Poly, ...]
    # Rows index valid clique masks, columns follow flags_by_type.
    forced_nullspace_poly: dict[int, tuple]
    forced_nullspace_mp: dict[int, np.ndarray]
    clique_masks: dict[int, tuple]
    root_weights_poly: dict[int, tuple]


@lru_cache(maxsize=None)
def _partitions(mask, n):
    """Return valid clique masks and cross edge/nonedge counts for this labelled graph."""
    output = []
    for clique in range(1 << n):
        inside, outside = clique, ((1 << n)-1) ^ clique
        good = True
        cross = 0
        for j in range(n):
            lower = (1 << j)-1
            adj = (mask >> (j*(j-1)//2)) & lower
            if inside & (1 << j):
                if inside & lower & ~adj:
                    good = False
                    break
                cross += (outside & adj).bit_count()
            else:
                if outside & adj:
                    good = False
                    break
                cross += (inside & adj).bit_count()
        if good:
            a = clique.bit_count()
            output.append((clique, cross, a*(n-a)-cross))
    return tuple(output)


@lru_cache(maxsize=None)
def _orbit_size(mask, n, q):
    # Only free vertices move. Degrees and adjacency to each root are invariants.
    groups = {}
    for v in range(q, n):
        key = (sum(bool(mask & bit(v, w)) for w in range(n) if w != v),
               tuple(bool(mask & bit(v, w)) for w in range(q)))
        groups.setdefault(key, []).append(v)
    aut = 0
    for choice in product(*(permutations(g) for g in groups.values())):
        order = list(range(n))
        for group, moved in zip(groups.values(), choice):
            for i, v in zip(group, moved):
                order[i] = v
        aut += induced(mask, order) == mask
    return factorial(n-q)//aut


def split_graphon_profile(flag_data: FlagData, case_id: Literal["F11", "F57"]) -> GraphonProfile:
    edges, modulus, approx, beta_coeff, expected = CASES[case_id]
    mp.mp.dps = 60
    alpha_mp = mp.findroot(lambda z: mp.polyval(modulus, z), mp.mpf(approx))
    mod = [sp.QQ.convert(c) for c in modulus]
    def element(coeffs):
        return ANP([sp.QQ.convert(sp.Rational(c)) for c in coeffs], mod, sp.QQ)

    @lru_cache(maxsize=None)
    def as_poly(a):
        return polynomial([sp.QQ.to_sympy(c) for c in a.to_list()])

    zero, one, alpha, beta = (element(c) for c in ([0], [1], [1, 0], beta_coeff))
    @lru_cache(maxsize=None)
    def weight(a, b, yes, no):
        return beta**a * (one-beta)**b * alpha**yes * (one-alpha)**no

    def conditional(h, n, q, root):
        clique, yes, no = root
        terms = zero
        for full, e, f in _partitions(h, n):
            if full & ((1 << q)-1) == clique:
                a = full.bit_count()-clique.bit_count()
                terms += weight(a, n-q-a, e-yes, f-no)
        if terms == zero:
            return zero
        return terms * element([_orbit_size(h, n, q)])

    empty = (0, 0, 0)
    densities = tuple(as_poly(conditional(h, flag_data.N, 0, empty))
                      for h in flag_data.graphs_N)
    target = as_poly(conditional(edges_mask(edges, 6), 6, 0, empty))
    if target != polynomial(expected):
        raise ArithmeticError(f"{case_id}: computed target polynomial {target}")
    vectors, numeric, masks, weights = {}, {}, {}, {}
    @lru_cache(maxsize=None)
    def real(poly):
        return evaluate(poly, alpha_mp)

    for t, block in enumerate(flag_data.types):
        partitions = _partitions(block.mask, block.q)
        flags = flag_data.flags_by_type[t]
        masks[t] = tuple(c for c, _, _ in partitions)
        weights[t] = tuple(as_poly(weight(c.bit_count(), block.q-c.bit_count(), e, f))
                           for c, e, f in partitions)
        rows = tuple(tuple(as_poly(conditional(h, block.s, block.q, root)) for h in flags)
                     for root in partitions)
        vectors[t] = rows
        numeric[t] = np.array([[real(v) for v in row] for row in rows],
                              dtype=object).reshape(len(rows), len(flags))
    return GraphonProfile(case_id, edges, modulus, float(approx), alpha_mp, as_poly(beta),
                          target, real(target), tuple(not p.is_zero for p in densities),
                          densities, vectors, numeric, masks, weights)

