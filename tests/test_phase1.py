"""Run directly with the managed Python, or via unittest discovery."""
from __future__ import annotations

import math
import random
import sys
import tempfile
import time
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.flag_engine import bit, build_flag_data, canonical, compute_target_densities, induced
from src.graphon_exact import CASES, X, polynomial, split_graphon_profile
from src.sdp_solver import F2, _basis, solve_flag_sdp


def _direct(h, n, q, s, lookup):
    """All injections into this larger host, including unused host vertices."""
    numerator = 0
    vertices = set(range(n))
    r = s-q
    for roots in permutations(range(n), q):
        tau = induced(h, roots)
        if tau not in lookup:
            continue
        flags = lookup[tau]
        rest = sorted(vertices.difference(roots))
        values = {}
        for part in combinations(rest, r):
            # Independent root-fixing canonicalization for the <=3 free vertices.
            key = min(induced(h, roots+tail) for tail in permutations(part))
            values[part] = flags[key]
        for part, a in values.items():
            numerator += a*sum(values[b] for b in combinations([v for v in rest if v not in part], r))
    den = math.perm(n, q)*math.comb(n-q, r)*math.comb(n-s, r)
    return Fraction(numerator, den)


def _coordinates(polys):
    """Clear a shared denominator, keeping five ascending coefficients per element."""
    den = math.lcm(*(int(c.q) for p in polys for c in p.all_coeffs()))
    rows = [[int(p.nth(i)*den) for i in range(5)] for p in polys]
    return np.array(rows, dtype=object).reshape(-1, 5), den


def _check_moments(test, data, profile):
    # Clear rational denominators before matrix accumulation. A single final
    # 9-to-5 linear map reduces all products of degree-four representatives.
    mod = polynomial(profile.min_poly_coeffs)
    powers = [sp.Poly(X**j, X, domain=sp.QQ).rem(mod) for j in range(9)]
    reduction, reduction_den = _coordinates(powers)
    density, density_den = _coordinates(profile.graph_densities_N_poly)
    supported = [i for i, p in enumerate(profile.graph_densities_N_poly) if not p.is_zero]
    for t, prod in data.products.items():
        d = len(data.flags_by_type[t])
        lhs = np.zeros((d*d, 5), dtype=object)
        m = prod.numerators
        for h in supported:
            sl = slice(m.indptr[h], m.indptr[h+1])
            lhs[m.indices[sl]] += m.data[sl, None].astype(object)*density[h]
        vectors = profile.forced_nullspace_poly[t]
        weights = profile.root_weights_poly[t]
        if not vectors:
            test.assertFalse(lhs.any(), f"non-split type {t}")
            continue
        for v in vectors:
            test.assertEqual(sum(v, polynomial([0])), polynomial([1]))
        coords, den_v = _coordinates([v for row in vectors for v in row])
        weighted, den_w = _coordinates([(w*v).rem(mod) for w, row in zip(weights, vectors)
                                        for v in row])
        coords = coords.reshape(-1, d, 5)
        weighted = weighted.reshape(-1, d, 5)
        convolution = np.zeros((d, d, 9), dtype=object)
        for i in range(5):
            for j in range(5):
                convolution[:, :, i+j] += weighted[:, :, i].T @ coords[:, :, j]
        rhs = convolution.reshape(d*d, 9) @ reduction
        test.assertTrue(np.array_equal(lhs*(den_v*den_w*reduction_den),
                                       rhs*(prod.denominator*density_den)), f"moment type {t}")


class PhaseOne(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        start = time.perf_counter()
        cls.data = build_flag_data(7, cls.folder.name)
        cls.cold_seconds = time.perf_counter()-start

    def test_atlas_and_cache(self):
        self.assertEqual(len(set(self.data.graphs_N)), 1044)
        self.assertEqual(Counter(t.q for t in self.data.types), {1: 1, 3: 4, 5: 34})
        start = time.perf_counter()
        second = build_flag_data(7, self.folder.name)
        warm = time.perf_counter()-start
        print(f"N=7 cache: cold {self.cold_seconds:.3f}s, warm {warm:.3f}s")
        self.assertEqual(self.data.graphs_N, second.graphs_N)
        self.assertEqual(self.data.types, second.types)
        self.assertEqual(self.data.flags_by_type, second.flags_by_type)
        for t, prod in self.data.products.items():
            copy = second.products[t]
            q = self.data.types[t].q
            self.assertEqual(prod.denominator, math.perm(7, q)*math.comb(7-q, (7-q)//2))
            self.assertEqual(prod.denominator, copy.denominator)
            for attr in ("indices", "indptr", "data"):
                np.testing.assert_array_equal(getattr(prod.numerators, attr), getattr(copy.numerators, attr))
            d = len(self.data.flags_by_type[t])
            m = prod.numerators
            # Test both orientations, not just the quadratic form of their average.
            transposed_columns = np.arange(d*d).reshape(d, d).T.ravel()
            self.assertEqual((m != m[:, transposed_columns]).nnz, 0)
        self.assertLess(self.cold_seconds, 60)
        self.assertLess(warm, 2)

    def test_random_host_quadratic_forms(self):
        rng = random.Random(73211)
        data = self.data
        index = {h: i for i, h in enumerate(data.graphs_N)}
        for n in (8, 9, 10):
            h = rng.getrandbits(math.comb(n, 2))
            histogram = np.zeros(len(index), dtype=np.int64)
            for subset in combinations(range(n), 7):
                histogram[index[canonical(induced(h, subset), 7)]] += 1
            for q in (1, 3, 5):
                lookup = {}
                by_tensor = Fraction()
                for t, block in enumerate(data.types):
                    if block.q != q:
                        continue
                    flags = data.flags_by_type[t]
                    u = np.array([rng.randrange(-4, 5) for _ in flags], dtype=np.int64)
                    lookup[block.mask] = dict(zip(flags, map(int, u)))
                    prod = data.products[t]
                    values = prod.numerators @ np.outer(u, u).ravel()
                    by_tensor += Fraction(int(histogram @ values), math.comb(n, 7)*prod.denominator)
                self.assertEqual(by_tensor, _direct(h, n, q, (7+q)//2, lookup), (n, q))

    def test_graphons(self):
        for case in CASES:
            with self.subTest(case=case):
                profile = split_graphon_profile(self.data, case)
                # Independent split recognition by the Hammer-Simeone degree equality.
                for h, expected in zip(self.data.graphs_N, profile.is_split_N):
                    deg = sorted((sum(bool(h & bit(i, j)) for j in range(7) if i != j)
                                  for i in range(7)), reverse=True)
                    m = max(i+1 for i, d in enumerate(deg) if d >= i)
                    self.assertEqual(sum(deg[:m]) == m*(m-1)+sum(deg[m:]), expected)
                self.assertEqual(profile.lambda_poly, polynomial(CASES[case][4]))
                self.assertEqual(sum(profile.graph_densities_N_poly, polynomial([0])), polynomial([1]))
                obj = compute_target_densities(self.data, profile.target_edges)
                lifted = sum((p.mul_ground(sp.Rational(v.numerator, v.denominator))
                              for p, v in zip(profile.graph_densities_N_poly, obj)), polynomial([0]))
                self.assertEqual(lifted, profile.lambda_poly)
                _check_moments(self, self.data, profile)
                for t, rows in profile.forced_nullspace_mp.items():
                    d = len(self.data.flags_by_type[t])
                    b = _basis(rows, d)
                    if len(rows):
                        self.assertEqual(b.shape[0], d)
                        np.testing.assert_allclose(np.asarray(rows, dtype=float) @ b, 0, atol=2e-14)
                        np.testing.assert_allclose(b.T @ b, np.eye(b.shape[1]), atol=2e-14)

    def test_F2_free_control(self):
        result = solve_flag_sdp(self.data, compute_target_densities(self.data, F2))
        self.assertIsNotNone(result.upper_bound, result.attempts)
        self.assertLess(abs(result.upper_bound-0.24175467962291095767), 1e-8, result.attempts)
        self.assertLess(abs(result.dual_bound-result.upper_bound), 1e-8)
        self.assertLess(abs(sum(result.dual_y)-1), 1e-8)
        self.assertGreaterEqual(result.dual_checks["full_min_eig"], -1e-8)
        self.assertGreaterEqual(float(min(result.dual_y)), -1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)

