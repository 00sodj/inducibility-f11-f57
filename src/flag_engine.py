"""Bit (j*(j-1)//2+i) represents edge i,j for i<j. Roots occupy the prefix."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
from typing import Sequence

import numpy as np
from networkx.generators.atlas import graph_atlas_g
from scipy.sparse import csr_matrix


def bit(i, j):
    if i > j:
        i, j = j, i
    return 1 << (j * (j - 1) // 2 + i)


def edges_mask(edges, n):
    mask = 0
    for i, j in edges:
        if not (0 <= i < n and 0 <= j < n) or i == j:
            raise ValueError("Invalid edge")
        mask |= bit(i, j)
    return mask


def induced(mask, order):
    return sum(bit(i, j) for j, v in enumerate(order) for i, u in enumerate(order[:j])
               if mask & bit(u, v))


@lru_cache(maxsize=65536)
def canonical(mask, n):
    neighbors = [tuple(j for j in range(n) if i != j and mask & bit(i, j))
                 for i in range(n)]
    classes = {}
    for i, adj in enumerate(neighbors):
        key = len(adj), tuple(sorted(len(neighbors[v]) for v in adj))
        classes.setdefault(key, []).append(i)
    groups = [classes[k] for k in sorted(classes)]
    # True/false twins can be interchanged independently of every other class.
    orders = []
    for group in groups:
        first = group[0]
        twins = all(all(bool(mask & bit(first, w)) == bool(mask & bit(v, w))
                        for w in range(n) if w not in (first, v)) for v in group[1:])
        orders.append([group] if twins else permutations(group))
    return min(induced(mask, sum((tuple(g) for g in choice), ()))
               for choice in product(*orders))


@dataclass(frozen=True)
class TypeBlock:
    q: int
    s: int
    mask: int


@dataclass(frozen=True)
class FlagProduct:
    # Row h, column i*d+j, includes both orientations (C order).
    numerators: csr_matrix
    denominator: int


@dataclass
class FlagData:
    N: int
    graphs_N: tuple[int, ...]
    types: tuple[TypeBlock, ...]
    flags_by_type: dict[int, tuple[int, ...]]
    products: dict[int, FlagProduct]


@lru_cache(maxsize=8)
def _flag_codes(q, s):
    size = 1 << math.comb(s, 2)
    raw = np.arange(size, dtype=np.int32)
    best = raw.copy()
    for tail in permutations(range(q, s)):
        order = tuple(range(q)) + tail
        moved = np.zeros_like(raw)
        for j, v in enumerate(order):
            for i, u in enumerate(order[:j]):
                moved += ((raw & bit(u, v)) != 0) * np.int32(bit(i, j))
        np.minimum(best, moved, out=best)
    return best


def _projection_tables(n, orders):
    """For each ordering, project an input mask using three small table reads at N=7."""
    ar = np.asarray(orders, dtype=np.int32)
    src = np.zeros((n, n), dtype=np.int32)
    for j in range(n):
        for i in range(j):
            src[i, j] = src[j, i] = j * (j - 1) // 2 + i
    count = math.comb(n, 2)
    contributions = np.zeros((count, len(ar)), dtype=np.int32)
    cols = np.arange(len(ar))
    for j in range(ar.shape[1]):
        for i in range(j):
            contributions[src[ar[:, i], ar[:, j]], cols] = bit(i, j)
    tables = []
    for start in range(0, count, 7):
        table = np.zeros((1 << min(7, count - start), len(ar)), dtype=np.int32)
        for b in range(min(7, count - start)):
            size = 1 << b
            table[size:2*size] = table[:size] | contributions[start+b]
        tables.append(table)
    return tables


def _project(mask, tables):
    result = tables[0][mask & (len(tables[0])-1)].copy()
    for table in tables[1:]:
        mask >>= 7
        result |= table[mask & (len(table)-1)]
    return result


def _build(n):
    atlas = graph_atlas_g()
    def reps(k):
        return tuple(sorted(canonical(edges_mask(g.edges, k), k)
                            for g in atlas if len(g) == k))
    graphs = reps(n)
    types, flags, products = [], {}, {}
    for q in range(n % 2, n, 2):
        s = (n + q) // 2
        codes = _flag_codes(q, s)
        roots_mask = (1 << math.comb(q, 2)) - 1
        type_ids = np.full(len(codes), -1, dtype=np.int32)
        flag_ids = type_ids.copy()
        first = len(types)
        for tau in reps(q):
            t = len(types)
            types.append(TypeBlock(q, s, tau))
            valid = (codes & roots_mask) == tau
            unique, inv = np.unique(codes[valid], return_inverse=True)
            flags[t] = tuple(map(int, unique))
            type_ids[valid] = t
            flag_ids[valid] = inv
        orders_l, orders_r = [], []
        vertices = set(range(n))
        for root in permutations(range(n), q):
            rest = sorted(vertices.difference(root))
            for left in combinations(rest, s-q):
                orders_l.append(root + left)
                orders_r.append(root + tuple(v for v in rest if v not in left))
        den = len(orders_l)
        lt, rt = _projection_tables(n, orders_l), _projection_tables(n, orders_r)
        ids = range(first, len(types))
        offsets = np.cumsum([0] + [len(flags[t])**2 for t in ids])
        dims = np.array([len(flags[t]) for t in ids])
        columns, counts, row_sizes = [], [], []
        for h in graphs:
            a, b = _project(h, lt), _project(h, rt)
            valid = type_ids[a] >= 0
            local = type_ids[a[valid]] - first
            col = offsets[local] + dims[local]*flag_ids[a[valid]] + flag_ids[b[valid]]
            unique, freq = np.unique(col, return_counts=True)
            columns.append(unique)
            counts.append(freq)
            row_sizes.append(len(freq))
        combined = csr_matrix((np.concatenate(counts).astype(np.int32),
                               np.concatenate(columns), np.cumsum([0] + row_sizes)),
                              shape=(len(graphs), int(offsets[-1])))
        for idx, t in enumerate(ids):
            products[t] = FlagProduct(combined[:, offsets[idx]:offsets[idx+1]], den)
    return FlagData(n, graphs, tuple(types), flags, products)


def _load(n, archive, metadata):
    meta = json.loads(metadata.read_text(encoding="utf8"))
    if meta["version"] != 1 or meta["N"] != n:
        raise ValueError("Cache version mismatch")
    types = tuple(TypeBlock(*v) for v in meta["types"])
    flags = dict(enumerate(map(tuple, meta["flags"])))
    graphs = tuple(meta["graphs"])
    products = {}
    with np.load(archive, allow_pickle=False) as z:
        if str(z["id"].item()) != meta["id"]:
            raise ValueError("Cache pair mismatch")
        for t, den in enumerate(meta["denominators"]):
            mat = csr_matrix((z[f"v{t}"], z[f"i{t}"], z[f"p{t}"]),
                             shape=(len(graphs), len(flags[t])**2))
            products[t] = FlagProduct(mat, den)
    return FlagData(n, graphs, types, flags, products)


def build_flag_data(N: int = 7, cache_dir: str | Path = "cache") -> FlagData:
    if not 2 <= N <= 7:
        raise ValueError("Graph atlas supports this construction for 2 <= N <= 7")
    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"flag_data_N{N}.npz"
    metadata = folder / f"flag_data_N{N}_meta.json"
    if archive.exists() and metadata.exists():
        return _load(N, archive, metadata)
    data = _build(N)
    meta = dict(version=1, N=N, graphs=data.graphs_N,
                types=[(t.q, t.s, t.mask) for t in data.types],
                flags=list(data.flags_by_type.values()),
                denominators=[p.denominator for p in data.products.values()])
    meta["id"] = hashlib.sha256(json.dumps(meta).encode()).hexdigest()
    arrays = {"id": np.array(meta["id"])}
    for t, prod in data.products.items():
        mat = prod.numerators
        arrays.update({f"v{t}": mat.data, f"i{t}": mat.indices, f"p{t}": mat.indptr})
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        a, m = Path(tmp)/archive.name, Path(tmp)/metadata.name
        np.savez(a, **arrays)
        m.write_text(json.dumps(meta), encoding="utf8")
        os.replace(a, archive)
        os.replace(m, metadata)
    return data


def compute_target_densities(flag_data: FlagData, target_edges: Sequence[tuple[int, int]],
                             k: int = 6) -> list[Fraction]:
    if not 0 <= k <= flag_data.N:
        raise ValueError("Target size must lie in [0,N]")
    target = edges_mask(target_edges, k)
    orbit = {induced(target, order) for order in permutations(range(k))}
    subsets = list(combinations(range(flag_data.N), k))
    tables = _projection_tables(flag_data.N, subsets)
    lookup = np.zeros(1 << math.comb(k, 2), dtype=bool)
    lookup[list(orbit)] = True
    return [Fraction(int(lookup[_project(h, tables)].sum()), len(subsets))
            for h in flag_data.graphs_N]

