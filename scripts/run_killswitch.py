"""Run the N=7 controls and the three relaxation variants for each split graphon."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.flag_engine import build_flag_data, compute_target_densities
from src.graphon_exact import CASES, polynomial, split_graphon_profile
from src.sdp_solver import F2, F7, solve_flag_sdp


def _integer_psd(matrix):
    """Fraction-free symmetric elimination, including singular PSD matrices."""
    if not np.array_equal(matrix, matrix.T):
        return False
    m = matrix.tolist()
    prev = 1
    for k in range(len(m)):
        pivot = m[k][k]
        if pivot < 0:
            return False
        if not pivot:
            if any(m[k][k+1:]):
                return False
            continue
        for i in range(k+1, len(m)):
            for j in range(i, len(m)):
                a, rem = divmod(pivot*m[i][j]-m[i][k]*m[k][j], prev)
                if rem:
                    raise ArithmeticError("Non-exact Bareiss division")
                m[i][j] = m[j][i] = a
        prev = pivot
    return True


def _strictly_above(value, profile):
    """Enclose lambda on a rational isolating interval of the selected real root."""
    f = polynomial(profile.min_poly_coeffs)
    guess = sp.Rational(CASES[profile.case_id][2])
    for precision in (40, 80, 160):
        intervals = [ab for ab, _ in f.intervals(eps=sp.Rational(1, 10**precision))
                     if ab[0]-sp.Rational(1, 10**18) <= guess <= ab[1]+sp.Rational(1, 10**18)]
        if len(intervals) != 1:
            raise ArithmeticError("Could not identify the specified real embedding")
        a, b = intervals[0]
        lo = hi = 0
        for c in profile.lambda_poly.all_coeffs():
            vals = (a*lo, a*hi, b*lo, b*hi)
            lo, hi = min(vals)+c, max(vals)+c
        if value > hi:
            return True
        if value <= lo:
            return False
    return False


def _gap_witness(data, target, result, profile):
    """Certify only an original free dual witness, including for reduced solves."""
    info = {"certified": False, "reason": "no dual candidate"}
    if result.dual_y is None:
        return info
    # Construct a rational simplex point. Recheck every full moment block after this change.
    w = [max(0, round(float(v)*(1 << 50))) for v in result.dual_y]
    total = sum(w)
    if total == 0:
        return {**info, "reason": "zero candidate mass"}
    val = sum((wi*p for wi, p in zip(w, target)), Fraction()) / total
    info["rational_candidate_objective"] = str(val)
    if not _strictly_above(sp.Rational(val.numerator, val.denominator), profile):
        return {**info, "reason": "strict separation from the construction was not established"}
    for t, prod in data.products.items():
        d = len(data.flags_by_type[t])
        # The omitted scalar 1/(total*denominator) is strictly positive.
        flat = np.zeros(d*d, dtype=object)
        m = prod.numerators
        for h, wi in enumerate(w):
            if wi:
                sl = slice(m.indptr[h], m.indptr[h+1])
                flat[m.indices[sl]] += wi*m.data[sl].astype(object)
        if not _integer_psd(flat.reshape(d, d)):
            return {**info, "reason": f"full moment block {t} fails exact PSD"}
    return {**info, "certified": True, "reason": "exact full dual PSD and strict separation",
            "integer_weights_in_graph_order": w, "weight_sum": total}


def _record(r):
    return dict(mode=r.mode, status=r.status, selected_solver=r.solver, tolerance=r.tol,
                numerical_upper_bound=r.upper_bound, gap_to_lower=r.gap_to_lower,
                dual_objective=r.dual_bound, dual_checks=r.dual_checks,
                min_slack=float(min(r.slacks)) if r.slacks is not None else None,
                split_max_abs_slack=r.split_max_abs_slack, nonsplit_min_slack=r.nonsplit_min_slack,
                reduced_min_eig_per_block=r.min_eig_per_block,
                min_nonzero_eig_per_block=r.min_nonzero_eig_per_block,
                extra_null_dim_per_block=r.extra_null_dim_per_block,
                extra_null_dim_total=sum(r.extra_null_dim_per_block.values()) if r.Y_blocks else None,
                eigenvalue_threshold=r.eigenvalue_threshold, attempts=r.attempts)


def _save(report):
    path = ROOT / "docs" / "phase1_killswitch_results.json"
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent,
                                     suffix=".tmp", delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
            out.write("\n")
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def main():
    start = time.perf_counter()
    data = build_flag_data(7, ROOT / "cache")
    report = dict(N=7, graph_count=len(data.graphs_N), type_count=len(data.types),
                  build_or_load_seconds=time.perf_counter()-start,
                  bound_kind="numerical primal objective; gap certificates use exact full dual checks",
                  cases={})
    print(f"{'case':5} {'mode':26} {'status':19} {'primal':>15} {'dual':>15} {'gap':>13} {'min eig':>12} {'extra':>6} {'split res':>11} {'other slack':>12}", flush=True)
    references = {"F11": (0.1265831107, 0.12658311181244414),
                  "F57": (0.1297872775, 0.12978727765929413)}
    success = True
    for case, edges in [("F2", F2), ("F7", F7)] + [(k, v[0]) for k, v in CASES.items()]:
        target = compute_target_densities(data, edges)
        profile = split_graphon_profile(data, case) if case in CASES else None
        lower = float(profile.lambda_mp) if profile else (float(Fraction(160, 729)) if case == "F7"
                                                          else 0.24175467962291095767)
        entry = {"lower_bound": lower, "runs": []}
        report["cases"][case] = entry
        if profile:
            table, notebook = references[case]
            entry.update(paper_table_2_N7=table, notebook_N8=notebook,
                         lower_bound_60_digit_evaluation=str(profile.lambda_mp))
        for reduced, fix in ([(False, False), (True, False), (True, True)]
                             if profile else [(False, False)]):
            before = time.perf_counter()
            r = solve_flag_sdp(data, target, profile.forced_nullspace_mp if reduced else None,
                               profile.is_split_N if profile else None, fix)
            row = _record(r)
            row["seconds"] = time.perf_counter()-before
            if profile:
                row["gap_witness"] = _gap_witness(data, target, r, profile)
            entry["runs"].append(row)
            if profile:
                entry["certified_real_gap"] = any(s["gap_witness"]["certified"] for s in entry["runs"])
                entry["decision"] = ("certified free N=7 relaxation gap" if entry["certified_real_gap"]
                                     else "no certified gap found; tightness unresolved")
            elif case == "F2":
                entry["passes_absolute_error_1e-8"] = r.gap_to_lower is not None and abs(r.gap_to_lower) < 1e-8
                success &= entry["passes_absolute_error_1e-8"]
            success &= r.upper_bound is not None
            _save(report)
            def fmt(x, digits):
                return "n/a" if x is None else f"{x:.{digits}g}"
            minimum = min((v for v in r.min_eig_per_block.values() if v is not None), default=None)
            print(f"{case:5} {r.mode:26} {r.status:19} {fmt(r.upper_bound,12):>15} "
                  f"{fmt(r.dual_bound,12):>15} {fmt(r.gap_to_lower,5):>13} {fmt(minimum,4):>12} "
                  f"{fmt(row['extra_null_dim_total'],4):>6} {fmt(r.split_max_abs_slack,4):>11} "
                  f"{fmt(r.nonsplit_min_slack,4):>12}", flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

