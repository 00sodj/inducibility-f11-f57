"""Adversarial and end-to-end verification tests for the independent verifier M5."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import verify_cert as vc


class TestVerifyCert(unittest.TestCase):
    def test_rejects_forged_theorem_case_id(self):
        """Sol audit counterexample #1: case_id='F11' claiming K1 with bound 1 must be rejected."""
        forged = {
            "format_version": 1,
            "case_id": "F11",
            "N": 7,
            "target_k": 1,
            "target_edges": [],
            "field": {
                "min_poly_desc": [54, -39, 384, -312, 90, -7],
                "root_interval": ["121150/1000000", "121151/1000000"],
            },
            "bound_poly_asc": ["1"],
            "construction": {
                "beta_poly_asc": ["1/2"],
                "E00": 1,
                "E01": "alpha",
                "E11": 0,
            },
            "blocks": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "forged.json"
            p.write_text(json.dumps(forged), encoding="utf8")
            with self.assertRaises(ValueError):
                vc.verify_certificate(p)
            with self.assertRaises(ValueError):
                vc.verify_certificate(p, expected_case="F11")

    def test_rejects_out_of_range_graphon_parameters(self):
        """Sol audit counterexample #2: alpha = sqrt(17) > 1 must be rejected even with allow_custom=True."""
        bad_alpha = {
            "format_version": 1,
            "case_id": "CUSTOM_K2",
            "N": 7,
            "target_k": 2,
            "target_edges": [[0, 1]],
            "field": {
                "min_poly_desc": [1, 0, -17],
                "root_interval": ["4", "5"],
            },
            "bound_poly_asc": ["1/4", "1/2"],
            "construction": {
                "beta_poly_asc": ["1/2"],
                "E00": 1,
                "E01": "alpha",
                "E11": 0,
            },
            "blocks": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_alpha.json"
            p.write_text(json.dumps(bad_alpha), encoding="utf8")
            with self.assertRaises(ValueError):
                vc.verify_certificate(p, allow_custom=True)

    def test_rejects_reducible_modulus(self):
        """Modulus (2x - 1)(x - 2) = 2x^2 - 5x + 2 is reducible over QQ and must be rejected."""
        reducible = {
            "format_version": 1,
            "case_id": "CUSTOM_RED",
            "N": 7,
            "target_k": 2,
            "target_edges": [[0, 1]],
            "field": {
                "min_poly_desc": [2, -5, 2],
                "root_interval": ["1/4", "3/4"],
            },
            "bound_poly_asc": ["1/2"],
            "construction": {
                "beta_poly_asc": ["1/2"],
                "E00": 1,
                "E01": "alpha",
                "E11": 0,
            },
            "blocks": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reducible.json"
            p.write_text(json.dumps(reducible), encoding="utf8")
            with self.assertRaises(ValueError):
                vc.verify_certificate(p, allow_custom=True)

    def test_rejects_swapped_F57_cert_at_F11_path_and_duplicate_flag(self):
        """Sol Round 2 audit: putting F57 cert at F11_N7_exact.json or passing duplicate --expected-case must fail."""
        f57_cert = ROOT / "certs" / "F57_N7_exact.json"
        self.assertTrue(f57_cert.exists())
        # Duplicate --expected-case rejected with exit code 2
        rc = vc.main(["verify_cert.py", "--expected-case", "F11", "--expected-case", "F57", str(f57_cert)])
        self.assertEqual(rc, 2)
        # Valid F57 cert copied to F11_N7_exact.json must raise ValueError via CLI filename binding
        with tempfile.TemporaryDirectory() as tmp:
            swapped = Path(tmp) / "F11_N7_exact.json"
            swapped.write_bytes(f57_cert.read_bytes())
            with self.assertRaises(ValueError):
                vc.main(["verify_cert.py", str(swapped)])

    def test_official_F11_and_F57_certificates_pass(self):
        for case_id in ("F11", "F57"):
            cert_path = ROOT / "certs" / f"{case_id}_N7_exact.json"
            self.assertTrue(cert_path.exists(), f"Missing {cert_path}")
            res = vc.verify_certificate(cert_path, expected_case=case_id)
            self.assertEqual(res["status"], "PASS")
            self.assertEqual(res["graph_count"], 1044)
            self.assertEqual(res["split_exact_zero_slacks"], 164)
            self.assertEqual(res["nonsplit_strictly_positive_slacks"], 880)
            self.assertGreater(res["min_Y_ldl_pivot_lower_bound"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
