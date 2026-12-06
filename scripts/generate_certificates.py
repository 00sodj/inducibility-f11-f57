"""Generate the two checked algebraic certificates from the cached N=7 flag products."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.exact_round import round_certificate, solve_max_margin_reduced
from src.flag_engine import build_flag_data
from src.graphon_exact import split_graphon_profile


def main():
    data = build_flag_data(7, ROOT / "cache")
    for case in ("F11", "F57"):
        print(f"{case}: computing exact graphon profile", flush=True)
        profile = split_graphon_profile(data, case)
        seed = solve_max_margin_reduced(data, profile)
        path = round_certificate(data, profile, seed)
        print(f"{case}: exact checks passed, wrote {path}", flush=True)


if __name__ == "__main__":
    main()
