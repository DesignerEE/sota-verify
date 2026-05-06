"""Command-line interface for sota-verify."""

import argparse
import importlib.util
import json
import sys

from .core import run_all


def main():
    parser = argparse.ArgumentParser(
        prog="sota-verify",
        description="SOTA Verification Suite — 6-test methodology for scoring formula validation",
    )
    parser.add_argument(
        "formula_script",
        help="Path to a Python file that defines formula(data) -> float and load_data() -> dict",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output results as JSON",
    )
    parser.add_argument(
        "--gate",
        type=float,
        default=0.5,
        help="Hard gate threshold for E (default: 0.5)",
    )
    args = parser.parse_args()

    # Import user's script
    spec = importlib.util.spec_from_file_location("user_formula", args.formula_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if not hasattr(mod, "formula"):
        print("Error: script must define a formula(E, S, U, C, R, M) function", file=sys.stderr)
        sys.exit(1)
    if not hasattr(mod, "load_data"):
        print("Error: script must define a load_data() function", file=sys.stderr)
        sys.exit(1)

    data = mod.load_data()
    results = run_all(data, mod.formula, hard_gate_threshold=args.gate)

    if args.json_output:
        print(json.dumps(results, indent=2))

    n_pass = sum(1 for r in results if r["passed"])
    sys.exit(0 if n_pass == 6 else 1)


if __name__ == "__main__":
    main()
