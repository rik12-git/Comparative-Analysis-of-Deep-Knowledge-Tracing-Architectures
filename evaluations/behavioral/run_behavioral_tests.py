"""
Master runner for all 4 behavioral tests.
==========================================
Runs perturbation, continuity, initial KS, and convergence tests
for all discovered models and generates a unified report.

Usage:
    python run_behavioral_tests.py [--test TEST_NAME] [--max-users N]

    TEST_NAME can be: perturbation, continuity, initial_ks, convergence, all
"""

import os
import sys
import argparse
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(__file__))

from behavioral_test_utils import RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description="Run behavioral tests on KT models")
    parser.add_argument("--test", type=str, default="all",
                        choices=["perturbation", "continuity", "initial_ks",
                                 "convergence", "all"],
                        help="Which test to run (default: all)")
    parser.add_argument("--max-users", type=int, default=300,
                        help="Max users for perturbation/continuity tests")
    parser.add_argument("--max-concepts", type=int, default=100,
                        help="Max concepts for convergence test")
    args = parser.parse_args()

    print("=" * 70)
    print("  BEHAVIORAL TESTING OF DEEP NEURAL NETWORK KT MODELS")
    print("  (Kim et al. — Recreated for pyKT models)")
    print("=" * 70)
    print(f"  Results directory: {RESULTS_DIR}")
    print(f"  Test: {args.test}")
    print()

    start_time = time.time()

    if args.test in ["perturbation", "all"]:
        print("\n" + "▓" * 70)
        print("  TEST 1: PERTURBATION TESTS")
        print("▓" * 70)
        from perturbation_test import run_perturbation_test
        run_perturbation_test(max_users=args.max_users)

    if args.test in ["continuity", "all"]:
        print("\n" + "▓" * 70)
        print("  TEST 2: CONTINUITY TEST")
        print("▓" * 70)
        from continuity_test import run_continuity_test
        run_continuity_test(max_users=min(args.max_users, 200))

    if args.test in ["initial_ks", "all"]:
        print("\n" + "▓" * 70)
        print("  TEST 3: INITIAL KNOWLEDGE STATE TEST")
        print("▓" * 70)
        from initial_ks_test import run_initial_ks_test
        run_initial_ks_test()

    if args.test in ["convergence", "all"]:
        print("\n" + "▓" * 70)
        print("  TEST 4: CONVERGENCE TEST")
        print("▓" * 70)
        from convergence_test import run_convergence_test
        run_convergence_test(max_concepts=args.max_concepts)

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"  ALL TESTS COMPLETED in {elapsed / 60:.1f} minutes")
    print(f"  Results saved to: {RESULTS_DIR}")
    print("=" * 70)

    # List output files
    print("\nGenerated files:")
    for f in sorted(os.listdir(RESULTS_DIR)):
        fpath = os.path.join(RESULTS_DIR, f)
        size = os.path.getsize(fpath)
        print(f"  {f}  ({size:,} bytes)")


if __name__ == "__main__":
    main()
