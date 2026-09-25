#!/usr/bin/env python3
"""
Master Evaluation Runner for Knowledge Tracing Architectures
============================================================
Benchmark and behavioral testing framework corresponding to:
'Comparative Analysis of Deep Knowledge Tracing Architectures'
(Agnibh Karmakar, Prof. PTV Praveen Kumar — BITS Pilani Hyderabad)

Suites:
  1. Robustness Tests (Part 3 of KT_Report.pdf):
     - noise: Label noise injection (alpha = 0, 0.05, 0.10, 0.20, 0.30)
     - truncation: Sequence truncation / history limits (k = 5, 10, 20, 50, Full)
     - forgetting: Temporal forgetting / inactivity gaps (g = 0, 5, 10, 20, 40, 80)

  2. Educational Validity / Behavioral Tests (Part 4 of KT_Report.pdf):
     - perturbation: Monotonicity test under insertion, deletion, and flip
     - continuity: Knowledge state continuity (smoothness across time steps)
     - initial_ks: Initial knowledge state vs. empirical concept difficulty
     - convergence: Convergence under repeated identical evidence (n = 50)

Usage:
  python run_evaluations.py --suite robustness
  python run_evaluations.py --suite behavioral
  python run_evaluations.py --suite all
  python run_evaluations.py --test initial_ks
"""

import os
import sys
import argparse
import time

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "evaluations", "robustness"))
sys.path.insert(0, os.path.join(ROOT_DIR, "evaluations", "behavioral"))


def run_robustness_suite(test_choice=None):
    tests = ["noise", "truncation", "forgetting"] if test_choice in [None, "all", "robustness"] else [test_choice]
    
    if "noise" in tests:
        print("\n" + "=" * 70)
        print("  ROBUSTNESS TEST: NOISE INJECTION (Part 3.1)")
        print("=" * 70)
        from noise_test import main as run_noise
        run_noise()

    if "truncation" in tests:
        print("\n" + "=" * 70)
        print("  ROBUSTNESS TEST: SEQUENCE TRUNCATION (Part 3.2)")
        print("=" * 70)
        from truncation_test import main as run_truncation
        run_truncation()

    if "forgetting" in tests:
        print("\n" + "=" * 70)
        print("  ROBUSTNESS TEST: TEMPORAL FORGETTING (Part 3.3)")
        print("=" * 70)
        from forgetting_test import main as run_forgetting
        run_forgetting()


def run_behavioral_suite(test_choice=None, max_users=300, max_concepts=100):
    tests = ["perturbation", "continuity", "initial_ks", "convergence"] if test_choice in [None, "all", "behavioral"] else [test_choice]

    if "perturbation" in tests:
        print("\n" + "=" * 70)
        print("  EDUCATIONAL VALIDITY TEST: PERTURBATION MONOTONICITY (Part 4.1)")
        print("=" * 70)
        from perturbation_test import run_perturbation_test
        run_perturbation_test(max_users=max_users)

    if "continuity" in tests:
        print("\n" + "=" * 70)
        print("  EDUCATIONAL VALIDITY TEST: KNOWLEDGE STATE CONTINUITY (Part 4.2)")
        print("=" * 70)
        from continuity_test import run_continuity_test
        run_continuity_test(max_users=min(max_users, 200))

    if "initial_ks" in tests:
        print("\n" + "=" * 70)
        print("  EDUCATIONAL VALIDITY TEST: INITIAL KNOWLEDGE STATE (Part 4.3)")
        print("=" * 70)
        from initial_ks_test import run_initial_ks_test
        run_initial_ks_test()

    if "convergence" in tests:
        print("\n" + "=" * 70)
        print("  EDUCATIONAL VALIDITY TEST: CONVERGENCE STABILITY (Part 4.4)")
        print("=" * 70)
        from convergence_test import run_convergence_test
        run_convergence_test(max_concepts=max_concepts)


def main():
    parser = argparse.ArgumentParser(description="Evaluation runner for Deep Knowledge Tracing architectures")
    parser.add_argument("--suite", type=str, choices=["robustness", "behavioral", "all"], default=None,
                        help="Suite to run: robustness, behavioral, or all")
    parser.add_argument("--test", type=str, choices=["noise", "truncation", "forgetting",
                                                     "perturbation", "continuity", "initial_ks",
                                                     "convergence"], default=None,
                        help="Specific test to run")
    parser.add_argument("--max-users", type=int, default=300,
                        help="Max student sequences to sample for perturbation/continuity tests")
    parser.add_argument("--max-concepts", type=int, default=50,
                        help="Max concepts to evaluate for convergence test (report uses top 50)")

    args = parser.parse_args()

    if not args.suite and not args.test:
        parser.print_help()
        sys.exit(1)

    start_time = time.time()
    print("=" * 70)
    print("  COMPARATIVE ANALYSIS OF DEEP KNOWLEDGE TRACING ARCHITECTURES")
    print("  Empirical Robustness and Educational Validity Testing Framework")
    print("=" * 70)
    print(f"  Project Root: {ROOT_DIR}")

    if args.suite == "robustness" or args.test in ["noise", "truncation", "forgetting"]:
        run_robustness_suite(args.test or args.suite)

    if args.suite == "behavioral" or args.test in ["perturbation", "continuity", "initial_ks", "convergence"]:
        run_behavioral_suite(args.test or args.suite, max_users=args.max_users, max_concepts=args.max_concepts)

    if args.suite == "all":
        run_robustness_suite("all")
        run_behavioral_suite("all", max_users=args.max_users, max_concepts=args.max_concepts)

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"  EVALUATION COMPLETED in {elapsed / 60:.1f} minutes")
    print(f"  Results saved to: {os.path.join(ROOT_DIR, 'results')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
