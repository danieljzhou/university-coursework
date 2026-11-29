#!/usr/bin/env python3
import argparse
import test_utils

ASSIGNMENT_NAME = "A3 - Los Alamos Chess"
TEST_MODULE_NAME = "tests"
TEST_LIST_VARIABLE_NAME = "chess_tests"
DEFAULT_TIMEOUT_SECONDS = 120

# --- Marking Scheme ---
# Marks per test, out of 100 total. Raw test scores (e.g. 4/6 boards correct)
# are scaled to these marks automatically, so re-weighting only requires
# editing the numbers below; they must sum to 100.
# NOTE: keep in sync with MARKING_SCHEME in the remote public autograder.
MARKING_SCHEME = {
    "test_compute_utility":      8,
    "test_minimax_min_white":    6,
    "test_minimax_max_white":    6,
    "test_minimax_min_black":    6,
    "test_minimax_max_black":    6,
    "test_select_minimax":       8,
    "test_alphabeta_min_white":  6,
    "test_alphabeta_max_white":  6,
    "test_alphabeta_min_black":  6,
    "test_alphabeta_max_black":  6,
    "test_select_alphabeta":     8,
    "test_caching":             12,
    "test_ordering":             8,
    "test_heuristic_smoke":      2,
    "test_terminal_state":       2,
    "test_depth_sensitivity":    2,
    "test_starting_position":    2,
}
# --- End Marking Scheme ---


def main():
    assert sum(MARKING_SCHEME.values()) == 100, "MARKING_SCHEME must sum to 100"

    parser = argparse.ArgumentParser(description=f"Run {ASSIGNMENT_NAME} autograder.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--test", "-t", nargs="+")
    args = parser.parse_args()

    print(f"Running {ASSIGNMENT_NAME} Autograder...\n")

    all_tests = test_utils.load_tests_from_module(TEST_MODULE_NAME, TEST_LIST_VARIABLE_NAME)
    if not all_tests:
        print("No tests loaded. Exiting.")
        return

    if args.test:
        names = set(args.test)
        tests_to_run = [t for t in all_tests if t[2] in names]
        if not tests_to_run:
            print("No matching tests. Available:")
            for _, _, name, *_ in all_tests:
                print(f"  - {name}")
            return
    else:
        tests_to_run = all_tests

    results, overall_score, overall_max, group_scores, group_maxes = test_utils.run_all_tests(
        tests_to_run, DEFAULT_TIMEOUT_SECONDS)

    test_utils.print_report(results, args.verbose)

    groups = {t[2]: t[3] for t in tests_to_run}
    section_marks = {}
    section_totals = {}
    total_marks = 0.0
    total_weight = 0

    print("\n----- Marks -----")
    for result in results:
        weight = MARKING_SCHEME.get(result.name, 0)
        marks = result.score / result.max_score * weight if result.max_score else 0.0
        total_marks += marks
        total_weight += weight
        section = groups.get(result.name, "Other")
        section_marks[section] = section_marks.get(section, 0.0) + marks
        section_totals[section] = section_totals.get(section, 0) + weight
        print(f"{result.name:28s} {marks:6.2f} / {weight}")

    print("\n----- Marks by Section -----")
    for section in ("Utility", "Minimax", "AlphaBeta", "Caching", "Ordering", "Heuristic", "Robustness"):
        if section in section_totals:
            print(f"{section}: {section_marks[section]:.2f}/{section_totals[section]}")

    print(f"\nFinal Grade: {total_marks:.2f}/{total_weight}")
    if total_weight < 100:
        print("(subset of tests run; the full test suite is out of 100)")


if __name__ == "__main__":
    main()
