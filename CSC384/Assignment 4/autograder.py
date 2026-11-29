#!/usr/bin/env python3
import argparse
import test_utils

ASSIGNMENT_NAME = "A4 - Medical Alarm / Variable Elimination"
TEST_MODULE_NAME = "tests"
TEST_LIST_VARIABLE_NAME = "alarm_tests"
DEFAULT_TIMEOUT_SECONDS = 60


def main():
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
    else:
        tests_to_run = all_tests

    results, overall_score, overall_max, group_scores, group_maxes = test_utils.run_all_tests(
        tests_to_run, DEFAULT_TIMEOUT_SECONDS)

    test_utils.print_report(results, args.verbose)

    print("\n----- Scores by Section -----")
    for section in ("Multiply", "Restrict", "SumOut", "VE"):
        print(f"{section}: {group_scores.get(section, 0)}/{group_maxes.get(section, 0)}")
    print(f"\nOverall Test Score: {overall_score}/{overall_max}")


if __name__ == "__main__":
    main()
