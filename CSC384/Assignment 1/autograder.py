#!/usr/bin/env python3
import tests

import argparse
import test_utils

ASSIGNMENT_NAME = "A1 - Warehouse"
TEST_MODULE_NAME = "tests"
TEST_LIST_VARIABLE_NAME = "WAREHOUSE_TESTS"
DEFAULT_TIMEOUT_SECONDS = 60

try:
    import solution
except ImportError:
    raise FileNotFoundError


def main():
    parser = argparse.ArgumentParser(description=f"Run {ASSIGNMENT_NAME} autograder.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument("--test", "-t", nargs="+",
        help="Specify one or more test names to run. If omitted, all tests will be run.")
    args = parser.parse_args()

    print("*" * 60 + '\n')
    print(f"Running {ASSIGNMENT_NAME} Autograder...")

    all_tests = test_utils.load_tests_from_module(TEST_MODULE_NAME, TEST_LIST_VARIABLE_NAME)
    if not all_tests:
        print("No tests were loaded. Exiting.")
        return

    if args.test:
        specified = set(args.test)
        tests_to_run = [t for t in all_tests if t[2] in specified]
        if not tests_to_run:
            print(f"No matching tests for: {', '.join(specified)}. Available:")
            for _, _, name, _ in all_tests:
                print(f"  - {name}")
            return
        print(f"Running specified tests: {', '.join(specified)}\n")
    else:
        tests_to_run = all_tests
        print("Running all available tests...\n")
        print("*" * 60 + '\n')

    results, overall_score, overall_max = test_utils.run_all_tests(tests_to_run, DEFAULT_TIMEOUT_SECONDS)
    test_utils.print_report(results, args.verbose)
    print("\nOverall Test Score: %d/%d" % (overall_score, overall_max))

    if not args.verbose:
        print("\nTo view detailed reports, re-run with --verbose flag.")
        print("To focus on a specific test, re-run with --test <test_name> flag.")


if __name__ == "__main__":
    main()
