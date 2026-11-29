#!/usr/bin/env python3
import tests

import argparse
import test_utils

# --- Autograder Configuration ---
ASSIGNMENT_NAME = "A2 - NFL Schedule CSP"
TEST_MODULE_NAME = "tests"
TEST_LIST_VARIABLE_NAME = "schedule_tests"
DEFAULT_TIMEOUT_SECONDS = 60
TARGET_SCORES = {
    "FC": 25,
    "GAC": 25,
    "Model 1": 20,
    "Model 2": 20,
    "Ord": 10,
}
# --- End Autograder Configuration ---


def scale_group_score(group_name, group_scores, group_maxes):
    raw_max = group_maxes.get(group_name, 0)
    target_score = TARGET_SCORES.get(group_name, raw_max)
    if raw_max <= 0:
        return 0.0, target_score
    return round(group_scores.get(group_name, 0) / raw_max * target_score, 2), target_score


def main():
    parser = argparse.ArgumentParser(description=f"Run {ASSIGNMENT_NAME} autograder.")
    parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose output")
    parser.add_argument(
        "--test", "-t", nargs="+",
        help="Specify one or more test names to run. If omitted, all tests will be run.")
    args = parser.parse_args()

    print(f"Running {ASSIGNMENT_NAME} Autograder...\n")

    all_tests = test_utils.load_tests_from_module(
        TEST_MODULE_NAME, TEST_LIST_VARIABLE_NAME)

    if not all_tests:
        print("No tests were loaded. Exiting.")
        return

    if args.test:
        specified_test_names = set(args.test)
        tests_to_run = [t for t in all_tests if t[2] in specified_test_names]
        if not tests_to_run:
            print("No matching tests found. Available tests are:")
            for _, _, name, *_ in all_tests:
                print(f"  - {name}")
            return
        print(f"Running specified tests: {', '.join(specified_test_names)}\n")
    else:
        tests_to_run = all_tests
        print("Running all available tests...\n")

    results, overall_score, overall_max, group_scores, group_maxes = test_utils.run_all_tests(
        tests_to_run, DEFAULT_TIMEOUT_SECONDS)

    test_utils.print_report(results, args.verbose)

    fc_score, fc_max = scale_group_score("FC", group_scores, group_maxes)
    gac_score, gac_max = scale_group_score("GAC", group_scores, group_maxes)
    model1_score, model1_max = scale_group_score("Model 1", group_scores, group_maxes)
    model2_score, model2_max = scale_group_score("Model 2", group_scores, group_maxes)
    ord_score, ord_max = scale_group_score("Ord", group_scores, group_maxes)
    scaled_score = round(fc_score + gac_score + model1_score + model2_score + ord_score, 2)

    print("\n----- Scores by Section -----")
    print("FC Score: %.2f/%d" % (fc_score, fc_max))
    print("GAC Score: %.2f/%d" % (gac_score, gac_max))
    print("Model 1 Score: %.2f/%d" % (model1_score, model1_max))
    print("Model 2 Score: %.2f/%d" % (model2_score, model2_max))
    print("Ord MRV Score: %.2f/%d" % (ord_score, ord_max))
    print("Total Score: %.2f/100" % scaled_score)

    print("\nRaw Test Score: %d/%d" % (overall_score, overall_max))

    if not args.verbose:
        print("\nTo view detailed reports, re-run with --verbose flag.")
        print("To focus on a specific test, re-run with --test <test_name> flag.")


if __name__ == "__main__":
    main()
