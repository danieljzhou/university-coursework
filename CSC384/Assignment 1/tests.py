import time
from typing import List, Callable

from solution import (
    iterative_astar,
    iterative_gbfs,
    heur_manhattan_distance,
    heur_alternate,
    fval_function,
    weighted_astar,
)
from src import (
    warehouse_goal_state,
    WarehouseState,
    WAREHOUSE_PROBLEMS as PROBLEMS,
    SearchNode,
    SearchEngine,
)
from test_utils import (
    TestOutput,
    compare_to_benchmark
)

MAX_SCORES = {
    "test_manhattan_distance": 24,
    "test_alternate_heuristic": 25,
    "test_fval_function": 3,
    "test_iterative_gbfs": 25,
    "test_iterative_astar": 25,
    "test_weighted_astar": 10,
}


def test_timekeeping(
        search_fn: Callable,
        name: str,
        start_state,
        heur_fn: Callable = None,
        weight: float = None,
        timebound: float = 7.0,
) -> TestOutput:
    errors = ""
    output = ""
    score = 0

    try:
        heur_fn(start_state)
    except Exception as ex:
        errors = f"Exception encountered in heuristic: {ex}"
        return TestOutput(name=name, score=0, max_score=1, errors=errors)

    t0 = time.perf_counter()
    if weight is not None:
        search_fn(start_state, heur_fn=heur_fn, weight=weight, timebound=timebound)
    else:
        search_fn(start_state, heur_fn=heur_fn, timebound=timebound)
    elapsed = time.perf_counter() - t0

    if elapsed <= timebound + 0.1:
        score = 1
        output = f"Completed within timebound. Elapsed: {elapsed:.4f}s."
    else:
        errors = f"Time exceeded by {elapsed - timebound:.4f}s. Limit was {timebound:.4f}s."

    return TestOutput(name=name, score=score, max_score=1, output=output, errors=errors)


def test_time_astar_fun() -> TestOutput:
    start = PROBLEMS[19]
    result = test_timekeeping(
        iterative_astar, "iterative_astar", start,
        heur_fn=heur_alternate, weight=2
    )
    result.description = "Tests if iterative_astar respects the timebound on a difficult problem."
    return result


def test_time_gbfs_fun() -> TestOutput:
    start = PROBLEMS[19]
    result = test_timekeeping(
        iterative_gbfs, "iterative_gbfs", start,
        heur_fn=heur_alternate
    )
    result.description = "Tests if iterative_gbfs respects the timebound on a difficult problem."
    return result


def test_manhattan_fun() -> TestOutput:
    correct_distances = [2, 6, 2, 3, 4, 4, 4, 4, 8, 8,
                         7, 9, 8, 8, 8, 5, 7, 8, 11, 12,
                         10, 8, 10, 9]

    sub_tests: List[TestOutput] = []
    passed_count = 0

    for idx, state in enumerate(PROBLEMS):
        sub_test_name = f"Problem {idx}"
        score = 0
        output = ""
        errors = ""
        try:
            val = heur_manhattan_distance(state)
            output = f"Got {val}, expected {correct_distances[idx]}"
            if val == correct_distances[idx]:
                passed_count += 1
                score = 1
            else:
                errors = "Incorrect distance calculated."
        except Exception as ex:
            errors = f"Exception encountered: {ex}"

        sub_tests.append(TestOutput(
            name=sub_test_name, score=score, max_score=1,
            output=output, errors=errors
        ))

    return TestOutput(
        name="test_manhattan_distance",
        score=passed_count,
        max_score=MAX_SCORES["test_manhattan_distance"],
        description="Tests the Manhattan distance heuristic on all problems.",
        output=f"Passed {passed_count}/{len(PROBLEMS)} problems.",
        sub_tests=sub_tests
    )


def test_alternate_fun() -> TestOutput:
    sub_tests: List[TestOutput] = []
    timebound = 2.0

    manhattan_scores = [8, 9, 30, 74, 20, 63, 32, 108, 61, -99,
                        42, 54, 44, 103, 60, 147, 55, 54, 73, -99,
                        -99, 49, 141, -99]
    benchmark_scores = [8, 9, 30, 74, 20, 63, 32, 108, 61, 57,
                        -99, 52, 44, 103, 60, 147, 86, 65, 83, 75,
                        -99, 49, -99, 74]

    manhattan_solved = sum(i != -99 for i in manhattan_scores)
    benchmark_solved = sum(i != -99 for i in benchmark_scores)

    for idx, state in enumerate(PROBLEMS):
        sub_test_name = f"Problem {idx}"
        score = 0
        output = ""
        errors = ""

        try:
            se = SearchEngine("best_first", "full")
            se.init_search(state, goal_fn=warehouse_goal_state, heur_fn=heur_alternate)
            final, stats = se.search(timebound)

            if final:
                score = 1
                output = f"Solved with cost {final.gval}."
            else:
                errors = f"Not solved within {timebound}s."
        except Exception as ex:
            errors = f"Exception: {ex}"

        sub_tests.append(TestOutput(
            name=sub_test_name, score=score, max_score=1,
            output=output, errors=errors
        ))

    passed_count = sum(st.score for st in sub_tests)
    score = compare_to_benchmark(passed_count, manhattan_solved, benchmark_solved)
    output = (
        f"You solved {passed_count}/{len(PROBLEMS)} problems in less than {timebound}s.\n"
        f"Manhattan distance solved {manhattan_solved}/{len(PROBLEMS)}.\n"
        f"Our benchmark solved {benchmark_solved}/{len(PROBLEMS)}."
    )

    return TestOutput(
        name="test_alternate_heuristic",
        score=score,
        max_score=MAX_SCORES["test_alternate_heuristic"],
        description="Tests the alternate heuristic by solving problems within a timebound.",
        output=output,
        sub_tests=sub_tests
    )


def test_fval_function_fun() -> TestOutput:
    state = WarehouseState("START", 6, None, None, None, None, None, None, None)
    correct = [6, 11, 16]
    weights = [0.01, 0.5, 1.0]
    sub_tests: List[TestOutput] = []
    passed_count = 0

    for idx, w in enumerate(weights):
        sub_test_name = f"Weight {w}"
        score = 0
        output = ""
        errors = ""

        try:
            wrapped = lambda sN: fval_function(sN, w)
            node = SearchNode(state, hval=10, fval_function=wrapped)
            val = round(fval_function(node, w), 0)
            output = f"Got {val}, expected {correct[idx]}"
            if val == correct[idx]:
                passed_count += 1
                score = 1
            else:
                errors = "Incorrect f-value."
        except Exception as ex:
            errors = f"Exception: {ex}"

        sub_tests.append(TestOutput(
            name=sub_test_name, score=score, max_score=1,
            output=output, errors=errors
        ))

    return TestOutput(
        name="test_fval_function",
        score=passed_count,
        max_score=MAX_SCORES["test_fval_function"],
        description="Tests the fval_function with different weights.",
        sub_tests=sub_tests
    )


def test_iterative_gbfs_fun() -> TestOutput:
    manhattan_scores = [8, 9, 30, 74, 20, 63, 32, 108, 61, -99,
                        42, 54, 44, 103, 60, 147, 55, 54, 73, -99,
                        -99, 49, 141, -99]
    benchmark_scores = [6, 9, 3, 35, 12, 20, 14, 18, 44, 42,
                        -99, 34, 32, 64, 42, 87, 30, 52, 68, 52,
                        -99, 31, -99, 52]

    manhattan_solved = sum(i != -99 for i in manhattan_scores)
    benchmark_solved = sum(i != -99 for i in benchmark_scores)

    sub_tests: List[TestOutput] = []
    timebound = 2.0

    for idx, state in enumerate(PROBLEMS):
        sub_test_name = f"Problem {idx}"
        score = 0
        output = ""
        errors = ""

        try:
            final, stats = iterative_gbfs(state, heur_fn=heur_alternate, timebound=timebound)
            if final:
                score = 1
                cost = final.gval
                bm = benchmark_scores[idx]
                output = f"Solved with cost {cost}. Benchmark: {'N/A' if bm == -99 else bm}"
            else:
                errors = f"Not solved within {timebound}s."
        except Exception as ex:
            errors = f"Exception: {ex}"

        sub_tests.append(TestOutput(
            name=sub_test_name, score=score, max_score=1,
            output=output, errors=errors
        ))

    passed_count = sum(st.score for st in sub_tests)
    score = compare_to_benchmark(passed_count, manhattan_solved, benchmark_solved)
    output = (
        f"You solved {passed_count}/{len(PROBLEMS)} problems within the time limit.\n"
        f"Manhattan solved {manhattan_solved} and a better heuristic solved {benchmark_solved}."
    )

    return TestOutput(
        name="test_iterative_gbfs",
        score=score,
        max_score=MAX_SCORES["test_iterative_gbfs"],
        description="Tests iterative_gbfs on all problems for correctness and path cost.",
        output=output,
        sub_tests=sub_tests
    )


def test_iterative_astar_fun() -> TestOutput:
    manhattan_scores = [8, 9, 30, 74, 20, 63, 32, 108, 61, -99,
                        42, 54, 44, 103, 60, 147, 55, 54, 73, -99,
                        -99, 49, 141, -99]
    benchmark_scores = [6, 9, 3, 6, 12, 8, 14, 8, 14, 14,
                        16, 25, 22, 16, 14, 9, 14, 16, 30, 20,
                        -99, -99, -99, 22]

    manhattan_solved = sum(i != -99 for i in manhattan_scores)
    benchmark_solved = sum(i != -99 for i in benchmark_scores)

    sub_tests: List[TestOutput] = []
    timebound = 2.0

    for idx, state in enumerate(PROBLEMS):
        sub_test_name = f"Problem {idx}"
        score = 0
        output = ""
        errors = ""

        try:
            final, stats = iterative_astar(state, heur_fn=heur_alternate, weight=10, timebound=timebound)
            if final:
                score = 1
                cost = final.gval
                bm = benchmark_scores[idx]
                output = f"Solved with cost {cost}. Benchmark: {'N/A' if bm == -99 else bm}"
            else:
                errors = f"Not solved within {timebound}s."
        except Exception as ex:
            errors = f"Exception: {ex}"

        sub_tests.append(TestOutput(
            name=sub_test_name, score=score, max_score=1,
            output=output, errors=errors
        ))

    passed_count = sum(st.score for st in sub_tests)
    score = compare_to_benchmark(passed_count, manhattan_solved, benchmark_solved)
    output = (
        f"You solved {passed_count}/{len(PROBLEMS)} problems within the time limit.\n"
        f"Manhattan solved {manhattan_solved} and a better heuristic solved {benchmark_solved}."
    )

    return TestOutput(
        name="test_iterative_astar",
        score=score,
        max_score=MAX_SCORES["test_iterative_astar"],
        description="Tests iterative_astar on all problems for correctness and path cost.",
        output=output,
        sub_tests=sub_tests
    )


def test_weighted_astar_fun() -> TestOutput:
    weights = [10, 5, 2, 1]
    problems_to_test = 5
    sub_tests: List[TestOutput] = []

    for idx in range(problems_to_test):
        state = PROBLEMS[idx]
        counts = []
        costs = []
        output = ""
        errors = ""

        for w in weights:
            try:
                final, stats = weighted_astar(
                    state, heur_fn=heur_manhattan_distance, weight=w, timebound=2.0)
                if final:
                    output = f"Weight {w}: Solved (cost: {final.gval}, expanded: {stats.states_expanded})\n" + output
                    counts.append(stats.states_expanded)
                    costs.append(final.gval)
                else:
                    output = f"Weight {w}: Not solved\n" + output
                    counts.append(-99)
                    costs.append(-99)
            except Exception as ex:
                errors = f"Weight {w}: Exception: {ex}\n" + errors
                counts.append(-99)
                costs.append(-99)

        # State expansion monotonicity check
        comparisons = [counts[i] <= counts[i+1] for i in range(len(counts)-1)
                       if counts[i] != -99 and counts[i+1] != -99]
        exp_score = 1 if comparisons and all(comparisons) else 0
        sub_tests.append(TestOutput(
            name=f"Problem {idx} State Expansion Monotonicity",
            score=exp_score, max_score=1, output=output, errors=errors
        ))

        # Solution existence consistency
        sol_consistent = all(
            not (costs[i] == -99 and costs[i+1] != -99) for i in range(len(costs)-1))
        sol_score = 1 if len(costs) >= 2 and not all(c == -99 for c in costs) and sol_consistent else 0
        sub_tests.append(TestOutput(
            name=f"Problem {idx} Solution Existence Consistency",
            score=sol_score, max_score=1, output=output, errors=errors
        ))

    return TestOutput(
        name="test_weighted_astar",
        score=sum(st.score for st in sub_tests),
        max_score=MAX_SCORES["test_weighted_astar"],
        description="Tests weighted_astar for state expansion and solution consistency.",
        sub_tests=sub_tests
    )


WAREHOUSE_TESTS = [
    (test_manhattan_fun, (), "test_manhattan_distance", MAX_SCORES["test_manhattan_distance"]),
    (test_alternate_fun, (), "test_alternate_heuristic", MAX_SCORES["test_alternate_heuristic"]),
    (test_fval_function_fun, (), "test_fval_function", MAX_SCORES["test_fval_function"]),
    (test_iterative_gbfs_fun, (), "test_iterative_gbfs", MAX_SCORES["test_iterative_gbfs"]),
    (test_time_gbfs_fun, (), "test_time_gbfs", 1),
    (test_iterative_astar_fun, (), "test_iterative_astar", MAX_SCORES["test_iterative_astar"]),
    (test_weighted_astar_fun, (), "test_weighted_astar", MAX_SCORES["test_weighted_astar"]),
    (test_time_astar_fun, (), "test_time_astar", 1),
]
