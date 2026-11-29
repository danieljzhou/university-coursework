"""Structured tests for CSC384 Assignment 3 — Los Alamos Chess.

Move checks are value-based: minimax may have several equally-good moves, so a
returned move is accepted iff it attains the optimal value (the *_OPT tuples
below list every optimal move). Returned node values must match exactly.

Caching and ordering are checked by counting state expansions/evaluations
(deterministic), not by wall-clock or CPU time.
"""
import importlib
import numbers
import os

from test_utils import TestOutput
import chess_shared
import agent
from agent import (
    compute_heuristic,
    compute_utility,
    minimax_min_node,
    minimax_max_node,
    select_move_minimax,
    alphabeta_min_node,
    alphabeta_max_node,
    select_move_alphabeta,
)

WP, WR, WN, WQ, WK = 1, 2, 3, 4, 5
BP, BR, BN, BQ, BK = -1, -2, -3, -4, -5

SMALLBOARDS = [
    ((0,0,0,0,0,0),(0,0,0,0,0,0),(0,0,0,0,0,0),(0,0,WQ,0,0,0),(0,0,0,0,0,0),(BK,0,0,WK,0,0)),
    ((0,0,0,BK,0,0),(0,0,0,0,0,0),(0,0,0,0,0,0),(0,0,0,0,BP,0),(0,0,WR,0,0,0),(0,0,0,WK,0,0)),
    ((0,0,0,0,BK,0),(0,0,0,BP,0,0),(0,0,WN,0,0,0),(0,WP,0,0,0,0),(0,0,0,0,0,0),(0,0,0,WK,0,0)),
    ((0,0,BK,0,0,0),(0,0,0,0,0,0),(0,0,0,0,0,0),(WR,0,0,0,0,0),(0,0,0,0,0,0),(0,0,0,WK,0,0)),
    ((0,0,0,BK,0,0),(0,0,BP,0,BP,0),(0,0,0,0,0,0),(0,0,0,0,0,0),(0,0,WP,0,WP,0),(0,0,0,WK,0,0)),
    ((0,0,0,0,0,0),(0,0,0,BK,0,0),(0,0,0,0,BR,0),(0,0,0,0,0,0),(0,WQ,0,0,0,0),(0,0,WK,0,0,0)),
]

BIGBOARDS = [
    ((BR,0,BQ,BK,0,BR),(BP,BP,0,BP,BP,BP),(0,0,BN,0,0,0),(0,0,WP,0,BP,0),(0,WP,0,0,WP,0),(WR,WN,WQ,WK,0,WR)),
    ((BR,0,0,BK,0,BR),(BP,BP,BP,0,BP,BP),(0,0,0,BP,0,0),(0,0,WN,0,0,0),(WP,WP,0,WP,WP,WP),(WR,0,WQ,WK,0,WR)),
    ((0,0,0,BK,0,0),(0,BP,0,0,BP,0),(0,0,BN,0,0,0),(0,0,WP,WP,0,0),(0,WR,0,0,0,0),(0,0,0,WK,0,0)),
    ((0,BR,0,BK,0,0),(BP,0,0,BP,BP,0),(0,0,BP,0,0,0),(0,0,WP,WN,0,0),(WP,WP,0,0,0,WP),(WR,0,0,WK,0,0)),
    ((BR,0,0,BK,0,0),(BP,BP,0,0,BP,BP),(0,0,BN,BP,0,0),(0,0,WP,0,WN,0),(WP,WP,0,0,WP,WP),(WR,0,0,WK,0,0)),
]

UTILITY_EXPECTED = [9, 4, 3, 5, 0, 4]

# Every optimal move per board (any of these is a correct answer).
# Node entries are (optimal_moves, exact_value).
SELECT3_W_OPT = [
    ((3, 2, 0, 2), (3, 2, 0, 5), (3, 2, 1, 0), (3, 2, 1, 2),
     (3, 2, 1, 4), (3, 2, 2, 1), (3, 2, 2, 2), (3, 2, 2, 3),
     (3, 2, 3, 0), (3, 2, 3, 1), (3, 2, 3, 3), (3, 2, 3, 4),
     (3, 2, 3, 5), (3, 2, 4, 2), (3, 2, 4, 3), (3, 2, 5, 0),
     (3, 2, 5, 2), (3, 2, 5, 4), (5, 3, 4, 2), (5, 3, 4, 3),
     (5, 3, 4, 4), (5, 3, 5, 2), (5, 3, 5, 4)),
    ((4, 2, 3, 2), (4, 2, 4, 4), (5, 3, 4, 4)),
    ((2, 2, 0, 1), (2, 2, 1, 0), (2, 2, 3, 0), (2, 2, 3, 4),
     (2, 2, 4, 1), (2, 2, 4, 3)),
    ((3, 0, 0, 0), (3, 0, 1, 0), (3, 0, 2, 0), (3, 0, 3, 1),
     (3, 0, 3, 2), (3, 0, 3, 3), (3, 0, 3, 4), (3, 0, 3, 5),
     (3, 0, 4, 0), (3, 0, 5, 0), (5, 3, 4, 2), (5, 3, 4, 3),
     (5, 3, 4, 4), (5, 3, 5, 2), (5, 3, 5, 4)),
    ((4, 2, 3, 2), (4, 4, 3, 4), (5, 3, 4, 3), (5, 3, 5, 2),
     (5, 3, 5, 4)),
    ((4, 1, 0, 1), (4, 1, 0, 5), (4, 1, 1, 1), (4, 1, 3, 0),
     (4, 1, 3, 1), (4, 1, 3, 2), (4, 1, 4, 0), (4, 1, 4, 2),
     (4, 1, 4, 3), (4, 1, 4, 5), (4, 1, 5, 0), (4, 1, 5, 1),
     (5, 2, 4, 2), (5, 2, 4, 3), (5, 2, 5, 1), (5, 2, 5, 3)),
]
SELECT3_B_OPT = [
    ((5, 0, 4, 0), (5, 0, 5, 1)),
    ((0, 3, 0, 4), (0, 3, 1, 3), (0, 3, 1, 4)),
    ((1, 3, 2, 2),),
    ((0, 2, 0, 1), (0, 2, 0, 3), (0, 2, 1, 1), (0, 2, 1, 2),
     (0, 2, 1, 3)),
    ((0, 3, 0, 2), (0, 3, 0, 4), (0, 3, 1, 3), (1, 2, 2, 2),
     (1, 4, 2, 4)),
    ((1, 3, 0, 2), (1, 3, 0, 3), (1, 3, 0, 4), (1, 3, 1, 2),
     (1, 3, 2, 2), (2, 4, 0, 4), (2, 4, 1, 4), (2, 4, 2, 0),
     (2, 4, 2, 2), (2, 4, 2, 3), (2, 4, 2, 5), (2, 4, 3, 4),
     (2, 4, 5, 4)),
]
MIN_NODE_W = [
    (((2, 2, 4, 1),), -4),
    (((2, 3, 3, 2),), 8),
    (((2, 2, 4, 1),), -3),
    (((2, 2, 3, 3),), 0),
    (((2, 2, 3, 4), (2, 3, 3, 4)), -3),
]
MAX_NODE_W = [
    (((5, 0, 1, 0), (5, 2, 3, 4), (5, 5, 1, 5)), -2),
    (((3, 2, 1, 1),), 12),
    (((3, 3, 2, 2),), 5),
    (((3, 3, 1, 4),), 4),
    (((3, 4, 2, 2),), 3),
]
MIN_NODE_B = [
    (((5, 0, 1, 0), (5, 2, 3, 4), (5, 5, 1, 5)), 2),
    (((3, 2, 1, 1),), -12),
    (((3, 3, 2, 2),), -5),
    (((3, 3, 1, 4),), -4),
    (((3, 4, 2, 2),), -3),
]
MAX_NODE_B = [
    (((2, 2, 4, 1),), 4),
    (((2, 3, 3, 2),), -8),
    (((2, 2, 4, 1),), 3),
    (((2, 2, 3, 3),), 0),
    (((2, 2, 3, 4), (2, 3, 3, 4)), 3),
]
BB_SELECT3_W_OPT = [
    ((4, 1, 3, 1), (5, 0, 4, 0), (5, 2, 4, 2), (5, 3, 4, 2),
     (5, 3, 5, 4), (5, 5, 3, 5), (5, 5, 5, 4)),
    ((3, 2, 1, 1),),
    ((3, 3, 2, 2),),
    ((3, 3, 5, 2), (3, 3, 5, 4)),
    ((3, 4, 1, 5),),
]
BB0_SELECT1_W_OPT = ((5, 0, 1, 0), (5, 2, 3, 4), (5, 5, 1, 5))


def test_compute_utility(_args, name):
    correct = 0
    for i, board in enumerate(SMALLBOARDS):
        if compute_utility(board, 1) == UTILITY_EXPECTED[i] and compute_utility(board, 2) == -UTILITY_EXPECTED[i]:
            correct += 1
    return TestOutput(name, correct, len(SMALLBOARDS))


def _select_move_test(name, select_fn, expected_w, expected_b, *extra):
    correct = 0
    for i, board in enumerate(SMALLBOARDS):
        if select_fn(board, 1, 3, *extra) in expected_w[i] and select_fn(board, 2, 3, *extra) in expected_b[i]:
            correct += 1
    return TestOutput(name, correct, len(SMALLBOARDS))


def test_select_minimax(_args, name):
    return _select_move_test(name, select_move_minimax, SELECT3_W_OPT, SELECT3_B_OPT)


def test_select_alphabeta(_args, name):
    return _select_move_test(name, select_move_alphabeta, SELECT3_W_OPT, SELECT3_B_OPT)


def _node_test(name, fn, color, expected, is_ab):
    correct = 0
    for i, board in enumerate(BIGBOARDS):
        if is_ab:
            move, val = fn(board, color, float("-inf"), float("inf"), 1, 0, 0)
        else:
            move, val = fn(board, color, 1, 0)
        if move in expected[i][0] and val == expected[i][1]:
            correct += 1
    return TestOutput(name, correct, len(BIGBOARDS))


def test_minimax_min_w(_args, name): return _node_test(name, minimax_min_node, 1, MIN_NODE_W, False)
def test_minimax_max_w(_args, name): return _node_test(name, minimax_max_node, 1, MAX_NODE_W, False)
def test_minimax_min_b(_args, name): return _node_test(name, minimax_min_node, 2, MIN_NODE_B, False)
def test_minimax_max_b(_args, name): return _node_test(name, minimax_max_node, 2, MAX_NODE_B, False)
def test_alphabeta_min_w(_args, name): return _node_test(name, alphabeta_min_node, 1, MIN_NODE_W, True)
def test_alphabeta_max_w(_args, name): return _node_test(name, alphabeta_max_node, 1, MAX_NODE_W, True)
def test_alphabeta_min_b(_args, name): return _node_test(name, alphabeta_min_node, 2, MIN_NODE_B, True)
def test_alphabeta_max_b(_args, name): return _node_test(name, alphabeta_max_node, 2, MAX_NODE_B, True)


def _counted_run(fn_name, *args):
    """Run agent.<fn_name>(*args) counting state expansions (get_possible_moves
    calls) and evaluations (compute_utility calls).

    chess_shared.get_possible_moves is wrapped before reloading agent so the
    reloaded module binds the counting wrapper; agent is reloaded again
    afterwards so later tests see the pristine module.
    """
    counts = {"expand": 0, "evaluate": 0}
    orig_gpm = chess_shared.get_possible_moves

    def counting_gpm(*a, **k):
        counts["expand"] += 1
        return orig_gpm(*a, **k)

    chess_shared.get_possible_moves = counting_gpm
    try:
        mod = importlib.reload(agent)
        orig_cu = mod.compute_utility

        def counting_cu(*a, **k):
            counts["evaluate"] += 1
            return orig_cu(*a, **k)

        mod.compute_utility = counting_cu
        try:
            result = getattr(mod, fn_name)(*args)
        finally:
            mod.compute_utility = orig_cu
    finally:
        chess_shared.get_possible_moves = orig_gpm
        importlib.reload(agent)
    return result, counts["expand"], counts["evaluate"]


def test_caching(_args, name):
    """Caching must reduce the number of state evaluations/expansions, for both
    minimax and alpha-beta, without changing which (optimal) move is chosen."""
    check_reduced = 0
    check_correct = 0
    details = []
    for i, board in enumerate(BIGBOARDS):
        ab_base, ab_exp_b, ab_ev_b = _counted_run("select_move_alphabeta", board, 1, 3, 0)
        ab_cache, ab_exp_c, ab_ev_c = _counted_run("select_move_alphabeta", board, 1, 3, 1)
        mm_base, mm_exp_b, mm_ev_b = _counted_run("select_move_minimax", board, 1, 3, 0)
        mm_cache, mm_exp_c, mm_ev_c = _counted_run("select_move_minimax", board, 1, 3, 1)
        ab_reduced = ab_ev_c < ab_ev_b or ab_exp_c < ab_exp_b
        mm_reduced = mm_ev_c < mm_ev_b or mm_exp_c < mm_exp_b
        if ab_reduced and mm_reduced:
            check_reduced += 1
        if all(mv in BB_SELECT3_W_OPT[i] for mv in (ab_base, ab_cache, mm_base, mm_cache)):
            check_correct += 1
        details.append(
            f"BB{i}: ab evals {ab_ev_b}->{ab_ev_c}, mm evals {mm_ev_b}->{mm_ev_c}, "
            f"ab reduced={ab_reduced}, mm reduced={mm_reduced}")
    return TestOutput(name, check_reduced + check_correct, 2 * len(BIGBOARDS),
                      output="\n".join(details))


def test_ordering(_args, name):
    """Node ordering must increase pruning: with ordering on, alpha-beta must
    expand at most 90% of the states it expands with ordering off."""
    check = 0
    details = []
    for i, board in enumerate(BIGBOARDS):
        base_move, exp_b, _ = _counted_run("select_move_alphabeta", board, 1, 3, 0, 0)
        _, exp_o, _ = _counted_run("select_move_alphabeta", board, 1, 3, 0, 1)
        ok = base_move in BB_SELECT3_W_OPT[i] and exp_o <= 0.9 * exp_b
        if ok:
            check += 1
        details.append(f"BB{i}: expansions {exp_b}->{exp_o}, ok={ok}")
    return TestOutput(name, check, len(BIGBOARDS), output="\n".join(details))


def test_heuristic_smoke(_args, name):
    """Task 3 sanity check (not a quality grade — that is the hidden
    head-to-head): compute_heuristic must return a real number, must not be
    constant across clearly different positions, and must be fast enough to
    sit at the leaves of a search."""
    boards = SMALLBOARDS + BIGBOARDS
    values = [compute_heuristic(b, 1) for b in boards]
    numeric = all(isinstance(v, numbers.Real) for v in values)
    varies = numeric and len(set(values)) >= 2
    t0 = os.times()[0]
    for _ in range(1000):
        compute_heuristic(BIGBOARDS[0], 1)
    cpu = os.times()[0] - t0
    fast = cpu < 5.0
    ok = numeric and varies and fast
    return TestOutput(name, 1 if ok else 0, 1,
                      output=f"numeric={numeric} varies={varies} "
                             f"cpu_1000_calls={cpu:.2f}s")


# --- Robustness tests ---

def test_terminal_state(_args, name):
    """Black king cornered with no legal moves — utility queries must still work."""
    TERM = ((BK,0,0,0,0,0),(0,WQ,0,0,0,0),(0,0,WK,0,0,0),(0,)*6,(0,)*6,(0,)*6)
    # compute_utility from White's pov with White up a Queen should be +9
    ok = compute_utility(TERM, 1) == 9 and compute_utility(TERM, 2) == -9
    return TestOutput(name, 1 if ok else 0, 1,
                      output=f"utility W={compute_utility(TERM,1)} B={compute_utility(TERM,2)}")


def test_depth_sensitivity(_args, name):
    """BB0's optimal moves at depth 1 and depth 3 are disjoint sets; the agent
    must return an optimal move at each depth (a depth-1 greedy pick is wrong
    at depth 3, and vice versa)."""
    m1 = select_move_alphabeta(BIGBOARDS[0], 1, 1)
    m3 = select_move_alphabeta(BIGBOARDS[0], 1, 3)
    ok = m1 in BB0_SELECT1_W_OPT and m3 in BB_SELECT3_W_OPT[0]
    return TestOutput(name, 1 if ok else 0, 1, output=f"d1={m1} d3={m3}")


def test_starting_position(_args, name):
    """Agent returns a legal move from the Los Alamos opening at depth 2 within 10s."""
    import time as _t
    from chess_shared import get_possible_moves
    START = ((BR,BN,BQ,BK,BN,BR),(BP,)*6,(0,)*6,(0,)*6,(WP,)*6,(WR,WN,WQ,WK,WN,WR))
    t0 = _t.perf_counter()
    move = select_move_alphabeta(START, 1, 2)
    elapsed = _t.perf_counter() - t0
    legal = move in get_possible_moves(START, 1)
    ok = legal and elapsed < 10.0
    return TestOutput(name, 1 if ok else 0, 1,
                      output=f"move={move} legal={legal} t={elapsed:.2f}s")


chess_tests = [
    (test_compute_utility, None, "test_compute_utility", "Utility"),
    (test_minimax_min_w, None, "test_minimax_min_white", "Minimax"),
    (test_minimax_max_w, None, "test_minimax_max_white", "Minimax"),
    (test_minimax_min_b, None, "test_minimax_min_black", "Minimax"),
    (test_minimax_max_b, None, "test_minimax_max_black", "Minimax"),
    (test_select_minimax, None, "test_select_minimax", "Minimax"),
    (test_alphabeta_min_w, None, "test_alphabeta_min_white", "AlphaBeta"),
    (test_alphabeta_max_w, None, "test_alphabeta_max_white", "AlphaBeta"),
    (test_alphabeta_min_b, None, "test_alphabeta_min_black", "AlphaBeta"),
    (test_alphabeta_max_b, None, "test_alphabeta_max_black", "AlphaBeta"),
    (test_select_alphabeta, None, "test_select_alphabeta", "AlphaBeta"),
    (test_caching, None, "test_caching", "Caching"),
    (test_ordering, None, "test_ordering", "Ordering"),
    (test_heuristic_smoke, None, "test_heuristic_smoke", "Heuristic", 1),
    (test_terminal_state, None, "test_terminal_state", "Robustness", 1),
    (test_depth_sensitivity, None, "test_depth_sensitivity", "Robustness", 1),
    (test_starting_position, None, "test_starting_position", "Robustness", 1),
]
