import itertools
from src import CSP, Variable, Constraint, BacktrackingSearch
from test_utils import TestOutput

try:
    import propagators as student_propagators
except ImportError:
    student_propagators = None

try:
    import schedule_csp as student_models
except ImportError:
    student_models = None

from schedule_problems import PROBLEMS, make_game_key, generate_games

TIMEOUT = 60


# ============================================================================
# Helper: N-Queens CSP (same as Bahar's tests)
# ============================================================================

def nQueens(n):
    dom = list(range(1, n + 1))
    vars = [Variable(f'Q{i}', list(dom)) for i in dom]
    cons = []
    for qi in range(n):
        for qj in range(qi + 1, n):
            c = Constraint(f"C(Q{qi+1},Q{qj+1})", [vars[qi], vars[qj]])
            sat = [(a, b) for a in dom for b in dom
                   if a != b and abs(a - b) != abs(qi - qj)]
            c.add_satisfying_tuples(sat)
            cons.append(c)
    csp = CSP(f"{n}-Queens", vars)
    for c in cons:
        csp.add_constraint(c)
    return csp


# ============================================================================
# Helper: Validate a solved schedule
# ============================================================================

def validate_schedule(game_vars, bye_vars, schedule):
    teams = schedule["teams"]
    divisions = schedule["divisions"]
    weeks = schedule["weeks"]
    fixed = schedule.get("fixed", [])
    ordering = schedule.get("ordering", [])

    for gk, var in game_vars.items():
        if var.get_assigned_value() is None:
            return False, f"Game {gk} not assigned"
    for t, var in bye_vars.items():
        if var.get_assigned_value() is None:
            return False, f"Bye for {t} not assigned"

    for team in teams:
        weeks_used = []
        for gk, var in game_vars.items():
            if team in (gk[0], gk[1]):
                weeks_used.append(var.get_assigned_value())
        if len(weeks_used) != len(set(weeks_used)):
            return False, f"Team {team} plays twice in same week"

    for team in teams:
        bye_week = bye_vars[team].get_assigned_value()
        for gk, var in game_vars.items():
            if team in (gk[0], gk[1]) and var.get_assigned_value() == bye_week:
                return False, f"Team {team} has game during bye week {bye_week}"

    for div in divisions:
        for t1, t2 in itertools.combinations(div, 2):
            gk = make_game_key(t1, t2)
            gk1, gk2 = (gk[0], gk[1], 1), (gk[0], gk[1], 2)
            if gk1 in game_vars and gk2 in game_vars:
                w1 = game_vars[gk1].get_assigned_value()
                w2 = game_vars[gk2].get_assigned_value()
                if abs(w1 - w2) < 2:
                    return False, f"Rematch {gk} gap {abs(w1 - w2)} < 2"

    for t1, t2, w in fixed:
        gk = (make_game_key(t1, t2)[0], make_game_key(t1, t2)[1], 1)
        if game_vars[gk].get_assigned_value() != w:
            return False, f"Fixed {gk} should be week {w}"

    for t1a, t1b, op, t2a, t2b in ordering:
        gk1 = (make_game_key(t1a, t1b)[0], make_game_key(t1a, t1b)[1], 1)
        gk2 = (make_game_key(t2a, t2b)[0], make_game_key(t2a, t2b)[1], 1)
        w1 = game_vars[gk1].get_assigned_value()
        w2 = game_vars[gk2].get_assigned_value()
        if op == "<" and w1 >= w2:
            return False, f"Ordering {gk1} < {gk2} violated"

    return True, "Valid"


# ============================================================================
# FC Tests
# ============================================================================

def test_simple_fc(stu_propagators, test_name):
    try:
        queens = nQueens(8)
        curr_vars = queens.get_all_vars()
        curr_vars[0].assign(1)
        stu_propagators.prop_FC(queens, newVar=curr_vars[0])
        answer = [[1], [3,4,5,6,7,8], [2,4,5,6,7,8], [2,3,5,6,7,8],
                  [2,3,4,6,7,8], [2,3,4,5,7,8], [2,3,4,5,6,8], [2,3,4,5,6,7]]
        var_domain = [x.cur_domain() for x in curr_vars]
        if var_domain != answer:
            return TestOutput(test_name, 0, 1,
                              errors="Variable domains don't match expected results")
        return TestOutput(test_name, 1, 1)
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


def three_queen_fc(stu_propagators, test_name):
    try:
        queens = nQueens(8)
        curr_vars = queens.get_all_vars()
        curr_vars[0].assign(4)
        curr_vars[2].assign(1)
        curr_vars[7].assign(5)
        stu_propagators.prop_FC(queens)
        answer = [[4], [6,7,8], [1], [3,6,8], [6,7], [2,6,8], [2,3,7,8], [5]]
        var_vals = [x.cur_domain() for x in curr_vars]
        if var_vals != answer:
            return TestOutput(test_name, 0, 1,
                              errors="Variable domains don't match expected results")
        return TestOutput(test_name, 1, 1)
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


# ============================================================================
# GAC Tests
# ============================================================================

def test_simple_gac(stu_propagators, test_name):
    try:
        queens = nQueens(8)
        curr_vars = queens.get_all_vars()
        curr_vars[0].assign(1)
        stu_propagators.prop_GAC(queens, newVar=curr_vars[0])
        answer = [[1], [3,4,5,6,7,8], [2,4,5,6,7,8], [2,3,5,6,7,8],
                  [2,3,4,6,7,8], [2,3,4,5,7,8], [2,3,4,5,6,8], [2,3,4,5,6,7]]
        var_domain = [x.cur_domain() for x in curr_vars]
        if var_domain != answer:
            return TestOutput(test_name, 0, 1,
                              errors="Variable domains don't match expected results")
        return TestOutput(test_name, 1, 1)
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


def three_queen_gac(stu_propagators, test_name):
    try:
        queens = nQueens(8)
        curr_vars = queens.get_all_vars()
        curr_vars[0].assign(4)
        curr_vars[2].assign(1)
        curr_vars[7].assign(5)
        stu_propagators.prop_GAC(queens)
        answer = [[4], [6,7,8], [1], [3,8], [6,7], [2,8], [2,3,7,8], [5]]
        var_vals = [x.cur_domain() for x in curr_vars]
        if var_vals != answer:
            return TestOutput(test_name, 0, 1,
                              errors="Variable domains don't match expected results")
        return TestOutput(test_name, 1, 1)
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


# ============================================================================
# MRV Tests
# ============================================================================

def test_ord_mrv(stu_propagators, test_name):
    sub_tests = []

    # Test 1: smallest domain
    vars = [Variable(chr(65+i), list(range(s))) for i, s in enumerate([5,4,2,3,1])]
    csp = CSP("mrv_test", vars)
    result = stu_propagators.ord_mrv(csp)
    if result and result.name == "E":
        sub_tests.append(TestOutput("smallest_domain", 1, 1))
    else:
        sub_tests.append(TestOutput("smallest_domain", 0, 1,
                                    errors=f"Expected E, got {result.name if result else None}"))

    # Test 2: skips assigned
    vars2 = [Variable(chr(65+i), list(range(s))) for i, s in enumerate([1,3,2,4,5])]
    vars2[0].assign(0)
    csp2 = CSP("mrv_test2", vars2)
    result2 = stu_propagators.ord_mrv(csp2)
    if result2 and result2.name == "C":
        sub_tests.append(TestOutput("skips_assigned", 1, 1))
    else:
        sub_tests.append(TestOutput("skips_assigned", 0, 1,
                                    errors=f"Expected C, got {result2.name if result2 else None}"))

    score = sum(t.score for t in sub_tests)
    return TestOutput(test_name, score, 2, sub_tests=sub_tests)


# ============================================================================
# Schedule Model Tests
# ============================================================================

def test_model1_solvable(stu_models, test_name):
    try:
        csp, gv, bv = stu_models.schedule_csp_model_1(PROBLEMS[0])
        if csp is None:
            return TestOutput(test_name, 0, 1, errors="Returned None")
        prop_FC = student_propagators.prop_FC; ord_mrv = student_propagators.ord_mrv
        solver = BacktrackingSearch(csp)
        solver.search(prop_FC, ord_mrv)
        valid, msg = validate_schedule(gv, bv, PROBLEMS[0])
        if valid:
            return TestOutput(test_name, 1, 1)
        return TestOutput(test_name, 0, 1, errors=msg)
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


def test_model1_unsolvable(stu_models, test_name):
    try:
        csp, gv, bv = stu_models.schedule_csp_model_1(PROBLEMS[2])
        if csp is None:
            return TestOutput(test_name, 0, 1, errors="Returned None")
        prop_FC = student_propagators.prop_FC; ord_mrv = student_propagators.ord_mrv
        solver = BacktrackingSearch(csp)
        solver.search(prop_FC, ord_mrv)
        all_assigned = all(v.get_assigned_value() is not None
                           for v in list(gv.values()) + list(bv.values()))
        if not all_assigned:
            return TestOutput(test_name, 1, 1, output="Correctly found no solution")
        return TestOutput(test_name, 0, 1, errors="Should not have found a solution")
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


def test_model1_ordering(stu_models, test_name):
    try:
        csp, gv, bv = stu_models.schedule_csp_model_1(PROBLEMS[1])
        if csp is None:
            return TestOutput(test_name, 0, 1, errors="Returned None")
        prop_FC = student_propagators.prop_FC; ord_mrv = student_propagators.ord_mrv
        solver = BacktrackingSearch(csp)
        solver.search(prop_FC, ord_mrv)
        valid, msg = validate_schedule(gv, bv, PROBLEMS[1])
        if valid:
            return TestOutput(test_name, 1, 1)
        return TestOutput(test_name, 0, 1, errors=msg)
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


def test_model2_solvable(stu_models, test_name):
    try:
        csp, gv, bv = stu_models.schedule_csp_model_2(PROBLEMS[0])
        if csp is None:
            return TestOutput(test_name, 0, 1, errors="Returned None")
        prop_FC = student_propagators.prop_FC; ord_mrv = student_propagators.ord_mrv
        solver = BacktrackingSearch(csp)
        solver.search(prop_FC, ord_mrv)
        valid, msg = validate_schedule(gv, bv, PROBLEMS[0])
        if not valid:
            return TestOutput(test_name, 0, 1, errors=msg)
        from collections import Counter
        bye_weeks = [bv[t].get_assigned_value() for t in PROBLEMS[0]["teams"]]
        counts = Counter(bye_weeks)
        if max(counts.values()) <= 2:
            return TestOutput(test_name, 1, 1)
        return TestOutput(test_name, 0, 1, errors=f"Bye capacity violated: {counts}")
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


def test_model2_more_constraints(stu_models, test_name):
    try:
        csp1, _, _ = stu_models.schedule_csp_model_1(PROBLEMS[3])
        csp2, _, _ = stu_models.schedule_csp_model_2(PROBLEMS[3])
        if csp1 is None or csp2 is None:
            return TestOutput(test_name, 0, 1, errors="Returned None")
        c1 = len(csp1.get_all_cons())
        c2 = len(csp2.get_all_cons())
        if c2 > c1:
            return TestOutput(test_name, 1, 1, output=f"M1: {c1}, M2: {c2}")
        return TestOutput(test_name, 0, 1,
                          errors=f"M2 ({c2}) should have more constraints than M1 ({c1})")
    except Exception as e:
        return TestOutput(test_name, 0, 1, errors=f"Exception: {e}")


# ============================================================================
# Test Registry
# ============================================================================

schedule_tests = [
    # FC tests
    (test_simple_fc, student_propagators, "test_simple_fc", "FC"),
    (three_queen_fc, student_propagators, "three_queen_fc", "FC"),
    # GAC tests
    (test_simple_gac, student_propagators, "test_simple_gac", "GAC"),
    (three_queen_gac, student_propagators, "three_queen_gac", "GAC"),
    # MRV test
    (test_ord_mrv, student_propagators, "test_ord_mrv", "Ord", 2),
    # Model tests
    (test_model1_solvable, student_models, "test_model1_solvable", "Model 1"),
    (test_model1_unsolvable, student_models, "test_model1_unsolvable", "Model 1"),
    (test_model1_ordering, student_models, "test_model1_ordering", "Model 1"),
    (test_model2_solvable, student_models, "test_model2_solvable", "Model 2"),
    (test_model2_more_constraints, student_models, "test_model2_more_constraints", "Model 2"),
]
