"""Structured tests for CSC384 Assignment 4 — Medical Alarm / Variable Elimination."""
from test_utils import TestOutput
from bnetbase import Variable, Factor, BN, multiply_factors, restrict_factor, sum_out_variable, normalize, VE


def _build_sampleq4():
    E = Variable('E', ['e', '-e'])
    B = Variable('B', ['b', '-b'])
    S = Variable('S', ['s', '-s'])
    G = Variable('G', ['g', '-g'])
    W = Variable('W', ['w', '-w'])
    FE = Factor('P(E)', [E])
    FB = Factor('P(B)', [B])
    FS = Factor('P(S|E,B)', [S, E, B])
    FG = Factor('P(G|S)', [G, S])
    FW = Factor('P(W|S)', [W, S])
    FE.add_values([['e', 0.1], ['-e', 0.9]])
    FB.add_values([['b', 0.1], ['-b', 0.9]])
    FS.add_values([['s', 'e', 'b', .9], ['s', 'e', '-b', .2], ['s', '-e', 'b', .8], ['s', '-e', '-b', 0],
                   ['-s', 'e', 'b', .1], ['-s', 'e', '-b', .8], ['-s', '-e', 'b', .2], ['-s', '-e', '-b', 1]])
    FG.add_values([['g', 's', 0.5], ['g', '-s', 0], ['-g', 's', 0.5], ['-g', '-s', 1]])
    FW.add_values([['w', 's', 0.8], ['w', '-s', .2], ['-w', 's', 0.2], ['-w', '-s', 0.8]])
    return BN('SampleQ4', [E, B, S, G, W], [FE, FB, FS, FG, FW]), E, B, S, G, W, FE, FB, FS, FG, FW


def _close(a, b, eps=1e-4):
    return abs(a - b) < eps


# ---------- VE tests ----------
def test_ve_s_given_g(_a, name):
    bn, E, B, S, G, W, *_ = _build_sampleq4()
    G.set_evidence('g')
    probs = VE(bn, S, [G])
    ok = _close(probs[0], 1) and _close(probs[1], 0)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(s|g)={probs[0]} P(-s|g)={probs[1]}")


def test_ve_w_given_b(_a, name):
    bn, E, B, S, G, W, *_ = _build_sampleq4()
    B.set_evidence('b'); E.set_evidence('-e')
    probs = VE(bn, W, [B, E])
    ok = _close(probs[0], 0.68) and _close(probs[1], 0.32)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(w|b,-e)={probs[0]}")


def test_ve_g_given_s(_a, name):
    bn, E, B, S, G, W, *_ = _build_sampleq4()
    S.set_evidence('s'); p1 = VE(bn, G, [S])
    S.set_evidence('-s'); p2 = VE(bn, G, [S])
    ok = _close(p1[0], 0.5) and _close(p1[1], 0.5) and _close(p2[0], 0.0) and _close(p2[1], 1.0)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(g|s)={p1[0]} P(g|-s)={p2[0]}")


def test_ve_g_given_s_w(_a, name):
    bn, E, B, S, G, W, *_ = _build_sampleq4()
    S.set_evidence('s'); W.set_evidence('w'); p1 = VE(bn, G, [S, W])
    S.set_evidence('s'); W.set_evidence('-w'); p2 = VE(bn, G, [S, W])
    ok = _close(p1[0], 0.5) and _close(p2[0], 0.5)
    return TestOutput(name, 1 if ok else 0, 1)


def test_ve_g_given_nots_w(_a, name):
    bn, E, B, S, G, W, *_ = _build_sampleq4()
    S.set_evidence('-s'); W.set_evidence('w'); p1 = VE(bn, G, [S, W])
    S.set_evidence('-s'); W.set_evidence('-w'); p2 = VE(bn, G, [S, W])
    ok = _close(p1[0], 0.0) and _close(p2[0], 0.0)
    return TestOutput(name, 1 if ok else 0, 1)


def test_ve_g_given_w(_a, name):
    bn, E, B, S, G, W, *_ = _build_sampleq4()
    W.set_evidence('w'); p1 = VE(bn, G, [W])
    W.set_evidence('-w'); p2 = VE(bn, G, [W])
    ok = _close(p1[0], 0.152659984) and _close(p2[0], 0.013367539)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(g|w)={p1[0]} P(g|-w)={p2[0]}")


def test_ve_g_prior(_a, name):
    bn, *_ = _build_sampleq4()
    G = bn.variables()[3]
    probs = VE(bn, G, [])
    ok = _close(probs[0], 0.0495) and _close(probs[1], 0.9505)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(g)={probs[0]}")


def test_ve_e_prior(_a, name):
    bn, E, *_ = _build_sampleq4()
    probs = VE(bn, E, [])
    ok = _close(probs[0], 0.1) and _close(probs[1], 0.9)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(e)={probs[0]}")


# ---------- Multiply ----------
def test_multiply_single(_a, name):
    _, E, B, S, G, W, FE, *_ = _build_sampleq4()
    f = multiply_factors([FE])
    ok = _close(f.get_value(['e']), 0.1) and _close(f.get_value(['-e']), 0.9)
    return TestOutput(name, 1 if ok else 0, 1)


def test_multiply_two(_a, name):
    _, E, B, S, G, W, FE, FB, *_ = _build_sampleq4()
    f = multiply_factors([FB, FE])
    # P(e,b) = P(e)*P(b) = 0.1*0.1 = 0.01 ; P(-e,-b) = 0.9*0.9 = 0.81
    try:
        veb = f.get_value(['e', 'b'])
        vneb = f.get_value(['-e', '-b'])
    except Exception:
        veb = f.get_value(['b', 'e'])
        vneb = f.get_value(['-b', '-e'])
    ok = _close(veb, 0.01) and _close(vneb, 0.81)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(e,b)={veb}")


def test_multiply_three(_a, name):
    _, E, B, S, G, W, FE, FB, FS, *_ = _build_sampleq4()
    f = multiply_factors([FS, FE, FB])
    # Expected: P(s,e,b) = P(s|e,b)*P(e)*P(b) = 0.9*0.1*0.1 = 0.009
    # Look up values via the factor's own scope order to be order-agnostic
    scope = f.get_scope()
    assigns = {'S': 's', 'E': 'e', 'B': 'b'}
    vals = [assigns[v.name] for v in scope]
    v_seb = f.get_value(vals)
    ok = _close(v_seb, 0.009)
    return TestOutput(name, 1 if ok else 0, 1, output=f"P(s,e,b)={v_seb}")


# ---------- Restrict ----------
def test_restrict_one_var(_a, name):
    _, E, B, S, G, W, FE, *_ = _build_sampleq4()
    f = restrict_factor(FE, E, 'e')
    ok = _close(f.get_value_at_current_assignments(), 0.1)
    return TestOutput(name, 1 if ok else 0, 1)


def test_restrict_conditional(_a, name):
    _, E, B, S, G, W, FE, FB, FS, FG, FW = _build_sampleq4()
    f = restrict_factor(FG, S, 's')
    ok = _close(f.get_value_at_current_assignments(), 0.5)
    return TestOutput(name, 1 if ok else 0, 1)


def test_restrict_chained(_a, name):
    _, E, B, S, G, W, FE, FB, FS, *_ = _build_sampleq4()
    f = restrict_factor(FS, S, '-s')
    f = restrict_factor(f, E, '-e')
    f = restrict_factor(f, B, 'b')
    ok = _close(f.get_value_at_current_assignments(), 0.2)
    return TestOutput(name, 1 if ok else 0, 1)


# ---------- Sum-out ----------
def test_sumout_simple(_a, name):
    _, E, B, S, G, W, FE, FB, FS, FG, FW = _build_sampleq4()
    f = sum_out_variable(FE, E)
    # Scope is empty; calling get_value_at_current_assignments without setting anything
    # works since there's nothing in the scope.
    try:
        val = f.get_value_at_current_assignments()
    except Exception:
        val = f.get_value([])
    ok = _close(val, 1.0)
    return TestOutput(name, 1 if ok else 0, 1, output=f"sum_e P(E)={val}")


def test_sumout_conditional(_a, name):
    _, E, B, S, G, W, FE, FB, FS, *_ = _build_sampleq4()
    f = sum_out_variable(FS, E)
    # f's scope is {S,B}. Test sum_E P(S=s|E,B=b) = 0.9 + 0.8 = 1.7
    scope = f.get_scope()
    assigns = {'S': 's', 'B': 'b'}
    vals = [assigns[v.name] for v in scope]
    val_sb = f.get_value(vals)
    ok = _close(val_sb, 1.7)
    return TestOutput(name, 1 if ok else 0, 1, output=f"sum_E P(S=s|E,B=b) = {val_sb}")


alarm_tests = [
    (test_multiply_single, None, "test_multiply_single", "Multiply"),
    (test_multiply_two, None, "test_multiply_two", "Multiply"),
    (test_multiply_three, None, "test_multiply_three", "Multiply"),
    (test_restrict_one_var, None, "test_restrict_one_var", "Restrict"),
    (test_restrict_conditional, None, "test_restrict_conditional", "Restrict"),
    (test_restrict_chained, None, "test_restrict_chained", "Restrict"),
    (test_sumout_simple, None, "test_sumout_simple", "SumOut"),
    (test_sumout_conditional, None, "test_sumout_conditional", "SumOut"),
    (test_ve_s_given_g, None, "test_ve_s_given_g", "VE"),
    (test_ve_w_given_b, None, "test_ve_w_given_b", "VE"),
    (test_ve_g_given_s, None, "test_ve_g_given_s", "VE"),
    (test_ve_g_given_s_w, None, "test_ve_g_given_s_w", "VE"),
    (test_ve_g_given_nots_w, None, "test_ve_g_given_nots_w", "VE"),
    (test_ve_g_given_w, None, "test_ve_g_given_w", "VE"),
    (test_ve_g_prior, None, "test_ve_g_prior", "VE"),
    (test_ve_e_prior, None, "test_ve_e_prior", "VE"),
]
