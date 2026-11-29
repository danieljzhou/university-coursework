"""
General notes to consider:
    * Propagator functions return a tuple of the shape
            True/False, [(Variable, value), ...]
      where False indicates that the propagator has reached
      a dead-end (in which case `search` will backtrack),
      and True otherwise.

    * Propagator functions should not prune a value that has already
      been pruned.

    * `csp` is a required argument that represents the complete
      constraint satisfaction problem. Propagation functions will use
      this argument to access the variables and constraints that define
      the problem. Please read through the source code:
            `src/`
                `backtracking.py`
                `csp.py`
                `csp_constraint.py`
                `csp_variable.py`

    * `newVar` is an optional argument that represents the
      variable that has been most-recently assigned during search.
      If it is None, then the dedicated propagation algorithm will
      employ the logic described in the corresponding docstring
      to continue searching.
"""
from typing import Any
from collections import deque
from src import CSP, Variable
import math


def prop_BT(csp: 'CSP', newVar: 'Variable' = None) -> tuple[bool, list[tuple['Variable', Any]]]:
    """
    Return a tuple consisting of a boolean that represents whether we can
    continue propagating and the associated list of (Variable, Value) pairs
    that were pruned during propagation.

    If backtracking is called without a newly-instantiated variable,
    do nothing. That is, return (True, []).

    If backtracking is called with a newly-instantiated variable, check
    the satisfiability of every constraint whose scope contains newVar
    and whose variables are fully assigned.

    :param csp: the constraint satisfaction problem
    :param newVar: the most recently assigned variable
    """

    if not newVar:
        return True, []
    for constraint in csp.get_cons_with_var(newVar):
        if constraint.get_n_unassigned_vars() == 0:
            values = []
            variables = constraint.get_scope()
            for variable in variables:
                values.append(variable.get_assigned_value())
            if not constraint.check(values):
                return False, []
    return True, []


def prop_FC(csp: 'CSP', newVar: 'Variable' = None) -> tuple[bool, list[tuple['Variable', Any]]]:
    """
    Return a tuple consisting of a boolean that represents whether we can
    continue propagating and the associated list of (Variable, Value) pairs
    that were pruned during propagation.

    Implement Forward Checking (FC). Check constraints that have exactly
    one uninstantiated variable in their scope, and prune values from that
    variable's domain that have no support.

    If newVar is None, forward check all constraints.
    Otherwise, only check constraints containing newVar.

    :param csp: the constraint satisfaction problem
    :param newVar: the most recently assigned variable
    """
    propagate = True
    pruned_values = []

    for constraint in csp.constraints:
        if constraint.get_n_unassigned_vars() != 1:
            continue
        if newVar is not None and constraint not in csp.get_cons_with_var(newVar):
            continue
        var = constraint.get_unassigned_vars()[0]
        prune = []
        for val in var.cur_domain():
            if var.in_cur_domain(val) and not constraint.has_support(var, val):
                prune.append((var, val))
                var.prune_value(val)
        if var.cur_domain_size() == 0:
            propagate = False
            pruned_values += prune
            return propagate, pruned_values
        pruned_values += prune

    return propagate, pruned_values


def prop_GAC(csp: 'CSP', newVar: 'Variable' = None) -> tuple[bool, list[tuple['Variable', Any]]]:
    """
    Return a tuple consisting of a boolean that represents whether we can
    continue propagating and the associated list of (Variable, Value) pairs
    that were pruned during propagation.

    Implement Generalized Arc Consistency (GAC). Maintain a queue of
    constraints and iteratively prune unsupported values from variable
    domains using has_support. Initialize the queue with all constraints
    if newVar is None, or only those involving newVar otherwise.

    Whenever a value is pruned, related constraints must be reconsidered.
    Return failure if any domain wipeout occurs.

    :param csp: the constraint satisfaction problem
    :param newVar: the most recently assigned variable
    """
    if newVar is None:
        q = deque(csp.constraints)
    else:
        q = deque(csp.get_cons_with_var(newVar))

    propagate = True
    pruned_values = []

    while len(q) != 0:
        curr = q.popleft()
        for var in curr.scope:
            pruned = []
            did_prune = False
            for val in var.cur_domain():
                if not curr.has_support(var, val):
                    pruned.append((var, val))
                    var.prune_value(val)
                    did_prune = True
            if did_prune:
                for constraint in csp.get_cons_with_var(var):
                    if curr != constraint and constraint not in q:
                        q.append(constraint)
            if var.cur_domain_size() == 0:
                propagate = False
                pruned_values += pruned
                return propagate, pruned_values
            pruned_values += pruned

    return propagate, pruned_values


def ord_mrv(csp: 'CSP') -> 'Variable':
    """
    Return the next unassigned variable to be assigned according to the
    Minimum Remaining Values (MRV) heuristic. This function should return
    the variable with the most constrained current domain (i.e., the
    variable with the fewest legal values).

    :param csp: the constraint satisfaction problem
    :return: the variable with the smallest current domain
    """
    best_variable = None
    smallest_domain = math.inf

    for var in csp.variables:
        if var.is_assigned():
            continue
        cur_domain = var.cur_domain_size()
        if 0 < cur_domain < smallest_domain:
            best_variable = var
            smallest_domain = cur_domain

    return best_variable

