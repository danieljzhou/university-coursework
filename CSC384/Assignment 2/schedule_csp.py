"""
NFL Schedule CSP Models

Students implement two CSP models for scheduling NFL games:
  - schedule_csp_model_1: binary constraints only
  - schedule_csp_model_2: binary + ternary bye-capacity constraints

An example of how models can be used:

    csp, game_vars, bye_vars = schedule_csp_model_1(PROBLEMS[0])
    solver = BacktrackingSearch(csp)
    solver.search(prop_FC)

Upon completion, game_vars[(t1, t2, 1)].get_assigned_value() returns
the week that game is scheduled.
"""

#   You may only add standard python imports.
#   You may not remove any imports.
#   You may not import or otherwise source any of your own files.

from typing import Any
from itertools import combinations
from src import Variable, Constraint, CSP, BacktrackingSearch
from schedule_problems import PROBLEMS, make_game_key, generate_games


def schedule_csp_model_1(schedule: dict) -> tuple['CSP', dict, dict]:
    """
    Build a CSP model for NFL scheduling using only binary constraints.

    Constraints:
      1. NO DOUBLE PLAY: For each team, all their games must be in different
         weeks. Binary not-equal between every pair of a team's games.
      2. REMATCH GAP: Divisional rematches must be at least 2 weeks apart.
         Binary constraint: |game1_week - game2_week| >= 2.
      3. BYE WEEK: Each team has one bye week (no game).
         Bye variable per team, domain = {3, ..., weeks-2}.
         Binary not-equal between bye and each of that team's game weeks.
      4. FIXED GAMES: Certain games are pre-assigned to specific weeks.
         Domain restricted to {assigned_week}.
      5. ORDERING: Certain games must happen before others.
         Binary constraint: game1_week < game2_week.

    :param schedule: A problem dict from PROBLEMS.
    :return: (CSP, game_vars, bye_vars) where
             game_vars maps (team1, team2, game_num) -> Variable
             bye_vars maps team_name -> Variable
    """
    # Initialize CSP with just game and bye week variables
    csp, game_vars, bye_vars = _no_constraint_csp(schedule)
    ordered_games = schedule.get('ordering', [])
    all_games = list(game_vars.keys())

    # Constraints
    for game1 in all_games:
        var1 = game_vars[game1]
        for game2 in game_vars:
            if game2 >= game1:
                continue
            var2 = game_vars[game2]
            # No double play constraint
            if _compare_games(game1, game2) == 1:
                csp.add_constraint(_vars_neq_binary_constraint(var1, var2))
            elif _compare_games(game1, game2) == 2:
                # Rematch gap constraint
                csp.add_constraint(_vars_difference_constraint(var1, var2))

    # Bye week constraint
    for team in bye_vars:
        for game in game_vars:
            if team in game:
                csp.add_constraint(
                    _vars_neq_binary_constraint(bye_vars[team], game_vars[game]))

    # Ordering constraint
    for ordered_game in ordered_games:
        game1 = _get_first_game(ordered_game[0], ordered_game[1], all_games)
        game2 = _get_first_game(ordered_game[3], ordered_game[4], all_games)

        var1 = game_vars[game1]
        var2 = game_vars[game2]

        csp.add_constraint(_vars_less_than_constraint(var1, var2))

    return csp, game_vars, bye_vars


def schedule_csp_model_2(schedule: dict) -> tuple['CSP', dict, dict]:
    """
    Build a CSP model with all Model 1 constraints PLUS bye capacity.

    Model 2 adds:
      6. BYE CAPACITY: At most 2 teams can have their bye in the same week.
         For every triple of teams, not all 3 can have the same bye week.
         Satisfying tuples = all (b1,b2,b3) where NOT (b1 == b2 == b3).

    :param schedule: A problem dict from PROBLEMS.
    :return: (CSP, game_vars, bye_vars) — same format as Model 1.
    """
    csp, game_vars, bye_vars = schedule_csp_model_1(schedule)

    for team1, team2, team3 in combinations(bye_vars.values(), 3):
        csp.add_constraint(_vars_neq_ternary_constraint(team1, team2, team3))

    return csp, game_vars, bye_vars


def _no_constraint_csp(schedule: dict) -> tuple['CSP', dict, dict]:
    """
    Build a CSP model for NFL scheduling that does not consider constraints,
    only initializing the variables for each game and each bye week. It does
    restrict the domain for games which are fixed.

    :param schedule: A problem dict from PROBLEMS.
    :return: (CSP, game_vars, bye_vars) where
             game_vars maps (team1, team2, game_num) -> Variable
             bye_vars maps team_name -> Variable
    """
    csp = CSP(schedule['name'], [])
    game_vars = dict()
    bye_vars = dict()
    weeks = schedule['weeks']
    fixed_games = schedule['fixed']
    for game in generate_games(schedule['divisions']):
        fixed = False
        fixed_week = 0
        for fixed_game in fixed_games:
            if set(fixed_game[:2]) == set(game[:2]) and game[2] == 1:
                fixed = True
                fixed_week = fixed_game[2]
                break
        if fixed:
            var = Variable(str(game), [fixed_week])
        else:
            var = Variable(str(game), (list(range(1, weeks + 1))))
        csp.add_var(var)
        game_vars[game] = var

    for team in schedule['teams']:
        var = Variable(team, list(range(3, weeks - 1)))
        csp.add_var(var)
        bye_vars[team] = var

    return csp, game_vars, bye_vars


def _compare_games(game1: tuple[str, str, int],
                   game2: tuple[str, str, int]) -> int:
    """
    Return 0 if game1 and game2 are the same game or two games that do not
    share a team. Return 1 if they share exactly one team. Return 2
    if they share two teams but have different game numbers.

    :param game1: A tuple (team1, team2, game_num) representing a game
    :param game2: A tuple (team1, team2, game_num) representing a game
    :return: 0 if the games are the same or do not share a team, 1 if they
    share one team, and 2 if they share both teams but are different games.
    """
    same_teams = 0
    if game1[0] == game2[0] or game1[0] == game2[1]:
        same_teams += 1
    if game1[1] == game2[0] or game1[1] == game2[1]:
        same_teams += 1

    if same_teams == 0:
        return 0
    elif game1[2] == game2[2]:
        if same_teams == 2:
            return 0
        else:
            return 1
    else:
        if same_teams == 1:
            return 1
        elif same_teams == 2:
            return 2


def _vars_neq_binary_constraint(var1: Variable, var2: Variable) -> Constraint:
    """
    Return a constraint that satisfies the var1 and var2 variables
    never being equal.

    :param var1, var2: Variables
    :return: a Constraint object encoding that var1 != var2
    """
    constraint = Constraint('Not Equal Binary', [var1, var2])
    sat_tuples = []
    for a in var1.cur_domain():
        for b in var2.cur_domain():
            if a != b:
                sat_tuples.append((a, b))

    constraint.add_satisfying_tuples(sat_tuples)

    return constraint


def _vars_neq_ternary_constraint(var1: Variable, var2: Variable, var3: Variable) -> Constraint:
    """
    Return a constraint that satisfies the var1, var2, and var3 variables
    never being equal.

    :param var1, var2, var3: Variables
    :return: a Constraint object encoding that var1 != var2, var2 != var3
    and var1 != var3
    """
    constraint = Constraint('Not Equal Ternary', [var1, var2, var3])
    sat_tuples = []
    for a in var1.cur_domain():
        for b in var2.cur_domain():
            for c in var3.cur_domain():
                if not (a == b == c):
                    sat_tuples.append((a, b, c))

    constraint.add_satisfying_tuples(sat_tuples)

    return constraint


def _vars_difference_constraint(var1: Variable, var2: Variable,
                                difference: int = 2) -> Constraint:
    """
    Return a constraint that satisfies the var1 and var2 variables being
    at least difference apart. Assume var1 and var2 have domains of integers.

    :param var1, var2: Variables
    :param difference: the minimum distance between var1 and var2, with
    default value 2
    :return: a Constraint object encoding that |var1 - var2| >= difference
    """
    constraint = Constraint('Not Equal', [var1, var2])
    sat_tuples = []
    for a in var1.cur_domain():
        for b in var2.cur_domain():
            if abs(a - b) >= difference:
                sat_tuples.append((a, b))

    constraint.add_satisfying_tuples(sat_tuples)

    return constraint


def _vars_less_than_constraint(var1: Variable, var2: Variable) -> Constraint:
    """
    Return a constraint that satisfies var1 being less than var2

    :param var1, var2: Variables
    :return: a Constraint object encoding that var1 < var2
    """
    constraint = Constraint('Less Than', [var1, var2])
    sat_tuples = []
    for a in var1.cur_domain():
        for b in var2.cur_domain():
            if a < b:
                sat_tuples.append((a, b))

    constraint.add_satisfying_tuples(sat_tuples)

    return constraint


def _get_first_game(team1: str, team2: str,
                    games: list[tuple[str, str, int]]) -> tuple[str, str, int]:
    """
    Return the first game between team1 and team2

    :param team1, team2: strings of the team names
    :return: A tuple representing the first game between the two teams.
    """

    team_set = {team1, team2}

    for game in games:
        if game[2] == 1 and team_set == set(game[:2]):
            return game
