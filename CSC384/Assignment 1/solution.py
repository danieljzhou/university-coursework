#   You may only add standard python imports
#   You may not remove any imports.
#   You may not import or otherwise source any of your own files
from typing import Callable, Union, List, Tuple, FrozenSet, Optional
from collections import deque
import itertools

import os  # For time functions
import math  # For infinity

from src import (
    # For search engine implementations
    SearchEngine, SearchNode, SearchStatistics,
    # For Warehouse-specific implementations
    WarehouseState,
    warehouse_goal_state,
    UP, DOWN, LEFT, RIGHT,
    # You may further import any constants you may need.
    # See `search_constants.py`
)

from src.search_constants import (
    _CUSTOM_STR, _CC_FULL_STR, _CC_DEFAULT_STR, _CC_PATH_STR,
    _CC_NONE_STR, _BEST_FIRST_STR

)

INF = math.inf
EPS = 1e-6
DECAY_RATE = 1.5


# WAREHOUSE HEURISTICS
def heur_alternate(state: 'WarehouseState') -> float:
    """
    Returns a heuristic value with the goal of improving upon
    the flaws inherent to a heuristic that uses Manhattan distance
    and produce a more accurate estimate of the distance from the
    current state to the goal state.

    You must explain your heuristic via inline comments.

    HINTS for carry mechanics:
    - Consider the cost for a robot to reach an uncarried pod, pick it up,
      and carry it to a station.
    - Think about optimal robot-to-pod-to-station assignment
      (which robot should pick up which pod?).
    - A carried pod still needs to reach a station -- use the carrying
      robot's distance to the nearest free station.
    - There are no deadlocks in carry mechanics (unlike push),
      so focus on assignment optimization.

    :param state: A WarehouseState object representing the current
                  state in the warehouse problem.
    :return: An estimate of the distance from the current
             WarehouseState to the goal state.
    """
    if warehouse_goal_state(state):
        return 0

    global all_distances

    # The first time heur_alternate is called, create a dictionary with all
    # possible distances between any two open squares, considering obstacles
    if all_distances["tag"] != (state.width, state.height, state.obstacles):
        all_distances = _compute_all_distances(state)

    stations = state.stations
    pods = list(state.pods)
    robots = state.robots
    free_robots = []
    result = 0

    # Store the distances from each pod to the closest station beforehand
    pod_station_distance = {}
    for pod in pods:
        pod_station_distance[pod] = _closest_distance(pod, stations)

    robot_pod_distance = {}
    for i in range(len(state.carrying)):
        # If a robot is carrying a pod, add the distance to the closest station.
        if state.carrying[i]:
            result += _closest_distance(robots[i], stations)
        # Store cost between each free robot and each pod
        else:
            inner_dict = {}
            for j in range(len(pods)):
                inner_dict[pods[j]] = all_distances[robots[i]][pods[j]]
            robot_pod_distance[robots[i]] = inner_dict
            free_robots.append(robots[i])

    # Calculate the distance for every permutation of pods-robot
    # pairings, taking the one with the least distance.
    n = min(len(free_robots), len(pods))
    best1 = INF
    for perm in itertools.permutations(pods, n):
        unmatched = pods.copy()
        distance = 0
        for i in range(len(perm)):
            pod = perm[i]
            distance += robot_pod_distance[free_robots[i]][pod] + pod_station_distance[pod]
            unmatched.remove(pod)

        # For unmatched pods, bound by 2 * distance to the closest station
        while unmatched:
            curr = unmatched.pop()
            distance += 2 * pod_station_distance[curr]

        best1 = min(best1, distance)


    # For each pod, determine the lower bound on the distance it contributes
    pod_contributions = []
    for pod in pods:
        lower_bound = _pod_lower_bound(pod, free_robots, pod_station_distance,
                                       robot_pod_distance)
        pod_contributions.append(lower_bound)

    # Then the total lower bound is the sum of the n smallest lower bounds
    # for the pods, where n is the number of pods
    best2 = sum(sorted(pod_contributions)[:len(pods)])

    result = result + max(best1, best2) + state.gval * EPS

    return result


def heur_zero(state: 'WarehouseState') -> float:
    """
    This function is used in A* to perform a uniform cost search
    by returning zero.

    :param state: A WarehouseState object representing the current
                  state in the warehouse problem.
    :return: The zero value.
    """
    return 0


def heur_manhattan_distance(state: 'WarehouseState') -> float:
    """
    Returns an admissible heuristic by computing the sum of Manhattan
    distances between each undelivered pod and the nearest packing station.

    For pods on the floor (in state.pods), use the pod's position.
    For pods being carried by a robot (state.carrying[i] is True),
    use the carrying robot's position (state.robots[i]) as the pod's
    current location.

    You may assume there are no obstacles on the grid when calculating distances.
    You must implement this function exactly as specified.

    :param state: A WarehouseState object representing the current
                  state in the warehouse problem.
    :return: An admissible estimate of the distance from the
             current WarehouseState to the goal state.
    """
    result = 0
    # Find Manhattan distance for robots carrying pods
    for i in range(len(state.carrying)):
        if state.carrying[i]:
            result += _min_manhattan_distance(state.robots[i], state.stations)

    # Find Manhattan distance for pods on the ground
    for pod in state.pods:
        result += _min_manhattan_distance(pod, state.stations)

    return result


def fval_function(node: 'SearchNode', weight: float) -> float:
    """
    Returns the f-value of the state contained in node
    based on weight, to be used in Anytime Weighted A* search.

    :param node: A SearchNode object containing a WarehouseState object.
    :param weight: The weight used in Anytime Weighted A* search.
    :return: The f-value of the state contained in node.
    """
    return node.gval + node.hval * weight


# SEARCH ALGORITHMS
def weighted_astar(
        initial_state: 'WarehouseState',
        heur_fn: Callable,
        weight: float,
        timebound: int,
        costbound: Union[Tuple[float, float, float], bool] = None) -> tuple[
    Union['WarehouseState', bool], 'SearchStatistics']:
    """
    Returns a tuple of the goal WarehouseState and a SearchStatistics object
    by implementing weighted A* search as defined in the handout.

    If no goal state is found, returns a tuple of False and a SearchStatistics
    object.

    :param initial_state: The initial WarehouseState of the warehouse problem.
    :param heur_fn: The heuristic function used in weighted A* search.
    :param weight: The weight used in calculating the heuristic.
    :param timebound: The time bound used in weighted A* search, in seconds.
    :param costbound: the cost bound 3-tuple, as described in the assignment.
    :return: A tuple consisting of the goal WarehouseState or False if such
             a state is not found, and a SearchStatistics object.
    """
    wrapped_fval_function = (lambda sn: fval_function(sn, weight))
    search_engine = SearchEngine(_CUSTOM_STR, _CC_FULL_STR)
    search_engine.init_search(initial_state, warehouse_goal_state, heur_fn,
                              wrapped_fval_function)

    return search_engine.search(timebound, costbound)


def iterative_astar(
        initial_state: 'WarehouseState',
        heur_fn: Callable,
        weight: float = 1,
        timebound: int = 5) -> tuple[
    Union['WarehouseState', bool], 'SearchStatistics']:
    """
    Returns a tuple of the goal WarehouseState and a SearchStatistics object
    by implementing iterative weighted A* search as defined in the handout.

    If no goal state is found, returns a tuple of False and a SearchStatistics
    object.

    Refer to test_alternate_fun in autograder.py to see how to initialize
    a search.

    :param initial_state: The initial WarehouseState of the warehouse problem.
    :param heur_fn: The heuristic function used in iterative weighted A* search.
    :param weight: The weight used in calculating the heuristic.
    :param timebound: The time bound used in iterative weighted A* search,
                      in seconds.
    :return: A tuple consisting of the goal WarehouseState or False if such
             a state is not found, and a SearchStatistics object.
    """
    start_time = os.times()[0]
    best_result = weighted_astar(initial_state, heur_fn, weight, timebound)

    timebound = timebound - (os.times()[0] - start_time)
    while timebound > 0:
        # If weight is 1, then we have already checked the best possible case
        if weight == 1:
            break
        # Iterate on half the weight, or weight 1, whichever is larger
        elif weight >= 2:
            weight = weight / DECAY_RATE
        else:
            weight = 1
        # Cost boundary based on the result from the last search
        costbound = (INF, INF, best_result[0].gval)
        current_result = weighted_astar(initial_state, heur_fn, weight,
                                        timebound, costbound)
        if current_result[0]:
            best_result = current_result
        timebound = timebound - (os.times()[0] - start_time)
    return best_result


def iterative_gbfs(
        initial_state: 'WarehouseState',
        heur_fn: Callable,
        timebound: int = 5) -> tuple[
    Union['WarehouseState', bool], 'SearchStatistics']:
    """
    Returns a tuple of the goal WarehouseState and a SearchStatistics object
    by implementing iterative greedy best-first search as defined in the
    handout.

    If no goal state is found, returns a tuple of False and a SearchStatistics
    object.

    :param initial_state: The initial WarehouseState of the warehouse problem.
    :param heur_fn: The heuristic function used in iterative greedy
                    best-first search.
    :param timebound: The time bound used in iterative greedy best-first
                      search, in seconds.
    :return: A tuple consisting of the goal WarehouseState or False if such
             a state is not found, and a SearchStatistics object.
    """
    start_time = os.times()[0]
    best_result = _greedy_bfs(initial_state, heur_fn, timebound)

    timebound = timebound - (os.times()[0] - start_time)
    while timebound > 0:
        # Cost boundary based on the result from the last search
        costbound = (best_result[0].gval, INF, INF)
        current_result = _greedy_bfs(initial_state, heur_fn, timebound,
                                     costbound)
        if current_result[0]:
            best_result = current_result
        timebound = timebound - (os.times()[0] - start_time)

    return best_result


def _min_manhattan_distance(pod: Tuple[int, int],
                            goals: Union[frozenset[Tuple[int, int]],
                            Tuple[Tuple[int, int], ...],
                            List[Tuple[int, int]]]) -> float:
    """
    Return the Manhattan distance between pod and the closest goal.
    minimum starts as an upper bound for the Manhattan distance.

    :param pod: The location of the pod.
    :param goals: The potential destinations that you want the distance to.
    :return: The Manhattan distance to the closest destination.
    """
    minimum = INF
    # Loop through goals to find the closest one
    for goal in goals:
        distance = _manhattan_distance(pod, goal)
        minimum = min(distance, minimum)

    return minimum


distance_dict = {}


def _manhattan_distance(coord1: Tuple[int, int],
                        coord2: Tuple[int, int]) -> float:
    """
    Return the Manhattan distance between the two coordinates given.

    :param coord1: Coordinates of the first object.
    :param coord2: Coordinates of the second object.
    :return: The Manhattan distance between coord1 and coord2
    """
    global distance_dict
    key = (coord1, coord2)
    if key not in distance_dict:
        distance_dict[key] = abs(coord1[0] - coord2[0]) + abs(coord1[1] - coord2[1])
    return distance_dict[key]


def _greedy_bfs(
        initial_state: 'WarehouseState',
        heur_fn: Callable,
        timebound: int = 5,
        costbound: Tuple[float, float, float] = None) -> tuple[
    Union['WarehouseState', bool], 'SearchStatistics']:
    """
    Return the result of a greedy BFS on the given state and costbound.

    :param initial_state: The WarehouseState to search on.
    :param heur_fn: The heuristic function.
    :param timebound: The timebound.
    :param costbound: The costbound.
    :return: Return the greedy BFS result.
    """
    search_engine = SearchEngine(_BEST_FIRST_STR, _CC_FULL_STR)
    search_engine.init_search(initial_state, warehouse_goal_state, heur_fn)
    return search_engine.search(timebound, costbound)


def _find_perm_distance(free_robots: list[Tuple[int, int]], more_pods: bool,
                        perm: Tuple[Tuple[int, int], ...],
                        pod_station_distance: list[float],
                        pod_to_index: dict[Tuple[int, int], int],
                        pods: list[Tuple[int, int]]) -> (set[int], float):
    """
    Return the total heuristic distance for the robots/pods in perm and the
    robots/pods in free_robots/pods, depending on more_pods.

    :param free_robots: List of robots without assigned pods.
    :param more_pods: bool representing whether there are more pods than robots.
    :param perm: The permutation of robots/pods we are checking
    :param pod_station_distance: List of distances from each pod
           to the closest station.
    :param pod_to_index: Dictionary mapping each pod to its index number
    :param pods: List of all pods
    :return: The total heuristic distance for this given permutation.
    """
    distance = 0
    assigned_pods = set()
    for i in range(len(perm)):
        if more_pods:
            idx = pod_to_index[perm[i]]
            assigned_pods.add(idx)
            station_distance = pod_station_distance[idx]
        else:
            station_distance = pod_station_distance[i]
        if station_distance > 0:
            if more_pods:
                distance += _manhattan_distance(perm[i], free_robots[
                    i]) + station_distance
            else:
                distance += _manhattan_distance(perm[i],
                                                pods[i]) + station_distance
    return assigned_pods, distance


def _pod_lower_bound(pod: Tuple[int, int], free_robots: list[Tuple[int, int]],
                     pod_station_distance: dict[Tuple[int, int], float],
                     robot_pod_distance: dict[Tuple[int, int],
                     dict[Tuple[int, int], float]]) -> float:
    """
    Return a lower bound for the distance that pod contributes.

    :param pod: Coordinates of the pod.
    :param free_robots: List of free robots.
    :param pod_station_distance: Dict for distance to the closest station.
    :param robot_pod_distance: Dict for distance to each robot.
    :return:
    """
    # If a station is closer than any robot, then that's the lower bound
    robot_distance = pod_station_distance[pod]
    for robot in free_robots:
        robot_distance = min(robot_distance, robot_pod_distance[robot][pod])
    return pod_station_distance[pod] + robot_distance


all_distances = {"tag": None}


def _compute_all_distances(state: WarehouseState) -> dict:
    """
    Return a nested dictionary containing the real shortest path
    (including obstacles) between any two non-obstacle spots in the warehouse.

    :param state: The initial WarehouseState of the warehouse problem.
    :return: A nested dictionary of the shortest path between any two
             non-obstacle spots in the warehouse.
    """
    # Create a 2d array of all the non-empty nodes
    passable = _passable_nodes(state)
    result = {"tag": (state.width, state.height, state.obstacles)}
    for x1 in range(state.width):
        for y1 in range(state.height):
            if not passable[x1][y1]:
                continue
            result[(x1, y1)] = _closest_distance_bfs(state, (x1, y1), passable)

    return result


def _closest_distance_bfs(state: WarehouseState, coord1: Tuple[int, int],
                          passable: list[list[bool]]) -> dict:
    """
    Perform BFS to return a dictionary of the distances between coord1
    and all passable squares in state.

    :param state: The WarehouseState.
    :param coord1: The starting coordinate.
    :param passable: The matrix representing the non-obstacle squares.
    :return: a dictionary of the distance between coord1 and all
             passable squares in state.
    """
    queue = deque([(coord1, 0)])
    visited = {coord1}
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    result = {coord1: 0}

    # Iterate over the queue until it is empty
    while queue:
        curr = queue.popleft()

        # Check whether you can move to the 4 directions
        for x_move, y_move in moves:
            moved = (curr[0][0] + x_move, curr[0][1] + y_move)
            if 0 <= moved[0] < state.width and 0 <= moved[1] < state.height:
                # Make sure we have not already visited the square
                if passable[moved[0]][moved[1]] and moved not in visited:
                    queue.append((moved, curr[1] + 1))
                    visited.add(moved)
                    result[moved] = curr[1] + 1

    return result


def _passable_nodes(state: WarehouseState) -> list[list[bool]]:
    """
    Given a WarehouseState, return a 2x2 matrix where each coordinate is
    False if it contains an obstacle, and True otherwise.

    :param state: The given WarehouseState.
    :return: 2x2 matrix where each coordinate is False if it contains
             an obstacle, and True otherwise.
    """
    result = []
    for x in range(state.width):
        inner = []
        for y in range(state.height):
            inner.append((x, y) not in state.obstacles)
        result.append(inner)

    return result


def _closest_distance(pod: Tuple[int, int],
                      goals: Union[FrozenSet[Tuple[int, int]],
                      Tuple[Tuple[int, int], ...],]) -> int:
    """
    Return the distance between pod and the closest goal in goals.

    :param pod: The coordinates of the pod.
    :param goals: The set of goals.
    :return: Return the distance between pod and the closest goal.
    """
    minimum = INF
    for goal in goals:
        distance = all_distances[pod][goal]
        if distance < minimum:
            minimum = distance

    return minimum
