from typing import List, Tuple, FrozenSet, Optional

from .state import StateSpace
from .warehouse_direction import UP, DOWN, LEFT, RIGHT


class WarehouseState(StateSpace):
    """
    A class that represents a state in the warehouse robot navigation problem.

    Robots navigate a grid floor, pick up inventory pods, carry them
    to packing stations, and drop them off. Each robot can carry at
    most one pod at a time.
    """

    def __init__(
        self,
        action: Optional[str],
        gval: float,
        parent: Optional['WarehouseState'],
        width: int,
        height: int,
        robots: Tuple[Tuple[int, int], ...],
        pods: FrozenSet[Tuple[int, int]],
        stations: FrozenSet[Tuple[int, int]],
        obstacles: FrozenSet[Tuple[int, int]],
        carrying: Tuple[bool, ...] = None
    ):
        """
        :param width: The warehouse floor's X dimension (excluding walls).
        :param height: The warehouse floor's Y dimension (excluding walls).
        :param robots: The locations of the robots, each denoted by index.
        :param pods: The locations of inventory pods on the floor
                     (carried pods are NOT in this set).
        :param stations: The locations of the packing stations.
        :param obstacles: The locations of impassable obstacles.
        :param carrying: A tuple of booleans, one per robot.
                         True if that robot is carrying a pod.
        """
        StateSpace.__init__(self, action, gval, parent)
        self.width = width
        self.height = height
        self.robots = robots
        self.pods = pods
        self.stations = stations
        self.obstacles = obstacles
        self.carrying = carrying if carrying is not None else (tuple(False for _ in robots) if robots else ())

    def successors(self) -> List['WarehouseState']:
        """
        Generates all successor states from this state.

        Actions per robot:
          - If NOT carrying:
              MOVE: move to adjacent empty cell (cost 1)
              PICKUP: move onto adjacent pod cell, pick it up (cost 1)
          - If carrying:
              CARRY-MOVE: move to adjacent empty cell with pod (cost 1)
              DROP: drop pod at current position if on a station (cost 0)
        """
        successors = []
        for robot_idx, robot_pos in enumerate(self.robots):
            other_robots = set(self.robots) - {robot_pos}

            if self.carrying[robot_idx]:
                # --- Robot is carrying a pod ---

                # DROP: if on a station, drop the pod (cost 0)
                if robot_pos in self.stations:
                    new_pods = self.pods | frozenset({robot_pos})
                    new_carrying = list(self.carrying)
                    new_carrying[robot_idx] = False
                    successors.append(WarehouseState(
                        action=f"Robot {robot_idx} drop",
                        gval=self.gval,
                        parent=self,
                        width=self.width, height=self.height,
                        robots=self.robots,
                        pods=new_pods,
                        stations=self.stations,
                        obstacles=self.obstacles,
                        carrying=tuple(new_carrying)
                    ))

                # CARRY-MOVE: move to adjacent empty cell (cost 1)
                for direction in (UP, RIGHT, DOWN, LEFT):
                    new_pos = direction.move(robot_pos)
                    if not self._in_bounds(new_pos):
                        continue
                    if new_pos in self.obstacles or new_pos in other_robots or new_pos in self.pods:
                        continue
                    new_robots = list(self.robots)
                    new_robots[robot_idx] = new_pos
                    successors.append(WarehouseState(
                        action=f"Robot {robot_idx} carry {direction}",
                        gval=self.gval + 1,
                        parent=self,
                        width=self.width, height=self.height,
                        robots=tuple(new_robots),
                        pods=self.pods,
                        stations=self.stations,
                        obstacles=self.obstacles,
                        carrying=self.carrying
                    ))
            else:
                # --- Robot is NOT carrying ---
                for direction in (UP, RIGHT, DOWN, LEFT):
                    new_pos = direction.move(robot_pos)
                    if not self._in_bounds(new_pos):
                        continue
                    if new_pos in self.obstacles or new_pos in other_robots:
                        continue

                    if new_pos in self.pods:
                        # PICKUP: move onto pod and pick it up (cost 1)
                        new_robots = list(self.robots)
                        new_robots[robot_idx] = new_pos
                        new_pods = self.pods - frozenset({new_pos})
                        new_carrying = list(self.carrying)
                        new_carrying[robot_idx] = True
                        successors.append(WarehouseState(
                            action=f"Robot {robot_idx} pickup {direction}",
                            gval=self.gval + 1,
                            parent=self,
                            width=self.width, height=self.height,
                            robots=tuple(new_robots),
                            pods=new_pods,
                            stations=self.stations,
                            obstacles=self.obstacles,
                            carrying=tuple(new_carrying)
                        ))
                    else:
                        # MOVE: move to empty cell (cost 1)
                        new_robots = list(self.robots)
                        new_robots[robot_idx] = new_pos
                        successors.append(WarehouseState(
                            action=f"Robot {robot_idx} {direction}",
                            gval=self.gval + 1,
                            parent=self,
                            width=self.width, height=self.height,
                            robots=tuple(new_robots),
                            pods=self.pods,
                            stations=self.stations,
                            obstacles=self.obstacles,
                            carrying=self.carrying
                        ))
        return successors

    def hashable_state(self) -> int:
        return hash((self.robots, self.pods, self.carrying))

    def state_string(self) -> str:
        grid = []
        for y in range(self.height):
            grid.append([' '] * self.width)

        for station in self.stations:
            grid[station[1]][station[0]] = '.'
        for obstacle in self.obstacles:
            grid[obstacle[1]][obstacle[0]] = '#'
        for i, robot in enumerate(self.robots):
            if self.carrying[i]:
                grid[robot[1]][robot[0]] = chr(ord('0') + i)
            elif robot in self.stations:
                grid[robot[1]][robot[0]] = chr(ord('A') + i)
            else:
                grid[robot[1]][robot[0]] = chr(ord('a') + i)
        for pod in self.pods:
            if pod in self.stations:
                grid[pod[1]][pod[0]] = '*'
            else:
                grid[pod[1]][pod[0]] = '$'

        border = '#' * (self.width + 2)
        rows = [border]
        for row in grid:
            rows.append('#' + ''.join(row) + '#')
        rows.append(border)
        return '\n'.join(rows) + '\n'

    def print_state(self) -> None:
        print("ACTION was " + self.action)
        print(self.state_string())

    def _in_bounds(self, loc: Tuple[int, int]) -> bool:
        return 0 <= loc[0] < self.width and 0 <= loc[1] < self.height


def warehouse_goal_state(state: 'WarehouseState') -> bool:
    """Returns True if all pods are at stations and no robot is carrying."""
    for pod in state.pods:
        if pod not in state.stations:
            return False
    for c in state.carrying:
        if c:
            return False
    return True
