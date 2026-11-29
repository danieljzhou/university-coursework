#!/usr/bin/env python3
"""
Warehouse Operations Center — Web GUI Server

A lightweight HTTP server for visualizing search algorithms solving
warehouse robot navigation problems (CSC384 Assignment 1).

Usage:
    python3 warehouse_gui.py [-p PORT]

Options:
    -p PORT, --port=PORT  Server port (default: 8384)
    -h                    Show this help message
"""

import sys
import os
import getopt
import json
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from src import (
    WarehouseState, warehouse_goal_state, WAREHOUSE_PROBLEMS as PROBLEMS,
    SearchEngine, SearchNode, StateSpace,
)

# Import student solution
from solution import (
    heur_manhattan_distance, heur_alternate, heur_zero,
    fval_function, iterative_astar, iterative_gbfs,
)


def serialize_state(state):
    """Convert a WarehouseState to a JSON-serializable dict."""
    return {
        "width": state.width,
        "height": state.height,
        "robots": [list(r) for r in state.robots],
        "pods": [list(p) for p in sorted(state.pods)],
        "stations": [list(s) for s in sorted(state.stations)],
        "obstacles": [list(o) for o in sorted(state.obstacles)],
        "carrying": list(state.carrying),
        "action": state.action,
        "gval": state.gval,
    }


def extract_path(goal_state):
    """Walk parent pointers to build the full solution path."""
    path = []
    s = goal_state
    while s:
        path.append(s)
        s = s.parent
    path.reverse()
    return path


HEURISTICS = {
    "zero": heur_zero,
    "manhattan": heur_manhattan_distance,
    "alternate": heur_alternate,
}


def solve_problem(problem_index, algorithm, heuristic, weight, timebound):
    """
    Run a search algorithm on a warehouse problem.
    Returns (path_as_dicts, stats_dict) or (None, error_string).
    """
    if problem_index < 0 or problem_index >= len(PROBLEMS):
        return None, "Invalid problem index"

    initial = PROBLEMS[problem_index]
    heur_fn = HEURISTICS.get(heuristic, heur_zero)

    start_time = time.time()

    goal = False
    stats_obj = None

    if algorithm == "iterative_astar":
        goal, stats_obj = iterative_astar(
            initial, heur_fn=heur_fn, weight=weight, timebound=timebound
        )
    elif algorithm == "iterative_gbfs":
        goal, stats_obj = iterative_gbfs(
            initial, heur_fn=heur_fn, timebound=timebound
        )
    else:
        strategy_map = {
            "astar": "astar",
            "gbfs": "best_first",
            "ucs": "ucs",
        }
        strategy = strategy_map.get(algorithm, "astar")
        se = SearchEngine(strategy, "full")
        se.init_search(initial, goal_fn=warehouse_goal_state, heur_fn=heur_fn)
        goal, stats_obj = se.search(timebound=timebound)

    elapsed = time.time() - start_time

    nodes_expanded = stats_obj.states_expanded if stats_obj else 0
    states_generated = stats_obj.states_generated if stats_obj else 0

    if not goal:
        return None, {
            "error": "No solution found",
            "nodes_expanded": nodes_expanded,
            "states_generated": states_generated,
            "time": round(elapsed, 4),
        }

    path = extract_path(goal)
    path_data = [serialize_state(s) for s in path]

    stats = {
        "steps": len(path) - 1,
        "cost": goal.gval,
        "nodes_expanded": nodes_expanded,
        "states_generated": states_generated,
        "time": round(elapsed, 4),
    }

    return path_data, stats


class WarehouseHandler(BaseHTTPRequestHandler):
    """Handles HTTP requests for the warehouse GUI."""

    def log_message(self, format, *args):
        sys.stderr.write(f"[warehouse] {args[0]}\n")

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path):
        try:
            with open(path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_error(404, "File not found")

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length))

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self._send_html(os.path.join(SCRIPT_DIR, "warehouse_gui.html"))
        elif self.path == "/api/state":
            self._send_json(serialize_state(PROBLEMS[0]))
        elif self.path == "/api/problems":
            problems = []
            for i, p in enumerate(PROBLEMS):
                problems.append({
                    "index": i,
                    "width": p.width,
                    "height": p.height,
                    "robots": len(p.robots),
                    "pods": len(p.pods),
                    "stations": len(p.stations),
                })
            self._send_json(problems)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/solve":
            body = self._read_body()
            problem_index = body.get("problem", 0)
            algorithm = body.get("algorithm", "astar")
            heuristic = body.get("heuristic", "zero")
            weight = float(body.get("weight", 10))
            timebound = float(body.get("timebound", 8))

            path_data, stats = solve_problem(
                problem_index, algorithm, heuristic, weight, timebound
            )

            if path_data is None:
                self._send_json(stats, 200)
            else:
                self._send_json({"path": path_data, "stats": stats})

        elif self.path == "/api/reset":
            body = self._read_body()
            idx = body.get("problem", 0)
            if 0 <= idx < len(PROBLEMS):
                self._send_json(serialize_state(PROBLEMS[idx]))
            else:
                self._send_json({"error": "Invalid problem index"}, 400)
        else:
            self.send_error(404)


def main(argv):
    port = 8384

    try:
        opts, _ = getopt.getopt(argv, "hp:", ["port="])
    except getopt.GetoptError:
        print("Usage: python3 warehouse_gui.py [-p PORT]")
        sys.exit(2)

    for opt, arg in opts:
        if opt == "-h":
            print(__doc__)
            sys.exit()
        elif opt in ("-p", "--port"):
            port = int(arg)

    server = HTTPServer(("", port), WarehouseHandler)
    url = f"http://localhost:{port}"
    print(f"Warehouse Operations Center running at {url}")
    print("Press Ctrl+C to stop.\n")

    try:
        webbrowser.open(url)
    except Exception:
        pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main(sys.argv[1:])
