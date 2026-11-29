#!/usr/bin/env python3
"""
NFL Schedule Center — Web GUI Server

A lightweight HTTP server for visualizing CSP solving of
NFL scheduling problems (CSC384 Assignment 2).

Usage:
    python3 schedule_gui.py [-p PORT]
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

from src import Variable, Constraint, CSP, BacktrackingSearch
from schedule_problems import PROBLEMS, TEAM_COLORS, TEAM_ABBREV, make_game_key, generate_games
from propagators import prop_BT
from schedule_csp import schedule_csp_model_1, schedule_csp_model_2
from propagators import prop_FC, prop_GAC, ord_mrv


def verify_schedule(game_vars, bye_vars, schedule):
    """Check the solved schedule against all NFL rules. Returns list of violations."""
    violations = []
    teams = schedule["teams"]
    divisions = schedule["divisions"]
    fixed = schedule.get("fixed", [])
    ordering = schedule.get("ordering", [])

    # 1. No double play
    for team in teams:
        weeks_used = []
        for gk, var in game_vars.items():
            if team in (gk[0], gk[1]) and var.get_assigned_value() is not None:
                weeks_used.append(var.get_assigned_value())
        dups = [w for w in set(weeks_used) if weeks_used.count(w) > 1]
        for w in dups:
            violations.append(f"{team} plays multiple games in Week {w}")

    # 2. Rematch spacing
    for div in divisions:
        for i, t1 in enumerate(div):
            for t2 in div[i+1:]:
                gk = make_game_key(t1, t2)
                gk1, gk2 = (gk[0], gk[1], 1), (gk[0], gk[1], 2)
                if gk1 in game_vars and gk2 in game_vars:
                    w1 = game_vars[gk1].get_assigned_value()
                    w2 = game_vars[gk2].get_assigned_value()
                    if w1 is not None and w2 is not None and abs(w1 - w2) < 2:
                        violations.append(f"{gk[0]}-{gk[1]} rematch gap is {abs(w1-w2)}, need >= 2")

    # 3. Bye conflicts
    for team in teams:
        bye_w = bye_vars[team].get_assigned_value()
        if bye_w is not None:
            for gk, var in game_vars.items():
                if team in (gk[0], gk[1]) and var.get_assigned_value() == bye_w:
                    violations.append(f"{team} has a game during bye week {bye_w}")
                    break

    # 4. Fixed games
    for t1, t2, w in fixed:
        gk = (make_game_key(t1, t2)[0], make_game_key(t1, t2)[1], 1)
        if gk in game_vars and game_vars[gk].get_assigned_value() != w:
            violations.append(f"{gk[0]}-{gk[1]} should be Week {w}, got Week {game_vars[gk].get_assigned_value()}")

    # 5. Ordering
    for t1a, t1b, op, t2a, t2b in ordering:
        gk1 = (make_game_key(t1a, t1b)[0], make_game_key(t1a, t1b)[1], 1)
        gk2 = (make_game_key(t2a, t2b)[0], make_game_key(t2a, t2b)[1], 1)
        if gk1 in game_vars and gk2 in game_vars:
            w1 = game_vars[gk1].get_assigned_value()
            w2 = game_vars[gk2].get_assigned_value()
            if w1 is not None and w2 is not None:
                if op == "<" and w1 >= w2:
                    violations.append(f"{gk1[0]}-{gk1[1]} (Wk{w1}) should be before {gk2[0]}-{gk2[1]} (Wk{w2})")

    return violations


def solve_schedule(problem_index, model, propagator, use_mrv):
    if problem_index < 0 or problem_index >= len(PROBLEMS):
        return None, {"error": "Invalid problem index"}

    schedule = PROBLEMS[problem_index]

    if model == "model_1":
        result = schedule_csp_model_1(schedule)
    else:
        result = schedule_csp_model_2(schedule)

    if result is None or result[0] is None:
        return None, {"error": "Model returned None (not implemented)"}

    csp, game_vars, bye_vars = result

    prop_map = {"BT": prop_BT, "FC": prop_FC, "GAC": prop_GAC}
    prop_fn = prop_map.get(propagator, prop_BT)
    var_ord = ord_mrv if use_mrv else None

    solver = BacktrackingSearch(csp)
    start = time.time()
    solver.search(prop_fn, var_ord)
    elapsed = time.time() - start

    # Extract solution
    solved = (all(v.get_assigned_value() is not None for v in game_vars.values()) and
              all(v.get_assigned_value() is not None for v in bye_vars.values()))

    if not solved:
        return None, {
            "error": "No valid schedule found",
            "decisions": solver.num_decisions,
            "prunings": solver.num_prunings,
            "time": round(elapsed, 4),
        }

    # Build week-based schedule
    weeks_data = {}
    for gk, var in game_vars.items():
        w = var.get_assigned_value()
        if w not in weeks_data:
            weeks_data[w] = []
        weeks_data[w].append({"team1": gk[0], "team2": gk[1], "game": gk[2]})

    # Sort weeks
    result = []
    for w in sorted(weeks_data.keys()):
        result.append({"week": w, "games": weeks_data[w]})

    # Bye info
    byes = {t: bye_vars[t].get_assigned_value() for t in schedule["teams"]}

    stats = {
        "weeks_used": len(weeks_data),
        "total_games": len(game_vars),
        "decisions": solver.num_decisions,
        "prunings": solver.num_prunings,
        "time": round(elapsed, 4),
        "byes": byes,
        "violations": verify_schedule(game_vars, bye_vars, schedule),
    }

    return result, stats


class ScheduleHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stderr.write(f"[schedule] {args[0]}\n")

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
            self._send_html(os.path.join(SCRIPT_DIR, "schedule_gui.html"))
        elif self.path == "/api/problems":
            problems = []
            for i, p in enumerate(PROBLEMS):
                n = len(p["teams"])
                all_games = generate_games(p["divisions"])
                problems.append({
                    "index": i,
                    "name": p["name"],
                    "teams": p["teams"],
                    "divisions": p["divisions"],
                    "weeks": p["weeks"],
                    "num_games": len(all_games),
                    "fixed": [[t1, t2, w] for t1, t2, w in p.get("fixed", [])],
                    "ordering": p.get("ordering", []),
                })
            self._send_json(problems)
        elif self.path == "/api/team_info":
            self._send_json({"colors": TEAM_COLORS, "abbrev": TEAM_ABBREV})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/solve":
            body = self._read_body()
            idx = body.get("problem", 0)
            model = body.get("model", "model_1")
            propagator = body.get("propagator", "BT")
            use_mrv = body.get("mrv", False)

            schedule_data, stats = solve_schedule(idx, model, propagator, use_mrv)

            if schedule_data is None:
                self._send_json(stats, 200)
            else:
                self._send_json({"schedule": schedule_data, "stats": stats})
        else:
            self.send_error(404)


def main(argv):
    port = 8385

    try:
        opts, _ = getopt.getopt(argv, "hp:", ["port="])
    except getopt.GetoptError:
        print("Usage: python3 schedule_gui.py [-p PORT]")
        sys.exit(2)

    for opt, arg in opts:
        if opt == "-h":
            print(__doc__)
            sys.exit()
        elif opt in ("-p", "--port"):
            port = int(arg)

    server = HTTPServer(("", port), ScheduleHandler)
    url = f"http://localhost:{port}"
    print(f"NFL Schedule Center running at {url}")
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
