#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Los Alamos Chess — Web GUI Server

A lightweight HTTP server using only the standard library.
Serves chess_gui.html and exposes a JSON API for game state and moves.

Usage:
    python3 chess_gui.py [-p PORT] [-a AGENT] [-l LIMIT]

Options:
    -p PORT, --port=PORT     Server port (default: 8000)
    -a AGENT, --agent=AGENT  Path to AI agent file (default: randy_ai.py)
    -l LIMIT, --limit=LIMIT  Depth limit for AI (default: 4)
    -h                       Show this help message
"""

import sys
import os
import getopt
import json
import random
import threading
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler

# Ensure the script's directory is on the path so imports work
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from chess_shared import (
    get_possible_moves, play_move, get_score,
    is_checkmate, is_stalemate, is_in_check,
    INITIAL_BOARD, BOARD_SIZE
)
from chess_game import AiPlayerInterface, LosAlamosGameManager


# ---------------------------------------------------------------------------
# Game state (shared across requests, protected by a lock)
# ---------------------------------------------------------------------------

class GameState:
    """Thread-safe wrapper around the game manager and configuration."""

    def __init__(self, agent_file="randy_ai.py", depth=4):
        self.lock = threading.Lock()
        self.agent_file = agent_file
        self.depth = depth
        self.mode = "human_vs_ai"
        self.game = LosAlamosGameManager()
        self.last_move = None
        self.ai_white = None  # AiPlayerInterface or None
        self.ai_black = None

    # -- helpers --

    def _kill_ais(self):
        """Terminate any running AI subprocesses."""
        for ai in (self.ai_white, self.ai_black):
            if ai is not None:
                try:
                    ai.kill(self.game)
                except Exception:
                    pass
        self.ai_white = None
        self.ai_black = None

    def _spawn_ai(self, color):
        """Create an AiPlayerInterface for the given color."""
        return AiPlayerInterface(
            self.agent_file, color, self.depth,
            minimax=False, caching=False, ordering=False
        )

    def _status_string(self):
        cp = self.game.current_player
        if is_checkmate(self.game.board, cp):
            return "checkmate"
        if is_stalemate(self.game.board, cp):
            return "stalemate"
        if self.game.is_draw_by_repetition():
            return "draw_repetition"
        if self.game.is_draw_by_move_limit():
            return "draw_moves"
        return "playing"

    def to_dict(self):
        """Return a JSON-serialisable snapshot of the game."""
        board = self.game.board
        cp = self.game.current_player
        legal = [list(m) for m in get_possible_moves(board, cp)]
        ws, bs = get_score(board)
        return {
            "board": [list(row) for row in board],
            "current_player": cp,
            "legal_moves": legal,
            "status": self._status_string(),
            "in_check": is_in_check(board, cp),
            "scores": [ws, bs],
            "last_move": list(self.last_move) if self.last_move else None,
            "mode": self.mode,
            "depth": self.depth,
        }

    # -- public API (all acquire the lock) --

    def get_state(self):
        with self.lock:
            return self.to_dict()

    def new_game(self, mode=None, depth=None):
        with self.lock:
            self._kill_ais()
            if mode is not None:
                self.mode = mode
            if depth is not None:
                self.depth = depth
            self.game = LosAlamosGameManager()
            self.last_move = None

            # Spawn AI processes as needed
            if self.mode == "human_vs_ai":
                self.ai_black = self._spawn_ai(2)
            elif self.mode == "ai_vs_ai":
                self.ai_white = self._spawn_ai(1)
                self.ai_black = self._spawn_ai(2)
            # human_vs_human: no AIs

            return self.to_dict()

    def human_move(self, move_list):
        with self.lock:
            move = tuple(move_list)
            legal = get_possible_moves(self.game.board, self.game.current_player)
            if move not in legal:
                return {"error": "Illegal move"}
            self.game.play(move)
            self.last_move = move
            return self.to_dict()

    def ai_move(self):
        with self.lock:
            cp = self.game.current_player
            status = self._status_string()
            if status != "playing":
                return self.to_dict()

            ai = self.ai_white if cp == 1 else self.ai_black

            if ai is not None:
                # Use the subprocess-based AI
                try:
                    move = ai.get_move(self.game)
                except Exception as e:
                    # Fallback to random on error
                    print(f"AI error, falling back to random: {e}",
                          file=sys.stderr)
                    moves = get_possible_moves(self.game.board, cp)
                    move = random.choice(moves) if moves else None
            else:
                # Fallback: random legal move
                moves = get_possible_moves(self.game.board, cp)
                move = random.choice(moves) if moves else None

            if move is None:
                return self.to_dict()

            self.game.play(move)
            self.last_move = move
            return self.to_dict()


# ---------------------------------------------------------------------------
# HTTP request handler
# ---------------------------------------------------------------------------

class ChessHandler(BaseHTTPRequestHandler):
    """Handles HTTP requests for the chess GUI."""

    game_state: GameState  # set on the class before server starts

    def log_message(self, format, *args):
        # Quieter logging: just method + path
        sys.stderr.write(f"[server] {args[0]}\n")

    # -- routing helpers --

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
        raw = self.rfile.read(length)
        return json.loads(raw)

    # -- GET --

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            html_path = os.path.join(SCRIPT_DIR, "chess_gui.html")
            self._send_html(html_path)
        elif self.path == "/api/state":
            self._send_json(self.game_state.get_state())
        else:
            self.send_error(404)

    # -- POST --

    def do_POST(self):
        if self.path == "/api/move":
            body = self._read_body()
            move = body.get("move")
            if not move or len(move) != 4:
                self._send_json({"error": "Invalid move format"}, 400)
                return
            result = self.game_state.human_move(move)
            self._send_json(result)

        elif self.path == "/api/ai_move":
            result = self.game_state.ai_move()
            self._send_json(result)

        elif self.path == "/api/new_game":
            body = self._read_body()
            mode = body.get("mode")
            depth = body.get("depth")
            if depth is not None:
                depth = int(depth)
            result = self.game_state.new_game(mode=mode, depth=depth)
            self._send_json(result)

        else:
            self.send_error(404)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def usage():
    print("Usage: python3 chess_gui.py [-p PORT] [-a AGENT] [-l LIMIT]")
    print()
    print("Options:")
    print("  -p PORT, --port=PORT     Server port (default: 8000)")
    print("  -a AGENT, --agent=AGENT  Path to AI agent file (default: randy_ai.py)")
    print("  -l LIMIT, --limit=LIMIT  Depth limit for AI (default: 4)")
    print("  -h                       Show this help message")


def main(argv):
    port = 8000
    agent = os.path.join(SCRIPT_DIR, "randy_ai.py")
    limit = 4

    try:
        opts, _ = getopt.getopt(argv, "hp:a:l:",
                                ["port=", "agent=", "limit="])
    except getopt.GetoptError:
        usage()
        sys.exit(2)

    for opt, arg in opts:
        if opt == "-h":
            usage()
            sys.exit()
        elif opt in ("-p", "--port"):
            port = int(arg)
        elif opt in ("-a", "--agent"):
            agent = arg
        elif opt in ("-l", "--limit"):
            limit = int(arg)

    # Verify agent file exists
    if not os.path.isfile(agent):
        print(f"Warning: agent file '{agent}' not found. "
              "AI moves will fall back to random.", file=sys.stderr)

    # Create shared game state
    game_state = GameState(agent_file=agent, depth=limit)
    ChessHandler.game_state = game_state

    # Start server
    server = HTTPServer(("", port), ChessHandler)
    url = f"http://localhost:{port}"
    print(f"Los Alamos Chess GUI server running at {url}")
    print("Press Ctrl+C to stop.\n")

    # Try to open browser
    try:
        webbrowser.open(url)
    except Exception:
        pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        game_state._kill_ais()
        server.server_close()


if __name__ == "__main__":
    main(sys.argv[1:])
