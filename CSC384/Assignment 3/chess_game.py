#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
This module contains the main Los Alamos Chess game which maintains the board,
score, and players.

Based on the original Othello game manager by Daniel Bauer, Columbia University.
Adapted for Los Alamos Chess (6x6, no bishops, no castling, no en passant).
"""
import sys
import subprocess
from threading import Timer
from chess_shared import (get_possible_moves, play_move, get_score,
                          is_checkmate, is_stalemate, is_in_check,
                          is_game_over, get_winner, board_to_string,
                          INITIAL_BOARD, BOARD_SIZE)


class InvalidMoveError(RuntimeError):
    pass


class AiTimeoutError(RuntimeError):
    pass


class Player(object):
    def __init__(self, color, name="Human"):
        self.name = name
        self.color = color

    def get_move(self, manager):
        pass


class AiPlayerInterface(Player):

    TIMEOUT = 10

    def __init__(self, filename, color, limit, minimax=False, caching=False, ordering=False):

        #convert params to numbers
        m = 1 if minimax else 0
        c = 1 if caching else 0
        o = 1 if ordering else 0

        self.color = color
        self.process = subprocess.Popen([sys.executable, filename],
                                        stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE)
        name = self.process.stdout.readline().decode("ASCII").strip()
        print("AI introduced itself as: {}".format(name))
        self.name = name
        self.process.stdin.write(
            (str(color) + "," + str(limit) + "," + str(m) + "," + str(c) + "," + str(o) + "\n").encode("ASCII"))
        self.process.stdin.flush()

    def timeout(self):
        sys.stderr.write("{} timed out.".format(self.name))
        self.process.kill()
        self.timed_out = True

    def get_move(self, manager):
        white_score, black_score = get_score(manager.board)
        self.process.stdin.write("SCORE {} {}\n".format(white_score, black_score).encode("ASCII"))
        self.process.stdin.flush()
        self.process.stdin.write("{}\n".format(str(manager.board)).encode("ASCII"))
        self.process.stdin.flush()

        timer = Timer(AiPlayerInterface.TIMEOUT, lambda: self.timeout())
        self.timed_out = False
        timer.start()

        # Wait for the AI call
        move_s = self.process.stdout.readline().decode("ASCII")
        if self.timed_out:
            raise AiTimeoutError
        timer.cancel()
        parts = move_s.strip().split()
        fr = int(parts[0])
        fc = int(parts[1])
        tr = int(parts[2])
        tc = int(parts[3])
        return (fr, fc, tr, tc)

    def kill(self, manager):
        white_score, black_score = get_score(manager.board)
        self.process.stdin.write("FINAL {} {}\n".format(white_score, black_score).encode("ASCII"))
        try:
            self.process.stdin.flush()
        except BrokenPipeError:
            pass
        self.process.kill()


class LosAlamosGameManager(object):

    MAX_MOVES = 200  # Draw if game exceeds this many half-moves (plies)

    def __init__(self):
        self.board = INITIAL_BOARD
        self.current_player = 1  # White moves first
        self.move_count = 0
        self.position_history = {}  # board → count (for threefold repetition)
        self._record_position()

    def _record_position(self):
        """Track position for threefold repetition detection."""
        key = (self.board, self.current_player)
        self.position_history[key] = self.position_history.get(key, 0) + 1

    def is_draw_by_repetition(self):
        """Return True if current position has occurred 3 times."""
        key = (self.board, self.current_player)
        return self.position_history.get(key, 0) >= 3

    def is_draw_by_move_limit(self):
        """Return True if game has exceeded the maximum move count."""
        return self.move_count >= self.MAX_MOVES

    def print_board(self):
        print(board_to_string(self.board))

    def play(self, move):
        """
        Play a move. move is (from_row, from_col, to_row, to_col).
        Validates the move is legal, applies it, and switches the current player.
        """
        legal_moves = get_possible_moves(self.board, self.current_player)
        if move not in legal_moves:
            raise InvalidMoveError("Illegal move: {}".format(move))

        self.board = play_move(self.board, self.current_player, move)
        self.current_player = 2 if self.current_player == 1 else 1
        self.move_count += 1
        self._record_position()

    def get_possible_moves(self):
        return get_possible_moves(self.board, self.current_player)


def play_game(game, player1, player2):

    players = [None, player1, player2]

    while True:
        player_obj = players[game.current_player]
        possible_moves = game.get_possible_moves()

        # Check for game over conditions
        if is_checkmate(game.board, game.current_player):
            winner = 2 if game.current_player == 1 else 1
            winner_name = players[winner].name
            w_score, b_score = get_score(game.board)
            print("CHECKMATE! {} wins!".format(winner_name))
            print("FINAL: {} (White) {}:{} {} (Black)".format(
                player1.name, w_score, b_score, player2.name))
            player1.kill(game)
            player2.kill(game)
            break

        if is_stalemate(game.board, game.current_player):
            w_score, b_score = get_score(game.board)
            print("STALEMATE! Game is a draw.")
            print("FINAL: {} (White) {}:{} {} (Black)".format(
                player1.name, w_score, b_score, player2.name))
            player1.kill(game)
            player2.kill(game)
            break

        if game.is_draw_by_repetition():
            w_score, b_score = get_score(game.board)
            print("DRAW by threefold repetition (position repeated 3 times).")
            print("FINAL: {} (White) {}:{} {} (Black)".format(
                player1.name, w_score, b_score, player2.name))
            player1.kill(game)
            player2.kill(game)
            break

        if game.is_draw_by_move_limit():
            w_score, b_score = get_score(game.board)
            print("DRAW by move limit ({} plies reached).".format(game.MAX_MOVES))
            print("FINAL: {} (White) {}:{} {} (Black)".format(
                player1.name, w_score, b_score, player2.name))
            player1.kill(game)
            player2.kill(game)
            break

        if not possible_moves:
            w_score, b_score = get_score(game.board)
            print("FINAL: {} (White) {}:{} {} (Black)".format(
                player1.name, w_score, b_score, player2.name))
            player1.kill(game)
            player2.kill(game)
            break

        color = "White" if game.current_player == 1 else "Black"
        try:
            move = player_obj.get_move(game)
            fr, fc, tr, tc = move
            print("{} ({}) plays ({},{}) -> ({},{})".format(
                player_obj.name, color, fr, fc, tr, tc))
            game.play(move)
        except AiTimeoutError:
            w_score, b_score = get_score(game.board)
            print("{} ({}) timed out!".format(player_obj.name, color))
            print("FINAL: {} (White) {}:{} {} (Black)".format(
                player1.name, w_score, b_score, player2.name))
            player1.kill(game)
            player2.kill(game)
            break
