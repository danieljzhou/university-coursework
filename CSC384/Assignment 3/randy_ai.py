#!/usr/bin/env python3
# -*- coding: utf-8 -*
"""
Randy is an "AI" for Los Alamos Chess that randomly chooses a legal move.
Play against this AI to get familiar with the game. You can also have your
AI compete against Randy to test its performance.
"""

import random
import sys
import time

from chess_shared import get_possible_moves

def select_move(board, color):
    """
    Given a board and a player color, decide on a move.
    The return value is a tuple of integers (from_row, from_col, to_row, to_col),
    representing the piece to move and its destination.
    """
    moves = get_possible_moves(board, color)
    move = random.choice(moves)
    time.sleep(0.1) # Delay, so Randy doesn't look as simple as it really is.
    return move

def run_ai():
    """
    This function establishes communication with the game manager.
    It first introduces itself and receives its color.
    Then it repeatedly receives the current score and current board state
    until the game is over.
    """
    print("Randy") # First line is the name of this AI

    arguments = input().split(",")
    color = int(arguments[0]) # We read the color: 1 for White (goes first), 2 for Black.

    #All of the arguments below have no impact on Randy but will impact your AI.
    limit = int(arguments[1]) #sets depth limit
    minimax = int(arguments[2]) #minimax or alpha beta?
    caching = int(arguments[3]) #caching or no?
    ordering = int(arguments[4]) #node-ordering (for alpha-beta) or no?

    while True: # This is the main loop
        # Read in the current game status, for example:
        # "SCORE 31 31" or "FINAL 31 22" if the game is over.
        # The first number is the score for player 1 (White), the second for player 2 (Black)
        next_input = input()
        status, white_score_s, black_score_s = next_input.strip().split()
        white_score = int(white_score_s)
        black_score = int(black_score_s)

        if status == "FINAL": # Game is over.
            break
        else:
            board = eval(input()) # Read in the input and turn it into a Python
                                  # object. The format is a tuple of tuples.
                                  # Positive values = White pieces (1-5)
                                  # Negative values = Black pieces (-1 to -5)
                                  # 0 = empty square

            # Select the move and send it to the manager
            fr, fc, tr, tc = select_move(board, color)
            print("{} {} {} {}".format(fr, fc, tr, tc))


if __name__ == "__main__":
    run_ai()
