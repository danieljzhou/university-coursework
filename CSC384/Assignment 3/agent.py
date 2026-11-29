"""
An AI player for Los Alamos Chess.
"""
import math
import sys

# You can use the functions in chess_shared to write your AI
from chess_shared import B_KING, B_PAWN, W_KING, W_PAWN, get_possible_moves, \
    get_score, is_checkmate, is_stalemate, is_in_check, PIECE_VALUES, \
    BOARD_SIZE, INITIAL_BOARD, play_move

min_board_cache = {}
max_board_cache = {}

WIN = 10 ** 9
CHECK_SCORE = 0.15
DEVELOP_SCORE = 0.2
THREATENS_CHECKMATE_SCORE = 0.6
LEGAL_MOVES_SCORE = 0.2
PAWN_DEVELOPMENT_SCORE = 0.5
KING_DEVELOPMENT_SCORE = -1


def eprint(*args, **kwargs): #you can use this for debugging, as it will print to stderr and not stdout
    print(*args, file=sys.stderr, **kwargs)


def compute_utility(board, color):
    """
    Return the material-count utility of board from color's perspective
    (color is 1 for White, 2 for Black): the total material value of color's
    pieces minus the opponent's (Pawn=1, Knight=3, Rook=5, Queen=9, King=0).

    Used to evaluate terminal states AND non-terminal states at the depth
    limit. The correctness tests assume this exact evaluation at leaf nodes.
    """
    white_score, black_score = get_score(board)

    difference = white_score - black_score

    return difference * (3 - 2 * color)


def compute_heuristic(board, color):
    """
    Your custom evaluation function (Task 3). Return a numeric estimate of
    how good board is for color; a good heuristic beats plain material
    counting.

    Graded by head-to-head games against a staff agent (see the handout) and
    checked by the public test test_heuristic_smoke. Used only for the
    head-to-head; the correctness tests use compute_utility at leaf nodes.
    """
    opponent = _get_opponent(color)
    my_utility = compute_utility(board, color)

    if is_checkmate(board, opponent):
        return WIN

    if is_checkmate(board, color):
        return -WIN

    if is_stalemate(board, color) or is_stalemate(board, opponent):
        return 0

    if is_in_check(board, opponent):
        my_utility += CHECK_SCORE

    if is_in_check(board, color):
        my_utility -= CHECK_SCORE

    my_moves = get_possible_moves(board, color)
    opponent_moves = get_possible_moves(board, opponent)
    number_of_moves_difference = len(my_moves) - len(opponent_moves)
    my_utility += LEGAL_MOVES_SCORE * number_of_moves_difference

    my_utility += THREATENS_CHECKMATE_SCORE * _threatens_checkmate(board, color, my_moves, opponent_moves)

    my_utility += DEVELOP_SCORE * _pieces_off_home_square(board, color)

    return my_utility


############ MINIMAX ###############################
def minimax_min_node(board, color, limit, caching=0):
    """
    The minimizing player's turn. IMPORTANT: color is always the color of the
    MAXIMIZING player (the player the search was started for), NOT the player
    to move at this node. Expand the moves of color's OPPONENT and pick the
    child that minimizes the value from color's perspective.

    Return a tuple (move, value): move is the opponent's minimizing move as
    (from_row, from_col, to_row, to_col) and value is the resulting utility
    from color's perspective. If limit is 0 or the opponent has no legal
    moves, return compute_utility(board, color) as the value; the move
    returned alongside it is ignored by the tests.

    If caching is ON (i.e. 1), use state caching to reduce the number of
    state evaluations.
    """
    global min_board_cache
    if caching != 0:
        key = (board, color, limit)
        if key in min_board_cache:
            return min_board_cache[key]

    opponent = _get_opponent(color)
    legal_moves = get_possible_moves(board, opponent)

    if limit == 0 or legal_moves == []:
        utility = compute_utility(board, color)
        if caching != 0:
            min_board_cache[key] = (None, utility)
        return None, utility

    best_move = ()
    best_utility = math.inf

    for move in legal_moves:
        next_board = play_move(board, opponent, move)
        _, next_utility = minimax_max_node(next_board, color,
                                           limit - 1, caching)
        if next_utility < best_utility:
            best_utility = next_utility
            best_move = move

    if caching != 0:
        min_board_cache[key] = (best_move, best_utility)

    return best_move, best_utility


def minimax_max_node(board, color, limit, caching=0):
    """
    The maximizing player's turn: expand the moves of color and pick the
    child that maximizes the value from color's perspective.

    Return a tuple (move, value): move is color's maximizing move as
    (from_row, from_col, to_row, to_col) and value is the resulting utility
    from color's perspective. If limit is 0 or color has no legal moves,
    return compute_utility(board, color) as the value; the move returned
    alongside it is ignored by the tests.

    If caching is ON (i.e. 1), use state caching to reduce the number of
    state evaluations.
    """
    global max_board_cache
    if caching != 0:
        key = (board, color, limit)
        if key in max_board_cache:
            return max_board_cache[key]

    legal_moves = get_possible_moves(board, color)

    if limit == 0 or legal_moves == []:
        utility = compute_utility(board, color)
        if caching != 0:
            max_board_cache[key] = (None, utility)
        return None, utility

    best_move = ()
    best_utility = -math.inf

    for move in legal_moves:
        next_board = play_move(board, color, move)
        _, next_utility = minimax_min_node(next_board, color,
                                           limit - 1, caching)
        if next_utility > best_utility:
            best_utility = next_utility
            best_move = move

    if caching != 0:
        max_board_cache[key] = (best_move, best_utility)

    return best_move, best_utility


def select_move_minimax(board, color, limit, caching=0):
    """
    Given a board and a player color, decide on a move.
    The return value is a tuple of integers (from_row, from_col, to_row, to_col),
    representing the piece to move and its destination.

    Note that other parameters are accepted by this function:
    If limit is a positive integer, your code should enforce a depth limit that is equal to the value of the parameter.
    Search only to nodes at a depth-limit equal to the limit.  If nodes at this level are non-terminal, evaluate them
    with compute_utility. A limit of -1 means no depth limit.
    IMPORTANT: The correctness tests (tests.py) assume you use compute_utility at leaf nodes.
    Use compute_heuristic only for the tournament, not for the correctness tests.
    If caching is ON (i.e. 1), use state caching to reduce the number of state evaluations.
    If caching is OFF (i.e. 0), do NOT use state caching to reduce the number of state evaluations.
    """
    return minimax_max_node(board, color, limit, caching)[0]


############ ALPHA-BETA PRUNING #####################
def alphabeta_min_node(board, color, alpha, beta, limit, caching=0, ordering=0):
    """
    Same contract as minimax_min_node (color is the MAXIMIZING player; expand
    the moves of color's opponent; return (move, value) with value from
    color's perspective), with alpha-beta pruning added: alpha is the best
    value the maximizer can guarantee so far, beta the best value the
    minimizer can guarantee so far. Stop expanding children as soon as
    beta <= alpha.

    If ordering is ON (i.e. 1), order children to expedite pruning, e.g. by
    their compute_utility value (worst-first for the minimizer).
    """
    global min_board_cache

    if caching != 0:
        key = (board, color, limit)
        if key in min_board_cache:
            return min_board_cache[key]

    opponent = _get_opponent(color)
    legal_moves = get_possible_moves(board, opponent)

    if limit == 0 or legal_moves == []:
        utility = compute_utility(board, color)
        if caching != 0:
            min_board_cache[key] = (None, utility)
        return None, utility

    if ordering != 0:
        legal_moves.sort(key=lambda x: compute_utility(play_move(board, opponent, x), color))

    best_move = ()

    for move in legal_moves:
        next_board = play_move(board, opponent, move)
        _, next_utility = alphabeta_max_node(next_board, color, alpha, beta,
                                             limit - 1, caching, ordering)
        if next_utility < beta:
            beta = next_utility
            best_move = move
            if beta <= alpha:
                return best_move, beta

    if caching != 0:
        min_board_cache[key] = (best_move, beta)

    return best_move, beta


def alphabeta_max_node(board, color, alpha, beta, limit, caching=0, ordering=0):
    """
    Same contract as minimax_max_node (expand the moves of color; return
    (move, value) with value from color's perspective), with alpha-beta
    pruning added: alpha is the best value the maximizer can guarantee so
    far, beta the best value the minimizer can guarantee so far. Stop
    expanding children as soon as beta <= alpha.

    If ordering is ON (i.e. 1), order children to expedite pruning, e.g. by
    their compute_utility value (best-first for the maximizer).
    """
    global max_board_cache
    if caching != 0:
        key = (board, color, limit)
        if key in max_board_cache:
            return max_board_cache[key]

    legal_moves = get_possible_moves(board, color)

    if limit == 0 or legal_moves == []:
        utility = compute_utility(board, color)
        if caching != 0:
            max_board_cache[key] = (None, utility)
        return None, utility

    if ordering != 0:
        legal_moves.sort(reverse=True, key=lambda x: compute_utility(play_move(board, color, x), color))

    best_move = ()

    for move in legal_moves:
        next_board = play_move(board, color, move)
        _, next_utility = alphabeta_min_node(next_board, color, alpha, beta,
                                             limit - 1, caching, ordering)
        if next_utility > alpha:
            alpha = next_utility
            best_move = move
            if beta <= alpha:
                return best_move, alpha

    if caching != 0:
        max_board_cache[key] = (best_move, alpha)

    return best_move, alpha


def select_move_alphabeta(board, color, limit, caching=0, ordering=0):
    """
    Given a board and a player color, decide on a move.
    The return value is a tuple of integers (from_row, from_col, to_row, to_col),
    representing the piece to move and its destination.

    Note that other parameters are accepted by this function:
    If limit is a positive integer, your code should enforce a depth limit that is equal to the value of the parameter.
    Search only to nodes at a depth-limit equal to the limit.  If nodes at this level are non-terminal, evaluate them
    with compute_utility. A limit of -1 means no depth limit.
    IMPORTANT: The correctness tests (tests.py) assume you use compute_utility at leaf nodes.
    Use compute_heuristic only for the tournament, not for the correctness tests.
    If caching is ON (i.e. 1), use state caching to reduce the number of state evaluations.
    If caching is OFF (i.e. 0), do NOT use state caching to reduce the number of state evaluations.
    If ordering is ON (i.e. 1), use node ordering to expedite pruning and reduce the number of state evaluations.
    If ordering is OFF (i.e. 0), do NOT use node ordering to expedite pruning and reduce the number of state evaluations.
    """
    return alphabeta_max_node(board, color, -math.inf, math.inf,
                              limit, caching, ordering)[0]


############ HELPER FUNCTIONS ######################
def _get_opponent(color: int):
    """
    Returns the value of the opponent's colour, given color = 1 or 2
    """

    return 3 - color


def _pieces_off_home_square(board, color):
    """
    Return the difference between the number of color's pieces off their
    home square and the number of the opponent's pieces off their home square.
    """
    result = 0
    total_material = sum(get_score(board))

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            square = board[r][c]
            flipped_square = square * (3 - 2 * color)
            initial = INITIAL_BOARD[r][c] * (3 - 2 * color)
            if flipped_square > 0 and flipped_square != initial:
                if square == W_PAWN:
                    result += PAWN_DEVELOPMENT_SCORE * abs(r - 4)
                elif square == B_PAWN:
                    result += PAWN_DEVELOPMENT_SCORE * abs(r - 1)
                elif square == W_KING or square == B_KING:
                    if total_material > 40:
                        if square == W_KING:
                            result += KING_DEVELOPMENT_SCORE * abs(r - 5)
                        elif square == B_KING:
                            result += KING_DEVELOPMENT_SCORE * abs(r - 0)
                else:
                    result += 1
            elif flipped_square < 0 and flipped_square != initial:
                if square == W_PAWN:
                    result -= PAWN_DEVELOPMENT_SCORE * abs(r - 4)
                elif square == B_PAWN:
                    result -= PAWN_DEVELOPMENT_SCORE * abs(r - 1)
                elif square == W_KING or square == B_KING:
                    if total_material > 40:
                        if square == W_KING:
                            result -= KING_DEVELOPMENT_SCORE * abs(r - 5)
                        elif square == B_KING:
                            result -= KING_DEVELOPMENT_SCORE * abs(r - 0)
                else:
                    result -= 1

    return result


def _threatens_checkmate(board, color, my_moves, opponent_moves):
    """
    Return 1 if color is threatening checkmate, -1 if the opponent is
    threatening checkmate, and 0 if neither or both are threatening checkmate.
    """
    my_checkmates = 0
    opponent_checkmates = 0

    opponent = _get_opponent(color)

    for move in my_moves:
        next_board = play_move(board, color, move)
        if is_checkmate(next_board, opponent):
            my_checkmates = 1
            break

    for move in opponent_moves:
        next_board = play_move(board, opponent, move)
        if is_checkmate(next_board, color):
            opponent_checkmates = 1
            break

    return my_checkmates - opponent_checkmates


####################################################
def run_ai():
    """
    This function establishes communication with the game manager.
    It first introduces itself and receives its color, depth limit, and
    search flags (minimax/alpha-beta, caching, ordering).
    Then it repeatedly receives the current score and current board state
    until the game is over.
    """
    print("Los Alamos Chess AI") # First line is the name of this AI
    arguments = input().split(",")

    color = int(arguments[0]) #Player color: 1 for White (goes first), 2 for Black.
    limit = int(arguments[1]) #Depth limit
    minimax = int(arguments[2]) #Minimax or alpha beta
    caching = int(arguments[3]) #Caching
    ordering = int(arguments[4]) #Node-ordering (for alpha-beta only)

    if (minimax == 1): eprint("Running MINIMAX")
    else: eprint("Running ALPHA-BETA")

    if (caching == 1): eprint("State Caching is ON")
    else: eprint("State Caching is OFF")

    if (ordering == 1): eprint("Node Ordering is ON")
    else: eprint("Node Ordering is OFF")

    if (limit == -1): eprint("Depth Limit is OFF")
    else: eprint("Depth Limit is ", limit)

    if (minimax == 1 and ordering == 1): eprint("Node Ordering should have no impact on Minimax")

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
            if (minimax == 1): #run this if the minimax flag is given
                movefr, movefc, movetr, movetc = select_move_minimax(board, color, limit, caching)
            else: #else run alphabeta
                movefr, movefc, movetr, movetc = select_move_alphabeta(board, color, limit, caching, ordering)

            print("{} {} {} {}".format(movefr, movefc, movetr, movetc))

if __name__ == "__main__":
    run_ai()
