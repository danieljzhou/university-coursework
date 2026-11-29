"""
Los Alamos Chess — shared game logic.

6x6 board, no bishops, no castling, no en passant, no pawn double-move.
Pieces: Rook (R), Knight (N), Queen (Q), King (K), Pawn (P).
Pawns promote to Q, R, or N on the last rank (auto-promote to Queen).

Board representation: tuple of 6 tuples, each with 6 integers.
  Positive = White:  1=Pawn, 2=Rook, 3=Knight, 4=Queen, 5=King
  Negative = Black: -1=Pawn, -2=Rook, -3=Knight, -4=Queen, -5=King
  0 = empty

Colors: 1 = White (moves first), 2 = Black.

Moves are always (from_row, from_col, to_row, to_col) tuples. Pawns reaching
the last rank auto-promote to Queen; no promotion piece is ever specified in
a move.
"""

# Piece constants
EMPTY = 0
W_PAWN, W_ROOK, W_KNIGHT, W_QUEEN, W_KING = 1, 2, 3, 4, 5
B_PAWN, B_ROOK, B_KNIGHT, B_QUEEN, B_KING = -1, -2, -3, -4, -5

BOARD_SIZE = 6

# Material values for scoring
PIECE_VALUES = {
    W_PAWN: 1, W_ROOK: 5, W_KNIGHT: 3, W_QUEEN: 9, W_KING: 0,
    B_PAWN: 1, B_ROOK: 5, B_KNIGHT: 3, B_QUEEN: 9, B_KING: 0,
}

# Starting position for Los Alamos Chess
# Row 0 = top of board (Black's back rank = rank 6)
# Row 5 = bottom of board (White's back rank = rank 1)
INITIAL_BOARD = (
    (B_ROOK, B_KNIGHT, B_QUEEN, B_KING, B_KNIGHT, B_ROOK),
    (B_PAWN, B_PAWN,   B_PAWN,  B_PAWN, B_PAWN,   B_PAWN),
    (EMPTY,  EMPTY,    EMPTY,   EMPTY,  EMPTY,     EMPTY),
    (EMPTY,  EMPTY,    EMPTY,   EMPTY,  EMPTY,     EMPTY),
    (W_PAWN, W_PAWN,   W_PAWN,  W_PAWN, W_PAWN,   W_PAWN),
    (W_ROOK, W_KNIGHT, W_QUEEN, W_KING, W_KNIGHT, W_ROOK),
)


def _in_bounds(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def _is_white(piece):
    return piece > 0


def _is_black(piece):
    return piece < 0


def _is_own(piece, color):
    """Check if piece belongs to the given color (1=White, 2=Black)."""
    if color == 1:
        return piece > 0
    return piece < 0


def _is_enemy(piece, color):
    """Check if piece belongs to the opponent."""
    if piece == EMPTY:
        return False
    if color == 1:
        return piece < 0
    return piece > 0


def _piece_type(piece):
    """Return the absolute piece type (1-5)."""
    return abs(piece)


def _find_king(board, color):
    """Return (row, col) of the king for the given color."""
    king = W_KING if color == 1 else B_KING
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == king:
                return (r, c)
    return None


def _board_set(board, r, c, val):
    """Return a new board (list of lists) with board[r][c] = val."""
    new = [list(row) for row in board]
    new[r][c] = val
    return new


def _to_tuple(board_lists):
    """Convert list-of-lists board to tuple-of-tuples."""
    return tuple(tuple(row) for row in board_lists)


def _generate_sliding_moves(board, r, c, color, directions):
    """Generate moves for sliding pieces (Rook, Queen)."""
    moves = []
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        while _in_bounds(nr, nc):
            target = board[nr][nc]
            if target == EMPTY:
                moves.append((r, c, nr, nc))
            elif _is_enemy(target, color):
                moves.append((r, c, nr, nc))
                break
            else:
                break
            nr += dr
            nc += dc
    return moves


def _generate_piece_moves(board, r, c, color):
    """Generate all pseudo-legal moves for the piece at (r, c)."""
    piece = board[r][c]
    pt = _piece_type(piece)
    moves = []

    if pt == 1:  # Pawn
        direction = -1 if color == 1 else 1  # White moves up (decreasing row)
        # Forward one square
        nr = r + direction
        if _in_bounds(nr, c) and board[nr][c] == EMPTY:
            moves.append((r, c, nr, c))
        # Diagonal captures
        for dc in (-1, 1):
            nc = c + dc
            if _in_bounds(nr, nc) and _is_enemy(board[nr][nc], color):
                moves.append((r, c, nr, nc))

    elif pt == 2:  # Rook
        moves = _generate_sliding_moves(board, r, c, color,
                                        [(-1, 0), (1, 0), (0, -1), (0, 1)])

    elif pt == 3:  # Knight
        for dr, dc in [(-2, -1), (-2, 1), (-1, -2), (-1, 2),
                       (1, -2), (1, 2), (2, -1), (2, 1)]:
            nr, nc = r + dr, c + dc
            if _in_bounds(nr, nc) and not _is_own(board[nr][nc], color):
                moves.append((r, c, nr, nc))

    elif pt == 4:  # Queen
        moves = _generate_sliding_moves(board, r, c, color,
                                        [(-1, 0), (1, 0), (0, -1), (0, 1),
                                         (-1, -1), (-1, 1), (1, -1), (1, 1)])

    elif pt == 5:  # King
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if _in_bounds(nr, nc) and not _is_own(board[nr][nc], color):
                    moves.append((r, c, nr, nc))

    return moves


def _is_square_attacked(board, r, c, by_color):
    """Check if square (r, c) is attacked by any piece of by_color."""
    # Knight attacks
    for dr, dc in [(-2, -1), (-2, 1), (-1, -2), (-1, 2),
                   (1, -2), (1, 2), (2, -1), (2, 1)]:
        nr, nc = r + dr, c + dc
        if _in_bounds(nr, nc):
            p = board[nr][nc]
            if _is_own(p, by_color) and _piece_type(p) == 3:
                return True

    # King attacks (adjacent squares)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if _in_bounds(nr, nc):
                p = board[nr][nc]
                if _is_own(p, by_color) and _piece_type(p) == 5:
                    return True

    # Pawn attacks: a white pawn at (r+1, c-1) or (r+1, c+1) attacks (r, c);
    # a black pawn attacks from (r-1, c-1) or (r-1, c+1).
    pawn_row = r + (1 if by_color == 1 else -1)
    for dc in (-1, 1):
        pc = c + dc
        if _in_bounds(pawn_row, pc):
            p = board[pawn_row][pc]
            if _is_own(p, by_color) and _piece_type(p) == 1:
                return True

    # Rook/Queen attacks (straight lines)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        while _in_bounds(nr, nc):
            p = board[nr][nc]
            if p != EMPTY:
                if _is_own(p, by_color) and _piece_type(p) in (2, 4):
                    return True
                break
            nr += dr
            nc += dc

    # Queen attacks (diagonals)
    for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        nr, nc = r + dr, c + dc
        while _in_bounds(nr, nc):
            p = board[nr][nc]
            if p != EMPTY:
                if _is_own(p, by_color) and _piece_type(p) == 4:
                    return True
                break
            nr += dr
            nc += dc

    return False


def is_in_check(board, color):
    """Return True if the given color's king is in check."""
    king_pos = _find_king(board, color)
    if king_pos is None:
        return True  # King captured (shouldn't happen in legal play)
    opponent = 2 if color == 1 else 1
    return _is_square_attacked(board, king_pos[0], king_pos[1], opponent)


def _apply_move_raw(board, move):
    """Apply a move and return a new board as list-of-lists. Handles promotion."""
    fr, fc, tr, tc = move[0], move[1], move[2], move[3]
    piece = board[fr][fc]
    new = [list(row) for row in board]
    new[fr][fc] = EMPTY
    new[tr][tc] = piece

    # Pawn promotion: auto-promote to Queen
    pt = _piece_type(piece)
    if pt == 1:
        if _is_white(piece) and tr == 0:
            new[tr][tc] = W_QUEEN
        elif _is_black(piece) and tr == BOARD_SIZE - 1:
            new[tr][tc] = B_QUEEN

    return new


def play_move(board, color, move):
    """
    Apply a move and return the new board state as a tuple-of-tuples.

    Parameters:
        board: tuple of tuples (6x6)
        color: 1 (White) or 2 (Black)
        move: (from_row, from_col, to_row, to_col)

    Returns:
        New board state (tuple of tuples), immutable and hashable.
    """
    new = _apply_move_raw(board, move)
    return _to_tuple(new)


def get_possible_moves(board, color):
    """
    Return a list of all legal moves for the given color.
    A move is legal if:
      1. It's a valid piece move (pseudo-legal).
      2. After making the move, the player's own king is not in check.

    Parameters:
        board: tuple of tuples (6x6)
        color: 1 (White) or 2 (Black)

    Returns:
        List of (from_row, from_col, to_row, to_col) tuples.
    """
    pseudo_moves = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if _is_own(board[r][c], color):
                pseudo_moves.extend(_generate_piece_moves(board, r, c, color))

    legal_moves = []
    for move in pseudo_moves:
        new_board = _apply_move_raw(board, move)
        new_board_t = _to_tuple(new_board)
        if not is_in_check(new_board_t, color):
            legal_moves.append(move)

    return legal_moves


def get_score(board):
    """
    Return material scores as (white_score, black_score).
    Counts material value of all pieces on the board.
    """
    white_score = 0
    black_score = 0
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            piece = board[r][c]
            if piece > 0:
                white_score += PIECE_VALUES.get(piece, 0)
            elif piece < 0:
                black_score += PIECE_VALUES.get(piece, 0)
    return white_score, black_score


def is_checkmate(board, color):
    """Return True if the given color is in checkmate."""
    if not is_in_check(board, color):
        return False
    return len(get_possible_moves(board, color)) == 0


def is_stalemate(board, color):
    """Return True if the given color is in stalemate (no moves, not in check)."""
    if is_in_check(board, color):
        return False
    return len(get_possible_moves(board, color)) == 0


def is_game_over(board):
    """
    Return True if the game is over (checkmate or stalemate for either side).
    """
    # Check if either king is missing (captured — edge case)
    if _find_king(board, 1) is None or _find_king(board, 2) is None:
        return True
    # Check if current position is terminal for either player
    white_moves = get_possible_moves(board, 1)
    black_moves = get_possible_moves(board, 2)
    if len(white_moves) == 0 or len(black_moves) == 0:
        return True
    return False


def get_winner(board):
    """
    Determine the winner. Returns:
      1 if White wins, 2 if Black wins, 0 if draw (stalemate).
      None if game is not over.
    """
    if not is_game_over(board):
        return None

    if _find_king(board, 1) is None:
        return 2
    if _find_king(board, 2) is None:
        return 1

    if is_checkmate(board, 1):
        return 2
    if is_checkmate(board, 2):
        return 1

    return 0  # Stalemate = draw


def board_to_string(board):
    """Pretty-print the board for terminal display."""
    symbols = {
        W_PAWN: 'P', W_ROOK: 'R', W_KNIGHT: 'N', W_QUEEN: 'Q', W_KING: 'K',
        B_PAWN: 'p', B_ROOK: 'r', B_KNIGHT: 'n', B_QUEEN: 'q', B_KING: 'k',
        EMPTY: '.'
    }
    lines = []
    lines.append('  a b c d e f')
    for r in range(BOARD_SIZE):
        rank = BOARD_SIZE - r
        row_str = ' '.join(symbols.get(board[r][c], '?') for c in range(BOARD_SIZE))
        lines.append(f'{rank} {row_str}')
    return '\n'.join(lines)
