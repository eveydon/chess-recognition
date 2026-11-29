import os
import sys

from flask import Flask, render_template

from min_max_alpha_beta_pruning.position import Position
from min_max_alpha_beta_pruning.piece import Piece
from min_max_alpha_beta_pruning.chess_board import ChessBoard
from min_max_alpha_beta_pruning.chess_rules import ChessRules
from min_max_alpha_beta_pruning.player import Player
from min_max_alpha_beta_pruning.min_max_alpha_beta_pruning import GetMinMaxMove
from board_recognition.predict_board import predict_board

app = Flask(__name__)

FILES = "abcdefgh"
PIECE_NAMES = {"r": "Rook", "t": "Knight", "b": "Bishop", "q": "Queen", "k": "King", "p": "Pawn"}


def square_name(pos):
    return f"{FILES[pos.col]}{8 - pos.row}"


def board_from_rows(rows):
    chess = ChessBoard()
    for r, line in enumerate(rows):
        for c, name in enumerate(line):
            chess.add_piece(Position(r, c), name)
    return chess


TEST_BOARD = board_from_rows([
    "r.bqkbtr",  # 8
    "pppp.ppp",  # 7
    "..t.....",  # 6
    ".B..p...",  # 5
    "....P...",  # 4
    ".....T..",  # 3
    "PPPP.PPP",  # 2
    "RTBQK..R",  # 1
])

TEST_BEST_MOVES = {
    "white": (Position(7, 4), Position(7, 6)),  # e1 -> g1
    "black": (Position(1, 0), Position(2, 0)),  # a7 -> a6
}


def board_grid(board, best_moves):
    """8x8 list of cells for the template, rank 8 first."""
    highlight = {}
    for color, move in best_moves.items():
        if move:
            highlight[move[0]] = f"{color}-from"
            highlight[move[1]] = f"{color}-to"

    grid = []
    for r in range(8):
        row = []
        for c in range(8):
            pos = Position(r, c)
            piece = board.get_piece(pos) or Piece(".")
            row.append({
                "square": square_name(pos),
                "piece": None if piece.name == "." else piece,
                "light": (r + c) % 2 == 0,
                "highlight": highlight.get(pos, ""),
            })
        grid.append(row)
    return grid


def move_info(board, move):
    if not move:
        return None
    start, end = move
    piece = board.get_piece(start)
    return {
        "text": f"{square_name(start)} -> {square_name(end)}",
        "piece": piece,
        "name": PIECE_NAMES.get(piece.name.lower(), "") if piece else "",
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        grid=board_grid(TEST_BOARD, TEST_BEST_MOVES),
        files=FILES,
        moves={color: move_info(TEST_BOARD, move) for color, move in TEST_BEST_MOVES.items()},
    )


if __name__ == "__main__":
    app.run(debug=True)
