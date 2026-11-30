"""Bridge the policy network to the Minimax Player/Position interface."""
from functools import lru_cache
from pathlib import Path

import chess
import torch

from policy_network.predict_move import load_model, predict_moves

MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'policy_network.pt'


def board_from_player(player):
    """Convert Maryna's ChessBoard to python-chess (row 0 is rank 8)."""
    board = chess.Board(None)
    for position, piece in player.chess.board.items():
        if piece is None or piece.name == '.':
            continue
        name = piece.name.replace('T', 'N').replace('t', 'n')
        square = chess.square(position.col, 7 - position.row)
        board.set_piece_at(square, chess.Piece.from_symbol(name))
    if player.color not in ('white', 'black'):
        raise ValueError('Player color must be white or black.')
    board.turn = player.color == 'white'
    # ChessBoard does not track castling rights or en passant history.
    board.castling_rights = chess.BB_EMPTY
    board.ep_square = None
    if not board.is_valid():
        raise ValueError(f'Invalid chess position (status {board.status()}).')
    return board


@lru_cache(maxsize=2)
def get_model(path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return load_model(path, device)


def GetPolicyMove(player, model=None):
    """Return (Position, Position) or None, like GetMinMaxMove(player)."""
    from min_max_alpha_beta_pruning.position import Position

    board = board_from_player(player)
    if board.is_game_over():
        return None
    if model is None:
        model = get_model(MODEL_PATH)
    moves = predict_moves(board, model, top_k=1)
    if not moves:
        return None
    move = chess.Move.from_uci(moves[0]['uci'])
    # Two positions cannot encode a promotion piece. The UI can highlight
    # the squares, but ChessBoard.move must be extended to execute it.
    start = Position(7 - chess.square_rank(move.from_square),
                     chess.square_file(move.from_square))
    end = Position(7 - chess.square_rank(move.to_square),
                   chess.square_file(move.to_square))
    return start, end
