
import chess
import torch
from torch import nn

# Every geometric queen/knight move, plus all four promotion choices.
def build_move_vocabulary():
    moves = []
    for source in chess.SQUARES:
        for target in chess.SQUARES:
            dx = abs(chess.square_file(source) - chess.square_file(target))
            dy = abs(chess.square_rank(source) - chess.square_rank(target))
            if source != target and (dx == 0 or dy == 0 or dx == dy or (dx, dy) in ((1, 2), (2, 1))):
                moves.append(chess.Move(source, target).uci())
            if dx <= 1 and (chess.square_rank(source), chess.square_rank(target)) in ((6, 7), (1, 0)):
                for piece in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
                    moves.append(chess.Move(source, target, promotion=piece).uci())
    return moves


MOVES = build_move_vocabulary()
MOVE_TO_INDEX = {move: i for i, move in enumerate(MOVES)}
NUM_MOVES = len(MOVES)
NUM_PLANES = 18


def encode_board(board):
    """12 piece planes, turn, four castling planes and en passant. a8 is [0, 0]."""
    state = torch.zeros(NUM_PLANES, 8, 8, dtype=torch.uint8)
    for square, piece in board.piece_map().items():
        plane = piece.piece_type - 1 + (0 if piece.color == chess.WHITE else 6)
        state[plane, 7 - chess.square_rank(square), chess.square_file(square)] = 1
    state[12].fill_(int(board.turn))
    state[13].fill_(int(board.has_kingside_castling_rights(chess.WHITE)))
    state[14].fill_(int(board.has_queenside_castling_rights(chess.WHITE)))
    state[15].fill_(int(board.has_kingside_castling_rights(chess.BLACK)))
    state[16].fill_(int(board.has_queenside_castling_rights(chess.BLACK)))
    if board.ep_square is not None:
        state[17, 7 - chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1
    return state


def legal_indices(board):
    return [MOVE_TO_INDEX[move.uci()] for move in board.legal_moves]


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(NUM_PLANES, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 16, 1), nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(16 * 8 * 8, 256),
                                        nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, NUM_MOVES))

    def forward(self, x):
        return self.classifier(self.features(x.float()))


def mask_illegal(logits, indices):
    """indices: [batch, max legal moves], padded with -1."""
    mask = torch.zeros_like(logits, dtype=torch.bool)
    rows, cols = torch.where(indices >= 0)
    mask[rows, indices[rows, cols].long()] = True
    return logits.masked_fill(~mask, float('-inf'))
