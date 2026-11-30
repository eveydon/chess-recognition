"""Recommend legal chess moves from a FEN or recognition board_state.json."""
import argparse
import json
from pathlib import Path

import chess
import torch

from policy_network.policy_model import PolicyNetwork, MOVES, encode_board, legal_indices


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint['moves'] != MOVES:
        raise ValueError('Checkpoint move vocabulary differs from model.')
    model = PolicyNetwork().to(device)
    model.load_state_dict(checkpoint['model_state'])
    return model.eval()


def make_board(fen, turn=None, castling=None, en_passant=None):
    fields = fen.split()
    if len(fields) == 1:
        if turn is None:
            raise ValueError('Piece-only FEN requires --turn white or black.')
        fields.extend(['w' if turn == 'white' else 'b', castling or '-', en_passant or '-', '0', '1'])
    elif len(fields) != 6:
        raise ValueError('Provide piece placement or a complete six-field FEN.')
    elif any(value is not None for value in (turn, castling, en_passant)):
        raise ValueError('Do not override state fields in a complete FEN.')
    board = chess.Board(' '.join(fields))
    if not board.is_valid():
        raise ValueError(f'Invalid chess position (status {board.status()}). Check the recognized pieces and orientation.')
    return board


@torch.no_grad()
def predict_moves(board, model, top_k=5):
    if not board.is_valid():
        raise ValueError('Invalid chess position.')
    if top_k < 1:
        raise ValueError('top_k must be positive.')
    if board.is_game_over():
        return []
    device = next(model.parameters()).device
    indices = legal_indices(board)
    logits = model(encode_board(board).unsqueeze(0).to(device))[0, indices]
    probs = torch.softmax(logits, dim=0)
    scores, order = probs.topk(min(top_k, len(indices)))
    results = []
    for score, i in zip(scores.tolist(), order.tolist()):
        move = chess.Move.from_uci(MOVES[indices[i]])
        results.append({'uci': move.uci(), 'san': board.san(move), 'probability': score})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--fen')
    source.add_argument('--board-json', type=Path)
    parser.add_argument('--turn', choices=['white', 'black'])
    parser.add_argument('--castling', help='Known castling rights, e.g. KQkq or -')
    parser.add_argument('--en-passant', help='Known en passant target square or -')
    parser.add_argument('--model', type=Path, default=Path('policy_network/models/policy_network.pt'))
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--output', type=Path, default=Path('output/policy/move_prediction.json'))
    args = parser.parse_args()
    try:
        fen = args.fen if args.fen is not None else json.loads(args.board_json.read_text())['fen']
        board = make_board(fen, args.turn, args.castling, args.en_passant)
        if len(fen.split()) == 1:
            print('Photo FEN: castling and en passant default to unavailable unless supplied; counters are unknown.')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        moves = [] if board.is_game_over() else predict_moves(board, load_model(args.model, device), args.top_k)
        result = {'fen': board.fen(), 'best_move': moves[0] if moves else None, 'moves': moves,
                  'game_over': board.is_game_over()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))
