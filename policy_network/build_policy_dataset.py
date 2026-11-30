"""Convert standard PGN games or a CSV column of PGN movetext to training positions."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import chess.pgn
import numpy as np

from policy_network.policy_model import encode_board, legal_indices, MOVE_TO_INDEX, MOVES


def read_games(path, moves_column):
    with path.open(encoding='utf-8-sig', errors='replace', newline='') as f:
        if path.suffix.lower() == '.csv':
            reader = csv.DictReader(f)
            if moves_column not in (reader.fieldnames or []):
                raise ValueError(f'Column {moves_column!r} not found. Available: {reader.fieldnames}')
            for row in reader:
                game = chess.pgn.read_game(io.StringIO(row[moves_column]))
                if game is not None:
                    yield game
        else:
            while True:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                yield game


def build_dataset(path, output, max_games, max_positions, moves_column, min_elo):
    output.mkdir(parents=True, exist_ok=True)
    data = {split: [] for split in ('train', 'val', 'test')}
    seen = set()
    games = positions = 0
    for game in read_games(path, moves_column):
        if max_games and games >= max_games or positions >= max_positions:
            break
        if game.errors or game.board().chess960 or type(game.board()) is not chess.Board or not game.board().is_valid():
            continue
        if min_elo:
            try:
                if min(int(game.headers['WhiteElo']), int(game.headers['BlackElo'])) < min_elo:
                    continue
            except (ValueError, KeyError):
                continue
        moves = list(game.mainline_moves())
        if not moves:
            continue
        fingerprint = hashlib.sha256((game.board().fen() + ' ' + ' '.join(m.uci() for m in moves)).encode()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        bucket = int(fingerprint[:8], 16) % 100
        split = 'train' if bucket < 80 else 'val' if bucket < 90 else 'test'
        board = game.board()
        games += 1
        for move in moves:
            if positions >= max_positions:
                break
            data[split].append((encode_board(board).numpy(), MOVE_TO_INDEX[move.uci()], legal_indices(board)))
            positions += 1
            board.push(move)
        if games % 1000 == 0:
            print(f'{games} games, {positions} positions')
    if any(not rows for rows in data.values()):
        raise ValueError('At least one split is empty. Use more distinct games.')
    for split, rows in data.items():
        boards = np.stack([row[0] for row in rows])
        targets = np.array([row[1] for row in rows], dtype=np.int64)
        legal = np.full((len(rows), max(len(row[2]) for row in rows)), -1, dtype=np.int16)
        for i, row in enumerate(rows):
            legal[i, :len(row[2])] = row[2]
        np.savez_compressed(output / f'{split}.npz', boards=boards, targets=targets, legal=legal)
        print(f'{split}: {len(rows)} positions')
    (output / 'metadata.json').write_text(json.dumps({'games': games, 'positions': positions, 'moves': MOVES,
        'split_sizes': {k: len(v) for k, v in data.items()}}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('dataset/policy'))
    parser.add_argument('--max-games', type=int, default=10000, help='0 means unlimited')
    parser.add_argument('--max-positions', type=int, default=100000)
    parser.add_argument('--moves-column', default='moves')
    parser.add_argument('--min-elo', type=int, default=0, help='Optional filter using PGN Elo headers')
    args = parser.parse_args()
    if args.max_positions < 1 or args.max_games < 0 or args.min_elo < 0:
        parser.error('Limits must be nonnegative and max-positions must be positive.')
    build_dataset(args.games, args.output, args.max_games, args.max_positions, args.moves_column, args.min_elo)
