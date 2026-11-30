import unittest
import chess
import torch
from policy_network.policy_model import (PolicyNetwork, MOVES, MOVE_TO_INDEX, NUM_MOVES,
                                         encode_board, legal_indices, mask_illegal)
from policy_network.predict_move import make_board, predict_moves


class PolicyTests(unittest.TestCase):
    def test_vocabulary(self):
        self.assertEqual(len(MOVES), len(set(MOVES)))
        self.assertEqual(NUM_MOVES, 1968)
        for move in ('e2e4', 'e1g1', 'e8c8', 'a7a8q', 'h2g1n'):
            self.assertIn(move, MOVE_TO_INDEX)

    def test_encoding(self):
        board = chess.Board()
        state = encode_board(board)
        self.assertEqual(tuple(state.shape), (18, 8, 8))
        self.assertEqual(state[:12].sum().item(), 32)
        self.assertEqual(state[0, 6, 4].item(), 1)
        self.assertEqual(state[11, 0, 4].item(), 1)
        self.assertEqual(state[12].sum().item(), 64)
        board.push_uci('e2e4')
        self.assertEqual(encode_board(board)[17, 5, 4].item(), 1)

    def test_mask_and_training(self):
        board = chess.Board()
        legal = torch.tensor([legal_indices(board)])
        model = PolicyNetwork()
        logits = mask_illegal(model(encode_board(board).unsqueeze(0)), legal)
        self.assertEqual(torch.isfinite(logits).sum().item(), 20)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([MOVE_TO_INDEX['e2e4']]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        predictions = predict_moves(board, model.eval(), 5)
        self.assertEqual(len(predictions), 5)
        self.assertTrue(all(chess.Move.from_uci(p['uci']) in board.legal_moves for p in predictions))

    def test_special_moves(self):
        for fen, expected in [
            ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1'),
            ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6'),
            ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8n')]:
            self.assertIn(MOVE_TO_INDEX[expected], legal_indices(chess.Board(fen)))

    def test_fen_validation(self):
        with self.assertRaises(ValueError):
            make_board('8/8/8/8/8/8/8/8', 'white')
        with self.assertRaises(ValueError):
            make_board(chess.Board().board_fen())
        self.assertEqual(make_board(chess.Board().board_fen(), 'black').turn, chess.BLACK)
        mate = chess.Board('7k/6Q1/6K1/8/8/8/8/8 b - - 0 1')
        self.assertEqual(predict_moves(mate, PolicyNetwork()), [])


if __name__ == '__main__':
    unittest.main()
