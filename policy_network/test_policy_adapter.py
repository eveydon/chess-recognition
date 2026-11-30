import unittest
from unittest.mock import patch

import chess

from policy_network.policy_adapter import board_from_player, GetPolicyMove
from min_max_alpha_beta_pruning.chess_board import ChessBoard
from min_max_alpha_beta_pruning.position import Position
from min_max_alpha_beta_pruning.player import Player


class PolicyAdapterTests(unittest.TestCase):
    def setUp(self):
        board = ChessBoard()
        rows = ['rtbqkbtr', 'pppppppp', '........', '........',
                '........', '........', 'PPPPPPPP', 'RTBQKBTR']
        for r, row in enumerate(rows):
            for c, name in enumerate(row):
                board.add_piece(Position(r, c), name)
        self.player = Player('Policy', 'white', board, None, GetPolicyMove)

    def test_board_conversion(self):
        board = board_from_player(self.player)
        self.assertEqual(board.board_fen(), chess.Board().board_fen())
        self.assertTrue(board.turn)
        self.assertEqual(board.castling_rights, 0)
        self.assertIsNone(board.ep_square)
        self.player.color = 'black'
        self.assertFalse(board_from_player(self.player).turn)

    @patch('policy_network.policy_adapter.predict_moves', return_value=[{'uci': 'e2e4'}])
    def test_white_move(self, predict):
        self.assertEqual(GetPolicyMove(self.player, model=object()),
                         (Position(6, 4), Position(4, 4)))

    @patch('policy_network.policy_adapter.predict_moves', return_value=[{'uci': 'e7e5'}])
    def test_black_move(self, predict):
        self.player.color = 'black'
        self.assertEqual(GetPolicyMove(self.player, model=object()),
                         (Position(1, 4), Position(3, 4)))


if __name__ == '__main__':
    unittest.main()
