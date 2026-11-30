import random

from .constants import PIECE_VAL
from .player import Player


def evl(chess):
  white_score = 0
  black_score = 0

  for position, piece in chess.board.items():
    if piece.is_white():
      white_score += PIECE_VAL[piece.name.lower()]
    if piece.is_black():
      black_score += PIECE_VAL[piece.name.lower()]

  return white_score - black_score

def GetMinMaxMove(player: Player):
  sign = 1 if player.color == "white" else -1
  enemy_color = "black" if player.color == "white" else "white"
  enemy = Player("Human", enemy_color, player.chess, player.rules, None)

  best_moves = []
  alpha = float("-inf")

#MAX
  for from_position in player.GetPiecesWithLegalMoves():
    for to_position in player.GetListOfLegalMoves(from_position):
      from_piece = player.chess.get_piece(from_position)
      to_piece = player.chess.get_piece(to_position)
      player.chess.move(from_position, to_position)

      beta = float("inf")
      has_reply = False
      pruned = False

      # MIN
      for enemy_from in enemy.GetPiecesWithLegalMoves():
        for enemy_to in enemy.GetListOfLegalMoves(enemy_from):
          has_reply = True
          enemy_from_piece = player.chess.get_piece(enemy_from)
          enemy_to_piece = player.chess.get_piece(enemy_to)
          player.chess.move(enemy_from, enemy_to)
          score = sign * evl(player.chess)
          player.chess.undo_move(enemy_from, enemy_to, enemy_from_piece, enemy_to_piece)

          if score < beta:
            beta = score
          if beta < alpha:
            pruned = True
            break
        if pruned: break

      if not has_reply:
        beta = 100000 if enemy.IsInCheck() else 0

      player.chess.undo_move(from_position, to_position, from_piece, to_piece)

      if pruned:
        continue

      # MAX
      if beta > alpha:
        alpha = beta
        best_moves = [(from_position, to_position)]
      elif beta == alpha:
        best_moves.append((from_position, to_position))

  return random.choice(best_moves) if best_moves else None