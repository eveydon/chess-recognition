from .position import Position
from .chess_board import ChessBoard
from .chess_rules import ChessRules


class Player():
  def __init__(self, name:str, color:str, chess:ChessBoard, rules:ChessRules, strategy):
    self.name = name
    self.color = color
    self.chess = chess
    self.rules = rules
    self.strategy = strategy

  def make_move(self):
    move = self.strategy(self)
    if move is None: return False
    position_from, position_to = move
    self.chess.move(position_from, position_to)
    return True

  def IsInCheck(self):
    if self.color == "white":
      king_position, king_piece = self.chess.get_position_and_piece("K")
      if king_position is None:   # king was captured (only possible on a recognised, illegal board)
        return True
      for position, piece in self.chess.board.items():
        if piece.name != "." and piece.is_black() and self.rules.IsMoveLegal(position, king_position):
          return True

    if self.color == "black":
      king_position, king_piece = self.chess.get_position_and_piece("k")
      if king_position is None:   # king was captured (only possible on a recognised, illegal board)
        return True
      for position, piece in self.chess.board.items():
        if piece.name != "." and piece.is_white() and self.rules.IsMoveLegal(position, king_position):
          return True
    return False

  def DoesMovePutPlayerInCheck(self, position_from: Position, position_to: Position):
    from_piece = self.chess.get_piece(position_from)
    to_piece = self.chess.get_piece(position_to)

    self.chess.move(position_from, position_to)
    in_check = self.IsInCheck()
    self.chess.undo_move(position_from, position_to, from_piece, to_piece)

    return in_check

  def GetListOfLegalMoves(self, position_from:Position) -> list[(Position, Position)]:
    legal_moves = []
    for position, piece in self.chess.board.items():
      if self.rules.IsMoveLegal(position_from, position) and not self.DoesMovePutPlayerInCheck(position_from, position):
        legal_moves.append(position)

    return legal_moves

  def GetPiecesWithLegalMoves(self) -> list[Position]:
    positions = []
    if self.color == "white":
      for position, piece in self.chess.board.items():
        if piece.name != "." and piece.is_white() and len(self.GetListOfLegalMoves(position)) > 0:
          positions.append(position)
    if self.color == "black":
      for position, piece in self.chess.board.items():
        if piece.name != "." and piece.is_black() and len(self.GetListOfLegalMoves(position)) > 0:
          positions.append(position)
    return positions

  def IsCheckmate(self):
    return self.IsInCheck() and not self.GetPiecesWithLegalMoves()