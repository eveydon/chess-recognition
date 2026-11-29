from .position import Position
from .piece import Piece
from .chess_board import ChessBoard


class ChessRules():

  def __init__(self, chess:ChessBoard):
    self.chess = chess

  def IsMoveLegal(self, position_from:Position, position_to:Position):
    from_piece = self.chess.get_piece(position_from)
    to_piece = self.chess.get_piece(position_to)

    if position_from == position_to:
      return False
    if from_piece.name == "p" or from_piece.name == "P":
      return self.IsMoveLegalPawn(position_from, position_to, from_piece, to_piece)
    if from_piece.name == "r" or from_piece.name == "R":
      return self.IsMoveLegalRook(position_from, position_to, from_piece, to_piece)
    if from_piece.name == "t" or from_piece.name == "T":
      return self.IsMoveLegalKnight(position_from, position_to, from_piece, to_piece)
    if from_piece.name == "b" or from_piece.name == "B":
      return self.IsMoveLegalBishop(position_from, position_to, from_piece, to_piece)
    if from_piece.name == "q" or from_piece.name == "Q":
      return self.IsMoveLegalQueen(position_from, position_to, from_piece, to_piece)
    if from_piece.name == "k" or from_piece.name == "K":
      return self.IsMoveLegalKing(position_from, position_to, from_piece, to_piece)
    return False

  def IsMoveLegalPawn(self, position_from:Position, position_to:Position, from_piece:Piece, to_piece:Piece):
    col_diff = position_from.col - position_to.col
    row_diff = position_from.row - position_to.row

    if from_piece.is_white():
      if to_piece.name == "." and position_from.col == position_to.col and row_diff == 1: return True # move forvard
      if to_piece.name == "." and self.IsClearPath(position_from, position_to) and position_from.col == position_to.col and row_diff == 2 and position_from.row == 6: return True # move forvard 2
      if to_piece.name != "." and to_piece.is_black() and abs(col_diff) == 1 and row_diff == 1: return True # attack
    if from_piece.is_black():
      if to_piece.name == "." and position_from.col == position_to.col and row_diff == -1: return True # move forvard
      if to_piece.name == "." and self.IsClearPath(position_from, position_to) and position_from.col == position_to.col and row_diff == -2 and position_from.row == 1: return True # move forvard 2
      if to_piece.name != "." and to_piece.is_white() and abs(col_diff) == 1 and row_diff == -1: return True # attack
    return False

  def IsMoveLegalRook(self, position_from:Position, position_to:Position, from_piece:Piece, to_piece:Piece):
    if to_piece.name == "." or to_piece.is_white() != from_piece.is_white():
      if position_from.row == position_to.row and self.IsClearPath(position_from, position_to): return True
      if position_from.col == position_to.col and self.IsClearPath(position_from, position_to): return True
    return False

  def IsMoveLegalBishop(self, position_from:Position, position_to:Position, from_piece:Piece, to_piece:Piece):
    col_diff = position_from.col - position_to.col
    row_diff = position_from.row - position_to.row

    if to_piece.name == "." or to_piece.is_white() != from_piece.is_white():
      if abs(col_diff) == abs(row_diff) and self.IsClearPath(position_from, position_to): return True
    return False

  def IsMoveLegalQueen(self, position_from:Position, position_to:Position, from_piece:Piece, to_piece:Piece):
    col_diff = position_from.col - position_to.col
    row_diff = position_from.row - position_to.row

    if to_piece.name == "." or to_piece.is_white() != from_piece.is_white():
      if abs(col_diff) == abs(row_diff) and self.IsClearPath(position_from, position_to): return True
      if position_from.row == position_to.row and self.IsClearPath(position_from, position_to): return True
      if position_from.col == position_to.col and self.IsClearPath(position_from, position_to): return True
    return False

  def IsMoveLegalKnight(self, position_from:Position, position_to:Position, from_piece:Piece, to_piece:Piece):
    col_diff = position_from.col - position_to.col
    row_diff = position_from.row - position_to.row

    if to_piece.name == "." or to_piece.is_white() != from_piece.is_white():
      if abs(col_diff) == 1 and abs(row_diff) == 2: return True
      if abs(col_diff) == 2 and abs(row_diff) == 1: return True
    return False

  def IsMoveLegalKing(self, position_from:Position, position_to:Position, from_piece:Piece, to_piece:Piece):
    col_diff = position_from.col - position_to.col
    row_diff = position_from.row - position_to.row

    if to_piece.name == "." or to_piece.is_white() != from_piece.is_white():
      if self.IsClearPath(position_from, position_to) and abs(col_diff) == 1 and abs(row_diff) == 0: return True
      if self.IsClearPath(position_from, position_to) and abs(col_diff) == 0 and abs(row_diff) == 1: return True
      if self.IsClearPath(position_from, position_to) and abs(col_diff) == 1 and abs(row_diff) == 1: return True
    return False

  def IsClearPath(self, position_from: Position, position_to: Position):
    row_diff = position_to.row - position_from.row
    col_diff = position_to.col - position_from.col

    if abs(row_diff) <= 1 and abs(col_diff) <= 1:
        return True

    if col_diff == 0 and row_diff > 0:                                # +ve vertical
        new_from = Position(position_from.row + 1, position_from.col)
    elif col_diff == 0 and row_diff < 0:                              # -ve vertical
        new_from = Position(position_from.row - 1, position_from.col)
    elif row_diff == 0 and col_diff > 0:                              # +ho horizontal
        new_from = Position(position_from.row, position_from.col + 1)
    elif row_diff == 0 and col_diff < 0:                              # -ho horizontal
        new_from = Position(position_from.row, position_from.col - 1)
    elif abs(row_diff) == abs(col_diff) and row_diff > 0 and col_diff > 0:   # diagonal: row +, col +
        new_from = Position(position_from.row + 1, position_from.col + 1)
    elif abs(row_diff) == abs(col_diff) and row_diff > 0 and col_diff < 0:   # diagonal: row +, col -
        new_from = Position(position_from.row + 1, position_from.col - 1)
    elif abs(row_diff) == abs(col_diff) and row_diff < 0 and col_diff > 0:   # diagonal: row -, col +
        new_from = Position(position_from.row - 1, position_from.col + 1)
    elif abs(row_diff) == abs(col_diff) and row_diff < 0 and col_diff < 0:   # diagonal: row -, col -
        new_from = Position(position_from.row - 1, position_from.col - 1)
    else:
        return False

    if self.chess.board[new_from].name != ".": return False
    return self.IsClearPath(new_from, position_to)
