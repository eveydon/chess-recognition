from .position import Position
from .piece import Piece


class ChessBoard():

  def __init__(self):
    self.board = {}

  def add_piece(self, position, piece):
    self.board[position] = piece

  def get_piece(self, position):
    return self.board.get(position)

  def get_position(self, name: str):
    for position, piece in self.board.items():
      if piece.name == name: return position
    return None

  def get_position_and_piece(self, name: str):
    for position, piece in self.board.items():
      if piece.name == name: return position, piece
    return None, None

  def print_board(self, symbol=False):
    for row in range(8):
      for col in range(8):
        piece = self.board.get(Position(row, col))
        print(piece.symbol if symbol else piece.name, end=" ")
      print()
    print()
  
  def to_json(self):
    return [{   
      "row": position.row, 
      "col": position.col, 
      "name": piece.name, 
      "symbol": piece.symbol,
      "confidence": piece.confidence,
      "highlight": piece.highlight,
      "is_white": piece.is_white(),
      "is_black": piece.is_black(),
    } for position, piece in sorted(self.board.items(), key=lambda item: (item[0].row, item[0].col))]

  def move(self, position_from:Position, position_to:Position):
    self.board[position_to] = self.board.get(position_from)
    self.board[position_from] = Piece(".")

  def undo_move(self, position_from:Position, position_to:Position, piece_from:Piece, piece_to:Piece):
    self.board[position_from] = piece_from
    self.board[position_to] = piece_to