from .constants import PIECES_ICON
from .constants import PIECE_NAMES


class Piece():
  def __init__(self, name, confidence=1.0, highlight=None):
    self.name = name
    self.full_name = PIECE_NAMES[name]
    self.symbol = PIECES_ICON[name]
    self.confidence = confidence
    self.highlight = highlight

  def is_white(self):
    return self.name.isupper()

  def is_black(self):
    return self.name.islower()