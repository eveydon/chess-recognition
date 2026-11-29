from .constants import PIECES_ICON


class Piece():
  def __init__(self, name):
    self.name = name
    self.symbol = PIECES_ICON[name]
    self.confidence = 1.0

  def is_white(self):
    return self.name.isupper()

  def is_black(self):
    return self.name.islower()