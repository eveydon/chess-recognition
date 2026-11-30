from min_max_alpha_beta_pruning.constants import FILES

class Position():
  def __init__(self, row, col):
    self.row = row
    self.col = col

  def square_name(self):
    return f"{FILES[self.col]}{8 - self.row}"

  def __eq__(self, other):
    return isinstance(other, Position) and self.row == other.row and self.col == other.col

  def __hash__(self):
    return hash((self.row, self.col))