# Chess Board Recognition (CS 3793)

Reads a photo of a chessboard from kaggle dataset and outputs the position as an 8×8 board. 

**Pipeline:** image → OpenCV board localization → perspective correction → 64 square crops → ResNet-18 classifier (13 classes: empty + 6 white + 6 black pieces) → board state (FEN + JSON)

## Results
- Square classification test accuracy: **98.66%** (16,814 test squares from boards never seen in training)
- Weakest classes: kings and queens (92–96%)
- Board localization succeeded on 5,723 of 10,000 dataset images; boards it can't verify are skipped rather than mis-cropped
- See `results/` for the confusion matrix, training log, and sample predictions

## Setup
Requires Python 3.10+. Prediction runs on CPU in a few seconds per image. A GPU is needed if retraining the model.
- Dataset build (CPU, i7-12700K): 59 minutes (3,537 s) for all 10,000 images. Resulted in 5,723 valid chessboards for training ResNet-18 model.
- Training (RTX 3080): about 22 minutes for 10 epochs. The first epoch took 11 minutes while it loaded everything from disk, and each epoch after that took about 75 seconds.

### Google Colab Instructions (quickest)
```
!git clone https://github.com/eveydon/chess-recognition.git
%cd chess-recognition
!pip install opencv-python-headless
!python predict_board.py --image your_photo.png
```
PyTorch is preinstalled in Colab. To retrain, switch to a GPU runtime (Runtime → Change runtime type → T4 GPU). 

### Mac / Linux
Use `python3` instead of `py` in the commands below.
```
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python numpy matplotlib torch torchvision
```

### Windows (with NVIDIA GPU)

```
python -m venv .venv
.venv\Scripts\activate
pip install opencv-python numpy matplotlib
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Dataset
Create a new folder within the repository folder labeled as `dataset`.
Download the [Chess Pieces and Board Detection](https://www.kaggle.com/datasets/taroshg/chess-pieces-and-board-detection) dataset and extract it so the layout is:
```
dataset/data/0.png ...
dataset/dataset.db
```

## Usage
The trained model is in (`models/resnet18_squares.pt`), so there isn't any need to train the model yourself. You can go straight to prediction.

**Predict a board**
```
py predict_board.py --img-id 8          # image from the dataset
py predict_board.py --image photo.png   # any image
```
Prints the board and FEN, saves `output/prediction_<id>.png` and `output/board_state.json`. Add `--flip` if the board comes out rotated 180° (a single photo can't show which side is white).

FEN (Forsyth-Edwards Notation) is one-line text format for a chess position. Lists each rank from 8 down to one separated with a `/`. Letters stand for pieces (uppercase-white, lowercase-black). Fen notation uses `N` to denote knights. Number in the notation counts empty squares in a row.

Ex: `2R1qP2` means 2 empty squares, white rook, 1 empty square, black queen, white pawn, then 2 empty squares.

**Load into the Colab notebook**
```python
import json
rows = json.load(open("output/board_state.json"))["rows"]
chess = ChessBoard()
for r in range(8):
    for c in range(8):
        chess.add_piece(Position(r, c), rows[r][c])
```

**Retrain ResNet-18 model from scratch (optional)**
```
py test_square_extraction.py --start 0 --count 24                 # check board detection
py build_square_dataset.py --start 0 --count 10000 --workers 16   # ~1 hour, ~3 GB
py train_resnet18.py --epochs 10                                  # ~25 min on RTX 3080
```

## Dataset positions are not always legal
The Kaggle dataset places pieces at random, so many boards are not legal chess
positions: some have two or more kings of one color, some have no king at all,
and some have extra queens or pawns on the back rank.

This does not affect recognition (each square is classified independently), but
it matters if you load a predicted board into the chess notebook:
- `IsInCheck()` only looks at the first king it finds, and it crashes if a side has no king.
- Minimax may behave strangely on impossible positions.

Before running the game logic, check that each side has exactly one king, and
skip or reject the board if not.

## Files
| File | Purpose |
|---|---|
| `board_locator.py` | Finds the 8×8 grid, warps it top-down, cuts 64 squares |
| `test_square_extraction.py` | Runs localization on a few images and saves a contact sheet to check |
| `build_square_dataset.py` | Labels each square from the dataset annotations; train/val/test split by image |
| `train_resnet18.py` | Fine-tunes ImageNet ResNet-18; saves model and confusion matrix |
| `predict_board.py` | Full pipeline on one image |
