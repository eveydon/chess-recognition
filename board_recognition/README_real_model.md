# Real-world board model

This branch adds a version of the piece-recognition model that's fine-tuned on real photos of chessboards, for use by the team's `predict_board_new.py` and the live upload webpage. The version of `predict_board_new.py` within this portion uses terminal commands and outputs to terminal so that file will have to be changed if operating in webpage.

- `models/resnet18_squares_real.pt`: fine-tuned model (96.9% square accuracy on held-out real photos, up from 80.0%)
- `predict_board_new.py`: OpenCV board detection + ResNet-18 piece classification. Run `py predict_board.py --image <photo>` (add `--flip` if taken from black's side), or import `predict_board(image, flip)`.
- `label_real_photos.py`, `finetune_real.py`: retrain on more photos listed in `real_photos/positions.txt`.