"""
Whole-board ViT recognition for the app (same output as resnet_18/predict_board.py).

  camera frame -> find + orient the board (shared with the ResNet pipeline)
               -> 224x224 RGB warp, a8 top-left (what the notebook trained on)
               -> WholeBoardViT -> 64 squares x 13 classes

Model and training: chessboard_recognition_with_vits.ipynb (checkpoint is the state_dict
saved there as best_whole_board_vit.pt). Needs `pip install timm`.
"""
import os
from functools import lru_cache

import cv2
import timm
import torch
import torch.nn as nn
from torchvision import transforms

from board_recognition.resnet_18.board_locator import locate_board
from board_recognition.resnet_18.predict_board import a1_dark_turns, oriented_warp, to_fen

MODEL_PATH = os.path.join("models", "best_whole_board_vit.pt")
OUT_SIZE = 224

# class index -> app letter (T = knight), same order as PIECE_TO_IDX in the notebook
IDX_TO_ROW_CHAR = ".PTBRQKptbrqk"

INFER_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class WholeBoardViT(nn.Module):
    """Copied from the notebook so the checkpoint loads."""

    def __init__(self, model_name="vit_small_patch16_224", num_classes=13, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.grid_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.head = nn.Linear(self.backbone.num_features, num_classes)

    def forward(self, x):
        patch_tokens = self.backbone.forward_features(x)[:, 1:, :]       # (B, 196, D), drop CLS
        B, N, D = patch_tokens.shape
        g = int(N ** 0.5)                                                # 14x14 patches
        spatial = patch_tokens.transpose(1, 2).reshape(B, D, g, g)
        squares = self.grid_pool(spatial).flatten(2).transpose(1, 2)     # (B, 64, D)
        return self.head(squares)                                        # (B, 64, 13)


@lru_cache(maxsize=1)
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WholeBoardViT()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    return model.to(device).eval(), device


def predict_board(image, flip=False):
    """
    image: BGR numpy array (camera frame or cv2.imread)
    Returns (rows, confidence, fen, probs) like the ResNet version, or None if no board is found.
    """
    corners = locate_board(image)
    if corners is None:
        return None

    turns = a1_dark_turns(image, corners)
    board_img = oriented_warp(image, corners, turns[1] if flip else turns[0])    # 640x640, a8 top-left
    board_rgb = cv2.cvtColor(cv2.resize(board_img, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2RGB)

    model, device = load_model()
    with torch.no_grad():
        logits = model(INFER_TRANSFORM(board_rgb).unsqueeze(0).to(device))[0]  # (64, 13)
    probs = torch.softmax(logits, dim=-1).cpu().numpy().reshape(8, 8, 13)

    rows = ["".join(IDX_TO_ROW_CHAR[i] for i in probs[r].argmax(-1)) for r in range(8)]
    confidence = probs.max(-1).tolist()
    probs_grid = [[dict(zip(IDX_TO_ROW_CHAR, map(float, probs[r, c]))) for c in range(8)] for r in range(8)]
    return rows, confidence, to_fen(rows), probs_grid
