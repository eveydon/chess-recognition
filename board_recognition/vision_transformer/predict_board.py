# Function that takes any single image path, runs OpenCV corner detector, warps it, passes it throught the models, and returns json
from torchvision import transforms

IDX_TO_ROW_CHAR = {
    0: ".",
    1: "P", 2: "T", 3: "B", 4: "R", 5: "Q", 6: "K",
    7: "p", 8: "t", 9: "b", 10: "r", 11: "q", 12: "k",
}

IDX_TO_FEN = {
    0: ".",
    1: "P", 2: "N", 3: "B", 4: "R", 5: "Q", 6: "K",
    7: "p", 8: "n", 9: "b", 10: "r", 11: "q", 12: "k",
}

INFER_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_board(image_path, model, device, out_size=224, save_json_path=None):
    """
    Runs end-to-end inference on a single chessboard image:
    Image -> OpenCV Corner Localization -> Perspective Warp -> WholeBoardViT -> JSON
    """
    img_path = Path(image_path)
    img_id = int(img_path.stem)

    # Localize corners with OpenCV
    img_bgr, corners = detect_board_with_opencv(img_id, img_path.parent)
    if len(corners) != 4:
        raise ValueError(f"OpenCV could not detect 4 board corners in {image_path}")

    # Perspective warp to 224x224 RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    dst_points = np.array([
        [0, 0],
        [out_size - 1, 0],
        [out_size - 1, out_size - 1],
        [0, out_size - 1],
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(corners, dst_points)
    warped = cv2.warpPerspective(img_rgb, M, (out_size, out_size))

    # Run WholeBoardViT inference
    model.eval()
    img_tensor = INFER_TRANSFORM(warped).unsqueeze(0).to(device)  # (1, 3, 224, 224)
    with torch.no_grad():
        logits = model(img_tensor)                               # (1, 64, 13)
        preds_64 = logits.argmax(dim=-1).squeeze(0).cpu().numpy()

    # Build rows and fen
    grid = preds_64.reshape(8, 8)
    rows = [
        "".join(IDX_TO_ROW_CHAR[int(grid[r, c])] for c in range(8))
        for r in range(8)
    ]
    fen = grid_to_fen(preds_64)
    valid = is_valid_chess_board(fen)

    result = {
        "source": str(image_path),
        "rows": rows,
        "fen": fen,
        "is_valid": valid,
    }

    json_output = json.dumps(result, indent=2)
    if save_json_path:
        Path(save_json_path).write_text(json_output)

    return json_output