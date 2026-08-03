"""
Asama 1/2: 4x4 dikdortgen puzzle, tek goruntu renkli maca kizi karti.

Kart resmi asset olarak okunur, kendi oraninda tutulur ve 16 dikdortgen
parcaya bolunur. Parcalarda kimlik isareti yoktur.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np


BG_COLOR = (55, 90, 45)


def add_paper_texture(img: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.normal(0, 1, (28, 28, 1)).astype(np.float32)
    texture = cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
    texture = cv2.GaussianBlur(texture, (0, 0), 5.0)
    texture = texture / max(float(np.std(texture)), 1e-6)
    tint = np.array([0.85, 1.0, 1.12], np.float32).reshape(1, 1, 3)
    out = img.astype(np.float32) + texture[:, :, None] * tint * 13.0
    return np.clip(out, 0, 255).astype(np.uint8)


def load_card_image(path: str, rows: int, cols: int, width: int = 640, seed: int = 0) -> np.ndarray:
    src = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if src is None:
        raise SystemExit(f"kart resmi okunamadi: {path}")
    if src.shape[2] == 4:
        alpha = src[:, :, 3:4].astype(np.float32) / 255.0
        white = np.full(src[:, :, :3].shape, 255, np.uint8)
        src = (src[:, :, :3].astype(np.float32) * alpha + white * (1.0 - alpha)).astype(np.uint8)
    h, w = src.shape[:2]
    height = int(round(width * h / w))
    height = (height // rows) * rows
    width = (width // cols) * cols
    card = cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA)
    return add_paper_texture(card, seed)


def rotate_rgba_90(rgba: np.ndarray, turns: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(rgba, k=turns % 4))


def make_pieces(img: np.ndarray, rows: int, cols: int):
    h, w = img.shape[:2]
    ph, pw = h // rows, w // cols
    pieces = []
    for r in range(rows):
        for c in range(cols):
            crop = img[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            alpha = np.full(crop.shape[:2], 255, np.uint8)
            pid = r * cols + c
            pieces.append({
                "id": pid,
                "row": r,
                "col": c,
                "edges": [0, 0, 0, 0],
                "rgba": np.dstack([crop, alpha]),
            })
    return pieces


def scatter(pieces, rows: int, cols: int, rng, pad=48):
    rotated = []
    for p in pieces:
        turns = int(rng.integers(0, 4))
        rotated.append((p, turns, rotate_rgba_90(p["rgba"], turns)))

    cell = max(max(r.shape[:2]) for _, _, r in rotated) + pad
    scene = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    scene[:] = BG_COLOR

    truth = []
    for slot, idx in enumerate(rng.permutation(len(pieces))):
        p, turns, rimg = rotated[idx]
        gr, gc = divmod(slot, cols)
        hh, ww = rimg.shape[:2]
        jx = int(rng.integers(-pad // 5, pad // 5 + 1))
        jy = int(rng.integers(-pad // 5, pad // 5 + 1))
        x = gc * cell + (cell - ww) // 2 + jx
        y = gr * cell + (cell - hh) // 2 + jy
        roi = scene[y:y + hh, x:x + ww]
        a = rimg[:, :, 3:4].astype(np.float32) / 255.0
        scene[y:y + hh, x:x + ww] = (roi * (1 - a) + rimg[:, :, :3] * a).astype(np.uint8)
        truth.append({
            "id": int(p["id"]),
            "row": int(p["row"]),
            "col": int(p["col"]),
            "edges": [0, 0, 0, 0],
            "rotation_deg": int(turns * 90),
            "rotation_quarter": turns,
            "scene_xy": [int(x + ww / 2), int(y + hh / 2)],
        })
    return scene, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/queen_spades_stage1_seed00")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--asset", default=os.path.join("assets", "cards", "queen_of_spades.png"))
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--width", type=int, default=640)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "pieces"), exist_ok=True)
    card = load_card_image(args.asset, args.rows, args.cols, width=args.width, seed=args.seed)
    pieces = make_pieces(card, args.rows, args.cols)
    for p in pieces:
        cv2.imwrite(os.path.join(args.out, "pieces", f"piece_{p['id']:03d}.png"), p["rgba"])
    scene, truth = scatter(pieces, args.rows, args.cols, rng)
    cv2.imwrite(os.path.join(args.out, "source.png"), card)
    cv2.imwrite(os.path.join(args.out, "scene.png"), scene)
    puzzle = {
        "mode": "generic_image_grid",
        "rows": args.rows,
        "cols": args.cols,
        "image_width": int(card.shape[1]),
        "image_height": int(card.shape[0]),
        "piece_width": int(card.shape[1] // args.cols),
        "piece_height": int(card.shape[0] // args.rows),
        "source_asset": args.asset,
    }
    with open(os.path.join(args.out, "puzzle.json"), "w", encoding="utf-8") as f:
        json.dump(puzzle, f, indent=2)
    with open(os.path.join(args.out, "truth.json"), "w", encoding="utf-8") as f:
        truth_doc = dict(puzzle)
        truth_doc.update({
            "mode": "queen_spades_image_grid",
            "pieces": truth,
        })
        json.dump(truth_doc, f, indent=2)
    print(f"{args.rows * args.cols} dikdortgen parca uretildi -> {args.out}")
    print(f"  kaynak gorsel: {args.asset}")
    print(f"  scene.png {scene.shape[1]}x{scene.shape[0]}")


if __name__ == "__main__":
    main()
