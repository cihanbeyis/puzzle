"""
Asama 0b: 4x4, 16 ayni renk kare, iclerinde kirmizi nokta desenleri.

Parca n, 4x4 ic nokta izgara pozisyonlarinin ilk n tanesini tasir. Boylece
numara yazmadan 1..16 kimligi goruntuyle okunabilir.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np


ROWS, COLS = 4, 4
PIECE_COLOR = (205, 190, 132)
DOT_COLOR = (20, 20, 220)
BG_COLOR = (55, 90, 45)


def dot_centers(size: int):
    xs = np.linspace(0.24 * size, 0.76 * size, 4)
    ys = np.linspace(0.24 * size, 0.76 * size, 4)
    return [(int(x), int(y)) for y in ys for x in xs]


def draw_dot_square(count: int, size: int = 160) -> np.ndarray:
    img = np.full((size, size, 3), PIECE_COLOR, np.uint8)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), (178, 158, 95), 2, cv2.LINE_AA)
    radius = max(7, size // 18)
    for cx, cy in dot_centers(size)[:count]:
        cv2.circle(img, (cx, cy), radius, DOT_COLOR, -1, cv2.LINE_AA)
    return img


def rotate_rgba_90(rgba: np.ndarray, turns: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(rgba, k=turns % 4))


def make_pieces(size: int = 160):
    pieces = []
    for n in range(1, ROWS * COLS + 1):
        rgb = draw_dot_square(n, size)
        alpha = np.full(rgb.shape[:2], 255, np.uint8)
        pid = n - 1
        pieces.append({
            "id": pid,
            "count": n,
            "row": (n - 1) // COLS,
            "col": (n - 1) % COLS,
            "edges": [0, 0, 0, 0],
            "rgba": np.dstack([rgb, alpha]),
        })
    return pieces


def scatter(pieces, rng, pad=48):
    rotated = []
    for p in pieces:
        turns = int(rng.integers(0, 4))
        rotated.append((p, turns, rotate_rgba_90(p["rgba"], turns)))

    cell = max(max(r.shape[:2]) for _, _, r in rotated) + pad
    W, H = COLS * cell, ROWS * cell
    scene = np.zeros((H, W, 3), np.uint8)
    scene[:] = BG_COLOR

    truth = []
    for slot, idx in enumerate(rng.permutation(len(pieces))):
        p, turns, rimg = rotated[idx]
        gr, gc = divmod(slot, COLS)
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
            "count": int(p["count"]),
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
    ap.add_argument("--out", default="data/dots_stage0_seed00")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--piece-size", type=int, default=160)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "pieces"), exist_ok=True)
    pieces = make_pieces(args.piece_size)
    for p in pieces:
        cv2.imwrite(os.path.join(args.out, "pieces", f"piece_{p['id']:03d}.png"), p["rgba"])

    scene, truth = scatter(pieces, rng)
    cv2.imwrite(os.path.join(args.out, "source.png"),
                np.full((args.piece_size * ROWS, args.piece_size * COLS, 3), PIECE_COLOR, np.uint8))
    cv2.imwrite(os.path.join(args.out, "scene.png"), scene)
    with open(os.path.join(args.out, "truth.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": "dot_squares_1_to_16", "rows": ROWS, "cols": COLS, "pieces": truth}, f, indent=2)

    print(f"16 kirmizi noktali kare parca uretildi -> {args.out}")
    print(f"  scene.png {scene.shape[1]}x{scene.shape[0]}")
    print("  hedef dizilim: 1..16 nokta sayisi, 4x4")


if __name__ == "__main__":
    main()
