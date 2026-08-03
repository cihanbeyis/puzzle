"""
Asama 0: 9 ayni renk kare, ortada 1..9 rakamlari.

Parcalar 0/90/180/270 derece dondurulup sahneye dagitilir. Bu asamada
kenar eslestirme yoktur; cozucu rakami okuyup 1..9'u 3x3'e dizer.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np


PIECE_COLOR = (210, 190, 120)
TEXT_COLOR = (25, 25, 25)
BG_COLOR = (55, 90, 45)


def draw_number_square(number: int, size: int = 180) -> np.ndarray:
    img = np.full((size, size, 3), PIECE_COLOR, np.uint8)
    cv2.rectangle(img, (0, 0), (size - 1, size - 1), (185, 160, 95), 2, cv2.LINE_AA)
    draw_seven_segment_digit(img, number, TEXT_COLOR)
    return img


def draw_seven_segment_digit(img: np.ndarray, number: int, color):
    h, w = img.shape[:2]
    x0, x1 = int(0.34 * w), int(0.66 * w)
    y0, ym, y1 = int(0.24 * h), int(0.50 * h), int(0.76 * h)
    t = max(8, int(0.055 * w))
    segs = {
        "a": ((x0, y0), (x1, y0 + t)),
        "g": ((x0, ym - t // 2), (x1, ym + t // 2)),
        "d": ((x0, y1 - t), (x1, y1)),
        "f": ((x0 - t, y0), (x0, ym)),
        "b": ((x1, y0), (x1 + t, ym)),
        "e": ((x0 - t, ym), (x0, y1)),
        "c": ((x1, ym), (x1 + t, y1)),
    }
    active = {
        1: "bc",
        2: "abged",
        3: "abgcd",
        4: "fgbc",
        5: "afgcd",
        6: "afgecd",
        7: "abc",
        8: "abcdefg",
        9: "afgbcd",
    }[number]
    for key in active:
        (xa, ya), (xb, yb) = segs[key]
        cv2.rectangle(img, (xa, ya), (xb, yb), color, -1, cv2.LINE_AA)


def rotate_rgba_90(rgba: np.ndarray, turns: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(rgba, k=turns % 4))


def make_pieces(size: int = 180):
    pieces = []
    for n in range(1, 10):
        rgb = draw_number_square(n, size)
        alpha = np.full(rgb.shape[:2], 255, np.uint8)
        pid = n - 1
        pieces.append({
            "id": pid,
            "number": n,
            "row": (n - 1) // 3,
            "col": (n - 1) % 3,
            "edges": [0, 0, 0, 0],
            "rgba": np.dstack([rgb, alpha]),
        })
    return pieces


def scatter(pieces, rng, pad=58):
    n = len(pieces)
    cols_grid = 3
    rows_grid = 3
    rotated = []
    for p in pieces:
        turns = int(rng.integers(0, 4))
        rotated.append((p, turns, rotate_rgba_90(p["rgba"], turns)))

    cell = max(max(r.shape[:2]) for _, _, r in rotated) + pad
    W, H = cols_grid * cell, rows_grid * cell
    scene = np.zeros((H, W, 3), np.uint8)
    scene[:] = BG_COLOR

    truth = []
    for slot, idx in enumerate(rng.permutation(n)):
        p, turns, rimg = rotated[idx]
        gr, gc = divmod(slot, cols_grid)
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
            "number": int(p["number"]),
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
    ap.add_argument("--out", default="data/numbers_stage0_seed00")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--piece-size", type=int, default=180)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "pieces"), exist_ok=True)
    pieces = make_pieces(args.piece_size)
    for p in pieces:
        cv2.imwrite(os.path.join(args.out, "pieces", f"piece_{p['id']:03d}.png"), p["rgba"])

    scene, truth = scatter(pieces, rng)
    cv2.imwrite(os.path.join(args.out, "source.png"), np.full((args.piece_size * 3, args.piece_size * 3, 3), PIECE_COLOR, np.uint8))
    cv2.imwrite(os.path.join(args.out, "scene.png"), scene)
    with open(os.path.join(args.out, "truth.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": "number_squares_1_to_9", "rows": 3, "cols": 3, "pieces": truth}, f, indent=2)

    print(f"9 numarali kare parca uretildi -> {args.out}")
    print(f"  scene.png {scene.shape[1]}x{scene.shape[0]}")
    print("  hedef dizilim: 1 2 3 / 4 5 6 / 7 8 9")


if __name__ == "__main__":
    main()
