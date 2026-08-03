"""
Asama 1: 4x4 kare puzzle, tek goruntu bir maca 8 karti.

Parcalarda kimlik numarasi veya nokta sayisi yoktur. Cozucu sadece parca
kenarlarindaki goruntu surekliliginden grid'i kurar.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np


ROWS, COLS = 4, 4
BG_COLOR = (55, 90, 45)


def draw_spade(img, cx, cy, size, color=(28, 28, 28)):
    r = size
    pts = np.array([
        [cx, cy - int(1.25 * r)],
        [cx + int(0.85 * r), cy - int(0.25 * r)],
        [cx + int(0.55 * r), cy + int(0.45 * r)],
        [cx, cy + int(0.20 * r)],
        [cx - int(0.55 * r), cy + int(0.45 * r)],
        [cx - int(0.85 * r), cy - int(0.25 * r)],
    ], np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    cv2.circle(img, (cx - int(0.38 * r), cy - int(0.12 * r)), int(0.48 * r), color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx + int(0.38 * r), cy - int(0.12 * r)), int(0.48 * r), color, -1, cv2.LINE_AA)
    stem = np.array([
        [cx - int(0.18 * r), cy + int(0.25 * r)],
        [cx + int(0.18 * r), cy + int(0.25 * r)],
        [cx + int(0.38 * r), cy + int(0.95 * r)],
        [cx - int(0.38 * r), cy + int(0.95 * r)],
    ], np.int32)
    cv2.fillPoly(img, [stem], color, cv2.LINE_AA)


def make_card(size=640, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (244, 244, 238), np.uint8)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    tone = 7 * xx / size + 5 * yy / size
    waves = 5 * np.sin(2 * np.pi * (1.7 * xx / size + 2.3 * yy / size))
    noise = rng.normal(0, 1.4, (size, size))
    for ch, mul in enumerate([0.9, 1.0, 1.07]):
        img[:, :, ch] = np.clip(img[:, :, ch].astype(float) + mul * tone + waves + noise, 0, 255)

    for off in range(-size, size, 64):
        p1 = (max(0, off), max(0, -off))
        p2 = (min(size - 1, size + off), min(size - 1, size - off))
        cv2.line(img, p1, p2, (232, 229, 220), 1, cv2.LINE_AA)

    cv2.rectangle(img, (3, 3), (size - 4, size - 4), (18, 18, 18), 10, cv2.LINE_AA)
    cv2.rectangle(img, (28, 28), (size - 29, size - 29), (38, 38, 38), 3, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "8", (45, 82), font, 1.45, (24, 24, 24), 3, cv2.LINE_AA)
    draw_spade(img, 63, 124, 17)

    corner = np.zeros_like(img)
    cv2.putText(corner, "8", (45, 82), font, 1.45, (24, 24, 24), 3, cv2.LINE_AA)
    draw_spade(corner, 63, 124, 17)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), 180, 1.0)
    rot_corner = cv2.warpAffine(corner, M, (size, size), borderValue=(0, 0, 0))
    mask = rot_corner.max(axis=2) > 0
    img[mask] = rot_corner[mask]

    xs = [size * 0.36, size * 0.64]
    ys = [size * 0.23, size * 0.36, size * 0.50, size * 0.64, size * 0.77]
    pips = [
        (xs[0], ys[0], 1), (xs[1], ys[0], 1),
        (xs[0], ys[1], 1), (xs[1], ys[1], 1),
        (xs[0], ys[3], -1), (xs[1], ys[3], -1),
        (xs[0], ys[4], -1), (xs[1], ys[4], -1),
    ]
    for x, y, orient in pips:
        if orient == 1:
            draw_spade(img, int(x), int(y), 29)
        else:
            tmp = np.zeros_like(img)
            draw_spade(tmp, int(x), int(y), 29)
            local = cv2.warpAffine(tmp, M, (size, size), borderValue=(0, 0, 0))
            m = local.max(axis=2) > 0
            img[m] = local[m]
    return img


def rotate_rgba_90(rgba: np.ndarray, turns: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(rgba, k=turns % 4))


def make_pieces(img):
    h, w = img.shape[:2]
    ph, pw = h // ROWS, w // COLS
    pieces = []
    for r in range(ROWS):
        for c in range(COLS):
            crop = img[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            alpha = np.full(crop.shape[:2], 255, np.uint8)
            pid = r * COLS + c
            pieces.append({
                "id": pid,
                "row": r,
                "col": c,
                "edges": [0, 0, 0, 0],
                "rgba": np.dstack([crop, alpha]),
            })
    return pieces


def scatter(pieces, rng, pad=48):
    rotated = []
    for p in pieces:
        turns = int(rng.integers(0, 4))
        rotated.append((p, turns, rotate_rgba_90(p["rgba"], turns)))

    cell = max(max(r.shape[:2]) for _, _, r in rotated) + pad
    scene = np.zeros((ROWS * cell, COLS * cell, 3), np.uint8)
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
    ap.add_argument("--out", default="data/spade8_stage1_seed00")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "pieces"), exist_ok=True)
    card = make_card(seed=args.seed)
    pieces = make_pieces(card)
    for p in pieces:
        cv2.imwrite(os.path.join(args.out, "pieces", f"piece_{p['id']:03d}.png"), p["rgba"])
    scene, truth = scatter(pieces, rng)
    cv2.imwrite(os.path.join(args.out, "source.png"), card)
    cv2.imwrite(os.path.join(args.out, "scene.png"), scene)
    with open(os.path.join(args.out, "truth.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": "spade8_image_grid", "rows": ROWS, "cols": COLS, "pieces": truth}, f, indent=2)
    print(f"16 kare parca uretildi -> {args.out}")
    print("  kaynak gorsel: maca 8")
    print(f"  scene.png {scene.shape[1]}x{scene.shape[0]}")


if __name__ == "__main__":
    main()
