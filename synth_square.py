"""
Kare puzzle uretici: varsayilan karo 9 iskambil karti.

Bu asama jigsaw sekli kullanmaz. Parcalar karedir, sahneye 0-360 derece
arasinda rastgele dondurulerek dagitilir. Amac, segmentasyon + renk
surekliligiyle grid yerlestirmeyi canli izlenebilir hale getirmektir.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np


def draw_diamond(img, cx, cy, size, color=(20, 20, 220)):
    pts = np.array([[cx, cy - size], [cx + size, cy], [cx, cy + size], [cx - size, cy]], np.int32)
    cv2.fillConvexPoly(img, pts, color)


def make_card(size=600, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (244, 244, 238), np.uint8)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Hafif, yonlu kagit tonu. Karo 9 gorunur kalir ama beyaz alanlar
    # tamamen ayirtsiz olmadigi icin kare eslestirme olculebilir olur.
    tone = 10 * (xx / size) + 7 * (yy / size)
    noise = rng.normal(0, 2.0, (size, size))
    for ch, mul in enumerate([0.9, 1.0, 1.08]):
        img[:, :, ch] = np.clip(img[:, :, ch].astype(float) + mul * tone + noise, 0, 255)

    for off in range(-size, size, 70):
        p1 = (max(0, off), max(0, -off))
        p2 = (min(size - 1, size + off), min(size - 1, size - off))
        cv2.line(img, p1, p2, (232, 226, 214), 2, cv2.LINE_AA)
    cv2.putText(img, "PUZZLEBOT", (235, 565), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (218, 210, 200), 1, cv2.LINE_AA)

    cv2.rectangle(img, (2, 2), (size - 3, size - 3), (20, 20, 20), 10, cv2.LINE_AA)
    margin = 24
    cv2.rectangle(img, (margin, margin), (size - margin, size - margin), (30, 30, 30), 4, cv2.LINE_AA)
    cv2.rectangle(img, (margin + 8, margin + 8), (size - margin - 8, size - margin - 8),
                  (225, 225, 220), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    red = (20, 20, 220)
    cv2.putText(img, "9", (48, 86), font, 1.35, red, 3, cv2.LINE_AA)
    draw_diamond(img, 64, 122, 18, red)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), 180, 1)
    corner = np.zeros_like(img)
    cv2.putText(corner, "9", (48, 86), font, 1.35, red, 3, cv2.LINE_AA)
    draw_diamond(corner, 64, 122, 18, red)
    rot_corner = cv2.warpAffine(corner, M, (size, size), borderValue=(0, 0, 0))
    mask = rot_corner.max(axis=2) > 0
    img[mask] = rot_corner[mask]

    xs = [size * 0.35, size * 0.50, size * 0.65]
    ys = [size * 0.25, size * 0.38, size * 0.50, size * 0.62, size * 0.75]
    pips = [
        (xs[0], ys[0]), (xs[2], ys[0]),
        (xs[0], ys[1]), (xs[2], ys[1]),
        (xs[1], ys[2]),
        (xs[0], ys[3]), (xs[2], ys[3]),
        (xs[0], ys[4]), (xs[2], ys[4]),
    ]
    for x, y in pips:
        draw_diamond(img, int(x), int(y), 32, red)
    return img


def rotate_rgba(rgba, deg):
    h, w = rgba.shape[:2]
    diag = int(math.ceil(math.hypot(w, h)))
    canvas = np.zeros((diag, diag, 4), np.uint8)
    ox = (diag - w) // 2
    oy = (diag - h) // 2
    canvas[oy:oy + h, ox:ox + w] = rgba
    center = (diag / 2, diag / 2)
    M = cv2.getRotationMatrix2D(center, float(deg), 1.0)
    return cv2.warpAffine(
        canvas,
        M,
        (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def cut_square_pieces(img, rows=3, cols=3):
    h, w = img.shape[:2]
    ph, pw = h // rows, w // cols
    pieces = []
    for r in range(rows):
        for c in range(cols):
            crop = img[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            a = np.full(crop.shape[:2], 255, np.uint8)
            pieces.append({
                "id": r * cols + c,
                "row": r,
                "col": c,
                "edges": [0, 0, 0, 0],
                "seams": [f"H{r},{c}", f"V{r},{c+1}", f"H{r+1},{c}", f"V{r},{c}"],
                "rgba": np.dstack([crop, a]),
            })
    return pieces


def scatter(pieces, rng, bg=(60, 90, 40), pad=38):
    n = len(pieces)
    cols_grid = int(math.ceil(math.sqrt(n)))
    rows_grid = int(math.ceil(n / cols_grid))
    rotated = []
    for p in pieces:
        angle = float(rng.uniform(0.0, 360.0))
        rotated.append((p, angle, rotate_rgba(p["rgba"], angle)))

    cell = max(max(r.shape[:2]) for _, _, r in rotated) + pad
    W, H = cols_grid * cell, rows_grid * cell
    scene = np.zeros((H, W, 3), np.uint8)
    scene[:] = bg

    truth = []
    for slot, idx in enumerate(rng.permutation(n)):
        p, angle, rimg = rotated[idx]
        gr, gc = divmod(slot, cols_grid)
        hh, ww = rimg.shape[:2]
        jx = int(rng.integers(-pad // 4, pad // 4 + 1))
        jy = int(rng.integers(-pad // 4, pad // 4 + 1))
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
            "seams": p["seams"],
            "rotation_deg": round(angle, 3),
            "rotation_quarter": None,
            "scene_xy": [int(x + ww / 2), int(y + hh / 2)],
        })
    return scene, truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/square01")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--image", default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "pieces"), exist_ok=True)
    card = cv2.imread(args.image) if args.image else make_card(seed=args.seed)
    if card is None:
        raise SystemExit(f"Goruntu okunamadi: {args.image}")
    pieces = cut_square_pieces(card, args.rows, args.cols)
    for p in pieces:
        cv2.imwrite(os.path.join(args.out, "pieces", f"piece_{p['id']:03d}.png"), p["rgba"])
    scene, truth = scatter(pieces, rng)
    cv2.imwrite(os.path.join(args.out, "source.png"), card)
    cv2.imwrite(os.path.join(args.out, "scene.png"), scene)
    h, w = card.shape[:2]
    puzzle = {
        "mode": "square_image_grid",
        "rows": args.rows,
        "cols": args.cols,
        "piece_count": int(args.rows * args.cols),
        "piece_width": int(w // args.cols),
        "piece_height": int(h // args.rows),
        "source_asset": args.image,
    }
    with open(os.path.join(args.out, "puzzle.json"), "w", encoding="utf-8") as f:
        json.dump(puzzle, f, indent=2)
    with open(os.path.join(args.out, "truth.json"), "w", encoding="utf-8") as f:
        json.dump({**puzzle, "pieces": truth}, f, indent=2)
    print(f"{args.rows * args.cols} kare parca uretildi -> {args.out}")
    print(f"  scene.png {scene.shape[1]}x{scene.shape[0]}")
    print("  kart: karo 9" if not args.image else f"  kaynak: {args.image}")


if __name__ == "__main__":
    main()
