"""
Sentetik puzzle uretici.

Bir goruntuyu gercekci tab/blank (cikinti/girinti) geometrisiyle keser,
her parcayi ayri PNG olarak kaydeder ve parcalari rastgele dondurup
"masaya dagitilmis" bir sahne goruntusu uretir.

Ground truth (her parcanin gercek grid konumu, donus acisi, kenar tipleri)
JSON olarak yazilir; boylece cozucunun hatalarini kesin olcebilirsin.

Kullanim:
    python -m puzzlebot.synth --rows 4 --cols 6 --out data/run01
"""

from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np

# Kenar tipleri
FLAT = 0
TAB = 1     # disari cikinti
BLANK = -1  # iceri girinti

# Normalize edilmis tab profili: x 0..1 boyunca, y lateral sapma.
# Boyun (neck) daralmasi ve yuvarlak bas -> gercek puzzle silueti.
_TAB_CTRL = np.array([
    [0.00, 0.00], [0.30, 0.00], [0.36, 0.03], [0.33, 0.10],
    [0.36, 0.19], [0.44, 0.24], [0.56, 0.24], [0.64, 0.19],
    [0.67, 0.10], [0.64, 0.03], [0.70, 0.00], [1.00, 0.00],
])
# y'yi 0..1 araligina normalize et: tab_scale artik gercek cikinti oranidir
_TAB_CTRL[:, 1] /= _TAB_CTRL[:, 1].max()


def catmull_rom(points: np.ndarray, samples_per_seg: int = 14) -> np.ndarray:
    """Kontrol noktalarindan gecen puruzsuz egri (Catmull-Rom spline)."""
    p = np.vstack([points[0], points, points[-1]])  # uc noktalari cogalt
    out = []
    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    for i in range(len(p) - 3):
        p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
        out.append(
            0.5 * ((2 * p1)
                   + (-p0 + p2) * t
                   + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                   + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        )
    out.append(p[-2][None, :])
    return np.vstack(out)


def make_seam(a: np.ndarray, b: np.ndarray, kind: int,
              tab_scale: float, rng: np.random.Generator) -> np.ndarray:
    """a -> b arasi TEK kesim egrisi, iki uc noktasi dahil.

    KRITIK: Bu fonksiyon her dikis icin YALNIZCA BIR KEZ cagrilir ve ayni
    dizi iki komsu parcaya da verilir (biri ters cevrilerek). Gercek
    puzzle'da kesim tek bir bicak izidir; tab ile blank birbirinin tam
    tumleyenidir. Sekil eslestirmesini mumkun kilan sey budur.

    ESKI HATA: her parcanin kenari ayri ayri, bagimsiz gurultuyle
    uretiliyordu. Sonuc: eslesen kenarlar birbirinin tumleyeni degildi,
    sadece "benzer sekilli" idi. Sekil skoru rastgele secim kadar kotu
    calisiyordu ve sebep cozucude degil, veri uretimindeydi.
    """
    if kind == FLAT:
        t = np.linspace(0.0, 1.0, 25)[:, None]
        return a + t * (b - a)

    ctrl = _TAB_CTRL.copy()
    # Her dikise kendi "parmak izini" ver: konum, genislik ve yukseklik oynasin
    shift = rng.uniform(-0.05, 0.05)
    ctrl[1:-1, 0] += shift + rng.normal(0, 0.020, len(ctrl) - 2)
    ctrl[1:-1, 1] *= rng.normal(1.0, 0.12)
    ctrl[:, 1] *= kind
    scale = tab_scale * rng.normal(1.0, 0.10)

    curve = catmull_rom(ctrl)

    d = b - a
    L = float(np.linalg.norm(d))
    ux = d / L
    # Goruntu koordinatinda y asagi bakar; saat yonunde gezilen konturda
    # disa dogru normal [dy, -dx]'tir.
    uy = np.array([ux[1], -ux[0]])
    return a + curve[:, 0:1] * L * ux + curve[:, 1:2] * scale * L * uy


def build_seams(rows, cols, pw, ph, rng, tab_scale=0.22):
    """Tum dikisleri bir kez uret.

    H[(r, c)] : yatay dikis, (c*pw, r*ph) -> ((c+1)*pw, r*ph)   soldan saga
    V[(r, c)] : dikey dikis, (c*pw, r*ph) -> (c*pw, (r+1)*ph)   yukaridan asagi
    Dis sinirlar duz.
    """
    H, V = {}, {}
    for r in range(rows + 1):
        for c in range(cols):
            kind = FLAT if r in (0, rows) else int(rng.choice([TAB, BLANK]))
            H[(r, c)] = make_seam(np.array([c * pw, r * ph], float),
                                  np.array([(c + 1) * pw, r * ph], float),
                                  kind, tab_scale, rng)
    for r in range(rows):
        for c in range(cols + 1):
            kind = FLAT if c in (0, cols) else int(rng.choice([TAB, BLANK]))
            V[(r, c)] = make_seam(np.array([c * pw, r * ph], float),
                                  np.array([c * pw, (r + 1) * ph], float),
                                  kind, tab_scale, rng)
    return H, V


def piece_edges(r, c, H, V):
    """Parcanin 4 kenari, saat yonunde: ust, sag, alt, sol.

    Alt ve sol kenarlar komsunun kullandigi dizinin TERSI -- ayni geometri.
    """
    return [H[(r, c)], V[(r, c + 1)], H[(r + 1, c)][::-1], V[(r, c)][::-1]]


def piece_seam_ids(r, c):
    """Her kenarin hangi dikise ait oldugu. Kenar duzeyinde dogrulama icin."""
    return [f"H{r},{c}", f"V{r},{c + 1}", f"H{r + 1},{c}", f"V{r},{c}"]


def classify_edge_geom(edge, centroid, flat_thr=0.09):
    """Kenar tipini GEOMETRIDEN cikarir.

    Tipleri ayri bir tablodan okumak yerine gercek egriden hesapliyoruz;
    boylece ground truth ile goruntu arasinda isaret/konvansiyon uyusmazligi
    imkansiz hale geliyor. (Daha once tam bu yuzden tum etiketler ters cikmisti.)
    """
    a, b = edge[0], edge[-1]
    d = b - a
    L = float(np.linalg.norm(d))
    nrm = np.array([-d[1], d[0]]) / L
    signed = (edge - a) @ nrm
    dev = float(signed[int(np.argmax(np.abs(signed)))])
    if abs(dev) / L < flat_thr:
        return FLAT
    outward = 1.0 if np.dot(nrm, (a + b) / 2 - centroid) > 0 else -1.0
    return TAB if dev * outward > 0 else BLANK


def piece_polygon(r, c, H, V) -> np.ndarray:
    """Kapali kontur, saat yonunde. Son nokta her kenarda atlanir (tekrar)."""
    return np.vstack([e[:-1] for e in piece_edges(r, c, H, V)])


def cut_pieces(img, rows, cols, rng, margin=14):
    ih, iw = img.shape[:2]
    ph, pw = ih / rows, iw / cols
    H, V = build_seams(rows, cols, pw, ph, rng)

    pieces = []
    for r in range(rows):
        for c in range(cols):
            poly = piece_polygon(r, c, H, V)
            ipoly = np.round(poly).astype(np.int32)
            centroid = poly.mean(axis=0)

            mask = np.zeros((ih, iw), np.uint8)
            cv2.fillPoly(mask, [ipoly], 255)

            x, y, w, hh = cv2.boundingRect(ipoly)
            x0, y0 = max(0, x - margin), max(0, y - margin)
            x1, y1 = min(iw, x + w + margin), min(ih, y + hh + margin)

            rgba = np.dstack([img[y0:y1, x0:x1], mask[y0:y1, x0:x1]])

            pieces.append({
                "id": r * cols + c,
                "row": r, "col": c,
                "edges": [classify_edge_geom(e, centroid)
                          for e in piece_edges(r, c, H, V)],
                "seams": piece_seam_ids(r, c),
                "rgba": rgba,
            })
    return pieces


def rotate_rgba(rgba, deg):
    hh, ww = rgba.shape[:2]
    diag = int(math.hypot(hh, ww)) + 4
    canvas = np.zeros((diag, diag, 4), np.uint8)
    oy, ox = (diag - hh) // 2, (diag - ww) // 2
    canvas[oy:oy + hh, ox:ox + ww] = rgba
    M = cv2.getRotationMatrix2D((diag / 2, diag / 2), deg, 1.0)
    return cv2.warpAffine(canvas, M, (diag, diag), flags=cv2.INTER_LINEAR,
                          borderValue=(0, 0, 0, 0))


def scatter(pieces, rng, bg=(60, 90, 40), cols_grid=None, pad=26):
    """Parcalari dondurup zit renkli zemine, ust uste binmeden dagit."""
    n = len(pieces)
    cols_grid = cols_grid or int(math.ceil(math.sqrt(n)))
    rows_grid = int(math.ceil(n / cols_grid))

    rotated = []
    for p in pieces:
        ang = float(rng.uniform(0, 360))
        rotated.append((p, ang, rotate_rgba(p["rgba"], ang)))

    cell = max(max(r.shape[:2]) for _, _, r in rotated) + pad
    W, H = cols_grid * cell, rows_grid * cell
    scene = np.zeros((H, W, 3), np.uint8)
    scene[:] = bg

    order = rng.permutation(n)
    truth = []
    for slot, idx in enumerate(order):
        p, ang, rimg = rotated[idx]
        gr, gc = divmod(slot, cols_grid)
        hh, ww = rimg.shape[:2]
        # Hucre icinde kucuk rastgele kaydirma
        jx = int(rng.integers(-pad // 3, pad // 3 + 1))
        jy = int(rng.integers(-pad // 3, pad // 3 + 1))
        x = gc * cell + (cell - ww) // 2 + jx
        y = gr * cell + (cell - hh) // 2 + jy
        x, y = max(0, min(x, W - ww)), max(0, min(y, H - hh))

        roi = scene[y:y + hh, x:x + ww]
        a = (rimg[:, :, 3:4].astype(np.float32) / 255.0)
        scene[y:y + hh, x:x + ww] = (roi * (1 - a) + rimg[:, :, :3] * a).astype(np.uint8)

        truth.append({
            "id": int(p["id"]), "row": int(p["row"]), "col": int(p["col"]),
            "edges": [int(e) for e in p["edges"]],
            "seams": p["seams"],
            "rotation_deg": round(ang, 2),
            "scene_xy": [int(x + ww / 2), int(y + hh / 2)],
        })
    return scene, truth


def make_test_image(w=900, h=600, seed=0):
    """Bol detayli, ayirt edici bir test goruntusu (harici dosya gerekmez)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for ch in range(3):
        acc = np.zeros((h, w), np.float32)
        for _ in range(6):
            fx, fy = rng.uniform(1, 6), rng.uniform(1, 6)
            ph = rng.uniform(0, 6.28)
            acc += np.sin(2 * np.pi * (fx * xx / w + fy * yy / h) + ph)
        img[:, :, ch] = acc
    img = (img - img.min()) / (np.ptp(img) + 1e-6)
    img = (img * 255).astype(np.uint8)
    # Yerel referans noktalari: renkli daireler ve cizgiler
    for _ in range(40):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.circle(img, (cx, cy), int(rng.integers(8, 34)), col, -1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="Kaynak gorsel (yoksa sentetik uretilir)")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--out", default="data/run01")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    img = cv2.imread(args.image) if args.image else make_test_image(seed=args.seed)
    if img is None:
        raise SystemExit(f"Goruntu okunamadi: {args.image}")

    os.makedirs(os.path.join(args.out, "pieces"), exist_ok=True)
    pieces = cut_pieces(img, args.rows, args.cols, rng)
    for p in pieces:
        cv2.imwrite(os.path.join(args.out, "pieces", f"piece_{p['id']:03d}.png"), p["rgba"])

    scene, truth = scatter(pieces, rng)
    cv2.imwrite(os.path.join(args.out, "source.png"), img)
    cv2.imwrite(os.path.join(args.out, "scene.png"), scene)
    puzzle = {
        "mode": "jigsaw_image_grid",
        "rows": args.rows,
        "cols": args.cols,
        "piece_count": int(args.rows * args.cols),
        "source_asset": args.image,
    }
    with open(os.path.join(args.out, "puzzle.json"), "w") as f:
        json.dump(puzzle, f, indent=2)
    with open(os.path.join(args.out, "truth.json"), "w") as f:
        truth_doc = dict(puzzle)
        truth_doc["pieces"] = truth
        json.dump(truth_doc, f, indent=2)

    print(f"{len(pieces)} parca uretildi -> {args.out}")
    print(f"  scene.png  {scene.shape[1]}x{scene.shape[0]}  (segment.py girdisi)")
    print(f"  truth.json ground truth")


if __name__ == "__main__":
    main()
