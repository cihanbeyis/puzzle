"""
Sahne goruntusunden parca cikarma.

Yaptigi is:
  1. Zit renkli zeminden parcalari ayirir (segmentasyon)
  2. Her parcanin konturunu ve 4 kosesini bulur
  3. Konturu 4 kenara boler, her kenari FLAT / TAB / BLANK olarak siniflandirir
  4. Her kenar boyunca renk dizisi ornekler (eslestirme icin)

Ciktisi eslestirme asamasinin girdisidir.

Kullanim:
    python -m puzzlebot.segment --scene data/run01/scene.png --out data/run01
"""

from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np

FLAT, TAB, BLANK = 0, 1, -1
EDGE_SAMPLES = 64          # her kenar bu kadar noktaya yeniden orneklenir
FLAT_THRESHOLD = 0.09      # kenar uzunlugunun orani; altindaysa duz kabul
                           # (sentetik veri uzerinde taranarak secildi)
LONG_STRAIGHT_FLAT_THRESHOLD = 0.62
CORNER_REFINE_MAX_SHIFT = 80.0


def segment_scene(scene: np.ndarray, min_area: int = 900):
    """Zeminden parcalari ayirir, kontur listesi dondurur.

    Zemin tek renk ve parcalardan farkli oldugu icin HSV'de zemin rengine
    yakin pikselleri eleyerek maske cikariyoruz. Gercek kamerada bu adim
    isik kalitesine bagli; esik degerini kendi duzeneginle kalibre et.
    """
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)

    # Zemin rengini kenar seridinden tahmin et (parca olmayan bolge)
    border = np.concatenate([
        hsv[:6].reshape(-1, 3), hsv[-6:].reshape(-1, 3),
        hsv[:, :6].reshape(-1, 3), hsv[:, -6:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)

    dh = np.minimum(np.abs(hsv[:, :, 0].astype(int) - bg[0]),
                    180 - np.abs(hsv[:, :, 0].astype(int) - bg[0]))
    ds = np.abs(hsv[:, :, 1].astype(int) - bg[1])
    dv = np.abs(hsv[:, :, 2].astype(int) - bg[2])
    fg = ((dh > 12) | (ds > 55) | (dv > 55)).astype(np.uint8) * 255

    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    # Gurultu blob'larini ele: parcalar benzer alanda olmali
    if len(contours) >= 4:
        med = float(np.median([cv2.contourArea(c) for c in contours]))
        contours = [c for c in contours if cv2.contourArea(c) >= 0.4 * med]
    return contours, fg


def find_corners(contour: np.ndarray) -> np.ndarray:
    """4 kose indeksini bulur. Boru hattinin en kritik ve en kirilgan adimi.

    Yontem: minAreaRect'in 4 kosesine en yakin kontur noktalari. Parcalar
    kabaca kare oldugu icin sasirtici derecede iyi calisiyor.

    NOT: Denenip ELENEN alternatif -- maskeyi asindirip "cekirdek kare"den
    yonelim cikarmak. Sentetik veride hatayi 2'den 6'ya cikardi; blank'ler
    cekirdegi bozuyor. Iyilestirme yapacaksan olcerek yap, sezgiyle degil.

    Bu fonksiyonun sonucu piksel-hassasiyetinde (medyan ~1.6px, kuyrukta
    ~80px'e kadar hata olcduk). refine_corners() bunu ayri bir adimda
    inceltiyor -- ikisini ayri tutmamizin nedeni, bu fonksiyonun 4 koseyi
    KABA ama GUVENILIR sirada bulmasi (refine_corners buna dayaniyor).
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(contour))

    idx = sorted({int(np.argmin(np.linalg.norm(pts - corner, axis=1)))
                  for corner in box})
    if len(idx) != 4:   # nadiren iki kose ayni kontur noktasina duser
        return None
    return np.array(idx)


def _fit_line(pts: np.ndarray):
    """Nokta kumesine PCA ile dogru uydurur: (merkez, yon) dondurur."""
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean)
    return mean, vt[0]


def _line_intersect(pts_a: np.ndarray, pts_b: np.ndarray):
    pa, da = _fit_line(pts_a)
    pb, db = _fit_line(pts_b)
    A = np.stack([da, -db], axis=1)
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    ts = np.linalg.solve(A, pb - pa)
    return pa + ts[0] * da


def refine_corners(contour: np.ndarray, corner_idx: np.ndarray,
                   fit_frac: float = 0.12, min_pts: int = 5,
                   gap_frac: float = 0.04) -> np.ndarray:
    """find_corners'in kaba kose tahminini piksel-alti hassasiyete inceltir.

    Neden calisiyor: synth._TAB_CTRL'de her dikis, koseden cikarken ve
    koseye girerken kirisin ~%30'u kadar DUZ kalir (TAB/BLANK'te bile --
    sadece ortadaki bosun/kafa kismi egilir). Yani her kosenin iki
    yaninda da guvenilir birer duz cizgi parcasi var; bunlara PCA ile
    dogru uydurup kesistirmek, minAreaRect'in TAB cikintisinden saskin
    dusebilen kaba kutusundan cok daha kesin.

    Koseye bitisik birkac piksel atlaniyor (gap_frac): kontur oradaki
    keskin donusu "merdiven" seklinde pikselliyor, bu da dogru uydurmayi
    bozuyor. Uydurulan iki dogru ~90 derece degilse (55-125 disi) o kose
    icin bu inceltmeyi guvenilmez sayip find_corners'in kaba noktasina
    geri donuyoruz -- olcerek: bu guvenlik agi olmadan kuyruktaki en
    kotu hata degismiyordu (~80px), cunku bazi pencereler duz kisim
    yerine kavisli kisma denk geliyor.
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    refined = []
    for k in range(4):
        i = corner_idx[k]
        prev_i, next_i = corner_idx[(k - 1) % 4], corner_idx[(k + 1) % 4]
        seg_in = pts[prev_i:i + 1] if prev_i < i else np.vstack([pts[prev_i:], pts[:i + 1]])
        seg_out = pts[i:next_i + 1] if i < next_i else np.vstack([pts[i:], pts[:next_i + 1]])
        n_in = max(min_pts, int(len(seg_in) * fit_frac))
        n_out = max(min_pts, int(len(seg_out) * fit_frac))
        gap_in, gap_out = int(len(seg_in) * gap_frac), int(len(seg_out) * gap_frac)
        end_in = len(seg_in) - gap_in
        win_in = seg_in[max(0, end_in - n_in):end_in]
        win_out = seg_out[gap_out:gap_out + n_out]

        corner_pt = None
        if len(win_in) >= 3 and len(win_out) >= 3:
            _, da = _fit_line(win_in)
            _, db = _fit_line(win_out)
            ang = math.degrees(math.acos(np.clip(abs(np.dot(da, db)), 0, 1)))
            if 55 < ang < 125:
                corner_pt = _line_intersect(win_in, win_out)
        if corner_pt is None or np.linalg.norm(corner_pt - pts[i]) > CORNER_REFINE_MAX_SHIFT:
            corner_pt = pts[i].copy()
        refined.append(corner_pt)
    return np.array(refined)


def split_edges(contour: np.ndarray, corner_idx: np.ndarray, refined_corners=None):
    """Konturu 4 kenara boler, her birini sabit sayida noktaya orneklendirir.

    refined_corners verilirse, her kenarin BASLANGIC ve BITIS noktasi
    (aradaki egri degil) inceltilmis kose ile degistirilir. Kose hatasi
    kucuk gorunse de (medyan ~1.6px) local_frame'in kiris acisina
    duyarliligi yuzunden sekil skorunu olcerek kirebiliyor -- bkz.
    refine_corners().
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    n = len(pts)
    edges = []
    for k in range(4):
        i, j = corner_idx[k], corner_idx[(k + 1) % 4]
        seg = pts[i:j] if i < j else np.vstack([pts[i:], pts[:j]])
        if len(seg) < 8:
            return None
        if refined_corners is not None:
            a = refined_corners[k].astype(np.float32)
            b = refined_corners[(k + 1) % 4].astype(np.float32)
            seg = np.vstack([a[None, :], seg[1:-1], b[None, :]])
        # Yay uzunluguna gore yeniden ornekle
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
        t = np.linspace(0, d[-1], EDGE_SAMPLES)
        edges.append(np.column_stack([np.interp(t, d, seg[:, 0]),
                                      np.interp(t, d, seg[:, 1])]))
    return edges


def classify_edge(edge: np.ndarray, centroid: np.ndarray):
    """Kenari FLAT / TAB / BLANK olarak siniflandirir.

    Kenarin iki ucunu birlestiren kirise gore en buyuk sapmaya bakiyoruz.
    Sapma kucukse duz; degilse sapmanin yonu merkezden uzaklasiyorsa TAB.
    """
    a, b = edge[0], edge[-1]
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return FLAT, 0.0
    nrm = np.array([-d[1], d[0]]) / L        # kirise dik birim vektor

    signed = (edge - a) @ nrm                # isaretli sapma
    k = int(np.argmax(np.abs(signed)))
    dev = float(signed[k])

    if abs(dev) / L < FLAT_THRESHOLD:
        return FLAT, dev / L

    # Kose tahmini nadiren dis kenarin ucunu tab/blank parcasina kaydirabiliyor.
    # O durumda tum kenarin maksimum sapmasi buyuk gorunur, ama kontur icinde
    # kenar uzunlugunun buyuk bolumunu kaplayan tek bir duz alt-segment vardir.
    approx = cv2.approxPolyDP(edge.astype(np.float32).reshape(-1, 1, 2),
                              0.02 * cv2.arcLength(edge.astype(np.float32).reshape(-1, 1, 2), False),
                              False).reshape(-1, 2)
    if len(approx) >= 2:
        longest = max(float(np.linalg.norm(approx[i + 1] - approx[i]))
                      for i in range(len(approx) - 1))
        if longest / L >= LONG_STRAIGHT_FLAT_THRESHOLD:
            return FLAT, dev / L

    # Normalin disari mi baktigini merkeze gore belirle
    outward = 1.0 if np.dot(nrm, ((a + b) / 2) - centroid) > 0 else -1.0
    return (TAB if dev * outward > 0 else BLANK), dev / L


def sample_edge_colors(scene, edge, centroid, inset=3.0):
    """Kenarin hemen icinden renk dizisi ornekler (Lab uzayinda)."""
    lab = cv2.cvtColor(scene, cv2.COLOR_BGR2Lab)
    H, W = lab.shape[:2]
    inward = centroid - edge
    norms = np.linalg.norm(inward, axis=1, keepdims=True) + 1e-6
    p = edge + (inward / norms) * inset
    xs = np.clip(p[:, 0].round().astype(int), 0, W - 1)
    ys = np.clip(p[:, 1].round().astype(int), 0, H - 1)
    return lab[ys, xs].astype(float)


def analyze(scene: np.ndarray):
    contours, mask = segment_scene(scene)
    results, failed = [], 0

    for pid, c in enumerate(contours):
        ci = find_corners(c)
        if ci is None:
            failed += 1
            continue
        refined = refine_corners(c, ci)
        edges = split_edges(c, ci, refined_corners=refined)
        if edges is None:
            failed += 1
            continue

        M = cv2.moments(c)
        centroid = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])

        types, devs, colors = [], [], []
        for e in edges:
            t, dv = classify_edge(e, centroid)
            types.append(t)
            devs.append(round(dv, 4))
            colors.append(sample_edge_colors(scene, e, centroid))

        results.append({
            "id": pid,
            "centroid": [round(float(v), 1) for v in centroid],
            "area": float(cv2.contourArea(c)),
            "edge_types": types,
            "edge_deviation": devs,
            "corners_xy": refined.tolist(),
            "edges_xy": [e.tolist() for e in edges],
            "edge_colors_lab": [cl.tolist() for cl in colors],
        })

    return results, mask, failed


def draw_overlay(scene, results):
    """Gorsel dogrulama: kenar tipleri renklendirilmis, koseler isaretli."""
    vis = scene.copy()
    palette = {TAB: (0, 0, 255), BLANK: (255, 128, 0), FLAT: (0, 255, 0)}
    for r in results:
        for e, t in zip(r["edges_xy"], r["edge_types"]):
            pts = np.array(e, np.int32)
            cv2.polylines(vis, [pts], False, palette[t], 2)
        for x, y in r["corners_xy"]:
            cv2.circle(vis, (int(x), int(y)), 4, (255, 255, 255), -1)
        cx, cy = r["centroid"]
        flats = sum(1 for t in r["edge_types"] if t == FLAT)
        cv2.putText(vis, f"{r['id']}:{flats}F", (int(cx) - 18, int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", default="data/run01")
    args = ap.parse_args()

    scene = cv2.imread(args.scene)
    if scene is None:
        raise SystemExit(f"Okunamadi: {args.scene}")

    results, mask, failed = analyze(scene)
    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(os.path.join(args.out, "mask.png"), mask)
    cv2.imwrite(os.path.join(args.out, "overlay.png"), draw_overlay(scene, results))

    with open(os.path.join(args.out, "pieces.json"), "w") as f:
        json.dump(results, f, indent=2)

    corner = sum(1 for r in results if sum(1 for t in r["edge_types"] if t == FLAT) == 2)
    border = sum(1 for r in results if sum(1 for t in r["edge_types"] if t == FLAT) == 1)
    print(f"{len(results)} parca bulundu ({failed} kose tespiti basarisiz)")
    print(f"  kose parcasi (2 duz kenar): {corner}")
    print(f"  kenar parcasi (1 duz kenar): {border}")
    print(f"  overlay.png ile gozle dogrula")


if __name__ == "__main__":
    main()
