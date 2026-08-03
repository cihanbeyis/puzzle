"""
match.py'nin cozdugu solution.json'u truth.json ile karsilastirir.

match.py sadece sekil/renkten cozdugu icin cozulen puzzle'in "yukarisi"nin
gercekte hangi yon oldugunu bilemez -- tum cozum 90/180/270 derece donmus
olsa da yapisal olarak dogru olabilir. Bu yuzden her parca kumesini
4 olasi donusten en iyi uyanini secerek truth.json'a hizaliyoruz.

Kullanim:
    python scripts/eval.py data/run01 data/run02 data/run03 data/run04
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from collections import Counter

import cv2
import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from puzzlebot import match as pm  # noqa: E402


def load_json(path):
    with open(path) as f:
        return json.load(f)


def build_id_map(pieces: dict, truth_pieces: list) -> dict:
    """pieces.json'daki id'ler (segment.py'nin konturu bulma sirasi) ile
    truth.json'daki id'ler (synth.py'nin r*cols+c numaralandirmasi) AYNI
    parcayi GOSTERMIYOR -- iki ayri numaralandirma. Ilk yazdigimda ikisini
    dogrudan karsilastirdim ve dogruluk %12.5 cikti; nedeni buydu, algoritma
    degil. Duzeltme: sahnedeki konuma (centroid ~= scene_xy) gore en yakin
    komsu eslesmesi kurup pieces.json id -> truth id haritasi cikariyoruz.
    """
    remaining = list(truth_pieces)
    id_map = {}
    for pid, p in pieces.items():
        cx, cy = p["centroid"]
        best = min(remaining, key=lambda t: (t["scene_xy"][0] - cx) ** 2 + (t["scene_xy"][1] - cy) ** 2)
        id_map[pid] = best["id"]
        remaining.remove(best)
    return id_map


def align_component(pos: dict, truth_by_id: dict):
    """Bir kume icin en iyi (rotasyon, oteleme) hizasini bulur.

    Tek parcalik kumeler (hic eslesme bulunamamis parcalar) icin oteleme
    tek nokta uzerinden serbest oldugundan HER ZAMAN 'dogru' cikar --
    bu yanlis bir olcum olur. O yuzden boyle kumeleri bastan yanlis sayiyoruz:
    coz ucu bu parca hakkinda hicbir yapisal bilgi bulamamis demektir.
    """
    if len(pos) == 1:
        pid = next(iter(pos))
        return 0, {pid: (False, None, None)}

    best = None
    for k in range(4):
        rotated = {pid: pm.rotate_delta(r, c, k) for pid, (r, c) in pos.items()}
        offsets = Counter()
        for pid, (rr, rc) in rotated.items():
            if pid in truth_by_id:
                tr, tc = truth_by_id[pid]
                offsets[(tr - rr, tc - rc)] += 1
        if not offsets:
            continue
        (dr, dc), cnt = offsets.most_common(1)[0]
        if best is None or cnt > best[0]:
            best = (cnt, k, (dr, dc))

    if best is None:
        return 0, {pid: (False, None, None) for pid in pos}

    _, k, (dr, dc) = best
    detail = {}
    correct = 0
    for pid, (r, c) in pos.items():
        rr, rc = pm.rotate_delta(r, c, k)
        pr, pc = rr + dr, rc + dc
        ok = truth_by_id.get(pid) == (pr, pc)
        correct += int(ok)
        detail[pid] = (ok, pr, pc)
    return correct, detail


def evaluate(run_dir: str):
    truth = load_json(os.path.join(run_dir, "truth.json"))
    solution = load_json(os.path.join(run_dir, "solution.json"))
    pieces = pm.load_pieces(os.path.join(run_dir, "pieces.json"))

    id_map = build_id_map(pieces, truth["pieces"])  # pieces.json id -> truth id

    truth_by_id = {p["id"]: (p["row"], p["col"]) for p in truth["pieces"]}
    n = len(truth_by_id)

    by_component = {}
    for row in solution:
        tid = id_map[row["id"]]
        by_component.setdefault(row["component"], {})[tid] = (row["row"], row["col"])

    total_correct = 0
    detail = {}
    for comp_id, pos in by_component.items():
        cnt, comp_detail = align_component(pos, truth_by_id)
        total_correct += cnt
        detail.update(comp_detail)

    n_singletons = sum(1 for pos in by_component.values() if len(pos) == 1)
    n_components = len(by_component)
    return {
        "run_dir": run_dir, "correct": total_correct, "total": n,
        "pct": 100.0 * total_correct / n, "detail": detail,
        "n_components": n_components, "n_singletons": n_singletons,
        "truth": truth, "pieces": pieces, "id_map": id_map,
    }


def render_solved(run_dir: str, result: dict):
    truth = result["truth"]
    rows, cols = truth["rows"], truth["cols"]
    pieces = result["pieces"]
    reverse_map = {tid: pid for pid, tid in result["id_map"].items()}
    scene = cv2.imread(os.path.join(run_dir, "scene.png"))
    if scene is None:
        return None

    cell_px, gap = 130, 6
    canvas = np.full((rows * cell_px + gap, cols * cell_px + gap, 3), 30, np.uint8)

    for p in truth["pieces"]:
        pid, r, c = p["id"], p["row"], p["col"]
        piece = pieces[reverse_map[pid]]
        crop = pm.crop_upright_angle(scene, piece["corners_xy"], piece["centroid"],
                                     -p["rotation_deg"], size=cell_px - 10)
        x, y = c * cell_px + gap, r * cell_px + gap
        canvas[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
        ok = result["detail"].get(pid, (False,))[0]
        color = (0, 200, 0) if ok else (0, 0, 230)
        cv2.rectangle(canvas, (x - 2, y - 2), (x + cell_px - 4, y + cell_px - 4), color, 2)
        cv2.putText(canvas, str(pid), (x + 4, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    out_path = os.path.join(run_dir, "solved.png")
    cv2.imwrite(out_path, canvas)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="data/run01 data/run02 ...")
    args = ap.parse_args()

    results = []
    for run_dir in args.runs:
        r = evaluate(run_dir)
        results.append(r)
        wrong = sorted(pid for pid, (ok, *_ ) in r["detail"].items() if not ok)
        print(f"{run_dir}: {r['correct']}/{r['total']} dogru (%{r['pct']:.1f})"
              f"  [{r['n_components']} kume, {r['n_singletons']} tek-basina parca]")
        if wrong:
            lines = []
            for pid in wrong:
                ok, pr, pc = r["detail"][pid]
                tr, tc = next((p["row"], p["col"]) for p in r["truth"]["pieces"] if p["id"] == pid)
                lines.append(f"    parca {pid}: gercek ({tr},{tc})  bulunan ({pr},{pc})")
            print("  yanlis parcalar:")
            print("\n".join(lines))
        out = render_solved(run_dir, r)
        if out:
            print(f"  solved.png -> {out}")

    if len(results) > 1:
        total_correct = sum(r["correct"] for r in results)
        total_pieces = sum(r["total"] for r in results)
        avg_pct = sum(r["pct"] for r in results) / len(results)
        print(f"\nOZET ({len(results)} kosu): {total_correct}/{total_pieces} dogru, "
              f"ortalama %{avg_pct:.1f}")


if __name__ == "__main__":
    main()
