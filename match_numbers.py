"""
Asama 0 cozucu: ortasinda 1..9 rakami olan 9 ayni renk kare.

Her parca icin 4 olasi yon denenir, rakam sablon eslestirmeyle okunur.
Okunan rakam n ise hedef grid konumu ((n-1)//3, (n-1)%3)'tir.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

try:
    from . import match as pm
    from . import synth_numbers
except ImportError:
    import match as pm
    import synth_numbers


ROWS, COLS = 3, 3
TEMPLATE_SIZE = 160


def normalize_digit_image(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # Rakam koyu, kare zemini acik. Binary ters: rakam beyaz.
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = bw.shape
    m = int(0.18 * min(h, w))
    return bw[m:h - m, m:w - m]


def make_templates(size=TEMPLATE_SIZE):
    templates = {}
    for n in range(1, 10):
        img = synth_numbers.draw_number_square(n, size)
        templates[n] = normalize_digit_image(img)
    return templates


def order_corners(corners) -> np.ndarray:
    pts = np.asarray(corners, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), np.float32)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    ordered[1] = pts[np.argmin(d)]  # top-right
    ordered[3] = pts[np.argmax(d)]  # bottom-left
    return ordered


def warp_piece(scene, piece, size=TEMPLATE_SIZE) -> np.ndarray:
    src = order_corners(piece["corners_xy"])
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(scene, M, (size, size), flags=cv2.INTER_LINEAR)


def score_binary(a: np.ndarray, b: np.ndarray) -> float:
    b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.absdiff(a, b)) / 255.0)


def classify_piece(scene, piece, templates):
    candidates = []
    crop0 = warp_piece(scene, piece)
    for rot in range(4):
        crop = np.ascontiguousarray(np.rot90(crop0, k=rot))
        norm = normalize_digit_image(crop)
        for n, tpl in templates.items():
            candidates.append({
                "number": n,
                "rot": rot,
                "score": score_binary(norm, tpl),
            })
    candidates.sort(key=lambda x: x["score"])
    return candidates


def solve_numbers(run_dir: str, pieces: dict, scene: np.ndarray):
    templates = make_templates()
    claims = []
    all_candidates = {}
    for pid, piece in pieces.items():
        cands = classify_piece(scene, piece, templates)
        all_candidates[pid] = cands
        best = cands[0]
        claims.append((best["score"], pid, best["number"], best["rot"]))

    # Ayni rakam iki kez okunursa global en iyi benzersiz atamayi sec.
    claims.sort(key=lambda x: x[0])
    used_numbers = set()
    solution = []
    for score, pid, number, rot in claims:
        if number in used_numbers:
            # Bu asama basit; conflict varsa siradaki en iyi bos rakama dus.
            for cand in all_candidates[pid]:
                if cand["number"] not in used_numbers:
                    number, rot, score = cand["number"], cand["rot"], cand["score"]
                    break
        used_numbers.add(number)
        solution.append({
            "id": pid,
            "component": 0,
            "row": (number - 1) // COLS,
            "col": (number - 1) % COLS,
            "rot": rot,
            "number": number,
            "score": score,
        })
    solution.sort(key=lambda x: x["id"])
    return solution, all_candidates


def emit_trace(run_dir, pieces, solution, all_candidates, trace, top_n=6):
    trace.emit("solver_started", {
        "mode": "number_squares_1_to_9",
        "rows": ROWS,
        "cols": COLS,
        "piece_count": len(pieces),
    })
    by_pid = {s["id"]: s for s in solution}
    for pid in sorted(pieces):
        sol = by_pid[pid]
        cands = all_candidates[pid]
        rank = next(i for i, c in enumerate(cands, start=1)
                    if c["number"] == sol["number"] and c["rot"] == sol["rot"])
        trace.emit("piece_selected", {
            "piece_id": pid,
            "component_id": 0,
            "reason": "read centered digit",
            "candidate_edge": None,
            "candidate_score": sol["score"],
            "centroid": pieces[pid]["centroid"],
            "current_grid_pos": None,
        })
        trace.emit("edge_analyzed", {
            "piece_id": pid,
            "edge_types": pieces[pid]["edge_types"],
            "flat_count": 4,
            "piece_class": "number_square",
            "edges": [{"edge": k, "type": "FLAT", "deviation": pieces[pid]["edge_deviation"][k]}
                      for k in range(4)],
        })
        trace.emit("candidates_ranked", {
            "piece_id": pid,
            "edge": None,
            "top_n": top_n,
            "candidates": [
                {
                    "rank": i,
                    "other_piece_id": cand["number"],
                    "other_edge": None,
                    "shape_score": 0.0,
                    "color_score": cand["score"],
                    "total_score": cand["score"],
                    "type_compatible": True,
                    "geometric_status": f"digit={cand['number']} rot={cand['rot']}",
                    "rotation": cand["rot"],
                }
                for i, cand in enumerate(cands[:top_n], start=1)
            ],
        })
        for i, cand in enumerate(cands[:min(top_n, rank - 1)], start=1):
            trace.emit("match_rejected", {
                "piece_a": pid,
                "edge_a": None,
                "piece_b": cand["number"],
                "edge_b": None,
                "shape_score": 0.0,
                "color_score": cand["score"],
                "total_score": cand["score"],
                "reason": "digit_template_score_worse",
                "detail": f"candidate digit {cand['number']} rot {cand['rot']} ranked #{i}; selected rank #{rank}",
                "proposed": {"number": cand["number"], "rot": cand["rot"]},
            })
        trace.emit("match_accepted", {
            "piece_a": pid,
            "edge_a": None,
            "piece_b": sol["number"],
            "edge_b": None,
            "shape_score": 0.0,
            "color_score": sol["score"],
            "total_score": sol["score"],
            "mode": "digit_read",
            "component_a": 0,
            "component_b": 0,
            "matched_direction": f"NUMBER_{sol['number']}",
        })
        trace.emit("rotation_applied", {
            "piece_id": pid,
            "from_rot": 0,
            "to_rot": sol["rot"],
            "quarter_turns": sol["rot"],
            "angle_deg": sol["rot"] * 90,
            "reason": f"turn piece until digit {sol['number']} is upright",
        })
        trace.emit("piece_placed", {
            "piece_id": pid,
            "component_id": 0,
            "grid_pos": {"row": sol["row"], "col": sol["col"], "rot": sol["rot"]},
            "placed_next_to": None,
            "component_bounds": {"min_row": 0, "max_row": ROWS - 1, "min_col": 0, "max_col": COLS - 1},
        })
    trace.emit("solver_finished", {
        "accepted": len(solution),
        "rejected": 0,
        "components": 1,
        "largest_component": len(solution),
        "solution_path": os.path.join(run_dir, "solution.json"),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/numbers_stage0_seed00")
    ap.add_argument("--trace", dest="trace", action="store_true", default=True)
    ap.add_argument("--no-trace", dest="trace", action="store_false")
    ap.add_argument("--trace-path", default=None)
    ap.add_argument("--candidate-top-n", type=int, default=6)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()

    pieces = pm.load_pieces(os.path.join(args.out, "pieces.json"))
    scene = cv2.imread(os.path.join(args.out, "scene.png"))
    if scene is None:
        raise SystemExit(f"scene okunamadi: {args.out}")

    solution, all_candidates = solve_numbers(args.out, pieces, scene)
    with open(os.path.join(args.out, "solution.json"), "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in row.items() if k != "score"} for row in solution], f, indent=2)

    live_sink = None
    if args.live:
        try:
            from . import viz
        except ImportError:
            import viz
        live_sink = viz.LiveTraceWindow(args.out, pieces, scene, start_paused=True)

    trace_path = args.trace_path or os.path.join(args.out, "trace.jsonl")
    trace = pm.TraceLogger(trace_path if args.trace else None, args.out, live_sink)
    try:
        emit_trace(args.out, pieces, solution, all_candidates, trace, args.candidate_top_n)
    finally:
        trace.close()

    print(f"9 numarali kare cozuldu -> {args.out}")
    for row in sorted(solution, key=lambda x: x["number"]):
        print(f"  sayi {row['number']}: parca {row['id']} -> ({row['row']},{row['col']}) skor={row['score']:.4f}")
    if args.trace:
        print(f"  trace.jsonl -> {trace_path} ({trace.step} olay)")


if __name__ == "__main__":
    main()
