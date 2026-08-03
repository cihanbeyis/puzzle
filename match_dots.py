"""
Asama 0b cozucu: 4x4 kirmizi nokta desenli kareler.

Her parca icin 16 nokta deseni ve 4 donus denenir. En dusuk maske farki
hangi desen ise parca o nokta sayisi olarak kabul edilir.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

try:
    from . import match as pm
    from . import synth_dots
except ImportError:
    import match as pm
    import synth_dots


ROWS, COLS = 4, 4
TEMPLATE_SIZE = 160


def order_corners(corners) -> np.ndarray:
    pts = np.asarray(corners, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(d)]
    ordered[3] = pts[np.argmax(d)]
    return ordered


def warp_piece(scene, piece, size=TEMPLATE_SIZE) -> np.ndarray:
    src = order_corners(piece["corners_xy"])
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(scene, M, (size, size), flags=cv2.INTER_LINEAR)


def red_dot_mask(img: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(img)
    mask = ((r.astype(int) > 130) & (r.astype(int) > g.astype(int) + 60) &
            (r.astype(int) > b.astype(int) + 60)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def make_templates(size=TEMPLATE_SIZE):
    templates = {}
    for n in range(1, ROWS * COLS + 1):
        templates[n] = red_dot_mask(synth_dots.draw_dot_square(n, size))
    return templates


def score_binary(a: np.ndarray, b: np.ndarray) -> float:
    b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    return float(np.mean(cv2.absdiff(a, b)) / 255.0)


def classify_piece(scene, piece, templates):
    candidates = []
    crop0 = warp_piece(scene, piece)
    for rot in range(4):
        crop = np.ascontiguousarray(np.rot90(crop0, k=rot))
        mask = red_dot_mask(crop)
        for count, tpl in templates.items():
            candidates.append({"count": count, "rot": rot, "score": score_binary(mask, tpl)})
    candidates.sort(key=lambda x: x["score"])
    return candidates


def solve_dots(pieces: dict, scene: np.ndarray):
    templates = make_templates()
    claims = []
    all_candidates = {}
    for pid, piece in pieces.items():
        cands = classify_piece(scene, piece, templates)
        all_candidates[pid] = cands
        best = cands[0]
        claims.append((best["score"], pid, best["count"], best["rot"]))

    claims.sort(key=lambda x: x[0])
    used_counts = set()
    solution = []
    for score, pid, count, rot in claims:
        if count in used_counts:
            for cand in all_candidates[pid]:
                if cand["count"] not in used_counts:
                    count, rot, score = cand["count"], cand["rot"], cand["score"]
                    break
        used_counts.add(count)
        solution.append({
            "id": pid,
            "component": 0,
            "row": (count - 1) // COLS,
            "col": (count - 1) % COLS,
            "rot": rot,
            "count": count,
            "score": score,
        })
    solution.sort(key=lambda x: x["id"])
    return solution, all_candidates


def emit_trace(run_dir, pieces, solution, all_candidates, trace, top_n=6):
    trace.emit("solver_started", {
        "mode": "dot_squares_1_to_16",
        "rows": ROWS,
        "cols": COLS,
        "piece_count": len(pieces),
    })
    by_pid = {s["id"]: s for s in solution}
    for pid in sorted(pieces):
        sol = by_pid[pid]
        cands = all_candidates[pid]
        rank = next(i for i, c in enumerate(cands, start=1)
                    if c["count"] == sol["count"] and c["rot"] == sol["rot"])
        trace.emit("piece_selected", {
            "piece_id": pid,
            "component_id": 0,
            "reason": "read red dot pattern",
            "candidate_edge": None,
            "candidate_score": sol["score"],
            "centroid": pieces[pid]["centroid"],
            "current_grid_pos": None,
        })
        trace.emit("edge_analyzed", {
            "piece_id": pid,
            "edge_types": pieces[pid]["edge_types"],
            "flat_count": 4,
            "piece_class": "dot_square",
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
                    "other_piece_id": cand["count"],
                    "other_edge": None,
                    "shape_score": 0.0,
                    "color_score": cand["score"],
                    "total_score": cand["score"],
                    "type_compatible": True,
                    "geometric_status": f"dots={cand['count']} rot={cand['rot']}",
                    "rotation": cand["rot"],
                }
                for i, cand in enumerate(cands[:top_n], start=1)
            ],
        })
        for i, cand in enumerate(cands[:min(top_n, rank - 1)], start=1):
            trace.emit("match_rejected", {
                "piece_a": pid,
                "edge_a": None,
                "piece_b": cand["count"],
                "edge_b": None,
                "shape_score": 0.0,
                "color_score": cand["score"],
                "total_score": cand["score"],
                "reason": "dot_template_score_worse",
                "detail": f"candidate dot count {cand['count']} rot {cand['rot']} ranked #{i}; selected rank #{rank}",
                "proposed": {"count": cand["count"], "rot": cand["rot"]},
            })
        trace.emit("match_accepted", {
            "piece_a": pid,
            "edge_a": None,
            "piece_b": sol["count"],
            "edge_b": None,
            "shape_score": 0.0,
            "color_score": sol["score"],
            "total_score": sol["score"],
            "mode": "dot_read",
            "component_a": 0,
            "component_b": 0,
            "matched_direction": f"DOTS_{sol['count']}",
        })
        trace.emit("rotation_applied", {
            "piece_id": pid,
            "from_rot": 0,
            "to_rot": sol["rot"],
            "quarter_turns": sol["rot"],
            "angle_deg": sol["rot"] * 90,
            "reason": f"turn piece until dot pattern {sol['count']} is upright",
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
    ap.add_argument("--out", default="data/dots_stage0_seed00")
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

    solution, all_candidates = solve_dots(pieces, scene)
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

    print(f"16 kirmizi noktali kare cozuldu -> {args.out}")
    for row in sorted(solution, key=lambda x: x["count"]):
        print(f"  {row['count']:2d} nokta: parca {row['id']} -> ({row['row']},{row['col']}) skor={row['score']:.4f}")
    if args.trace:
        print(f"  trace.jsonl -> {trace_path} ({trace.step} olay)")


if __name__ == "__main__":
    main()
