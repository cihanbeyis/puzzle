"""
Asama 1 cozucu: bilinen kaynak gorseline gore kare parcayi yerine koy.

Her parca 4 olasi dondurmede kaynak gorselin 16 hucresiyle piksel piksel
karsilastirilir. Dusuk skor daha iyi eslesmedir.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

try:
    from . import match as pm
except ImportError:
    import match as pm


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


def warp_square_piece(scene: np.ndarray, piece: dict, size: int) -> np.ndarray:
    src = order_corners(piece["corners_xy"])
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(scene, matrix, (size, size), flags=cv2.INTER_LINEAR)


def load_puzzle_info(run_dir: str):
    with open(os.path.join(run_dir, "puzzle.json"), encoding="utf-8") as f:
        puzzle = json.load(f)
    return int(puzzle["rows"]), int(puzzle["cols"]), puzzle.get("mode", "template_image_grid")


def source_cells(source: np.ndarray, rows: int, cols: int, size: int):
    h, w = source.shape[:2]
    ph, pw = h // rows, w // cols
    cells = []
    for r in range(rows):
        for c in range(cols):
            crop = source[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            cells.append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
    return cells


def image_score(a: np.ndarray, b: np.ndarray) -> float:
    lab_a = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = lab_a - lab_b
    return float(np.mean(np.sqrt(np.sum(diff * diff, axis=2))))


def score_all(pieces: dict, scene: np.ndarray, cells: list[np.ndarray], piece_size: int):
    costs = {}
    crops = {}
    for pid, piece in pieces.items():
        base = warp_square_piece(scene, piece, piece_size)
        crops[pid] = base
        for rot in range(4):
            rotated = np.ascontiguousarray(np.rot90(base, k=rot))
            for cell_idx, cell in enumerate(cells):
                costs[(pid, cell_idx, rot)] = image_score(rotated, cell)
    return costs, crops


def solve_assignment(pieces: dict, rows: int, cols: int, costs: dict):
    ids = list(pieces)
    n = rows * cols
    dp = {0: (0.0, [])}
    for pid in ids:
        ndp = {}
        for mask, (score, path) in dp.items():
            for cell_idx in range(n):
                bit = 1 << cell_idx
                if mask & bit:
                    continue
                best_rot, best_cost = min(
                    ((rot, costs[(pid, cell_idx, rot)]) for rot in range(4)),
                    key=lambda x: x[1],
                )
                new_mask = mask | bit
                new_score = score + best_cost
                if new_mask not in ndp or new_score < ndp[new_mask][0]:
                    ndp[new_mask] = (new_score, path + [(pid, cell_idx, best_rot, best_cost)])
        dp = ndp
    return dp[(1 << n) - 1]


def write_solution(run_dir: str, rows: int, cols: int, assignment):
    sol = []
    for pid, cell_idx, rot, _score in assignment:
        r, c = divmod(cell_idx, cols)
        sol.append({"id": pid, "component": 0, "row": r, "col": c, "rot": rot})
    sol.sort(key=lambda x: x["id"])
    with open(os.path.join(run_dir, "solution.json"), "w", encoding="utf-8") as f:
        json.dump(sol, f, indent=2)


def emit_trace(run_dir, pieces, rows, cols, mode, assignment, costs, trace, top_n=8):
    trace.emit("solver_started", {
        "mode": mode,
        "rows": rows,
        "cols": cols,
        "piece_count": len(pieces),
        "score": sum(x[3] for x in assignment),
    })
    by_pid = {pid: (cell_idx, rot, score) for pid, cell_idx, rot, score in assignment}
    placed = {}
    for pid in pieces:
        cell_idx, rot, selected_score = by_pid[pid]
        r, c = divmod(cell_idx, cols)
        trace.emit("piece_selected", {
            "piece_id": pid,
            "component_id": 0,
            "reason": "compare piece image with every source cell",
            "candidate_edge": None,
            "candidate_score": selected_score,
            "centroid": pieces[pid]["centroid"],
            "current_grid_pos": None,
        })
        trace.emit("edge_analyzed", {
            "piece_id": pid,
            "edge_types": pieces[pid]["edge_types"],
            "flat_count": 4,
            "piece_class": "known_image_square",
            "edges": [{"edge": k, "type": "FLAT", "deviation": pieces[pid]["edge_deviation"][k]} for k in range(4)],
        })
        candidates = []
        rank = 1
        for other_cell in range(rows * cols):
            rr, cc = divmod(other_cell, cols)
            for other_rot in range(4):
                candidates.append({
                    "rank": 0,
                    "other_piece_id": pid,
                    "other_edge": None,
                    "cell_index": other_cell,
                    "shape_score": 0.0,
                    "color_score": costs[(pid, other_cell, other_rot)],
                    "total_score": costs[(pid, other_cell, other_rot)],
                    "type_compatible": True,
                    "geometric_status": f"cell=({rr},{cc}) rot={other_rot}",
                    "rotation": other_rot,
                })
        candidates.sort(key=lambda x: x["total_score"])
        for cand in candidates:
            cand["rank"] = rank
            rank += 1
        selected_rank = next(
            c["rank"] for c in candidates
            if c["cell_index"] == cell_idx and int(c["rotation"]) == int(rot)
        )
        trace.emit("candidates_ranked", {
            "piece_id": pid,
            "edge": None,
            "top_n": top_n,
            "uses_source_image": True,
            "candidates": candidates[:top_n],
        })
        for cand in candidates[:min(top_n, selected_rank - 1)]:
            proposed = cand["geometric_status"].replace("cell=(", "").replace(")", "").replace(" rot=", ",").split(",")
            trace.emit("match_rejected", {
                "piece_a": pid,
                "edge_a": None,
                "piece_b": pid,
                "edge_b": None,
                "shape_score": 0.0,
                "color_score": cand["total_score"],
                "total_score": cand["total_score"],
                "reason": "image_template_score_worse",
                "detail": "kaynak gorsel hucresiyle piksel farki daha yuksek",
                "proposed": {"row": int(proposed[0]), "col": int(proposed[1]), "rot": int(proposed[2])},
            })
        trace.emit("match_accepted", {
            "piece_a": pid,
            "edge_a": None,
            "piece_b": pid,
            "edge_b": None,
            "shape_score": 0.0,
            "color_score": selected_score,
            "total_score": selected_score,
            "mode": "image_template",
            "component_a": 0,
            "component_b": 0,
            "matched_direction": f"CELL_{r}_{c}",
        })
        trace.emit("rotation_applied", {
            "piece_id": pid,
            "from_rot": 0,
            "to_rot": rot,
            "quarter_turns": rot,
            "angle_deg": rot * 90,
            "reason": f"source image cell ({r},{c}) ile ayni yone getir",
        })
        placed[pid] = (r, c, rot)
        trace.emit("piece_placed", {
            "piece_id": pid,
            "component_id": 0,
            "grid_pos": {"row": r, "col": c, "rot": rot},
            "placed_next_to": None,
            "component_bounds": {"min_row": 0, "max_row": rows - 1, "min_col": 0, "max_col": cols - 1},
        })
    trace.emit("solver_finished", {
        "accepted": rows * cols,
        "rejected": 0,
        "components": 1,
        "largest_component": rows * cols,
        "solution_path": os.path.join(run_dir, "solution.json"),
        "score": sum(x[3] for x in assignment),
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/queen_spades_stage1_seed00")
    ap.add_argument("--piece-size", type=int, default=96)
    ap.add_argument("--trace", dest="trace", action="store_true", default=True)
    ap.add_argument("--no-trace", dest="trace", action="store_false")
    ap.add_argument("--trace-path", default=None)
    ap.add_argument("--candidate-top-n", type=int, default=8)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()

    rows, cols, mode = load_puzzle_info(args.out)
    pieces = pm.load_pieces(os.path.join(args.out, "pieces.json"))
    scene = cv2.imread(os.path.join(args.out, "scene.png"))
    source = cv2.imread(os.path.join(args.out, "source.png"))
    if scene is None:
        raise SystemExit(f"scene okunamadi: {args.out}")
    if source is None:
        raise SystemExit(f"source okunamadi: {args.out}")

    cells = source_cells(source, rows, cols, args.piece_size)
    costs, _ = score_all(pieces, scene, cells, args.piece_size)
    score, assignment = solve_assignment(pieces, rows, cols, costs)
    write_solution(args.out, rows, cols, assignment)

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
        emit_trace(args.out, pieces, rows, cols, mode, assignment, costs, trace, args.candidate_top_n)
    finally:
        trace.close()

    print(f"{rows}x{cols} kaynak gorsel puzzle cozuldu -> {args.out}")
    print(f"  template score: {score:.2f}")
    print("  solution.json yazildi")
    if args.trace:
        print(f"  trace.jsonl -> {trace_path} ({trace.step} olay)")


if __name__ == "__main__":
    main()
