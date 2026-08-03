"""
Asama 1 cozucu: kare parcalardan tek goruntu grid'i kur.

Kimlik isareti yoktur; kararlar kenar renk surekliligiyle verilir.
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


TOP, RIGHT, BOTTOM, LEFT = 0, 1, 2, 3
DIRECTION = {TOP: "NORTH", RIGHT: "EAST", BOTTOM: "SOUTH", LEFT: "WEST"}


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


def warp_rect_piece(scene: np.ndarray, piece: dict, width: int, height: int) -> np.ndarray:
    src = order_corners(piece["corners_xy"])
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(scene, matrix, (width, height), flags=cv2.INTER_LINEAR)


def load_puzzle_config(run_dir):
    path = os.path.join(run_dir, "puzzle.json")
    if not os.path.exists(path):
        raise SystemExit(f"puzzle config yok: {path}")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    rows, cols = int(cfg["rows"]), int(cfg["cols"])
    return (
        rows,
        cols,
        cfg.get("mode", "image_grid"),
        int(cfg["piece_width"]),
        int(cfg["piece_height"]),
    )


def resample_line(line: np.ndarray, n: int = 160) -> np.ndarray:
    if line.shape[0] == n:
        return line
    return cv2.resize(line.reshape(1, line.shape[0], line.shape[1]), (n, 1),
                      interpolation=cv2.INTER_LINEAR).reshape(n, line.shape[1])


def edge_for_dir(rot: int, direction: int) -> int:
    return (rot - direction) % 4


def edge_color(pieces, pid, rot, direction):
    return pieces[pid]["edge_colors_lab"][edge_for_dir(rot, direction)]


def pair_score(pieces, pid_a, rot_a, dir_a, pid_b, rot_b):
    if "_crop_lab" in pieces[pid_a] and "_crop_lab" in pieces[pid_b]:
        a = np.ascontiguousarray(np.rot90(pieces[pid_a]["_crop_lab"], k=rot_a))
        b = np.ascontiguousarray(np.rot90(pieces[pid_b]["_crop_lab"], k=rot_b))
        if dir_a == RIGHT:
            ae, ap = a[:, -1, :], a[:, -2, :]
            be, bn = b[:, 0, :], b[:, 1, :]
        elif dir_a == LEFT:
            ae, ap = a[:, 0, :], a[:, 1, :]
            be, bn = b[:, -1, :], b[:, -2, :]
        elif dir_a == BOTTOM:
            ae, ap = a[-1, :, :], a[-2, :, :]
            be, bn = b[0, :, :], b[1, :, :]
        else:
            ae, ap = a[0, :, :], a[1, :, :]
            be, bn = b[-1, :, :], b[-2, :, :]
        ae, ap, be, bn = (resample_line(x) for x in (ae, ap, be, bn))
        # DENENIP OLCULDU: sadece iki kenarin rengini esit kabul etmek,
        # beyaz alanlari yanlis eslestirdi (seed 0: %18.8). Bu metrik iki
        # taraftaki son iki pikselden renk/cizgi devamini tahmin eder; dogru
        # 24 komsulugun 24'u top-1 cikti.
        e1 = 2 * ae - ap - be
        e2 = 2 * be - bn - ae
        return float(np.mean(np.sqrt(np.sum(e1 * e1, axis=1))) +
                     np.mean(np.sqrt(np.sum(e2 * e2, axis=1))))
    return pm.color_distance(edge_color(pieces, pid_a, rot_a, dir_a),
                             edge_color(pieces, pid_b, rot_b, (dir_a + 2) % 4))


def border_score(pieces, pid, rot, direction):
    strips = pieces[pid].get("_strips")
    if strips is not None:
        colors = strips[(rot, direction)]
        return float(np.mean(colors[:, :, 0]))
    colors = edge_color(pieces, pid, rot, direction)
    # Maca kartin disinda siyah cerceve var. Dusuk L daha iyi.
    return float(np.mean(colors[:, 0]))


def attach_image_strips(pieces, scene, piece_width=128, piece_height=128, band=12):
    for piece in pieces.values():
        crop = warp_rect_piece(scene, piece, piece_width, piece_height)
        piece["_crop_lab"] = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        strips = {}
        for rot in range(4):
            img = np.ascontiguousarray(np.rot90(crop, k=rot))
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
            strips[(rot, TOP)] = lab[:band, :, :]
            strips[(rot, RIGHT)] = lab[:, -band:, :]
            strips[(rot, BOTTOM)] = lab[-band:, :, :]
            strips[(rot, LEFT)] = lab[:, :band, :]
        piece["_strips"] = strips


def precompute_pair_scores(pieces):
    scores = {}
    ids = list(pieces)
    for a in ids:
        for b in ids:
            if a == b:
                continue
            for ra in range(4):
                for rb in range(4):
                    scores[(a, ra, RIGHT, b, rb)] = pair_score(pieces, a, ra, RIGHT, b, rb)
                    scores[(a, ra, BOTTOM, b, rb)] = pair_score(pieces, a, ra, BOTTOM, b, rb)
    return scores


def incremental_score(grid, rows, cols, pieces, pair_scores, r, c, pid, rot, border_weight=0.45):
    score = 0.0
    details = []
    idx = r * cols + c
    if r > 0 and grid[idx - cols] is not None:
        up_pid, up_rot = grid[idx - cols]
        s = pair_scores[(up_pid, up_rot, BOTTOM, pid, rot)]
        score += s
        details.append({"kind": "neighbor", "piece": up_pid, "dir": "NORTH", "score": s})
    if c > 0 and grid[idx - 1] is not None:
        left_pid, left_rot = grid[idx - 1]
        s = pair_scores[(left_pid, left_rot, RIGHT, pid, rot)]
        score += s
        details.append({"kind": "neighbor", "piece": left_pid, "dir": "WEST", "score": s})
    for on_border, direction, name in [
        (r == 0, TOP, "TOP_BORDER"),
        (c == cols - 1, RIGHT, "RIGHT_BORDER"),
        (r == rows - 1, BOTTOM, "BOTTOM_BORDER"),
        (c == 0, LEFT, "LEFT_BORDER"),
    ]:
        if on_border:
            s = border_weight * border_score(pieces, pid, rot, direction)
            score += s
            details.append({"kind": "border", "piece": None, "dir": name, "score": s})
    return score, details


def solve_grid(pieces, rows, cols, beam_width=8000, border_weight=0.0):
    pair_scores = precompute_pair_scores(pieces)
    ids = list(pieces)
    empty = tuple([None] * (rows * cols))
    beam = [(0.0, empty, frozenset())]
    step_stats = []

    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        next_states = []
        for score, grid, used in beam:
            for pid in ids:
                if pid in used:
                    continue
                for rot in range(4):
                    inc, _ = incremental_score(grid, rows, cols, pieces, pair_scores, r, c, pid, rot, border_weight)
                    ng = list(grid)
                    ng[idx] = (pid, rot)
                    next_states.append((score + inc, tuple(ng), used | {pid}))
        next_states.sort(key=lambda x: x[0])
        beam = next_states[:beam_width]
        step_stats.append({"idx": idx, "expanded": len(next_states), "kept": len(beam), "best": beam[0][0]})
    return beam[0][1], beam[0][0], pair_scores, step_stats


def candidate_comparisons(grid, rows, cols, r, c, pid, rot, details):
    out = []
    for d in details:
        if d["kind"] != "neighbor":
            out.append({
                "kind": "border",
                "candidate_piece": pid,
                "candidate_rot": rot,
                "candidate_edge": {"TOP_BORDER": TOP, "RIGHT_BORDER": RIGHT, "BOTTOM_BORDER": BOTTOM, "LEFT_BORDER": LEFT}[d["dir"]],
                "border": d["dir"],
                "score": d["score"],
            })
            continue
        if d["dir"] == "NORTH":
            neighbor_idx = (r - 1) * cols + c
            neighbor_dir = BOTTOM
            candidate_dir = TOP
        else:
            neighbor_idx = r * cols + c - 1
            neighbor_dir = RIGHT
            candidate_dir = LEFT
        neighbor_pid, neighbor_rot = grid[neighbor_idx]
        out.append({
            "kind": "neighbor",
            "neighbor_piece": neighbor_pid,
            "neighbor_rot": neighbor_rot,
            "neighbor_edge": edge_for_dir(neighbor_rot, neighbor_dir),
            "candidate_piece": pid,
            "candidate_rot": rot,
            "candidate_edge": edge_for_dir(rot, candidate_dir),
            "side": d["dir"],
            "score": d["score"],
        })
    return out


def candidates_for_cell(grid, used, rows, cols, pieces, pair_scores, r, c, border_weight=0.0):
    out = []
    for pid in pieces:
        if pid in used:
            continue
        for rot in range(4):
            inc, details = incremental_score(grid, rows, cols, pieces, pair_scores, r, c, pid, rot, border_weight)
            out.append({
                "piece_id": pid,
                "rot": rot,
                "score": inc,
                "details": details,
                "comparisons": candidate_comparisons(grid, rows, cols, r, c, pid, rot, details),
            })
    out.sort(key=lambda x: x["score"])
    return out


def write_solution(run_dir, grid, rows, cols):
    sol = []
    for idx, (pid, rot) in enumerate(grid):
        r, c = divmod(idx, cols)
        sol.append({"id": pid, "component": 0, "row": r, "col": c, "rot": rot})
    sol.sort(key=lambda x: x["id"])
    with open(os.path.join(run_dir, "solution.json"), "w", encoding="utf-8") as f:
        json.dump(sol, f, indent=2)


def emit_trace(run_dir, pieces, grid, rows, cols, mode, total_score, pair_scores, trace, top_n=8, border_weight=0.0):
    trace.emit("solver_started", {
        "mode": mode,
        "rows": rows,
        "cols": cols,
        "piece_count": len(pieces),
        "score": total_score,
    })
    partial = [None] * (rows * cols)
    used = set()
    for idx, (pid, rot) in enumerate(grid):
        r, c = divmod(idx, cols)
        cands = candidates_for_cell(partial, used, rows, cols, pieces, pair_scores, r, c, border_weight)
        selected_rank = next(i for i, cand in enumerate(cands, start=1)
                             if cand["piece_id"] == pid and cand["rot"] == rot)
        selected = cands[selected_rank - 1]
        trace.emit("piece_selected", {
            "piece_id": pid,
            "component_id": 0,
            "reason": f"fill image grid cell ({r},{c}) by edge continuity",
            "candidate_edge": None,
            "candidate_score": selected["score"],
            "centroid": pieces[pid]["centroid"],
            "current_grid_pos": None,
        })
        trace.emit("edge_analyzed", {
            "piece_id": pid,
            "edge_types": pieces[pid]["edge_types"],
            "flat_count": 4,
            "piece_class": "image_square",
            "edges": [{"edge": k, "type": "FLAT", "deviation": pieces[pid]["edge_deviation"][k]}
                      for k in range(4)],
        })
        trace.emit("candidates_ranked", {
            "piece_id": pid,
            "edge": None,
            "top_n": top_n,
            "candidates": [
                {"rank": i, "other_piece_id": cand["piece_id"], "other_edge": None,
                 "shape_score": 0.0, "color_score": cand["score"], "total_score": cand["score"],
                 "type_compatible": True,
                 "geometric_status": f"cell=({r},{c}) rot={cand['rot']}",
                 "rotation": cand["rot"],
                 "comparisons": cand["comparisons"]}
                for i, cand in enumerate(cands[:top_n], start=1)
            ],
        })
        for i, cand in enumerate(cands[:min(top_n, selected_rank - 1)], start=1):
            trace.emit("match_rejected", {
                "piece_a": cand["piece_id"], "edge_a": cand["comparisons"][0]["candidate_edge"] if cand["comparisons"] else None,
                "piece_b": pid, "edge_b": None,
                "shape_score": 0.0,
                "color_score": cand["score"],
                "total_score": cand["score"],
                "reason": "not_best_image_continuity",
                "detail": f"candidate rank #{i} for cell ({r},{c}); selected rank #{selected_rank}",
                "proposed": {"row": r, "col": c, "rot": cand["rot"]},
                "comparisons": cand["comparisons"],
            })
        trace.emit("match_accepted", {
            "piece_a": pid,
            "edge_a": selected["comparisons"][0]["candidate_edge"] if selected["comparisons"] else None,
            "piece_b": pid,
            "edge_b": None,
            "shape_score": 0.0,
            "color_score": selected["score"],
            "total_score": selected["score"],
            "mode": "image_continuity",
            "component_a": 0,
            "component_b": 0,
            "matched_direction": f"CELL_{r}_{c}",
            "comparisons": selected["comparisons"],
        })
        trace.emit("rotation_applied", {
            "piece_id": pid,
            "from_rot": 0,
            "to_rot": rot,
            "quarter_turns": rot,
            "angle_deg": rot * 90,
            "reason": f"orient piece for image continuity at cell ({r},{c})",
        })
        partial[idx] = (pid, rot)
        used.add(pid)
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
        "score": total_score,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/spade8_stage1_seed00")
    ap.add_argument("--beam-width", type=int, default=8000)
    ap.add_argument("--trace", dest="trace", action="store_true", default=True)
    ap.add_argument("--no-trace", dest="trace", action="store_false")
    ap.add_argument("--trace-path", default=None)
    ap.add_argument("--candidate-top-n", type=int, default=8)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--border-weight", type=float, default=0.0)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()

    rows, cols, mode, piece_width, piece_height = load_puzzle_config(args.out)
    if args.mode:
        mode = args.mode
    pieces = pm.load_pieces(os.path.join(args.out, "pieces.json"))
    scene = cv2.imread(os.path.join(args.out, "scene.png"))
    if scene is None:
        raise SystemExit(f"scene okunamadi: {args.out}")
    attach_image_strips(pieces, scene, piece_width, piece_height)

    grid, score, pair_scores, _ = solve_grid(pieces, rows, cols, args.beam_width, args.border_weight)
    write_solution(args.out, grid, rows, cols)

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
        emit_trace(args.out, pieces, grid, rows, cols, mode, score, pair_scores, trace,
                   args.candidate_top_n, args.border_weight)
    finally:
        trace.close()

    print(f"{rows}x{cols} gorsel puzzle cozuldu -> {args.out}")
    print(f"  beam score: {score:.2f}")
    print("  solution.json yazildi")
    if args.trace:
        print(f"  trace.jsonl -> {trace_path} ({trace.step} olay)")


if __name__ == "__main__":
    main()
