"""
3x3 kare puzzle cozucu.

Jigsaw sekli yoktur; tum kararlar edge renk surekliligiyle verilir. Arama
kucuk oldugu icin grid row-major doldurulur ve beam search ile en dusuk
komsuluk skorlu yerlesim secilir. Cozumden sonra karar yolu trace.jsonl'e
yazilir; --live ayni olaylari anlik oynatir.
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


ROWS, COLS = 3, 3
TOP, RIGHT, BOTTOM, LEFT = 0, 1, 2, 3


def edge_for_dir(rot: int, direction: int) -> int:
    # segment.py konturu OpenCV'den geldigi sirada boler; kare sahnelerde bu
    # sira pratikte grid yonlerine ters el ile denk geliyor. Once (rot+d)%4
    # denendi: eval'da 3x3 cozum transpozisyon/ayna cikti. Bu asamada bunu
    # olcerek degistiriyoruz.
    return (rot - direction) % 4


def pair_score(pieces, pid_a, rot_a, dir_a, pid_b, rot_b):
    edge_a = edge_for_dir(rot_a, dir_a)
    edge_b = edge_for_dir(rot_b, (dir_a + 2) % 4)
    return pm.color_distance(pieces[pid_a]["edge_colors_lab"][edge_a],
                             pieces[pid_b]["edge_colors_lab"][edge_b])


def precompute_pair_scores(pieces):
    scores = {}
    ids = list(pieces)
    for a in ids:
        for b in ids:
            if a == b:
                continue
            for ra in range(4):
                for rb in range(4):
                    for d in (RIGHT, BOTTOM):
                        scores[(a, ra, d, b, rb)] = pair_score(pieces, a, ra, d, b, rb)
    return scores


def border_score(pieces, pid, rot, direction):
    edge = edge_for_dir(rot, direction)
    colors = pieces[pid]["edge_colors_lab"][edge]
    # Lab L kanali: kartin dis siyah cercevesi dusuk L verir. Ic kesimler
    # genelde kagit/pip rengi oldugu icin daha yuksektir.
    return float(np.mean(colors[:, 0]))


def incremental_score(grid, pieces, pair_scores, r, c, pid, rot, border_weight=0.55):
    score = 0.0
    details = []
    if r > 0 and grid[(r - 1) * COLS + c] is not None:
        up_pid, up_rot = grid[(r - 1) * COLS + c]
        s = pair_scores[(up_pid, up_rot, BOTTOM, pid, rot)]
        score += s
        details.append({"neighbor_piece": up_pid, "direction": "NORTH", "score": s,
                        "edge": edge_for_dir(rot, TOP),
                        "neighbor_edge": edge_for_dir(up_rot, BOTTOM)})
    if c > 0 and grid[r * COLS + c - 1] is not None:
        left_pid, left_rot = grid[r * COLS + c - 1]
        s = pair_scores[(left_pid, left_rot, RIGHT, pid, rot)]
        score += s
        details.append({"neighbor_piece": left_pid, "direction": "WEST", "score": s,
                        "edge": edge_for_dir(rot, LEFT),
                        "neighbor_edge": edge_for_dir(left_rot, RIGHT)})
    for on_border, direction, name in [
        (r == 0, TOP, "NORTH_BORDER"),
        (c == COLS - 1, RIGHT, "EAST_BORDER"),
        (r == ROWS - 1, BOTTOM, "SOUTH_BORDER"),
        (c == 0, LEFT, "WEST_BORDER"),
    ]:
        if on_border:
            s = border_weight * border_score(pieces, pid, rot, direction)
            score += s
            details.append({"neighbor_piece": None, "direction": name, "score": s,
                            "edge": edge_for_dir(rot, direction), "neighbor_edge": None})
    return score, details


def solve_square(pieces, beam_width=2000):
    pair_scores = precompute_pair_scores(pieces)
    ids = list(pieces)
    # state: (score, grid_tuple, used_frozenset)
    empty = tuple([None] * (ROWS * COLS))
    beam = [(0.0, empty, frozenset())]

    for idx in range(ROWS * COLS):
        r, c = divmod(idx, COLS)
        next_states = []
        for score, grid, used in beam:
            for pid in ids:
                if pid in used:
                    continue
                for rot in range(4):
                    inc, _ = incremental_score(grid, pieces, pair_scores, r, c, pid, rot)
                    new_grid = list(grid)
                    new_grid[idx] = (pid, rot)
                    next_states.append((score + inc, tuple(new_grid), used | {pid}))
        next_states.sort(key=lambda x: x[0])
        beam = next_states[:beam_width]
    best_score, best_grid, _ = beam[0]
    return best_grid, best_score, pair_scores


def candidate_list_for_cell(grid, used, pieces, pair_scores, r, c):
    out = []
    for pid in pieces:
        if pid in used:
            continue
        for rot in range(4):
            inc, details = incremental_score(grid, pieces, pair_scores, r, c, pid, rot)
            out.append({"piece_id": pid, "rot": rot, "score": inc, "details": details})
    out.sort(key=lambda x: x["score"])
    return out


def emit_trace(run_dir, pieces, best_grid, best_score, pair_scores, trace, top_n=10):
    trace.emit("solver_started", {
        "mode": "square_card_9d",
        "rows": ROWS,
        "cols": COLS,
        "piece_count": len(pieces),
        "score": best_score,
    })
    grid = [None] * (ROWS * COLS)
    used = set()

    for idx, (pid, rot) in enumerate(best_grid):
        r, c = divmod(idx, COLS)
        candidates = candidate_list_for_cell(grid, used, pieces, pair_scores, r, c)
        accepted_rank = next(i for i, cand in enumerate(candidates, start=1)
                             if cand["piece_id"] == pid and cand["rot"] == rot)
        trace.emit("piece_selected", {
            "piece_id": pid,
            "component_id": 0,
            "reason": f"fill grid cell ({r},{c}); best final beam path rank={accepted_rank}",
            "candidate_edge": None,
            "candidate_score": candidates[accepted_rank - 1]["score"],
            "centroid": pieces[pid]["centroid"],
            "current_grid_pos": None,
        })
        trace.emit("edge_analyzed", {
            "piece_id": pid,
            "edge_types": pieces[pid]["edge_types"],
            "flat_count": 4,
            "piece_class": "square",
            "edges": [{"edge": k, "type": "FLAT", "deviation": pieces[pid]["edge_deviation"][k]}
                      for k in range(4)],
        })
        trace.emit("candidates_ranked", {
            "piece_id": pid,
            "edge": None,
            "top_n": top_n,
            "candidates": [
                {
                    "rank": rank,
                    "other_piece_id": cand["piece_id"],
                    "other_edge": None,
                    "shape_score": 0.0,
                    "color_score": cand["score"],
                    "total_score": cand["score"],
                    "type_compatible": True,
                    "geometric_status": "available",
                    "rotation": cand["rot"],
                }
                for rank, cand in enumerate(candidates[:top_n], start=1)
            ],
        })

        for rank, cand in enumerate(candidates[:min(top_n, accepted_rank - 1)], start=1):
            trace.emit("match_rejected", {
                "piece_a": cand["piece_id"], "edge_a": None,
                "piece_b": pid, "edge_b": None,
                "shape_score": 0.0,
                "color_score": cand["score"],
                "total_score": cand["score"],
                "reason": "not_on_best_global_path",
                "detail": f"candidate ranked #{rank} for cell ({r},{c}) but beam search selected rank #{accepted_rank}",
                "proposed": {"row": r, "col": c, "rot": cand["rot"]},
            })

        details = candidates[accepted_rank - 1]["details"]
        if details:
            primary = details[0]
            piece_a = primary["neighbor_piece"]
            edge_a = primary["neighbor_edge"]
            edge_b = primary["edge"]
            direction = primary["direction"]
        else:
            piece_a, edge_a, edge_b, direction = pid, None, None, "START"
        trace.emit("match_accepted", {
            "piece_a": piece_a,
            "edge_a": edge_a,
            "piece_b": pid,
            "edge_b": edge_b,
            "shape_score": 0.0,
            "color_score": candidates[accepted_rank - 1]["score"],
            "total_score": candidates[accepted_rank - 1]["score"],
            "mode": "place_square_cell",
            "component_a": 0,
            "component_b": 0,
            "matched_direction": direction,
        })
        trace.emit("rotation_applied", {
            "piece_id": pid,
            "from_rot": 0,
            "to_rot": rot,
            "quarter_turns": rot,
            "angle_deg": rot * 90,
            "reason": f"orient square piece for grid cell ({r},{c})",
        })
        grid[idx] = (pid, rot)
        used.add(pid)
        trace.emit("piece_placed", {
            "piece_id": pid,
            "component_id": 0,
            "grid_pos": {"row": r, "col": c, "rot": rot},
            "placed_next_to": None if direction == "START" else {
                "piece_id": piece_a,
                "edge": edge_a,
                "direction": direction,
            },
            "component_bounds": {"min_row": 0, "max_row": r, "min_col": 0, "max_col": COLS - 1},
        })

    trace.emit("solver_finished", {
        "accepted": ROWS * COLS,
        "rejected": 0,
        "components": 1,
        "largest_component": ROWS * COLS,
        "solution_path": os.path.join(run_dir, "solution.json"),
        "score": best_score,
    })


def write_solution(run_dir, best_grid):
    rows = []
    for idx, (pid, rot) in enumerate(best_grid):
        r, c = divmod(idx, COLS)
        rows.append({"id": pid, "component": 0, "row": r, "col": c, "rot": rot})
    rows.sort(key=lambda x: x["id"])
    with open(os.path.join(run_dir, "solution.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/square01")
    ap.add_argument("--beam-width", type=int, default=2000)
    ap.add_argument("--trace", dest="trace", action="store_true", default=True)
    ap.add_argument("--no-trace", dest="trace", action="store_false")
    ap.add_argument("--trace-path", default=None)
    ap.add_argument("--candidate-top-n", type=int, default=10)
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()

    pieces = pm.load_pieces(os.path.join(args.out, "pieces.json"))
    scene = cv2.imread(os.path.join(args.out, "scene.png"))
    if scene is None:
        raise SystemExit(f"scene okunamadi: {args.out}")

    best_grid, best_score, pair_scores = solve_square(pieces, args.beam_width)
    write_solution(args.out, best_grid)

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
        trace_top_n = max(args.candidate_top_n, 1)
        emit_trace(args.out, pieces, best_grid, best_score, pair_scores, trace, trace_top_n)
    finally:
        trace.close()

    print(f"3x3 kare cozuldu -> {args.out}")
    print(f"  beam score: {best_score:.2f}")
    print("  solution.json yazildi")
    if args.trace:
        print(f"  trace.jsonl -> {trace_path} ({trace.step} olay)")


if __name__ == "__main__":
    main()
