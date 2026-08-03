from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from puzzlebot import match as pm  # noqa: E402
from puzzlebot import synth  # noqa: E402
from puzzlebot.scripts import eval as peval  # noqa: E402


FLAT, TAB, BLANK = 0, 1, -1


def load_json(path):
    with open(path) as f:
        return json.load(f)


def best_edge_alignment(seg_types, truth_types):
    """Segment edge index -> truth edge index eslemesini bul.

    Kontur baslangici keyfi oldugu icin 4 cyclic shift denenir. Reversal da
    olculur; normal sentetik akista beklenen yon cyclic-only'dir.
    """
    best = None
    for rev in (False, True):
        for shift in range(4):
            if rev:
                mapped = [truth_types[(shift - k) % 4] for k in range(4)]
                truth_idx = [(shift - k) % 4 for k in range(4)]
            else:
                mapped = [truth_types[(k + shift) % 4] for k in range(4)]
                truth_idx = [(k + shift) % 4 for k in range(4)]
            score = sum(int(a == b) for a, b in zip(seg_types, mapped))
            cand = (score, not rev, shift, truth_idx)
            if best is None or cand > best:
                best = cand
    _, normal, shift, truth_idx = best
    return truth_idx, normal, shift


def edge_records(run_dir: str):
    truth = load_json(os.path.join(run_dir, "truth.json"))
    truth_by_id = {p["id"]: p for p in truth["pieces"]}
    pieces = pm.load_pieces(os.path.join(run_dir, "pieces.json"))
    id_map = peval.build_id_map(pieces, truth["pieces"])

    records = []
    reversed_pieces = 0
    type_ok = 0
    for seg_pid, piece in pieces.items():
        tid = id_map[seg_pid]
        tr = truth_by_id[tid]
        truth_idx, normal, _ = best_edge_alignment(piece["edge_types"], tr["edges"])
        reversed_pieces += int(not normal)
        for edge_idx, truth_edge_idx in enumerate(truth_idx):
            ok = piece["edge_types"][edge_idx] == tr["edges"][truth_edge_idx]
            type_ok += int(ok)
            records.append({
                "seg_pid": seg_pid,
                "truth_pid": tid,
                "edge": edge_idx,
                "truth_edge": truth_edge_idx,
                "det_type": piece["edge_types"][edge_idx],
                "truth_type": tr["edges"][truth_edge_idx],
                "seam": tr["seams"][truth_edge_idx],
                "shape": piece["edges_xy"][edge_idx],
                "color": piece["edge_colors_lab"][edge_idx],
                "type_ok": ok,
            })
    return records, len(pieces), reversed_pieces, type_ok


def top1(records, score_fn, use_truth_types: bool):
    anchors = []
    for r in records:
        typ = r["truth_type"] if use_truth_types else r["det_type"]
        if typ == TAB and not r["seam"].startswith(("H0,", "V0,")):
            anchors.append(r)

    total = correct = no_candidate = 0
    ranks = []
    for a in anchors:
        candidates = []
        for b in records:
            if a["seg_pid"] == b["seg_pid"]:
                continue
            btyp = b["truth_type"] if use_truth_types else b["det_type"]
            if btyp != BLANK:
                continue
            candidates.append((score_fn(a, b), b))
        if not candidates:
            no_candidate += 1
            continue
        candidates.sort(key=lambda x: x[0])
        same = [idx for idx, (_, b) in enumerate(candidates, start=1) if b["seam"] == a["seam"]]
        if not same:
            no_candidate += 1
            continue
        total += 1
        ranks.append(same[0])
        correct += int(candidates[0][1]["seam"] == a["seam"])

    pct = 100.0 * correct / total if total else 0.0
    med_rank = float(np.median(ranks)) if ranks else None
    return {"correct": correct, "total": total, "pct": pct,
            "no_candidate": no_candidate, "median_rank": med_rank}


def resample_edge(edge: np.ndarray, n: int = 64) -> np.ndarray:
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, edge[:, 0]), np.interp(t, d, edge[:, 1])])


def clean_edges_by_seam(seed: int, rows: int = 4, cols: int = 6):
    rng = np.random.default_rng(seed)
    H, V = synth.build_seams(rows, cols, 900.0 / cols, 600.0 / rows, rng)
    out = {}
    for r in range(rows):
        for c in range(cols):
            for seam, edge in zip(synth.piece_seam_ids(r, c), synth.piece_edges(r, c, H, V)):
                out.setdefault(seam, []).append(resample_edge(edge))
    return out


def segment_vs_clean(records, seed: int | None):
    if seed is None:
        return None
    clean = clean_edges_by_seam(seed)
    dists = []
    for r in records:
        if r["truth_type"] == FLAT:
            continue
        options = clean.get(r["seam"], [])
        if not options:
            continue
        dists.append(min(pm.shape_distance(r["shape"], c) for c in options))
    if not dists:
        return None
    arr = np.array(dists, dtype=float)
    return {
        "count": int(arr.size),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def diagnose(run_dir: str, seed: int | None = None):
    records, n_pieces, reversed_pieces, type_ok = edge_records(run_dir)
    nonflat = [r for r in records if r["truth_type"] != FLAT]
    nonflat_type_ok = sum(int(r["type_ok"]) for r in nonflat)

    shape = lambda a, b: pm.shape_distance(a["shape"], b["shape"])
    color = lambda a, b: pm.color_distance(a["color"], b["color"])

    return {
        "run_dir": run_dir,
        "pieces": n_pieces,
        "edges": len(records),
        "reversed_piece_alignments": reversed_pieces,
        "edge_type": {
            "correct": type_ok,
            "total": len(records),
            "pct": 100.0 * type_ok / len(records),
            "nonflat_correct": nonflat_type_ok,
            "nonflat_total": len(nonflat),
            "nonflat_pct": 100.0 * nonflat_type_ok / len(nonflat) if nonflat else 0.0,
        },
        "shape_top1_detected_types": top1(records, shape, use_truth_types=False),
        "shape_top1_truth_types": top1(records, shape, use_truth_types=True),
        "color_top1_truth_types": top1(records, color, use_truth_types=True),
        "segment_vs_clean": segment_vs_clean(records, seed),
    }


def fmt_metric(m):
    med = "n/a" if m["median_rank"] is None else f"{m['median_rank']:.1f}"
    return (f"{m['correct']}/{m['total']} (%{m['pct']:.1f}), "
            f"no_candidate={m['no_candidate']}, median_rank={med}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seeds", nargs="*", type=int, default=None,
                    help="Run sirasi ile ayni sirada seed listesi; segment-vs-clean geometri raporu icin.")
    args = ap.parse_args()

    all_results = []
    seeds = args.seeds or [None] * len(args.runs)
    if len(seeds) != len(args.runs):
        raise SystemExit("--seeds sayisi run sayisi ile ayni olmali")

    for run_dir, seed in zip(args.runs, seeds):
        r = diagnose(run_dir, seed)
        all_results.append(r)
        et = r["edge_type"]
        print(f"{run_dir}:")
        print(f"  edge type all      : {et['correct']}/{et['total']} (%{et['pct']:.1f})")
        print(f"  edge type non-flat : {et['nonflat_correct']}/{et['nonflat_total']} (%{et['nonflat_pct']:.1f})")
        print(f"  shape top1 detected: {fmt_metric(r['shape_top1_detected_types'])}")
        print(f"  shape top1 truth   : {fmt_metric(r['shape_top1_truth_types'])}")
        print(f"  color top1 truth   : {fmt_metric(r['color_top1_truth_types'])}")
        if r["segment_vs_clean"]:
            s = r["segment_vs_clean"]
            print(f"  seg-vs-clean shape : n={s['count']} median={s['median']:.4f} p90={s['p90']:.4f} max={s['max']:.4f}")

    if len(all_results) > 1:
        def agg(path):
            c = sum(r[path]["correct"] for r in all_results)
            t = sum(r[path]["total"] for r in all_results)
            return c, t, 100.0 * c / t if t else 0.0

        print("\nOZET:")
        c = sum(r["edge_type"]["correct"] for r in all_results)
        t = sum(r["edge_type"]["total"] for r in all_results)
        print(f"  edge type all      : {c}/{t} (%{100.0*c/t:.1f})")
        for key, label in [
            ("shape_top1_detected_types", "shape top1 detected"),
            ("shape_top1_truth_types", "shape top1 truth"),
            ("color_top1_truth_types", "color top1 truth"),
        ]:
            c, t, p = agg(key)
            print(f"  {label:20}: {c}/{t} (%{p:.1f})")


if __name__ == "__main__":
    main()
