from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import match  # noqa: E402
import synth  # noqa: E402


def canonical_partner(points: np.ndarray) -> np.ndarray:
    g = match.local_frame(points)[::-1].copy()
    g[:, 0] = 1.0 - g[:, 0]
    g[:, 1] = -g[:, 1]
    return g


def resample_edge(edge: np.ndarray, n: int = 64) -> np.ndarray:
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.column_stack([np.interp(t, d, edge[:, 0]), np.interp(t, d, edge[:, 1])])


class ShapeScoreTest(unittest.TestCase):
    def test_matching_seams_have_identical_canonical_geometry(self):
        rows, cols = 4, 6
        seeds = [0, 1, 2, 42]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            H, V = synth.build_seams(rows, cols, 150.0, 150.0, rng)

            for r in range(rows - 1):
                for c in range(cols):
                    top_bottom = synth.piece_edges(r, c, H, V)[2]
                    bottom_top = synth.piece_edges(r + 1, c, H, V)[0]
                    f = match.local_frame(top_bottom)
                    g = canonical_partner(bottom_top)
                    self.assertLess(float(np.max(np.abs(f - g))), 1e-12)
                    self.assertLess(match.shape_distance(top_bottom, bottom_top), 1e-12)

            for r in range(rows):
                for c in range(cols - 1):
                    left_right = synth.piece_edges(r, c, H, V)[1]
                    right_left = synth.piece_edges(r, c + 1, H, V)[3]
                    f = match.local_frame(left_right)
                    g = canonical_partner(right_left)
                    self.assertLess(float(np.max(np.abs(f - g))), 1e-12)
                    self.assertLess(match.shape_distance(left_right, right_left), 1e-12)

    def test_clean_geometry_shape_score_top1(self):
        rows, cols = 4, 6
        seeds = [0, 1, 2, 42]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            H, V = synth.build_seams(rows, cols, 150.0, 150.0, rng)
            pieces = {}
            for r in range(rows):
                for c in range(cols):
                    edges = [resample_edge(e) for e in synth.piece_edges(r, c, H, V)]
                    centroid = np.vstack(edges).mean(axis=0)
                    pieces[r * cols + c] = {
                        "id": r * cols + c,
                        "edge_types": [synth.classify_edge_geom(e, centroid) for e in edges],
                        "edges_xy": edges,
                        "edge_colors_lab": [np.zeros((len(e), 3), float) for e in edges],
                    }

            candidates = match.build_candidates(pieces, color_weight=0.0)
            by_edge = {}
            for cand in candidates:
                by_edge.setdefault((cand["piece_a"], cand["edge_a"]), []).append(cand)

            checked = 0
            for r in range(rows):
                for c in range(cols):
                    pid = r * cols + c
                    neighbors = [
                        (0, r - 1, c, 2),
                        (1, r, c + 1, 3),
                        (2, r + 1, c, 0),
                        (3, r, c - 1, 1),
                    ]
                    for edge, nr, nc, nedge in neighbors:
                        if not (0 <= nr < rows and 0 <= nc < cols):
                            continue
                        if pieces[pid]["edge_types"][edge] != synth.TAB:
                            continue
                        ranked = by_edge[(pid, edge)]
                        best = ranked[0]
                        self.assertEqual((best["piece_b"], best["edge_b"]), (nr * cols + nc, nedge))
                        checked += 1
            self.assertEqual(checked, (rows - 1) * cols + rows * (cols - 1))


if __name__ == "__main__":
    unittest.main()
