from __future__ import annotations

import json
import pathlib
import sys
import unittest

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import match  # noqa: E402
import viz  # noqa: E402


RUN_DIR = ROOT / "data" / "image2_5x5_jigsaw_seed000010"


class VisualSolutionQualityTest(unittest.TestCase):
    def setUp(self):
        required = ["pieces.json", "scene.png", "source.png", "trace.jsonl"]
        missing = [name for name in required if not (RUN_DIR / name).exists()]
        if missing:
            self.skipTest(f"ana jigsaw run eksik: {missing}")

    def test_final_viz_render_matches_source_orientation(self):
        pieces = match.load_pieces(str(RUN_DIR / "pieces.json"))
        scene = cv2.imread(str(RUN_DIR / "scene.png"))
        source = cv2.imread(str(RUN_DIR / "source.png"))
        with open(RUN_DIR / "trace.jsonl", encoding="utf-8") as f:
            events = [json.loads(line) for line in f if line.strip()]

        state = viz.build_state_until(str(RUN_DIR), pieces, scene, events, len(events))
        self.assertEqual(len(state.placements), 25)

        rendered = render_board_pixels(state)
        expected = cv2.resize(source, (rendered.shape[1], rendered.shape[0]), interpolation=cv2.INTER_AREA)
        diff = cv2.cvtColor(cv2.absdiff(rendered, expected), cv2.COLOR_BGR2GRAY)

        # Ortalama fark genel cozumun yanlis yon/rotasyonla cizildigini yakalar.
        self.assertLess(float(diff.mean()), 34.0)

        # Lokal fark, "24 parca iyi ama 1 parca yamuk" durumunu yakalar.
        cell_h = rendered.shape[0] // state.rows
        cell_w = rendered.shape[1] // state.cols
        worst = 0.0
        for r in range(state.rows):
            for c in range(state.cols):
                patch = diff[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
                worst = max(worst, float(patch.mean()))
        self.assertLess(worst, 72.0)


def render_board_pixels(state: viz.TraceState) -> np.ndarray:
    groups = viz.component_groups(state)
    group = viz.board_display_group(state, groups[0])
    rows = [p[0] for p in group.values()]
    cols = [p[1] for p in group.values()]
    r0, c0 = min(rows), min(cols)
    total_rows, total_cols = state.rows, state.cols
    cell_w, cell_h = 140, 105
    canvas = np.full((total_rows * cell_h, total_cols * cell_w, 3), 255, np.uint8)
    for pid, (r, c, rot) in group.items():
        crop, alpha, off_x, off_y = viz.piece_warped_to_cell(
            state, pid, rot, cell_w, cell_h,
            reflected_display=not state.placements_are_display_coords,
        )
        x = (c - c0) * cell_w + off_x
        y = (r - r0) * cell_h + off_y
        viz.blit_alpha(canvas, crop, alpha, x, y)
    return canvas


if __name__ == "__main__":
    unittest.main()
