from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import match  # noqa: E402
from scripts import diagnose_edges  # noqa: E402


RUN_DIR = ROOT / "data" / "image2_5x5_jigsaw_seed000010"


class SegmentGeometryQualityTest(unittest.TestCase):
    def setUp(self):
        required = ["pieces.json", "truth.json"]
        missing = [name for name in required if not (RUN_DIR / name).exists()]
        if missing:
            self.skipTest(f"ana jigsaw run eksik: {missing}")

    def test_truth_flat_edges_have_low_chord_deviation(self):
        records, _n_pieces, _reversed, _type_ok = diagnose_edges.edge_records(str(RUN_DIR))
        bad = []
        for rec in records:
            if rec["truth_type"] != match.FLAT:
                continue
            edge = np.asarray(rec["shape"], dtype=np.float64)
            ratio = chord_deviation_ratio(edge)
            if ratio > 0.08:
                bad.append((rec["seg_pid"], rec["truth_pid"], rec["edge"], rec["truth_edge"], ratio))

        self.assertFalse(
            bad,
            "truth flat kenar geometri sapmasi yuksek: "
            + ", ".join(
                f"seg={seg_pid}/truth={truth_pid} edge={edge}->truth_edge={truth_edge} ratio={ratio:.3f}"
                for seg_pid, truth_pid, edge, truth_edge, ratio in bad
            ),
        )


def chord_deviation_ratio(edge: np.ndarray) -> float:
    a, b = edge[0], edge[-1]
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        return 0.0
    normal = np.array([-d[1], d[0]]) / length
    signed = (edge - a) @ normal
    return float(np.max(np.abs(signed)) / length)


if __name__ == "__main__":
    unittest.main()
