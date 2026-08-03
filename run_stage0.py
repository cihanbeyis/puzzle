"""
Asama 0 tek komut calistirici.

Varsayilan: 4x4 renkli maca kizi gorsel puzzle.

Kullanim:
    python run_stage0.py --seed random --show
    python run_stage0.py --seed 3 --out data/my_run
    python run_stage0.py --kind dots --seed random --show
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print(">", " ".join(cmd))
    p = subprocess.run(cmd, text=True)
    if p.returncode:
        raise SystemExit(p.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["queen_edges", "queen_spades", "spade8", "dots", "numbers"], default="queen_edges")
    ap.add_argument("--seed", default="random")
    ap.add_argument("--out", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()

    seed = random.randrange(1_000_000) if args.seed == "random" else int(args.seed)
    if args.out:
        out = Path(args.out)
    else:
        out = Path("data") / f"{args.kind}_stage0_seed{seed:06d}"

    synth = {
        "queen_spades": "synth_queen_spades.py",
        "queen_edges": "synth_queen_spades.py",
        "spade8": "synth_spade8.py",
        "dots": "synth_dots.py",
        "numbers": "synth_numbers.py",
    }[args.kind]
    matcher = {
        "queen_spades": "match_template_grid.py",
        "queen_edges": "match_image_grid.py",
        "spade8": "match_image_grid.py",
        "dots": "match_dots.py",
        "numbers": "match_numbers.py",
    }[args.kind]

    run([sys.executable, synth, "--seed", str(seed), "--out", str(out)])
    run([sys.executable, "segment.py", "--scene", str(out / "scene.png"), "--out", str(out)])
    match_cmd = [sys.executable, matcher, "--out", str(out)]
    if args.kind == "queen_edges":
        match_cmd.extend(["--mode", "queen_spades_edge_grid"])
    if args.live:
        match_cmd.append("--live")
    run(match_cmd)
    run([sys.executable, "scripts\\eval.py", str(out)])

    print(f"\nrun_dir: {out}")
    print(f"seed: {seed}")
    if args.show and not args.live:
        subprocess.Popen([sys.executable, "viz.py", str(out)], cwd=os.getcwd())


if __name__ == "__main__":
    main()
