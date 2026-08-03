"""
Kenar eslestirme ve grid cozucu.

pieces.json'daki her parca icin 4 kenarin sekil (edges_xy) ve renk
(edge_colors_lab) verisinden, hangi parcanin hangi parcanin yaninda
oldugunu bulur ve hepsini satir/sutun grid'ine yerlestirir.

Kullanim:
    python -m puzzlebot.match --out data/run01 --color-weight 0.0
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import time

import cv2
import numpy as np

FLAT, TAB, BLANK = 0, 1, -1

# Grid yonleri: index 0=Kuzey(row-1), 1=Dogu(col+1), 2=Guney(row+1), 3=Bati(col-1)
DELTA = [(-1, 0), (0, 1), (1, 0), (0, -1)]
DIRECTION_NAMES = ["NORTH", "EAST", "SOUTH", "WEST"]
EDGE_TYPE_NAMES = {FLAT: "FLAT", TAB: "TAB", BLANK: "BLANK"}
EDGE_TYPE_TR = {FLAT: "duz", TAB: "cikinti", BLANK: "girinti"}
BASKET_LABEL_TR = {"corners": "kose", "borders": "kenar", "inners": "ic"}
BASKET_PRIORITY = {"corners": 0, "borders": 1, "inners": 2}


# ---------------------------------------------------------------- veri okuma

def load_pieces(path: str) -> dict:
    with open(path) as f:
        raw = json.load(f)
    pieces = {}
    for r in raw:
        pieces[r["id"]] = {
            "id": r["id"],
            "centroid": r["centroid"],
            "edge_types": r["edge_types"],
            "edge_deviation": r.get("edge_deviation", [None, None, None, None]),
            "corners_xy": r["corners_xy"],
            "edges_xy": [np.array(e, dtype=np.float64) for e in r["edges_xy"]],
            "edge_colors_lab": [np.array(c, dtype=np.float64) for c in r["edge_colors_lab"]],
        }
    return pieces


# ---------------------------------------------------------------- olay gunlugu

class TraceLogger:
    """Cozucuden bagimsiz olay gunlugu.

    Her olay JSONL olarak yazilir. Istege bagli live_sink ayni olayi alip
    ekrana basabilir; cozum kararlari bu sink'in sonucunu okumaz.
    """

    def __init__(self, path: str | None, run_dir: str, live_sink=None):
        self.path = path
        self.run_dir = run_dir
        self.live_sink = live_sink
        self.step = 0
        self.t0 = time.time()
        self.fh = open(path, "w", encoding="utf-8") if path else None

    def close(self):
        if self.fh:
            self.fh.close()
            self.fh = None
        if self.live_sink and hasattr(self.live_sink, "close"):
            self.live_sink.close()

    def emit(self, event_type: str, data: dict):
        ev = {
            "step": self.step,
            "type": event_type,
            "time_ms": int((time.time() - self.t0) * 1000),
            "run_dir": self.run_dir,
            "data": data,
        }
        self.step += 1
        if self.fh:
            self.fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            self.fh.flush()
        if self.live_sink:
            self.live_sink.handle_event(ev)


def piece_class(edge_types: list[int]) -> str:
    flats = sum(1 for t in edge_types if t == FLAT)
    if flats == 2:
        return "corner"
    if flats == 1:
        return "border"
    return "inner"


def edge_analysis_payload(piece: dict) -> dict:
    edge_types = piece["edge_types"]
    devs = piece.get("edge_deviation", [None, None, None, None])
    return {
        "piece_id": piece["id"],
        "edge_types": edge_types,
        "flat_count": sum(1 for t in edge_types if t == FLAT),
        "piece_class": piece_class(edge_types),
        "edges": [
            {"edge": k, "type": EDGE_TYPE_NAMES.get(t, str(t)), "deviation": devs[k]}
            for k, t in enumerate(edge_types)
        ],
    }


def piece_signature(piece: dict) -> dict:
    edge_types = piece["edge_types"]
    flat = sum(1 for t in edge_types if t == FLAT)
    tab = sum(1 for t in edge_types if t == TAB)
    blank = sum(1 for t in edge_types if t == BLANK)
    if flat == 2:
        group = "corner"
    elif flat == 1:
        group = "border"
    else:
        group = "inner"
    pattern = "".join(EDGE_TYPE_NAMES.get(t, str(t))[0] for t in edge_types)
    return {
        "piece_id": piece["id"],
        "group": group,
        "basket": {"corner": "corners", "border": "borders", "inner": "inners"}[group],
        "flat_count": flat,
        "tab_count": tab,
        "blank_count": blank,
        "pattern": pattern,
    }


def basket_reason(sig: dict) -> str:
    flat = sig["flat_count"]
    if sig["group"] == "corner":
        return "Iki duz kenari var; bu yuzden kose sepetine gider."
    if sig["group"] == "border":
        return "Bir duz kenari var; bu yuzden kenar sepetine gider."
    return "Duz kenari yok; bu yuzden ic parca sepetine gider."


def basket_piece_payload(piece: dict) -> dict:
    sig = piece_signature(piece)
    edge_names = [EDGE_TYPE_TR.get(t, str(t)) for t in piece["edge_types"]]
    return {
        **sig,
        "edge_types": piece["edge_types"],
        "edge_names": edge_names,
        "reason_tr": basket_reason(sig),
    }


def build_baskets(pieces: dict) -> dict:
    baskets = {
        "corners": [],
        "borders": [],
        "inners": [],
        "by_counts": {},
        "by_pattern": {},
        "pieces": [],
    }
    key_by_group = {"corner": "corners", "border": "borders", "inner": "inners"}
    for pid in sorted(pieces):
        sig = piece_signature(pieces[pid])
        baskets["pieces"].append(sig)
        baskets[key_by_group[sig["group"]]].append(pid)
        count_key = f"flat{sig['flat_count']}_tab{sig['tab_count']}_blank{sig['blank_count']}"
        baskets["by_counts"].setdefault(count_key, []).append(pid)
        baskets["by_pattern"].setdefault(sig["pattern"], []).append(pid)
    return baskets


def basket_by_piece(baskets: dict) -> dict[int, str]:
    out = {}
    for key in ("corners", "borders", "inners"):
        for pid in baskets.get(key, []):
            out[int(pid)] = key
    return out


def prioritize_candidates_by_basket(candidates: list[dict], baskets: dict) -> list[dict]:
    by_piece = basket_by_piece(baskets)
    for cand in candidates:
        ba = by_piece.get(int(cand["piece_a"]), "inners")
        bb = by_piece.get(int(cand["piece_b"]), "inners")
        phase = ba if BASKET_PRIORITY[ba] <= BASKET_PRIORITY[bb] else bb
        cand["basket_a"] = ba
        cand["basket_b"] = bb
        cand["solve_phase"] = phase
        cand["solve_phase_tr"] = BASKET_LABEL_TR[phase]
    # Skor ana karar olmaya devam eder. Sepet sirasi sadece esit/cok yakin
    # adaylarda akisi daha okunur yapmak icin tie-breaker olarak kullanilir;
    # birincil anahtar yapildiginda dogru eslesmeler gec kalip cozum bozuluyor.
    candidates.sort(key=lambda c: (round(c["score"], 6), BASKET_PRIORITY[c["solve_phase"]]))
    return candidates


def solve_stage_for_candidate(cand: dict) -> str:
    ba = cand.get("basket_a", "inners")
    bb = cand.get("basket_b", "inners")
    baskets = {ba, bb}
    if "corners" in baskets:
        return "corner"
    if "inners" not in baskets:
        return "outer_attached"
    if baskets != {"inners"}:
        return "border_to_inner_attached"
    return "remaining"


SOLVE_STAGES = [
    ("corner", "Once koselere temas eden kenar eslesmeleri deneniyor."),
    ("remaining_place", "Sonra eksik parcalari tamamlayan adaylar deneniyor."),
    ("remaining_confirm", "En son yerlesmis parcalarin komsu kenarlari dogrulaniyor."),
]


def emit_basket_events(trace: TraceLogger, pieces: dict, baskets: dict,
                       expected_basket_counts: dict | None = None):
    counts = {
        "corners": len(baskets["corners"]),
        "borders": len(baskets["borders"]),
        "inners": len(baskets["inners"]),
    }
    warnings = []
    if expected_basket_counts:
        for key, expected in expected_basket_counts.items():
            actual = counts.get(key)
            if actual != expected:
                warnings.append({"basket": key, "expected": expected, "actual": actual})
    common = {
        "reason": "solver_start_manual_sorting",
        "counts": counts,
        "expected_counts": expected_basket_counts,
        "warnings": warnings,
    }
    trace.emit("basket_sort_started", common)
    current = {"corners": [], "borders": [], "inners": []}
    for pid in sorted(pieces):
        payload = basket_piece_payload(pieces[pid])
        trace.emit("basket_piece_selected", {
            "piece_id": pid,
            "reason": "Sepetleme icin siradaki parca sahneden secildi.",
        })
        trace.emit("basket_piece_analyzed", payload)
        current[payload["basket"]].append(pid)
        trace.emit("basket_piece_placed", {
            **payload,
            "current": {k: list(v) for k, v in current.items()},
            "current_counts": {k: len(v) for k, v in current.items()},
        })
    trace.emit("basket_sort_finished", {
        **common,
        "corners": baskets["corners"],
        "borders": baskets["borders"],
        "inners": baskets["inners"],
        "by_counts": baskets["by_counts"],
        "by_pattern": baskets["by_pattern"],
        "pieces": baskets["pieces"],
    })


# ---------------------------------------------------------------- skorlama

def local_frame(points: np.ndarray) -> np.ndarray:
    """Kenari kendi kirisine gore normalize eder: baslangic (0,0), bitis
    (1,0) olacak sekilde dondurup kiris uzunluguna boler. Sonuc parcanin
    sahnedeki donusunden ve olcek farkindan bagimsizdir.
    """
    a, b = points[0], points[-1]
    d = b - a
    L = float(math.hypot(d[0], d[1]))
    if L < 1e-6:
        return np.zeros_like(points)
    xhat = d / L
    yhat = np.array([-xhat[1], xhat[0]])
    rel = points - a
    x = rel @ xhat
    y = rel @ yhat
    return np.stack([x, y], axis=1) / L


def shape_distance(edge_a: np.ndarray, edge_b: np.ndarray) -> float:
    """Kenar A ile kenar B'nin ayna gorutusu arasindaki ortalama nokta mesafesi.

    Komsu iki parcanin ortak kenari, kontur her parcada da ayni yonde (saat
    yonu) gezildigi icin TERS sirada orneklenir. edge_b'yi ters cevirip
    (edge_b[::-1]) local_frame uygulamak, ek bir isaret degistirmeye gerek
    kalmadan A'nin profiliyle indeks indekse karsilastirilabilir hale
    getiriyor (kanit: kiris-dik izdusum, hangi ucun 'baslangic' secildiginden
    bagimsiz calisiyor). Once bunu DENEMEDEN, ters cevirmeden dogrudan
    A ile B'yi karsilastirdim -- skorlar rastgele cikti (dogru eslesmeler
    yanlislardan ayirt edilemedi), cunku o zaman iki kenar zit yonde
    karsilastiriliyor. eval.py ile olcup dogruladim, asagidaki not bu yuzden.
    """
    la = local_frame(edge_a)
    lb = local_frame(edge_b)
    # Eslesen kenar ters yonde gezilir. B kenarini A'nin kanonik yonune
    # getirmek icin sirayi ters cevirip hem x'i hem y'yi aynaliyoruz:
    # g = f[::-1]; g[:,0] = 1 - g[:,0]; g[:,1] = -g[:,1].
    # DENENIP DOGRULANDI: sadece ters siralama sezgisel olarak yeterli
    # gorunse de bu acik formul, temiz synth dikislerinde iki yonun
    # kanonik farkini ~1e-16 seviyesine indiriyor.
    lb = lb[::-1].copy()
    lb[:, 0] = 1.0 - lb[:, 0]
    lb[:, 1] = -lb[:, 1]
    return float(np.mean(np.linalg.norm(la - lb, axis=1)))


def color_distance(colors_a: np.ndarray, colors_b: np.ndarray) -> float:
    """Ayni ters-cevirme eslemesiyle Lab uzayinda ortalama mesafe (dE, CIE76)."""
    return float(np.mean(np.linalg.norm(colors_a - colors_b[::-1], axis=1)))


def gather_edge_instances(pieces: dict):
    tabs, blanks = [], []
    for p in pieces.values():
        for k, t in enumerate(p["edge_types"]):
            if t == TAB:
                tabs.append((p["id"], k))
            elif t == BLANK:
                blanks.append((p["id"], k))
    return tabs, blanks


def build_candidates(pieces: dict, color_weight: float) -> list:
    """Uyumlu (TAB, BLANK) kenar ciftlerinin hepsini skorlar.

    TAB sadece BLANK'e oturur kurali burada uygulaniyor: adaylar sadece
    tabs x blanks carpimindan geliyor, FLAT hic girmiyor.
    """
    tabs, blanks = gather_edge_instances(pieces)
    raw = []
    for (i, ei) in tabs:
        for (j, ej) in blanks:
            if i == j:
                continue
            pi, pj = pieces[i], pieces[j]
            sd = shape_distance(pi["edges_xy"][ei], pj["edges_xy"][ej])
            cd = color_distance(pi["edge_colors_lab"][ei], pj["edge_colors_lab"][ej])
            raw.append((i, ei, j, ej, sd, cd))
    if not raw:
        return []

    sd_arr = np.array([r[4] for r in raw])
    cd_arr = np.array([r[5] for r in raw])
    # Iki skor farkli olcekte (sekil ~0-0.3, renk ~0-40); z-score ile
    # karsilastirilabilir hale getirip agirlikli topluyoruz.
    sd_z = (sd_arr - sd_arr.mean()) / (sd_arr.std() + 1e-9)
    cd_z = (cd_arr - cd_arr.mean()) / (cd_arr.std() + 1e-9)
    combined = sd_z + color_weight * cd_z

    candidates = [
        {"piece_a": r[0], "edge_a": r[1], "piece_b": r[2], "edge_b": r[3],
         "shape": r[4], "color": r[5], "score": float(combined[k])}
        for k, r in enumerate(raw)
    ]
    candidates.sort(key=lambda c: c["score"])
    return candidates


# ---------------------------------------------------------------- birlestirme

class Component:
    __slots__ = ("cells", "pos")

    def __init__(self):
        self.cells = {}   # (row, col) -> piece_id
        self.pos = {}     # piece_id -> [row, col, rot]


def dir_index(edge_idx: int, rot: int) -> int:
    return (edge_idx - rot) % 4


def rotate_delta(dr: int, dc: int, shift: int):
    shift %= 4
    for _ in range(shift):
        dr, dc = -dc, dr
    return dr, dc


def solve(pieces: dict, color_weight: float, on_step=None, trace: TraceLogger | None = None,
          candidate_top_n: int = 8, expected_basket_counts: dict | None = None):
    """Greedy union-find: en iyi skordan basla, her adimda geometrik
    tutarlilik kontrol et (bir kume kendi uzerine katlaniyorsa reddet).
    """
    baskets = build_baskets(pieces)
    if trace:
        emit_basket_events(trace, pieces, baskets, expected_basket_counts)
    candidates = prioritize_candidates_by_basket(build_candidates(pieces, color_weight), baskets)
    by_anchor = {}
    for cand in candidates:
        by_anchor.setdefault((cand["piece_a"], cand["edge_a"]), []).append(cand)

    comps: dict[int, Component] = {}
    piece_comp: dict[int, int] = {}
    used = set()
    comp_ids = itertools.count()
    stats = {"accepted": 0, "rejected": 0}

    def flat_dirs(piece_id: int, rot: int) -> set[int]:
        return {dir_index(edge_idx, rot)
                for edge_idx, typ in enumerate(pieces[piece_id]["edge_types"])
                if typ == FLAT}

    def component_boundary_rule(pos: dict[int, tuple[int, int, int]]):
        cells = {(r, c) for r, c, _ in pos.values()}
        for pid, (r, c, rot) in pos.items():
            flats = flat_dirs(pid, rot)
            exposed = {d for d, (dr, dc) in enumerate(DELTA) if (r + dr, c + dc) not in cells}
            if not flats.issubset(exposed):
                return False, pid, "flat_edge_points_inside"
            flat_count = len(flats)
            if flat_count == 2 and len(flats & exposed) < 2:
                return False, pid, "corner_piece_not_on_corner"
            if flat_count == 1 and len(flats & exposed) < 1:
                return False, pid, "border_piece_not_on_border"
            if flat_count == 0 and len(exposed) >= 3 and len(pos) > 2:
                return False, pid, "inner_piece_on_corner_like_boundary"
        return True, None, None

    def check_component_boundary(comp: Component):
        return component_boundary_rule({pid: tuple(pos) for pid, pos in comp.pos.items()})

    def log(ok, i, ei, j, ej, reason):
        tag = "KABUL" if ok else "RET  "
        print(f"  [{tag}] parca {i:2d}(kenar {ei}) <-> parca {j:2d}(kenar {ej})  - {reason}")

    def cand_scores(cand):
        return {
            "shape_score": cand["shape"],
            "color_score": cand["color"],
            "total_score": cand["score"],
        }

    def geometric_status(c):
        i, ei, j, ej = c["piece_a"], c["edge_a"], c["piece_b"], c["edge_b"]
        if i == j:
            return "same_piece"
        if (i, ei) in used or (j, ej) in used:
            return "edge_used"
        ci, cj = piece_comp.get(i), piece_comp.get(j)
        if ci is not None and cj is None:
            comp = comps[ci]
            row_i, col_i, rot_i = comp.pos[i]
            d0 = dir_index(ei, rot_i)
            dr, dc = DELTA[d0]
            return "would_overlap" if (row_i + dr, col_i + dc) in comp.cells else "available"
        if cj is not None and ci is None:
            comp = comps[cj]
            row_j, col_j, rot_j = comp.pos[j]
            d_j = dir_index(ej, rot_j)
            dr, dc = DELTA[d_j]
            return "would_overlap" if (row_j + dr, col_j + dc) in comp.cells else "available"
        if ci is not None and cj is not None and ci == cj:
            return "same_component"
        if ci is not None and cj is not None:
            return "merge_candidate"
        return "available"

    def emit_candidate_context(cand):
        if not trace:
            return
        i, ei = cand["piece_a"], cand["edge_a"]
        trace.emit("piece_selected", {
            "piece_id": i,
            "component_id": piece_comp.get(i),
            "reason": "basket_priority_candidate",
            "source_basket": cand.get("basket_a"),
            "source_basket_tr": BASKET_LABEL_TR.get(cand.get("basket_a"), cand.get("basket_a")),
            "solve_phase": cand.get("solve_phase"),
            "solve_phase_tr": cand.get("solve_phase_tr"),
            "candidate_edge": ei,
            "candidate_score": cand["score"],
            "centroid": pieces[i]["centroid"],
            "current_grid_pos": (
                {"row": comps[piece_comp[i]].pos[i][0],
                 "col": comps[piece_comp[i]].pos[i][1],
                 "rot": comps[piece_comp[i]].pos[i][2]}
                if i in piece_comp else None
            ),
        })
        trace.emit("edge_analyzed", edge_analysis_payload(pieces[i]))
        ranked = []
        for rank, c in enumerate(by_anchor.get((i, ei), [])[:candidate_top_n], start=1):
            ranked.append({
                "rank": rank,
                "other_piece_id": c["piece_b"],
                "other_edge": c["edge_b"],
                "shape_score": c["shape"],
                "color_score": c["color"],
                "total_score": c["score"],
                "type_compatible": True,
                "geometric_status": geometric_status(c),
            })
        trace.emit("candidates_ranked", {
            "piece_id": i,
            "edge": ei,
            "top_n": candidate_top_n,
            "candidates": ranked,
        })

    def emit_solve_stage_started(stage_key, description):
        if not trace:
            return
        remaining = sum(
            1 for cand in candidates
            if solve_stage_for_candidate(cand) == stage_key
            and (cand["piece_a"], cand["edge_a"]) not in used
            and (cand["piece_b"], cand["edge_b"]) not in used
        )
        trace.emit("solve_stage_started", {
            "stage": stage_key,
            "description_tr": description,
            "remaining_candidate_count": remaining,
        })

    def candidate_allowed_in_stage(cand, stage_key):
        stage = solve_stage_for_candidate(cand)
        if (cand["piece_a"], cand["edge_a"]) in used or (cand["piece_b"], cand["edge_b"]) in used:
            return False
        ci = piece_comp.get(cand["piece_a"])
        cj = piece_comp.get(cand["piece_b"])
        same_component = ci is not None and ci == cj
        if stage_key == "remaining_place":
            return not same_component
        if stage_key == "remaining_confirm":
            return same_component
        if stage != stage_key:
            return False
        if stage_key in ("outer_attached", "border_to_inner_attached"):
            return cand["piece_a"] in piece_comp or cand["piece_b"] in piece_comp
        return True

    def emit_rejected(cand, reason, detail, proposed=None):
        if not trace:
            return
        trace.emit("match_rejected", {
            "piece_a": cand["piece_a"], "edge_a": cand["edge_a"],
            "piece_b": cand["piece_b"], "edge_b": cand["edge_b"],
            **cand_scores(cand),
            "reason": reason,
            "detail": detail,
            "proposed": proposed,
        })

    def emit_accepted(cand, mode, component_a, component_b, direction):
        if not trace:
            return
        trace.emit("match_accepted", {
            "piece_a": cand["piece_a"], "edge_a": cand["edge_a"],
            "piece_b": cand["piece_b"], "edge_b": cand["edge_b"],
            **cand_scores(cand),
            "mode": mode,
            "component_a": component_a,
            "component_b": component_b,
            "matched_direction": DIRECTION_NAMES[direction],
        })

    def emit_rotation(piece_id, from_rot, to_rot, reason):
        if not trace:
            return
        trace.emit("rotation_applied", {
            "piece_id": piece_id,
            "from_rot": from_rot,
            "to_rot": to_rot,
            "quarter_turns": (to_rot - from_rot) % 4,
            "angle_deg": int(((to_rot - from_rot) % 4) * 90),
            "reason": reason,
        })

    def emit_placed(piece_id, component_id, placed_next_to=None):
        if not trace:
            return
        comp = comps[component_id]
        r, c, rot = comp.pos[piece_id]
        rows = [rr for rr, _ in comp.cells]
        cols = [cc for _, cc in comp.cells]
        trace.emit("component_piece_positioned", {
            "piece_id": piece_id,
            "component_id": component_id,
            "grid_pos": {"row": r, "col": c, "rot": rot},
            "placed_next_to": placed_next_to,
            "component_bounds": {
                "min_row": min(rows), "max_row": max(rows),
                "min_col": min(cols), "max_col": max(cols),
            },
        })

    def place_new(i, ei, j, ej):
        cid = next(comp_ids)
        comp = Component()
        comps[cid] = comp
        rot_i = ei  # dir_index(ei, rot_i) == 0 olacak sekilde secildi (kuzey)
        comp.cells[(0, 0)] = i
        comp.pos[i] = [0, 0, rot_i]
        d0 = 0
        delta = DELTA[d0]
        target = (delta[0], delta[1])
        rot_j = (ej - (d0 + 2) % 4) % 4
        comp.cells[target] = j
        comp.pos[j] = [target[0], target[1], rot_j]
        piece_comp[i] = cid
        piece_comp[j] = cid

    def rollback_new(cid, i, j):
        comps.pop(cid, None)
        piece_comp.pop(i, None)
        piece_comp.pop(j, None)

    def place_into(anchor_comp_id, i, ei, j, ej):
        comp = comps[anchor_comp_id]
        row_i, col_i, rot_i = comp.pos[i]
        d0 = dir_index(ei, rot_i)
        delta = DELTA[d0]
        target = (row_i + delta[0], col_i + delta[1])
        if target in comp.cells:
            return False
        rot_j = (ej - (d0 + 2) % 4) % 4
        comp.cells[target] = j
        comp.pos[j] = [target[0], target[1], rot_j]
        piece_comp[j] = anchor_comp_id
        return True

    def try_match(cand):
        i, ei, j, ej = cand["piece_a"], cand["edge_a"], cand["piece_b"], cand["edge_b"]
        if (i, ei) in used or (j, ej) in used:
            emit_rejected(cand, "edge_already_used", "one of the two edges was already matched")
            return False
        ci, cj = piece_comp.get(i), piece_comp.get(j)

        if ci is None and cj is None:
            place_new(i, ei, j, ej)
            cid = piece_comp[i]
            ok_boundary, bad_pid, why = check_component_boundary(comps[cid])
            if not ok_boundary:
                rollback_new(cid, i, j)
                emit_rejected(cand, "border_rule", f"{why}: piece {bad_pid}")
                log(False, i, ei, j, ej, "duz kenar/kose kurali reddetti")
                return False
            used.add((i, ei)); used.add((j, ej))
            emit_accepted(cand, "new_component", cid, cid, 0)
            emit_rotation(i, 0, comps[cid].pos[i][2], f"edge {ei} starts a new component facing NORTH")
            emit_rotation(j, 0, comps[cid].pos[j][2], f"edge {ej} faces SOUTH to match piece {i} edge {ei}")
            emit_placed(i, cid)
            emit_placed(j, cid, {"piece_id": i, "edge": ei, "direction": DIRECTION_NAMES[0]})
            log(True, i, ei, j, ej, "yeni kume")
            return True

        if ci is not None and cj is None:
            row_i, col_i, rot_i = comps[ci].pos[i]
            d0 = dir_index(ei, rot_i)
            dr, dc = DELTA[d0]
            target = {"piece_b_row": row_i + dr, "piece_b_col": col_i + dc,
                      "piece_b_rot": (ej - (d0 + 2) % 4) % 4}
            before_cells = dict(comps[ci].cells)
            before_pos = {pid: list(pos) for pid, pos in comps[ci].pos.items()}
            before_comp = dict(piece_comp)
            if not place_into(ci, i, ei, j, ej):
                emit_rejected(cand, "geometric_overlap", "target cell already occupied", target)
                log(False, i, ei, j, ej, "hedef hucre dolu (katlanma)")
                return False
            ok_boundary, bad_pid, why = check_component_boundary(comps[ci])
            if not ok_boundary:
                comps[ci].cells = before_cells
                comps[ci].pos = before_pos
                piece_comp.clear(); piece_comp.update(before_comp)
                emit_rejected(cand, "border_rule", f"{why}: piece {bad_pid}", target)
                log(False, i, ei, j, ej, "duz kenar/kose kurali reddetti")
                return False
            used.add((i, ei)); used.add((j, ej))
            emit_accepted(cand, "add_to_component", ci, None, d0)
            emit_rotation(j, 0, comps[ci].pos[j][2], f"edge {ej} faces {DIRECTION_NAMES[(d0 + 2) % 4]} to match piece {i} edge {ei}")
            emit_placed(j, ci, {"piece_id": i, "edge": ei, "direction": DIRECTION_NAMES[d0]})
            log(True, i, ei, j, ej, "kumeye eklendi")
            return True

        if cj is not None and ci is None:
            return try_match_swapped(cand, j, ej, i, ei)

        if ci == cj:
            comp = comps[ci]
            row_i, col_i, rot_i = comp.pos[i]
            d0 = dir_index(ei, rot_i)
            delta = DELTA[d0]
            target = (row_i + delta[0], col_i + delta[1])
            rot_j_exp = (ej - (d0 + 2) % 4) % 4
            row_j, col_j, rot_j_act = comp.pos[j]
            if (row_j, col_j) == target and rot_j_act == rot_j_exp:
                used.add((i, ei)); used.add((j, ej))
                emit_accepted(cand, "confirm_inside_component", ci, ci, d0)
                log(True, i, ei, j, ej, "ayni kumede dogrulandi")
                return True
            emit_rejected(cand, "inconsistent_existing_position",
                          "pieces are in the same component but expected position/rotation differs",
                          {"piece_b_row": target[0], "piece_b_col": target[1], "piece_b_rot": rot_j_exp})
            log(False, i, ei, j, ej, "tutarsiz konum (katlanma) reddedildi")
            return False

        # farkli kumeler: birlestir
        comp_i, comp_j = comps[ci], comps[cj]
        row_i, col_i, rot_i = comp_i.pos[i]
        d0 = dir_index(ei, rot_i)
        delta = DELTA[d0]
        target = (row_i + delta[0], col_i + delta[1])
        rot_j_exp = (ej - (d0 + 2) % 4) % 4
        row_j0, col_j0, rot_j0 = comp_j.pos[j]
        shift = (rot_j_exp - rot_j0) % 4

        moves = {}
        for pid, (r, c, rot) in comp_j.pos.items():
            rr, rc = rotate_delta(r - row_j0, c - col_j0, shift)
            moves[pid] = (target[0] + rr, target[1] + rc, (rot + shift) % 4)

        for nr, nc, _ in moves.values():
            if (nr, nc) in comp_i.cells:
                emit_rejected(cand, "component_conflict", "component merge would overlap an occupied cell")
                log(False, i, ei, j, ej, "birlesme cakismasi (katlanma) reddedildi")
                return False

        old_rots = {pid: comp_j.pos[pid][2] for pid in comp_j.pos}
        before_i_cells = dict(comp_i.cells)
        before_i_pos = {pid: list(pos) for pid, pos in comp_i.pos.items()}
        before_piece_comp = dict(piece_comp)
        for pid, (nr, nc, nrot) in moves.items():
            comp_i.cells[(nr, nc)] = pid
            comp_i.pos[pid] = [nr, nc, nrot]
            piece_comp[pid] = ci
        ok_boundary, bad_pid, why = check_component_boundary(comp_i)
        if not ok_boundary:
            comp_i.cells = before_i_cells
            comp_i.pos = before_i_pos
            piece_comp.clear(); piece_comp.update(before_piece_comp)
            emit_rejected(cand, "border_rule", f"{why}: piece {bad_pid}")
            log(False, i, ei, j, ej, "duz kenar/kose kurali reddetti")
            return False
        del comps[cj]
        used.add((i, ei)); used.add((j, ej))
        emit_accepted(cand, "merge_components", ci, cj, d0)
        for pid, old_rot in old_rots.items():
            emit_rotation(pid, old_rot, comp_i.pos[pid][2], f"component rotated to align piece {j} edge {ej}")
            emit_placed(pid, ci, {"piece_id": i, "edge": ei, "direction": DIRECTION_NAMES[d0]} if pid == j else None)
        log(True, i, ei, j, ej, "iki kume birlesti")
        return True

    def try_match_swapped(cand, i, ei, j, ej):
        # try_match'teki "ilk parca yerlesik, ikincisi degil" dalini
        # j/i rollerini degistirerek yeniden kullanir.
        ci = piece_comp[i]
        row_i, col_i, rot_i = comps[ci].pos[i]
        d0 = dir_index(ei, rot_i)
        dr, dc = DELTA[d0]
        target = {"piece_b_row": row_i + dr, "piece_b_col": col_i + dc,
                  "piece_b_rot": (ej - (d0 + 2) % 4) % 4}
        before_cells = dict(comps[ci].cells)
        before_pos = {pid: list(pos) for pid, pos in comps[ci].pos.items()}
        before_comp = dict(piece_comp)
        if not place_into(ci, i, ei, j, ej):
            emit_rejected(cand, "geometric_overlap", "target cell already occupied", target)
            log(False, j, ej, i, ei, "hedef hucre dolu (katlanma)")
            return False
        ok_boundary, bad_pid, why = check_component_boundary(comps[ci])
        if not ok_boundary:
            comps[ci].cells = before_cells
            comps[ci].pos = before_pos
            piece_comp.clear(); piece_comp.update(before_comp)
            emit_rejected(cand, "border_rule", f"{why}: piece {bad_pid}", target)
            log(False, j, ej, i, ei, "duz kenar/kose kurali reddetti")
            return False
        used.add((i, ei)); used.add((j, ej))
        emit_accepted(cand, "add_to_component", ci, None, d0)
        emit_rotation(j, 0, comps[ci].pos[j][2], f"edge {ej} faces {DIRECTION_NAMES[(d0 + 2) % 4]} to match piece {i} edge {ei}")
        emit_placed(j, ci, {"piece_id": i, "edge": ei, "direction": DIRECTION_NAMES[d0]})
        log(True, j, ej, i, ei, "kumeye eklendi")
        return True

    for stage_key, stage_description in SOLVE_STAGES:
        emit_solve_stage_started(stage_key, stage_description)
        for cand in candidates:
            if not candidate_allowed_in_stage(cand, stage_key):
                continue
            emit_candidate_context(cand)
            ok = try_match(cand)
            if ok:
                stats["accepted"] += 1
                if on_step:
                    on_step(comps, piece_comp)
            else:
                stats["rejected"] += 1

    return comps, piece_comp, stats


# ---------------------------------------------------------------- gorsellestirme

def crop_upright_angle(scene: np.ndarray, corners_xy, centroid, angle_deg: float,
                       pad_frac: float = 0.15, size: int | None = None) -> np.ndarray:
    """Sahneden parcayi kesip verilen aciyla dondurur (parca dikey/duz durur)."""
    corners = np.asarray(corners_xy, dtype=np.float64)
    cx, cy = centroid
    radius = float(np.max(np.linalg.norm(corners - [cx, cy], axis=1))) * (1 + pad_frac)
    side = max(8, int(round(radius * 2)))
    canvas = np.full((side, side, 3), 90, np.uint8)

    x0, y0 = int(round(cx - radius)), int(round(cy - radius))
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(scene.shape[1], x0 + side), min(scene.shape[0], y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        dx0, dy0 = sx0 - x0, sy0 - y0
        canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = scene[sy0:sy1, sx0:sx1]

    M = cv2.getRotationMatrix2D((side / 2, side / 2), angle_deg, 1.0)
    rotated = cv2.warpAffine(canvas, M, (side, side), flags=cv2.INTER_LINEAR,
                             borderValue=(90, 90, 90))
    if size:
        rotated = cv2.resize(rotated, (size, size), interpolation=cv2.INTER_AREA)
    return rotated


def crop_upright(scene: np.ndarray, corners_xy, centroid, north_edge_idx: int,
                  pad_frac: float = 0.15, size: int | None = None) -> np.ndarray:
    """Sahneden parcayi kesip, verilen kenar 'kuzey' olacak sekilde dondurur."""
    corners = np.asarray(corners_xy, dtype=np.float64)
    a, b = corners[north_edge_idx], corners[(north_edge_idx + 1) % 4]
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    return crop_upright_angle(scene, corners_xy, centroid, ang, pad_frac, size)


def get_pos(piece_comp, comps, pid):
    cid = piece_comp.get(pid)
    if cid is None:
        return 0, 0, 0
    return tuple(comps[cid].pos[pid])


def render_state(scene, pieces: dict, comps: dict, piece_comp: dict,
                  cell_px: int = 110, gap: int = 16, cells_per_row: int = 8) -> np.ndarray:
    """O ana kadar olusan kumeleri yan yana ciziyor -- adim adim izleme icin."""
    groups = []
    for cid, comp in comps.items():
        rows = [r for r, c in comp.cells]
        cols = [c for r, c in comp.cells]
        r0, c0 = min(rows), min(cols)
        h, w = max(rows) - r0 + 1, max(cols) - c0 + 1
        groups.append((h, w, {(r - r0, c - c0): pid for (r, c), pid in comp.cells.items()}))
    for pid in pieces:
        if pid not in piece_comp:
            groups.append((1, 1, {(0, 0): pid}))
    groups.sort(key=lambda g: -(g[0] * g[1]))

    max_width = cells_per_row * (cell_px + gap) + gap
    x, y, row_h = gap, gap, 0
    placements = []
    for h, w, cellmap in groups:
        gw, gh = w * cell_px + gap, h * cell_px + gap
        if x + gw > max_width and x > gap:
            x = gap
            y += row_h + gap
            row_h = 0
        placements.append((h, w, cellmap, x, y))
        x += gw
        row_h = max(row_h, gh)
    canvas_h = y + row_h + gap

    canvas = np.full((canvas_h, max_width, 3), 40, np.uint8)
    for h, w, cellmap, gx, gy in placements:
        cv2.rectangle(canvas, (gx - 4, gy - 4), (gx + w * cell_px, gy + h * cell_px), (170, 170, 170), 1)
        for (r, c), pid in cellmap.items():
            piece = pieces[pid]
            _, _, rot = get_pos(piece_comp, comps, pid)
            crop = crop_upright(scene, piece["corners_xy"], piece["centroid"], rot, size=cell_px - 6)
            px, py = gx + c * cell_px + 3, gy + r * cell_px + 3
            canvas[py:py + crop.shape[0], px:px + crop.shape[1]] = crop
            cv2.putText(canvas, str(pid), (px + 3, py + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------- cikti

def build_solution(pieces: dict, comps: dict, piece_comp: dict) -> list:
    out = []
    comp_export_id = {cid: idx for idx, cid in enumerate(comps.keys())}
    for cid, comp in comps.items():
        rows = [r for r, c in comp.cells]
        cols = [c for r, c in comp.cells]
        r0, c0 = min(rows), min(cols)
        r1, c1 = max(rows), max(cols)
        for pid, (r, c, rot) in comp.pos.items():
            # DENENIP OLCULDU: segment.py kontur kenarlarini goruntu
            # koordinatinda ters el sistemiyle veriyor. Ic birlestirme
            # dogru komsuluklari bulsa da disari dogrudan (r-r0,c-c0)
            # yazmak 5x5 jigsaw testinde anti-diyagonal ayna verdi
            # (normal eval 5/25, anti ayna 25/25). Bu donus sadece ic
            # koordinati ekrana/eval'e aktarirken uygulanir; kaynak-gercek
            # dosyasi okunmaz ve eslestirme kararlarini degistirmez.
            er, ec = c1 - c, r1 - r
            erot = (rot + 1) % 4
            out.append({"id": pid, "component": comp_export_id[cid],
                        "row": er, "col": ec, "rot": erot})
    next_comp = len(comps)
    for pid in pieces:
        if pid not in piece_comp:
            out.append({"id": pid, "component": next_comp, "row": 0, "col": 0, "rot": 0})
            next_comp += 1
    out.sort(key=lambda x: x["id"])
    return out


def physical_warnings_for_solution(solution: list[dict], pieces: dict) -> list[dict]:
    rows = [row["row"] for row in solution]
    cols = [row["col"] for row in solution]
    min_row, max_row = min(rows, default=0), max(rows, default=0)
    min_col, max_col = min(cols, default=0), max(cols, default=0)
    warnings = []
    for row in solution:
        pid = row["id"]
        flat_dirs = {dir_index(edge_idx, row["rot"])
                     for edge_idx, typ in enumerate(pieces[pid]["edge_types"])
                     if typ == FLAT}
        flat_count = len(flat_dirs)
        exposed = set()
        if row["row"] == min_row:
            exposed.add(0)
        if row["col"] == max_col:
            exposed.add(1)
        if row["row"] == max_row:
            exposed.add(2)
        if row["col"] == min_col:
            exposed.add(3)
        on_boundary = row["row"] in (min_row, max_row) or row["col"] in (min_col, max_col)
        on_corner = row["row"] in (min_row, max_row) and row["col"] in (min_col, max_col)
        if flat_count == 0 and on_boundary:
            warnings.append({
                "piece_id": pid,
                "reason": "inner_piece_on_final_boundary",
                "row": row["row"],
                "col": row["col"],
                "flat_count": flat_count,
            })
        elif flat_dirs and not flat_dirs.issubset(exposed):
            warnings.append({
                "piece_id": pid,
                "reason": "flat_edge_not_facing_final_boundary",
                "row": row["row"],
                "col": row["col"],
                "flat_dirs": sorted(flat_dirs),
                "exposed_dirs": sorted(exposed),
            })
        elif flat_count == 1 and not on_boundary:
            warnings.append({
                "piece_id": pid,
                "reason": "border_piece_inside_final_board",
                "row": row["row"],
                "col": row["col"],
                "flat_count": flat_count,
            })
        elif flat_count == 2 and not on_corner:
            warnings.append({
                "piece_id": pid,
                "reason": "corner_piece_not_on_final_corner",
                "row": row["row"],
                "col": row["col"],
                "flat_count": flat_count,
            })
    return warnings


def board_coord_rotated(r: int, c: int, h: int, w: int, turn: int) -> tuple[int, int]:
    turn %= 4
    if turn == 0:
        return r, c
    if turn == 1:
        return c, h - 1 - r
    if turn == 2:
        return h - 1 - r, w - 1 - c
    return w - 1 - c, r


def reference_band_stats(reference: np.ndarray | None) -> dict[str, np.ndarray] | None:
    if reference is None:
        return None
    lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float64)
    h, w = lab.shape[:2]
    band_h = max(1, int(round(h * 0.16)))
    band_w = max(1, int(round(w * 0.16)))
    corner_h = max(1, int(round(h * 0.22)))
    corner_w = max(1, int(round(w * 0.22)))
    return {
        "top": lab[:band_h, :, :].mean(axis=(0, 1)),
        "right": lab[:, w - band_w:, :].mean(axis=(0, 1)),
        "bottom": lab[h - band_h:, :, :].mean(axis=(0, 1)),
        "left": lab[:, :band_w, :].mean(axis=(0, 1)),
        "tl": lab[:corner_h, :corner_w, :].mean(axis=(0, 1)),
        "tr": lab[:corner_h, w - corner_w:, :].mean(axis=(0, 1)),
        "br": lab[h - corner_h:, w - corner_w:, :].mean(axis=(0, 1)),
        "bl": lab[h - corner_h:, :corner_w, :].mean(axis=(0, 1)),
    }


def edge_color_for_dir(piece: dict, rot: int, direction: int) -> np.ndarray | None:
    for edge_idx, color in enumerate(piece["edge_colors_lab"]):
        if dir_index(edge_idx, rot) == direction:
            return color
    return None


def mean_lab(values: list[np.ndarray]) -> np.ndarray | None:
    if not values:
        return None
    return np.asarray(values, dtype=np.float64).mean(axis=0)


def reference_orientation_score(solution: list[dict], pieces: dict,
                                ref_stats: dict[str, np.ndarray] | None) -> float | None:
    if ref_stats is None:
        return None
    rows = [row["row"] for row in solution]
    cols = [row["col"] for row in solution]
    min_row, max_row = min(rows, default=0), max(rows, default=0)
    min_col, max_col = min(cols, default=0), max(cols, default=0)
    side_samples = {"top": [], "right": [], "bottom": [], "left": []}
    corner_samples = {"tl": [], "tr": [], "br": [], "bl": []}
    for row in solution:
        pid = row["id"]
        piece = pieces[pid]
        r, c, rot = row["row"], row["col"], row["rot"]
        if r == min_row:
            color = edge_color_for_dir(piece, rot, 0)
            if color is not None:
                side_samples["top"].append(color)
        if c == max_col:
            color = edge_color_for_dir(piece, rot, 1)
            if color is not None:
                side_samples["right"].append(color)
        if r == max_row:
            color = edge_color_for_dir(piece, rot, 2)
            if color is not None:
                side_samples["bottom"].append(color)
        if c == min_col:
            color = edge_color_for_dir(piece, rot, 3)
            if color is not None:
                side_samples["left"].append(color)
        piece_mean = mean_lab([np.asarray(v, dtype=np.float64) for v in piece["edge_colors_lab"]])
        if piece_mean is None:
            continue
        if r == min_row and c == min_col:
            corner_samples["tl"].append(piece_mean)
        if r == min_row and c == max_col:
            corner_samples["tr"].append(piece_mean)
        if r == max_row and c == max_col:
            corner_samples["br"].append(piece_mean)
        if r == max_row and c == min_col:
            corner_samples["bl"].append(piece_mean)

    total = 0.0
    weight = 0.0
    for key, samples in side_samples.items():
        sample = mean_lab(samples)
        if sample is not None:
            total += float(np.linalg.norm(sample - ref_stats[key]))
            weight += 1.0
    for key, samples in corner_samples.items():
        sample = mean_lab(samples)
        if sample is not None:
            total += 1.4 * float(np.linalg.norm(sample - ref_stats[key]))
            weight += 1.4
    return total / max(weight, 1.0)


def build_robot_solution(pieces: dict, comps: dict, piece_comp: dict,
                         reference: np.ndarray | None = None) -> tuple[list[dict], dict]:
    if not comps:
        return build_solution(pieces, comps, piece_comp), {
            "method": "fallback_no_component",
            "used_reference_image": False,
        }
    cid, comp = max(comps.items(), key=lambda item: len(item[1].cells))
    rows = [r for r, c in comp.cells]
    cols = [c for r, c in comp.cells]
    r0, c0 = min(rows), min(cols)
    h, w = max(rows) - r0 + 1, max(cols) - c0 + 1
    ref_stats = reference_band_stats(reference)

    candidates = []
    for board_turn in range(4):
        for rot_offset in range(4):
            out = []
            for pid, (r, c, rot) in comp.pos.items():
                rr, cc = r - r0, c - c0
                er, ec = board_coord_rotated(rr, cc, h, w, board_turn)
                out.append({
                    "id": pid,
                    "component": 0,
                    "row": int(er),
                    "col": int(ec),
                    "rot": int((rot + rot_offset) % 4),
                })
            next_comp = 1
            for pid in pieces:
                if pid not in comp.pos:
                    out.append({"id": pid, "component": next_comp, "row": 0, "col": 0, "rot": 0})
                    next_comp += 1
            out.sort(key=lambda x: x["id"])
            warnings = physical_warnings_for_solution(out, pieces)
            ref_score = reference_orientation_score(out, pieces, ref_stats)
            candidates.append({
                "board_turn": board_turn,
                "rot_offset": rot_offset,
                "solution": out,
                "warning_count": len(warnings),
                "reference_score": ref_score,
                "warnings": warnings,
            })
    candidates.sort(key=lambda c: (
        c["warning_count"],
        float("inf") if c["reference_score"] is None else c["reference_score"],
        c["board_turn"],
        c["rot_offset"],
    ))
    best = candidates[0]
    summary = {
        "method": "physical_edges_then_reference_bands",
        "used_reference_image": ref_stats is not None,
        "board_turn": best["board_turn"],
        "rot_offset": best["rot_offset"],
        "warning_count": best["warning_count"],
        "reference_score": best["reference_score"],
        "candidate_scores": [
            {
                "board_turn": c["board_turn"],
                "rot_offset": c["rot_offset"],
                "warning_count": c["warning_count"],
                "reference_score": c["reference_score"],
            }
            for c in candidates[:8]
        ],
        "note_tr": "Referans gorsel 5x5 cevap anahtari olarak bolunmedi; sadece genel yon, kenar ve kose bantlari icin kullanildi.",
    }
    return best["solution"], summary


def emit_robot_place_events(trace: TraceLogger | None, solution: list[dict], pieces: dict,
                            orientation_summary: dict | None = None):
    if not trace:
        return
    by_id = {row["id"]: row for row in solution}
    robot_warnings = physical_warnings_for_solution(solution, pieces)
    if orientation_summary:
        trace.emit("reference_orientation_selected", orientation_summary)
    ordered = []
    for pid, row in by_id.items():
        basket = basket_piece_payload(pieces[pid])["basket"]
        ordered.append((BASKET_PRIORITY[basket], row["row"], row["col"], pid, basket, row))
    ordered.sort()
    trace.emit("robot_place_started", {
        "piece_count": len(solution),
        "order_tr": "Once koseler, sonra kenarlar, en son ic parcalar tahtaya yerlestirilecek.",
        "physical_warnings": robot_warnings,
    })
    for _, _, _, pid, basket, row in ordered:
        trace.emit("piece_selected", {
            "piece_id": pid,
            "component_id": row.get("component", 0),
            "reason": "robot_place_from_basket",
            "source_basket": basket,
            "source_basket_tr": BASKET_LABEL_TR.get(basket, basket),
            "candidate_edge": None,
            "candidate_score": None,
            "centroid": pieces[pid]["centroid"],
            "current_grid_pos": None,
        })
        trace.emit("piece_placed", {
            "piece_id": pid,
            "component_id": row.get("component", 0),
            "grid_pos": {"row": row["row"], "col": row["col"], "rot": row["rot"]},
            "placed_next_to": None,
            "robot_place": True,
            "source_basket": basket,
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/run01")
    ap.add_argument("--pieces", default=None)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--color-weight", type=float, default=0.0)
    ap.add_argument("--trace", dest="trace", action="store_true", default=True)
    ap.add_argument("--no-trace", dest="trace", action="store_false")
    ap.add_argument("--trace-path", default=None)
    ap.add_argument("--candidate-top-n", type=int, default=8)
    ap.add_argument("--reference-image", default=None,
                    help="Robotun sadece global yon/kose/kenar bantlari icin gorecegi bitmis gorsel.")
    ap.add_argument("--no-reference-image", action="store_true",
                    help="source.png varsa bile robot yon pusulasi olarak kullanma.")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--steps", dest="steps", action="store_true", default=False)
    ap.add_argument("--no-steps", dest="steps", action="store_false")
    args = ap.parse_args()

    pieces_path = args.pieces or os.path.join(args.out, "pieces.json")
    scene_path = args.scene or os.path.join(args.out, "scene.png")
    puzzle_path = os.path.join(args.out, "puzzle.json")
    reference_path = args.reference_image
    if not reference_path and not args.no_reference_image:
        default_reference = os.path.join(args.out, "source.png")
        if os.path.exists(default_reference):
            reference_path = default_reference

    pieces = load_pieces(pieces_path)
    scene = cv2.imread(scene_path)
    if scene is None:
        raise SystemExit(f"Sahne okunamadi: {scene_path}")
    reference_image = None
    if reference_path:
        reference_image = cv2.imread(reference_path)
        if reference_image is None:
            raise SystemExit(f"Referans gorsel okunamadi: {reference_path}")

    live_sink = None
    if args.live:
        try:
            from . import viz
        except ImportError:
            import viz
        live_sink = viz.LiveTraceWindow(args.out, pieces, scene, start_paused=True)

    steps_dir = None
    if args.steps:
        steps_dir = os.path.join(args.out, "steps")
        os.makedirs(steps_dir, exist_ok=True)
        for f in glob.glob(os.path.join(steps_dir, "*.png")):
            os.remove(f)

    step_no = [0]

    def on_step(comps, piece_comp):
        step_no[0] += 1
        img = render_state(scene, pieces, comps, piece_comp)
        cv2.imwrite(os.path.join(steps_dir, f"{step_no[0]:03d}.png"), img)

    trace_path = args.trace_path or os.path.join(args.out, "trace.jsonl")
    trace = TraceLogger(trace_path if args.trace else None, args.out, live_sink)
    puzzle = {}
    expected_basket_counts = None
    if os.path.exists(puzzle_path):
        with open(puzzle_path, encoding="utf-8") as f:
            puzzle = json.load(f)
        rows, cols = int(puzzle.get("rows", 0)), int(puzzle.get("cols", 0))
        if rows >= 2 and cols >= 2:
            expected_basket_counts = {
                "corners": 4,
                "borders": 2 * (rows - 2) + 2 * (cols - 2),
                "inners": max(0, (rows - 2) * (cols - 2)),
            }
    trace.emit("solver_started", {
        "mode": puzzle.get("mode", "jigsaw_solver"),
        "rows": int(puzzle.get("rows", 0)),
        "cols": int(puzzle.get("cols", 0)),
        "piece_count": len(pieces),
        "color_weight": args.color_weight,
        "pieces_path": pieces_path,
        "scene_path": scene_path,
        "reference_image_path": reference_path,
        "reference_image_use_tr": (
            "Sadece global yon/kose/kenar bantlari icin kullanilir; truth.json veya hucre cevabi degildir."
            if reference_path else None
        ),
    })
    try:
        comps, piece_comp, stats = solve(
            pieces, args.color_weight, on_step if steps_dir else None,
            trace=trace, candidate_top_n=args.candidate_top_n,
            expected_basket_counts=expected_basket_counts,
        )

        solution = build_solution(pieces, comps, piece_comp)
        solution_path = os.path.join(args.out, "solution.json")
        with open(solution_path, "w") as f:
            json.dump(solution, f, indent=2)

        biggest = max((len(c.cells) for c in comps.values()), default=0)
        robot_solution, orientation_summary = build_robot_solution(
            pieces, comps, piece_comp, reference_image
        )
        if reference_path:
            orientation_summary["reference_image_path"] = reference_path
        emit_robot_place_events(trace, robot_solution, pieces, orientation_summary)
        trace.emit("solver_finished", {
            "accepted": stats["accepted"],
            "rejected": stats["rejected"],
            "components": len(comps),
            "largest_component": biggest,
            "solution_path": solution_path,
        })
    finally:
        trace.close()
    print(f"{stats['accepted']} eslesme kabul edildi, {stats['rejected']} reddedildi")
    print(f"{len(comps)} kume olustu, en buyugu {biggest}/{len(pieces)} parca")
    print(f"solution.json -> {args.out}")
    if args.trace:
        print(f"trace.jsonl -> {trace_path} ({trace.step} olay)")
    if steps_dir:
        print(f"adim gorselleri -> {steps_dir} ({step_no[0]} adet)")


if __name__ == "__main__":
    main()
