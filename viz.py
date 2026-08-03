"""
trace.jsonl oynatici.

Kullanim:
    python -m puzzlebot.viz data/run01
    python -m puzzlebot.viz data/run01 --from 120 --export out.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import textwrap

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QGraphicsRectItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QMainWindow

try:
    from . import match as pm
except ImportError:  # python viz.py ile calistirmak icin
    import match as pm


WIN = "puzzlebot trace"
CANVAS_W, CANVAS_H = 1900, 1120
MARGIN = 20
TOP_Y = 52
SCENE_W, SCENE_H = 900, 620
BOARD_X, BOARD_Y = 980, TOP_Y
BOARD_W, BOARD_H = 900, 620
TEXT_X, TEXT_Y = 20, 700
TEXT_W, TEXT_H = 1860, 378

COLORS = {
    "bg": (231, 235, 240),
    "panel": (250, 251, 253),
    "panel_alt": (241, 245, 249),
    "border": (196, 204, 214),
    "grid": (116, 178, 196),
    "text": (32, 40, 52),
    "muted": (105, 116, 130),
    "accent": (28, 102, 214),
    "accent_soft": (225, 237, 255),
    "accept": (25, 137, 84),
    "reject": (196, 50, 50),
    "warn": (226, 124, 34),
}


class TraceState:
    def __init__(self, run_dir: str, pieces: dict, scene: np.ndarray):
        self.run_dir = run_dir
        self.pieces = pieces
        self.scene = scene
        self.current_piece = None
        self.current_edge = None
        self.candidates = []
        self.last_event = None
        self.last_rejected = None
        self.last_accepted = None
        self.placements = {}
        self.component_by_piece = {}
        self.rot_by_piece = {}
        self.puzzle_meta = load_puzzle_meta(run_dir)
        self.mode = self.puzzle_meta.get("mode")
        self.rows = self.puzzle_meta.get("rows")
        self.cols = self.puzzle_meta.get("cols")
        self.history = []
        self.history_scroll = 0
        self.best_digit = None
        self.baskets = None
        self.basket_total_counts = {}
        self.thumb_cache = {}
        self.basketed_piece_ids = set()
        self.solve_taken_piece_ids = set()
        self.basket_scroll = 0
        self.scene_bg_hsv = scene_background_hsv(scene)
        self.placements_are_display_coords = False
        self.graphics_items_mode = False
        self.scene_piece_positions = {}
        self.board_piece_positions = {}
        self.board_buffer_piece_slots = {}
        self.straightened_piece_ids = set()

    def copy(self):
        other = TraceState(self.run_dir, self.pieces, self.scene)
        other.current_piece = self.current_piece
        other.current_edge = self.current_edge
        other.candidates = list(self.candidates)
        other.last_event = self.last_event
        other.last_rejected = self.last_rejected
        other.last_accepted = self.last_accepted
        other.placements = dict(self.placements)
        other.component_by_piece = dict(self.component_by_piece)
        other.rot_by_piece = dict(self.rot_by_piece)
        other.mode = self.mode
        other.rows = self.rows
        other.cols = self.cols
        other.history = list(self.history)
        other.history_scroll = self.history_scroll
        other.best_digit = dict(self.best_digit) if self.best_digit else None
        other.puzzle_meta = self.puzzle_meta
        other.baskets = json.loads(json.dumps(self.baskets)) if self.baskets else None
        other.basket_total_counts = dict(self.basket_total_counts)
        other.thumb_cache = self.thumb_cache
        other.basketed_piece_ids = set(self.basketed_piece_ids)
        other.solve_taken_piece_ids = set(self.solve_taken_piece_ids)
        other.basket_scroll = self.basket_scroll
        other.scene_bg_hsv = self.scene_bg_hsv
        other.placements_are_display_coords = self.placements_are_display_coords
        other.graphics_items_mode = self.graphics_items_mode
        other.scene_piece_positions = dict(self.scene_piece_positions)
        other.board_piece_positions = dict(self.board_piece_positions)
        other.board_buffer_piece_slots = dict(self.board_buffer_piece_slots)
        other.straightened_piece_ids = set(self.straightened_piece_ids)
        return other

    def apply(self, ev: dict, auto_scroll: bool = True):
        self.last_event = ev
        line = history_line(ev)
        if line:
            self.history.append(line)
            if auto_scroll:
                self.history_scroll = 0
        typ, data = ev["type"], ev.get("data", {})
        if typ == "solver_started":
            self.mode = data.get("mode")
            self.rows = data.get("rows")
            self.cols = data.get("cols")
        elif typ == "basket_sort_started":
            self.basket_total_counts = dict(data.get("counts", {}))
            self.baskets = {
                "counts": dict(data.get("counts", {})),
                "expected_counts": dict(data.get("expected_counts") or {}),
                "warnings": list(data.get("warnings") or []),
                "corners": [],
                "borders": [],
                "inners": [],
                "by_counts": {},
                "by_pattern": {},
                "pieces": [],
            }
        elif typ == "basket_piece_selected":
            self.current_piece = data.get("piece_id")
            self.current_edge = None
        elif typ == "basket_piece_analyzed":
            self.current_piece = data.get("piece_id", self.current_piece)
        elif typ == "basket_piece_placed":
            self.current_piece = None
            self.current_edge = None
            if self.baskets is None:
                self.baskets = {"corners": [], "borders": [], "inners": [], "counts": {}}
            basket = data.get("basket")
            pid = data.get("piece_id")
            if basket in ("corners", "borders", "inners") and pid is not None:
                self.baskets.setdefault(basket, [])
                if pid not in self.baskets[basket]:
                    self.baskets[basket].append(pid)
                self.basketed_piece_ids.add(int(pid))
                self.baskets["counts"] = {k: len(self.baskets.get(k, [])) for k in ("corners", "borders", "inners")}
        elif typ == "basket_sort_finished":
            self.baskets = json.loads(json.dumps(data))
            self.basket_total_counts = dict(data.get("counts", {}))
        elif typ == "piece_selected":
            self.current_piece = data.get("piece_id")
            self.current_edge = data.get("candidate_edge")
            self.last_rejected = None
        elif typ == "edge_analyzed":
            self.current_piece = data.get("piece_id", self.current_piece)
        elif typ == "candidates_ranked":
            self.current_piece = data.get("piece_id", self.current_piece)
            self.current_edge = data.get("edge", self.current_edge)
            self.candidates = data.get("candidates", [])
            if self.mode == "number_squares_1_to_9" and self.candidates:
                c = self.candidates[0]
                label = c.get("geometric_status", "")
                number = None
                if isinstance(label, str) and label.startswith("digit="):
                    number = int(label.split()[0].split("=")[1])
                self.best_digit = {
                    "piece_id": self.current_piece,
                    "number": number,
                    "rot": c.get("rotation", 0),
                    "score": c.get("total_score", 0.0),
                }
            elif self.mode == "dot_squares_1_to_16" and self.candidates:
                c = self.candidates[0]
                label = c.get("geometric_status", "")
                count = None
                if isinstance(label, str) and label.startswith("dots="):
                    count = int(label.split()[0].split("=")[1])
                self.best_digit = {
                    "piece_id": self.current_piece,
                    "number": count,
                    "rot": c.get("rotation", 0),
                    "score": c.get("total_score", 0.0),
                }
        elif typ == "match_rejected":
            self.last_rejected = data
        elif typ == "match_accepted":
            self.last_accepted = data
            self.last_rejected = None
        elif typ == "rotation_applied":
            self.straightened_piece_ids.add(int(data["piece_id"]))
            self.rot_by_piece[data["piece_id"]] = data.get("to_rot", 0)
        elif typ == "robot_place_started":
            self.current_piece = None
            self.current_edge = None
            self.placements = {}
            self.component_by_piece = {}
            self.rot_by_piece = {}
            self.solve_taken_piece_ids = set()
            self.straightened_piece_ids = set()
            self.placements_are_display_coords = True
        elif typ == "piece_placed":
            gp = data["grid_pos"]
            pid = data["piece_id"]
            self.current_piece = None
            self.current_edge = None
            self.solve_taken_piece_ids.add(int(pid))
            if self.baskets:
                for key in ("corners", "borders", "inners"):
                    self.baskets[key] = [x for x in self.baskets.get(key, []) if int(x) != int(pid)]
                self.baskets["counts"] = {key: len(self.baskets.get(key, [])) for key in ("corners", "borders", "inners")}
            self.straightened_piece_ids.add(int(pid))
            self.board_piece_positions.pop(pid, None)
            self.board_buffer_piece_slots.pop(pid, None)
            self.placements[pid] = (gp["row"], gp["col"], gp["rot"])
            self.rot_by_piece[pid] = gp["rot"]
            self.component_by_piece[pid] = data.get("component_id")


def read_events(path: str):
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def is_background_solver_event(ev: dict, mode: str | None = None) -> bool:
    """Trace icinde kalsin, ama robot oynatiminda tek tek durak olmasin."""
    if mode != "jigsaw_image_grid":
        return False
    typ = ev.get("type")
    data = ev.get("data", {})
    if typ in {
        "solve_stage_started",
        "edge_analyzed",
        "candidates_ranked",
        "match_rejected",
        "match_accepted",
        "rotation_applied",
        "component_piece_positioned",
    }:
        return True
    if typ == "piece_selected":
        return data.get("reason") != "robot_place_from_basket"
    if typ == "piece_placed":
        return not data.get("robot_place")
    return False


def load_puzzle_meta(run_dir: str):
    path = os.path.join(run_dir, "puzzle.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            puzzle = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        "mode": puzzle.get("mode"),
        "rows": int(puzzle.get("rows", 0) or 0) or None,
        "cols": int(puzzle.get("cols", 0) or 0) or None,
        "piece_count": int(puzzle.get("piece_count", 0) or 0) or None,
        "piece_width": int(puzzle.get("piece_width", 128)),
        "piece_height": int(puzzle.get("piece_height", 128)),
    }


def fit_image(img: np.ndarray, max_w: int, max_h: int):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return resized, scale


def scene_background_hsv(scene: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    border = np.concatenate([
        hsv[:6].reshape(-1, 3), hsv[-6:].reshape(-1, 3),
        hsv[:, :6].reshape(-1, 3), hsv[:, -6:].reshape(-1, 3),
    ])
    return np.median(border, axis=0)


def background_like_mask(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dh = np.minimum(np.abs(hsv[:, :, 0].astype(int) - bg[0]),
                    180 - np.abs(hsv[:, :, 0].astype(int) - bg[0]))
    ds = np.abs(hsv[:, :, 1].astype(int) - bg[1])
    dv = np.abs(hsv[:, :, 2].astype(int) - bg[2])
    return ((dh <= 18) & (ds <= 85) & (dv <= 85))


def remove_scene_background(img: np.ndarray, fill_color=COLORS["panel"], bg_hsv: np.ndarray | None = None) -> np.ndarray:
    bg = scene_background_hsv(img) if bg_hsv is None else bg_hsv
    bg_mask = background_like_mask(img, bg)
    out = img.copy()
    out[bg_mask] = fill_color
    return out


def piece_cutout(img: np.ndarray, fill_color=COLORS["panel"]) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    border = np.concatenate([
        hsv[:4].reshape(-1, 3), hsv[-4:].reshape(-1, 3),
        hsv[:, :4].reshape(-1, 3), hsv[:, -4:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    dh = np.minimum(np.abs(hsv[:, :, 0].astype(int) - bg[0]),
                    180 - np.abs(hsv[:, :, 0].astype(int) - bg[0]))
    ds = np.abs(hsv[:, :, 1].astype(int) - bg[1])
    dv = np.abs(hsv[:, :, 2].astype(int) - bg[2])
    fg = ((dh > 9) | (ds > 38) | (dv > 38)).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    alpha = cv2.GaussianBlur(fg, (5, 5), 0).astype(np.float32) / 255.0
    alpha = alpha[:, :, None]
    fill = np.full_like(img, fill_color, dtype=np.uint8)
    return np.clip(img.astype(np.float32) * alpha + fill.astype(np.float32) * (1.0 - alpha),
                   0, 255).astype(np.uint8)


def piece_alpha_mask(img: np.ndarray, bg_hsv: np.ndarray) -> np.ndarray:
    bg_like = background_like_mask(img, bg_hsv)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    padding_like = (gray < 45) | (gray > 235)
    removable = (bg_like | padding_like).astype(np.uint8)
    flood = removable.copy()
    mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)
    for sx, sy in ((0, 0), (flood.shape[1] - 1, 0), (0, flood.shape[0] - 1), (flood.shape[1] - 1, flood.shape[0] - 1)):
        if flood[sy, sx]:
            cv2.floodFill(flood, mask, (sx, sy), 2)
    alpha = np.where(flood == 2, 0, 255).astype(np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.GaussianBlur(alpha, (5, 5), 0)


def blit_alpha(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray, x: int, y: int):
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + sw), min(dh, y + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - x, y0 - y
    src_roi = src[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
    alpha_roi = alpha[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)[:, :, None] / 255.0
    dst_roi = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = np.clip(src_roi * alpha_roi + dst_roi * (1.0 - alpha_roi), 0, 255).astype(np.uint8)


def piece_contour_points(piece: dict) -> np.ndarray:
    pts = np.vstack([np.asarray(edge, dtype=np.float32) for edge in piece.get("edges_xy", [])])
    return pts.reshape(-1, 2)


def piece_bbox_with_pad(state: TraceState, piece: dict):
    pts = piece_contour_points(piece)
    x, y, w, h = cv2.boundingRect(pts.astype(np.int32).reshape(-1, 1, 2))
    pad = max(12, int(0.08 * max(w, h)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(state.scene.shape[1], x + w + pad), min(state.scene.shape[0], y + h + pad)
    return x0, y0, x1, y1, pts


def piece_object_image(state: TraceState, pid: int, size: int | None = None,
                       upright: bool = False) -> tuple[np.ndarray, np.ndarray]:
    cache_key = ("piece_obj", int(pid), int(size or 0), bool(upright))
    cached = state.thumb_cache.get(cache_key)
    if cached is not None:
        return cached
    piece = state.pieces[pid]
    x0, y0, x1, y1, pts = piece_bbox_with_pad(state, piece)
    crop = state.scene[y0:y1, x0:x1].copy()
    alpha = np.zeros(crop.shape[:2], np.uint8)
    local_pts = (pts - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(alpha, [local_pts], 255)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
    if upright:
        cx, cy = np.asarray(piece["centroid"], dtype=np.float32) - np.array([x0, y0], dtype=np.float32)
        corners = np.asarray(piece["corners_xy"], dtype=np.float32) - np.array([x0, y0], dtype=np.float32)
        ordered = order_corners(corners)
        a, b = ordered[0], ordered[1]
        angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        side = max(crop.shape[:2])
        canvas = np.zeros((side, side, 3), np.uint8)
        alpha_canvas = np.zeros((side, side), np.uint8)
        ox = (side - crop.shape[1]) // 2
        oy = (side - crop.shape[0]) // 2
        canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        alpha_canvas[oy:oy + alpha.shape[0], ox:ox + alpha.shape[1]] = alpha
        center = (float(cx + ox), float(cy + oy))
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        crop = cv2.warpAffine(canvas, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        alpha = cv2.warpAffine(alpha_canvas, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=0)
    if size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)
    result = (crop, alpha)
    state.thumb_cache[cache_key] = result
    return result


def piece_object_upright_by_edge(state: TraceState, pid: int, north_edge_idx: int,
                                 size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    cache_key = ("piece_obj_edge", int(pid), int(north_edge_idx), int(size or 0))
    cached = state.thumb_cache.get(cache_key)
    if cached is not None:
        return cached
    piece = state.pieces[pid]
    corners = np.asarray(piece["corners_xy"], dtype=np.float64)
    cx, cy = piece["centroid"]
    radius = float(np.max(np.linalg.norm(corners - [cx, cy], axis=1))) * 1.15
    side = max(8, int(round(radius * 2)))
    x0, y0 = int(round(cx - radius)), int(round(cy - radius))

    canvas = np.zeros((side, side, 3), np.uint8)
    alpha = np.zeros((side, side), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(state.scene.shape[1], x0 + side), min(state.scene.shape[0], y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        dx0, dy0 = sx0 - x0, sy0 - y0
        canvas[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = state.scene[sy0:sy1, sx0:sx1]

    pts = piece_contour_points(piece) - np.array([x0, y0], dtype=np.float32)
    cv2.fillPoly(alpha, [pts.astype(np.int32)], 255)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

    edge_pts = np.asarray(piece.get("edges_xy", [])[north_edge_idx], dtype=np.float64)
    a, b = edge_pts[0], edge_pts[-1]
    angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    M = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
    crop = cv2.warpAffine(canvas, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    alpha = cv2.warpAffine(alpha, M, (side, side), flags=cv2.INTER_LINEAR, borderValue=0)
    if size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (size, size), interpolation=cv2.INTER_AREA)
    result = (crop, alpha)
    state.thumb_cache[cache_key] = result
    return result


def jigsaw_cell_aspect(state: TraceState) -> float:
    source_path = os.path.join(state.run_dir, "source.png")
    if state.rows and state.cols and os.path.exists(source_path):
        src = cv2.imread(source_path)
        if src is not None and src.shape[0] > 0 and src.shape[1] > 0:
            return float(src.shape[1] * state.rows) / float(src.shape[0] * state.cols)
    ratios = []
    for pid, (_, _, rot) in state.placements.items():
        piece = state.pieces.get(pid)
        if not piece:
            continue
        corners = np.asarray(piece["corners_xy"], dtype=np.float32)
        a = corners[rot % 4]
        b = corners[(rot + 1) % 4]
        c = corners[(rot + 2) % 4]
        width = float(np.linalg.norm(b - a))
        height = float(np.linalg.norm(c - b))
        if width > 1 and height > 1:
            ratios.append(width / height)
    if not ratios:
        return 1.0
    return float(np.median(ratios))


def piece_warped_to_cell(state: TraceState, pid: int, north_edge_idx: int,
                         cell_w: int, cell_h: int,
                         reflected_display: bool = False) -> tuple[np.ndarray, np.ndarray, int, int]:
    cache_key = ("piece_cell_warp", int(pid), int(north_edge_idx), int(cell_w), int(cell_h), bool(reflected_display))
    cached = state.thumb_cache.get(cache_key)
    if cached is not None:
        return cached
    piece = state.pieces[pid]
    x0, y0, x1, y1, pts = piece_bbox_with_pad(state, piece)
    crop = state.scene[y0:y1, x0:x1].copy()
    alpha = np.zeros(crop.shape[:2], np.uint8)
    local_pts = (pts - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(alpha, [local_pts], 255)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0)

    corners = np.asarray(piece["corners_xy"], dtype=np.float32)
    if reflected_display:
        order = [north_edge_idx + 2, north_edge_idx + 1, north_edge_idx, north_edge_idx + 3]
    else:
        order = [north_edge_idx + i for i in range(4)]
    src = np.array([corners[i % 4] for i in order], dtype=np.float32)
    src_local = src - np.array([x0, y0], dtype=np.float32)
    dst = np.array([[0, 0], [cell_w, 0], [cell_w, cell_h], [0, cell_h]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_local, dst)
    contour_dst = cv2.perspectiveTransform((pts - np.array([x0, y0], dtype=np.float32)).reshape(-1, 1, 2), H).reshape(-1, 2)
    min_x = int(math.floor(float(np.min(contour_dst[:, 0])))) - 2
    min_y = int(math.floor(float(np.min(contour_dst[:, 1])))) - 2
    max_x = int(math.ceil(float(np.max(contour_dst[:, 0])))) + 2
    max_y = int(math.ceil(float(np.max(contour_dst[:, 1])))) + 2
    out_w = max(1, max_x - min_x)
    out_h = max(1, max_y - min_y)
    T = np.array([[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]], dtype=np.float32)
    H2 = T @ H
    warped = cv2.warpPerspective(crop, H2, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    warped_alpha = cv2.warpPerspective(alpha, H2, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0)
    result = (warped, warped_alpha, min_x, min_y)
    state.thumb_cache[cache_key] = result
    return result


def hide_piece_on_scene(img: np.ndarray, piece: dict, fill_color=COLORS["panel"]):
    pts = np.vstack([np.asarray(edge, dtype=np.int32) for edge in piece.get("edges_xy", [])])
    if pts.size == 0:
        return
    x, y, w, h = cv2.boundingRect(pts.reshape(-1, 1, 2))
    pad = 18
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
    img[y0:y1, x0:x1] = fill_color


def scene_piece_thumb_size(state: TraceState) -> int:
    content_y = 48
    _scene_small, scale = fit_image(state.scene, SCENE_W - 34, SCENE_H - content_y - 18)
    sizes = []
    for piece in state.pieces.values():
        pts = np.vstack([np.asarray(edge, dtype=np.float32) for edge in piece.get("edges_xy", [])])
        if pts.size == 0:
            continue
        x, y, w, h = cv2.boundingRect(pts.reshape(-1, 1, 2))
        sizes.append(max(w, h) * scale)
    if not sizes:
        return 72
    return int(max(58, min(96, round(float(np.median(sizes))))))


def scene_panel_transform(state: TraceState):
    content_y = 48
    _scene_small, scale = fit_image(state.scene, SCENE_W - 34, SCENE_H - content_y - 18)
    ox = (SCENE_W - int(round(state.scene.shape[1] * scale))) // 2
    oy = content_y + (SCENE_H - content_y - int(round(state.scene.shape[0] * scale))) // 2
    return scale, ox, oy


def scene_hit_test(state: TraceState, canvas_x: float, canvas_y: float) -> int | None:
    panel_x = canvas_x - MARGIN
    panel_y = canvas_y - TOP_Y
    if panel_x < 0 or panel_x >= SCENE_W or panel_y < 0 or panel_y >= SCENE_H:
        return None
    if state.graphics_items_mode:
        for pid in reversed(list(state.pieces)):
            if pid in state.basketed_piece_ids or pid in state.placements or pid in state.board_piece_positions:
                continue
            _pixmap, path, x, y = piece_pixmap_and_path(state, pid)
            x, y = state.scene_piece_positions.get(pid, (x, y))
            if path.contains(QPointF(float(canvas_x - x), float(canvas_y - y))):
                return int(pid)
        return None
    scale, ox, oy = scene_panel_transform(state)
    sx = (panel_x - ox) / scale
    sy = (panel_y - oy) / scale
    if sx < 0 or sy < 0 or sx >= state.scene.shape[1] or sy >= state.scene.shape[0]:
        return None
    best = None
    best_dist = float("inf")
    for pid, piece in state.pieces.items():
        if pid in state.basketed_piece_ids or pid in state.placements:
            continue
        pts = piece_contour_points(piece).astype(np.float32)
        hit = cv2.pointPolygonTest(pts, (float(sx), float(sy)), True)
        if hit >= 0:
            return int(pid)
        dist = abs(hit)
        if dist < best_dist and dist <= 14 / max(scale, 1e-6):
            best = int(pid)
            best_dist = dist
    return best


def board_grid_geometry(state: TraceState) -> tuple[int, int, int, int, int, int] | None:
    if not is_square_grid_mode(state):
        return None
    rows = state.rows or 0
    cols = state.cols or 0
    if rows <= 0 or cols <= 0:
        return None
    reserve_right = 240 if getattr(state, "graphics_items_mode", False) else 74
    avail_w = BOARD_W - reserve_right - 48
    reserve_detail = 210 if state.mode in ("number_squares_1_to_9", "dot_squares_1_to_16") else 92
    avail_h = BOARD_H - reserve_detail
    if is_rect_grid_mode(state):
        aspect = float(state.puzzle_meta.get("piece_height", 128)) / max(float(state.puzzle_meta.get("piece_width", 128)), 1.0)
        max_cell = 360 if rows <= 2 and cols <= 2 else (180 if rows <= 4 and cols <= 4 else 96)
        cell_w = max(22, min(max_cell, avail_w // cols, int(avail_h / max(rows * aspect, 1))))
        cell_h = max(22, int(cell_w * aspect))
    else:
        max_cell = 118 if state.mode == "jigsaw_image_grid" else (190 if rows <= 2 and cols <= 2 else (130 if rows <= 4 and cols <= 4 else 72))
        cell_w = cell_h = max(22, min(max_cell, avail_w // cols, avail_h // rows))
    grid_w = cols * cell_w
    grid_h = rows * cell_h
    x0 = BOARD_X + 48
    y0 = BOARD_Y + (58 if state.mode in ("number_squares_1_to_9", "dot_squares_1_to_16") else 72)
    return x0, y0, cell_w, cell_h, rows, cols


def board_hit_cell(state: TraceState, canvas_x: float, canvas_y: float) -> tuple[int, int] | None:
    geom = board_grid_geometry(state)
    if geom is None:
        return None
    x0, y0, cell_w, cell_h, rows, cols = geom
    if canvas_x < BOARD_X or canvas_x >= BOARD_X + BOARD_W or canvas_y < BOARD_Y or canvas_y >= BOARD_Y + BOARD_H:
        return None
    grid_w = cols * cell_w
    grid_h = rows * cell_h
    if not (x0 <= canvas_x < x0 + grid_w and y0 <= canvas_y < y0 + grid_h):
        return None
    col = int((canvas_x - x0) // cell_w)
    row = int((canvas_y - y0) // cell_h)
    if 0 <= row < rows and 0 <= col < cols:
        return row, col
    return None


def board_hit_piece(state: TraceState, canvas_x: float, canvas_y: float) -> tuple[int, int, int, int] | None:
    if state.graphics_items_mode:
        for pid in reversed(list(state.board_piece_positions)):
            _pixmap, path, x, y = piece_pixmap_and_path(state, pid)
            x, y = state.board_piece_positions[pid]
            if path.contains(QPointF(float(canvas_x - x), float(canvas_y - y))):
                return int(pid), -1, -1, int(state.rot_by_piece.get(pid, 0))
    cell = board_hit_cell(state, canvas_x, canvas_y)
    if cell is None:
        return None
    row, col = cell
    for pid, (pr, pc, rot) in state.placements.items():
        if int(pr) == row and int(pc) == col:
            return int(pid), row, col, int(rot)
    return None


def base_board_buffer_slots(state: TraceState) -> list[tuple[int, int, int, int]]:
    geom = board_grid_geometry(state)
    if geom is not None:
        _gx, _gy, cell_w, cell_h, _rows, _cols = geom
        slot_w, slot_h = cell_w, cell_h
    else:
        size = max(58, min(96, scene_piece_thumb_size(state)))
        slot_w = slot_h = size
    x0 = BOARD_X + BOARD_W - slot_w - 36
    y0 = BOARD_Y + 86
    return [(x0, y0, slot_w, slot_h), (x0, y0 + slot_h + 18, slot_w, slot_h)]


def buffer_piece_box_size(state: TraceState, pid: int) -> tuple[int, int]:
    crop, _alpha = piece_object_image(state, pid, upright=False)
    scale, _ox, _oy = scene_panel_transform(state)
    h, w = crop.shape[:2]
    bw, bh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    if int(state.rot_by_piece.get(pid, 0)) % 2:
        return bh, bw
    return bw, bh


def board_buffer_slots(state: TraceState) -> list[tuple[int, int, int, int]]:
    base_slots = base_board_buffer_slots(state)
    if not base_slots:
        return []
    base_x, base_y, base_w, base_h = base_slots[0]
    slot_gap = 18
    adjusted = []
    y = base_y
    for idx in range(len(base_slots)):
        sx, _sy, sw, sh = base_slots[idx]
        pid_at_slot = None
        for pid, slot_idx in state.board_buffer_piece_slots.items():
            if int(slot_idx) == idx and int(pid) in state.board_piece_positions:
                pid_at_slot = int(pid)
                break
        if pid_at_slot is None:
            bw, bh = sw, sh
        else:
            bw, bh = buffer_piece_box_size(state, pid_at_slot)
        right_aligned_x = BOARD_X + BOARD_W - bw - 36
        adjusted.append((right_aligned_x, y, bw, bh))
        y += bh + slot_gap
    return adjusted


def next_board_buffer_slot(state: TraceState, preferred: int = 0) -> tuple[int, int, int, int]:
    slots = board_buffer_slots(state)
    used = set()
    for slot_idx in state.board_buffer_piece_slots.values():
        used.add(int(slot_idx))
    for idx in range(preferred, len(slots)):
        if idx not in used:
            return slots[idx]
    for idx in range(0, preferred):
        if idx not in used:
            return slots[idx]
    return slots[min(preferred, len(slots) - 1)]


def draw_panel_frame(panel: np.ndarray, title: str, subtitle: str | None = None):
    h, w = panel.shape[:2]
    cv2.rectangle(panel, (0, 0), (w - 1, h - 1), COLORS["border"], 1)
    cv2.rectangle(panel, (1, 1), (w - 2, 46), COLORS["panel_alt"], -1)
    cv2.line(panel, (1, 47), (w - 2, 47), COLORS["border"], 1)
    cv2.putText(panel, title, (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.82,
                COLORS["text"], 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(panel, subtitle, (w - 285, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    COLORS["muted"], 1, cv2.LINE_AA)


def draw_app_header(canvas: np.ndarray, state: TraceState):
    cv2.rectangle(canvas, (0, 0), (CANVAS_W, 46), (248, 250, 252), -1)
    cv2.line(canvas, (0, 46), (CANVAS_W, 46), COLORS["border"], 1)
    if state.mode == "jigsaw_image_grid":
        title = "Puzzlebot - Asama 1: Girinti Cikintili Puzzle"
    elif state.mode == "square_image_grid":
        dims = f"{state.rows}x{state.cols}" if state.rows and state.cols else "Kare"
        title = f"Puzzlebot - Asama 0: {dims} Kare Gorsel Puzzle"
    elif is_edge_grid_mode(state):
        title = "Puzzlebot - Asama 2: Kaynak Gizli Kenar Cozumu"
    elif is_image_grid_mode(state):
        title = "Puzzlebot - Asama 1: Maca Kizi Gorsel Puzzle"
    elif state.mode == "dot_squares_1_to_16":
        title = "Puzzlebot - Asama 0b: Kirmizi Noktali Kareler"
    else:
        title = "Puzzlebot - Asama 0: Numarali Kareler"
    cv2.putText(canvas, title, (22, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.92,
                COLORS["text"], 2, cv2.LINE_AA)
    placed = len(set(state.placements) | set(state.board_piece_positions))
    total = (state.rows or 0) * (state.cols or 0)
    if total <= 0:
        total = max(len(state.pieces), 1)
    pct = min(1.0, placed / total)
    x0, y0, w, h = CANVAS_W - 360, 17, 250, 13
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (220, 226, 232), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + int(w * pct), y0 + h), COLORS["accept"], -1)
    cv2.putText(canvas, f"{placed}/{total} yerlesti", (x0 - 145, y0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, COLORS["muted"], 1, cv2.LINE_AA)


def draw_piece_edges(dst, piece, scale, ox, oy, color, thick=1, edge=None):
    for k, e in enumerate(piece["edges_xy"]):
        pts = np.array(e, np.float32)
        pts[:, 0] = pts[:, 0] * scale + ox
        pts[:, 1] = pts[:, 1] * scale + oy
        col = COLORS["warn"] if edge is not None and k == edge else color
        cv2.polylines(dst, [pts.astype(np.int32)], False, col, thick, cv2.LINE_8)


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
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(scene, M, (size, size), flags=cv2.INTER_LINEAR)


def warp_rect_piece(scene: np.ndarray, piece: dict, width: int, height: int) -> np.ndarray:
    src = order_corners(piece["corners_xy"])
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(scene, M, (width, height), flags=cv2.INTER_LINEAR)


def normalize_digit_mask(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    h, w = bw.shape
    m = int(0.18 * min(h, w))
    return bw[m:h - m, m:w - m]


def number_template_mask(number: int, size: int) -> np.ndarray | None:
    try:
        from . import synth_numbers
    except ImportError:
        try:
            import synth_numbers
        except ImportError:
            return None
    img = synth_numbers.draw_number_square(number, size)
    return normalize_digit_mask(img)


def red_dot_mask(img: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(img)
    mask = ((r.astype(int) > 130) & (r.astype(int) > g.astype(int) + 60) &
            (r.astype(int) > b.astype(int) + 60)).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def dot_template_mask(count: int, size: int) -> np.ndarray | None:
    try:
        from . import synth_dots
    except ImportError:
        try:
            import synth_dots
        except ImportError:
            return None
    img = synth_dots.draw_dot_square(count, size)
    return red_dot_mask(img)


def mask_to_panel(mask: np.ndarray, size: int) -> np.ndarray:
    img = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def diff_to_panel(mask: np.ndarray, template: np.ndarray, size: int) -> np.ndarray:
    tpl = cv2.resize(template, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    diff = cv2.absdiff(mask, tpl)
    out = np.full((diff.shape[0], diff.shape[1], 3), 255, np.uint8)
    out[diff > 0] = (60, 60, 220)
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_NEAREST)


def render_piece_crop(state: TraceState, piece: dict, rot: int, size: int) -> np.ndarray:
    if is_rect_grid_mode(state):
        pw = int(state.puzzle_meta.get("piece_width", 128))
        ph = int(state.puzzle_meta.get("piece_height", 128))
        crop = warp_rect_piece(state.scene, piece, pw, ph)
        crop = np.ascontiguousarray(np.rot90(crop, k=rot))
        return fit_image(crop, size, size)[0]
    if is_square_grid_mode(state):
        crop = warp_square_piece(state.scene, piece, size)
        return np.ascontiguousarray(np.rot90(crop, k=rot))
    return pm.crop_upright(state.scene, piece["corners_xy"], piece["centroid"], rot, size=size)


def is_square_grid_mode(state: TraceState) -> bool:
    return state.mode in ("number_squares_1_to_9", "dot_squares_1_to_16") or is_image_grid_mode(state) or is_edge_grid_mode(state)


def is_rect_grid_mode(state: TraceState) -> bool:
    return (is_image_grid_mode(state) or is_edge_grid_mode(state)) and int(state.puzzle_meta.get("piece_height", 128)) != int(state.puzzle_meta.get("piece_width", 128))


def is_image_grid_mode(state: TraceState) -> bool:
    return isinstance(state.mode, str) and state.mode.endswith("_image_grid")


def is_edge_grid_mode(state: TraceState) -> bool:
    return isinstance(state.mode, str) and state.mode.endswith("_edge_grid")


def draw_labeled_image(panel: np.ndarray, img: np.ndarray, x: int, y: int, label: str):
    h, w = img.shape[:2]
    cv2.rectangle(panel, (x - 4, y - 24), (x + w + 4, y + h + 4), (239, 244, 248), -1)
    cv2.rectangle(panel, (x - 4, y - 24), (x + w + 4, y + h + 4), COLORS["border"], 1)
    cv2.putText(panel, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                COLORS["muted"], 1, cv2.LINE_AA)
    panel[y:y + h, x:x + w] = img


def render_digit_pipeline(panel: np.ndarray, state: TraceState, origin: tuple[int, int] | None = None):
    if state.mode not in ("number_squares_1_to_9", "dot_squares_1_to_16") or state.current_piece not in state.pieces:
        return
    best = state.best_digit
    if not best or best.get("number") is None:
        return

    if origin is None:
        x0, y0 = 26, BOARD_H - 116
    else:
        x0, y0 = origin
    title = "Rakam Okuma" if state.mode == "number_squares_1_to_9" else "Nokta Deseni Okuma"
    cv2.putText(panel, title, (x0, y0 - 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, COLORS["text"], 1, cv2.LINE_AA)
    number = int(best["number"])
    rot = int(best.get("rot", 0))
    piece = state.pieces[state.current_piece]
    crop = warp_square_piece(state.scene, piece, 150)
    crop = np.ascontiguousarray(np.rot90(crop, k=rot))
    if state.mode == "number_squares_1_to_9":
        mask = normalize_digit_mask(crop)
        tpl = number_template_mask(number, 150)
        template_label = f"3 sablon {number}"
    else:
        mask = red_dot_mask(crop)
        tpl = dot_template_mask(number, 150)
        template_label = f"3 sablon {number} nokta"
    if tpl is None:
        return
    small = 68
    crop_small = cv2.resize(crop, (small, small), interpolation=cv2.INTER_AREA)
    mask_small = mask_to_panel(mask, small)
    tpl_small = mask_to_panel(tpl, small)
    diff_small = diff_to_panel(mask, tpl, small)
    items = [
        (crop_small, "1 parca"),
        (mask_small, "2 maske"),
        (tpl_small, template_label),
        (diff_small, "4 fark"),
    ]
    x = x0
    for img, label in items:
        draw_labeled_image(panel, img, x, y0, label)
        x += small + 18
    cv2.putText(panel, f"hata={best.get('score', 0.0):.4f}  dusuk hata daha iyi",
                (x0, y0 + small + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                COLORS["muted"], 1, cv2.LINE_AA)


def edge_strip_from_piece(state: TraceState, pid: int, edge: int, w: int = 180, h: int = 28) -> np.ndarray | None:
    if pid not in state.pieces or edge is None:
        return None
    if is_rect_grid_mode(state):
        crop = warp_rect_piece(state.scene, state.pieces[pid],
                               int(state.puzzle_meta.get("piece_width", 128)),
                               int(state.puzzle_meta.get("piece_height", 128)))
    else:
        crop = warp_square_piece(state.scene, state.pieces[pid], 160)
    band = 10
    if edge == 0:
        strip = crop[:band, :]
    elif edge == 1:
        strip = np.transpose(crop[:, -band:], (1, 0, 2))
    elif edge == 2:
        strip = crop[-band:, :]
    else:
        strip = np.transpose(crop[:, :band], (1, 0, 2))
    return cv2.resize(strip, (w, h), interpolation=cv2.INTER_AREA)


def render_edge_pipeline(panel: np.ndarray, state: TraceState, origin: tuple[int, int] | None = None):
    if not is_edge_grid_mode(state) or not state.last_event:
        return
    data = state.last_event.get("data", {})
    comparisons = data.get("comparisons") or []
    if not comparisons:
        return
    comp = next((c for c in comparisons if c.get("kind") == "neighbor"), comparisons[0])
    if origin is None:
        x0, y0 = 26, BOARD_H - 116
    else:
        x0, y0 = origin
    cv2.putText(panel, "Kenar Karsilastirma", (x0, y0 - 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, COLORS["text"], 1, cv2.LINE_AA)
    if comp.get("kind") == "border":
        strip = edge_strip_from_piece(state, comp.get("candidate_piece"), comp.get("candidate_edge"))
        if strip is not None:
            draw_labeled_image(panel, strip, x0, y0, f"parca {comp.get('candidate_piece')} dis kenar")
        cv2.putText(panel, f"dis sinir skoru={comp.get('score', 0.0):.2f}",
                    (x0, y0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLORS["muted"], 1, cv2.LINE_AA)
        return

    left = edge_strip_from_piece(state, comp.get("neighbor_piece"), comp.get("neighbor_edge"))
    right = edge_strip_from_piece(state, comp.get("candidate_piece"), comp.get("candidate_edge"))
    if left is None or right is None:
        return
    diff = cv2.absdiff(left, right)
    diff = np.clip(diff.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    draw_labeled_image(panel, left, x0, y0, f"komsu {comp.get('neighbor_piece')}")
    draw_labeled_image(panel, right, x0, y0 + 48, f"aday {comp.get('candidate_piece')}")
    draw_labeled_image(panel, diff, x0 + 220, y0 + 24, "fark")
    cv2.putText(panel, f"yon={comp.get('side')}  skor={comp.get('score', 0.0):.2f}  dusuk daha iyi",
                (x0, y0 + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLORS["muted"], 1, cv2.LINE_AA)


def draw_piece_thumb(panel: np.ndarray, state: TraceState, pid: int, x: int, y: int, size: int,
                     fill_color=COLORS["panel"], outline: bool = True, label: bool = True,
                     transparent: bool = True):
    if pid not in state.pieces:
        return
    cache_key = ("thumb_alpha" if transparent else "thumb", int(pid), int(size), tuple(fill_color))
    crop = state.thumb_cache.get(cache_key)
    if crop is None:
        hi_size = max(size * 3, size + 24)
        if transparent:
            crop, alpha = piece_object_image(state, pid, size=size, upright=True)
            crop = (crop, alpha)
        else:
            crop_hi, alpha_hi = piece_object_image(state, pid, size=hi_size, upright=True)
            fill = np.full_like(crop_hi, fill_color, dtype=np.uint8)
            a = alpha_hi.astype(np.float32)[:, :, None] / 255.0
            crop_hi = np.clip(crop_hi.astype(np.float32) * a + fill.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)
            crop = cv2.resize(crop_hi, (size, size), interpolation=cv2.INTER_AREA)
        state.thumb_cache[cache_key] = crop
    if transparent:
        crop_img, alpha = crop
        blit_alpha(panel, crop_img, alpha, x, y)
    else:
        blit_clipped(panel, crop, x, y)
    if outline:
        cv2.rectangle(panel, (x, y), (x + size - 1, y + size - 1), COLORS["border"], 1)
    if label:
        cv2.putText(panel, str(pid), (x + 3, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    COLORS["text"], 1, cv2.LINE_AA)


def blit_clipped(dst: np.ndarray, src: np.ndarray, x: int, y: int):
    dh, dw = dst.shape[:2]
    sh, sw = src.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + sw), min(dh, y + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - x, y0 - y
    dst[y0:y1, x0:x1] = src[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]


def basket_section_layout(data: dict, visible_ids: set[int] | None = None):
    warnings = data.get("warnings") or []
    top = 76 if warnings else 58
    sections = [
        ("corners", "Kose", data.get("corners", []), (224, 242, 255)),
        ("borders", "Kenar", data.get("borders", []), (255, 239, 220)),
        ("inners", "Ic", data.get("inners", []), (238, 242, 247)),
    ]
    x0, gap = 16, 12
    section_w = (SCENE_W - 2 * x0 - 2 * gap) // 3
    thumb, pad = 52, 8
    layout = []
    targets = {}
    for idx, (key, title, ids, bg) in enumerate(sections):
        sx = x0 + idx * (section_w + gap)
        sy = top
        sh = SCENE_H - sy - 16
        cols = max(1, (section_w - 2 * pad) // (thumb + pad))
        visible = ids if visible_ids is None else [pid for pid in ids if int(pid) in visible_ids]
        entries = []
        for n, pid in enumerate(visible):
            row, col = divmod(n, cols)
            px = sx + pad + col * (thumb + pad)
            py = sy + 38 + row * (thumb + pad)
            if py + thumb > sy + sh - 4:
                continue
            ipid = int(pid)
            entries.append((ipid, px, py))
            targets[ipid] = (px, py, thumb)
        layout.append({
            "key": key,
            "title": title,
            "ids": ids,
            "visible": entries,
            "bg": bg,
            "rect": (sx, sy, section_w, sh),
            "thumb": thumb,
        })
    return layout, targets


def basket_detail_layout(data: dict, x: int, y: int, w: int, h: int,
                         visible_ids: set[int] | None = None, thumb: int = 72,
                         scroll: int = 0):
    sections = [
        ("corners", "Kose", data.get("corners", []), (224, 242, 255)),
        ("borders", "Kenar", data.get("borders", []), (255, 239, 220)),
        ("inners", "Ic", data.get("inners", []), (238, 242, 247)),
    ]
    gap, pad = 9, 8
    section_w = (w - 2 * gap) // 3
    layout = []
    targets = {}
    for idx, (key, title, ids, bg) in enumerate(sections):
        sx = x + idx * (section_w + gap)
        sy = y
        cols = max(1, (section_w - 2 * pad) // (thumb + pad))
        visible = ids if visible_ids is None else [pid for pid in ids if int(pid) in visible_ids]
        entries = []
        row_step = thumb + pad
        max_rows = max(1, (h - 38) // row_step)
        first_row = max(0, scroll)
        for n, pid in enumerate(visible):
            row, col = divmod(n, cols)
            if row < first_row or row >= first_row + max_rows:
                continue
            px = sx + pad + col * (thumb + pad)
            py = sy + 34 + (row - first_row) * row_step
            if py + thumb > sy + h - 4:
                continue
            ipid = int(pid)
            entries.append((ipid, px, py))
            targets[ipid] = (px, py, thumb)
        layout.append({
            "key": key,
            "title": title,
            "ids": ids,
            "visible": entries,
            "bg": bg,
            "rect": (sx, sy, section_w, h),
            "thumb": thumb,
            "cols": cols,
            "rows": int(math.ceil(len(visible) / max(cols, 1))),
        })
    return layout, targets


def render_basket_detail(canvas: np.ndarray, state: TraceState, rect: tuple[int, int, int, int],
                         visible_ids: set[int] | None = None):
    x, y, w, h = rect
    data = state.baskets or {}
    cv2.putText(canvas, "Sepetler", (x + 12, y + 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, COLORS["text"], 2, cv2.LINE_AA)
    thumb = scene_piece_thumb_size(state)
    layout, _targets = basket_detail_layout(data, x + 8, y + 44, w - 16, h - 52,
                                            visible_ids, thumb=thumb, scroll=state.basket_scroll)
    for section in layout:
        sx, sy, sw, sh = section["rect"]
        original_total = state.basket_total_counts.get(section["key"], len(data.get(section["key"], [])))
        remaining_ids = section["ids"]
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), section["bg"], -1)
        cv2.rectangle(canvas, (sx, sy), (sx + sw, sy + sh), COLORS["border"], 1)
        cv2.putText(canvas, f"{section['title']}", (sx + 8, sy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLORS["text"], 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{len(remaining_ids)}/{original_total}", (sx + sw - 54, sy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLORS["muted"], 1, cv2.LINE_AA)
        for pid, px, py in section["visible"]:
            draw_piece_thumb(canvas, state, pid, px, py, section["thumb"], fill_color=section["bg"])
    max_rows = max((section.get("rows", 1) for section in layout), default=1)
    visible_rows = max(1, (h - 52 - 38) // max(thumb + 8, 1))
    if max_rows > visible_rows:
        cv2.putText(canvas, f"scroll {state.basket_scroll + 1}/{max_rows - visible_rows + 1}",
                    (x + w - 150, y + 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, COLORS["muted"], 1, cv2.LINE_AA)


def render_basket_panel(state: TraceState, visible_ids: set[int] | None = None,
                        moving: tuple[int, int, int, int, int, int, float] | None = None) -> np.ndarray:
    panel = np.full((SCENE_H, SCENE_W, 3), COLORS["panel"], np.uint8)
    data = state.baskets or {}
    counts = data.get("counts", {})
    warnings = data.get("warnings") or []
    subtitle = f"kose {counts.get('corners', 0)}  kenar {counts.get('borders', 0)}  ic {counts.get('inners', 0)}"
    draw_panel_frame(panel, "Sepetler", subtitle)
    if warnings:
        cv2.putText(panel, "uyari: beklenen sepet sayisi ile algilanan farkli",
                    (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLORS["warn"], 1, cv2.LINE_AA)
        top = 76
    else:
        top = 58

    layout, _targets = basket_section_layout(data, visible_ids)
    for section in layout:
        title = section["title"]
        ids = section["ids"]
        bg = section["bg"]
        sx, sy, section_w, sh = section["rect"]
        cv2.rectangle(panel, (sx, sy), (sx + section_w, sy + sh), bg, -1)
        cv2.rectangle(panel, (sx, sy), (sx + section_w, sy + sh), COLORS["border"], 1)
        cv2.putText(panel, f"{title} ({len(ids)})", (sx + 10, sy + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["text"], 1, cv2.LINE_AA)
        for pid, px, py in section["visible"]:
            draw_piece_thumb(panel, state, pid, px, py, section["thumb"], fill_color=section["bg"])
    if moving:
        pid, sx, sy, tx, ty, size, t, *rest = moving
        fill_color = rest[0] if rest else COLORS["panel"]
        x = int(round(sx + (tx - sx) * t))
        y = int(round(sy + (ty - sy) * t))
        draw_piece_thumb(panel, state, pid, x, y, size, fill_color=fill_color, outline=False)
    return panel


def render_raw_scene_panel(state: TraceState, selected_pid: int | None = None) -> np.ndarray:
    content_y = 48
    active = selected_pid if selected_pid is not None else state.current_piece
    panel = np.full((SCENE_H, SCENE_W, 3), COLORS["panel"], np.uint8)
    draw_panel_frame(panel, "Sahne", "ham parcalar")
    scale, ox, oy = scene_panel_transform(state)
    if state.graphics_items_mode:
        return panel

    for pid, piece in state.pieces.items():
        if pid in state.basketed_piece_ids or pid in state.placements:
            continue
        crop, alpha = piece_object_image(state, pid, upright=False)
        h, w = crop.shape[:2]
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        crop_small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
        alpha_small = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        x0, y0, _x1, _y1, _pts = piece_bbox_with_pad(state, piece)
        px = int(round(x0 * scale + ox))
        py = int(round(y0 * scale + oy))
        blit_alpha(panel, crop_small, alpha_small, px, py)

    for pid, piece in state.pieces.items():
        if pid == active or pid in state.basketed_piece_ids or pid in state.placements:
            continue
        draw_piece_edges(panel, piece, scale, ox, oy, (142, 151, 163), 1)

    if active in state.pieces and active not in state.basketed_piece_ids and active not in state.placements:
        piece = state.pieces[active]
        edge = state.current_edge if active == state.current_piece else None
        draw_piece_edges(panel, piece, scale, ox, oy, COLORS["accent"], 2, edge)
        cx, cy = piece["centroid"]
        cv2.circle(panel, (int(cx * scale + ox), int(cy * scale + oy)), 5, COLORS["warn"], -1)

    data = state.last_event.get("data", {}) if state.last_event else {}
    if state.last_event and state.last_event["type"] in ("match_accepted", "match_rejected"):
        for pid, edge, col in [
            (data.get("piece_a"), data.get("edge_a"), COLORS["accept"]),
            (data.get("piece_b"), data.get("edge_b"), COLORS["reject"] if state.last_event["type"] == "match_rejected" else COLORS["warn"]),
        ]:
            if pid in state.pieces and pid not in state.basketed_piece_ids and pid not in state.placements:
                draw_piece_edges(panel, state.pieces[pid], scale, ox, oy, col, 2, edge)
    return panel


def basket_analysis_text(data: dict) -> list[str]:
    pid = data.get("piece_id")
    edge_names = data.get("edge_names") or []
    edges = ", ".join(str(x) for x in edge_names) if edge_names else "bilinmiyor"
    return [
        f"Parca {pid} inceleniyor",
        f"Kenarlar: {edges}",
        data.get("reason_tr", ""),
    ]


def render_basket_analysis_panel(state: TraceState, ev: dict) -> np.ndarray:
    data = ev.get("data", {})
    pid = data.get("piece_id")
    panel = render_raw_scene_panel(state, selected_pid=pid)
    x, y, w, h = 18, SCENE_H - 116, SCENE_W - 36, 92
    cv2.rectangle(panel, (x, y), (x + w, y + h), (255, 255, 255), -1)
    cv2.rectangle(panel, (x, y), (x + w, y + h), COLORS["border"], 1)
    for i, text in enumerate(basket_analysis_text(data)):
        color = COLORS["text"] if i < 2 else COLORS["accept"]
        cv2.putText(panel, text, (x + 14, y + 26 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    return panel


def history_line(ev: dict):
    typ, data = ev["type"], ev.get("data", {})
    step = ev.get("step", 0)
    if typ == "solver_started":
        mode = data.get("mode", "solver")
        if mode == "number_squares_1_to_9":
            return ("info", f"[{step:03d}] Basladi: 9 numarali kareyi 1-9 sirasina dizecegim.")
        if mode == "dot_squares_1_to_16":
            return ("info", f"[{step:03d}] Basladi: 16 kirmizi nokta desenini 4x4 siraya dizecegim.")
        if isinstance(mode, str) and mode.endswith("_edge_grid"):
            return ("info", f"[{step:03d}] Basladi: kaynak resim yok; sadece parca kenarlarini karsilastiracagim.")
        if mode == "square_image_grid":
            rows = data.get("rows", "?")
            cols = data.get("cols", "?")
            return ("info", f"[{step:03d}] Basladi: {rows}x{cols} kare gorsel puzzle cozuluyor.")
        if isinstance(mode, str) and mode.endswith("_image_grid"):
            name = "maca kizi" if mode == "queen_spades_image_grid" else "kart"
            return ("info", f"[{step:03d}] Basladi: {name} gorselini kare parcalardan yeniden kuracagim.")
        return ("info", f"[{step:03d}] Basladi: {mode}, parca sayisi={data.get('piece_count')}")
    if typ == "basket_sort_started":
        counts = data.get("counts", {})
        corners = counts.get("corners", 0)
        borders = counts.get("borders", 0)
        inners = counts.get("inners", 0)
        warnings = data.get("warnings") or []
        msg = f"[{step:03d}] Sepetleme basliyor: {corners} kose, {borders} kenar, {inners} ic parca bekleniyor."
        if warnings:
            parts = [f"{w.get('basket')}: beklenen {w.get('expected')}, bulunan {w.get('actual')}" for w in warnings]
            msg += " Uyari: " + "; ".join(parts)
        return ("warn" if warnings else "info", msg)
    if typ == "basket_piece_selected":
        return ("info", f"[{step:03d}] Parca {data.get('piece_id')} sahneden secildi.")
    if typ == "basket_piece_analyzed":
        return ("info", f"[{step:03d}] Parca {data.get('piece_id')} kenarlari incelendi: {data.get('reason_tr')}")
    if typ == "basket_piece_placed":
        labels = {"corners": "kose", "borders": "kenar", "inners": "ic"}
        return ("info", f"[{step:03d}] Parca {data.get('piece_id')} {labels.get(data.get('basket'), 'sepet')} sepetine tasindi.")
    if typ == "basket_sort_finished":
        counts = data.get("counts", {})
        return ("info", f"[{step:03d}] Sepetleme bitti: {counts.get('corners', 0)} kose, {counts.get('borders', 0)} kenar, {counts.get('inners', 0)} ic.")
    if typ == "solve_stage_started":
        return ("info", f"[{step:03d}] Cozum asamasi: {data.get('description_tr')}")
    if typ == "component_piece_positioned":
        return None
    if typ == "robot_place_started":
        warnings = data.get("physical_warnings") or []
        msg = f"[{step:03d}] Robot yerlesimi basliyor: {data.get('order_tr')}"
        if warnings:
            pieces = ", ".join(str(w.get("piece_id")) for w in warnings[:5])
            msg += f" Uyari: fiziksel tahta kurali supheli parca(lar): {pieces}."
        return ("warn" if warnings else "info", msg)
    if typ == "reference_orientation_selected":
        used = "referans gorselin kenar/kose bantlariyla" if data.get("used_reference_image") else "sadece parca kenarlariyla"
        warn_count = data.get("warning_count", 0)
        return ("info" if warn_count == 0 else "warn",
                f"[{step:03d}] Bitmis bulmacanin yonu {used} secildi; fiziksel uyari sayisi {warn_count}.")
    if typ == "manual_piece_selected":
        return ("info", f"[{step}] Parca {data.get('piece_id')} sahneden tiklandi.")
    if typ == "manual_piece_rotated":
        return ("info", f"[{step}] Parca {data.get('piece_id')} 90 derece donduruldu: {data.get('from_rot')} -> {data.get('to_rot')}.")
    if typ == "piece_selected":
        if data.get("reason") == "robot_place_from_basket":
            return ("info", f"[{step:03d}] Robot parca {data.get('piece_id')} {data.get('source_basket_tr')} sepetinden aldi.")
        if data.get("source_basket_tr"):
            return ("info", f"[{step:03d}] Parca {data.get('piece_id')} {data.get('source_basket_tr')} sepetinden alindi; kenari deneniyor.")
        reason = data.get("reason", "")
        if "source cell" in reason or "piece image" in reason:
            return ("info", f"[{step:03d}] Parca {data.get('piece_id')} secildi. Kaynak gorseldeki hucrelerle karsilastiriliyor.")
        if "edge continuity" in reason:
            return ("info", f"[{step:03d}] Parca {data.get('piece_id')} secildi. Kenarlari komsularla ne kadar uyuyor bakiliyor.")
        what = "kirmizi nokta deseni" if "dot" in reason else "ortasindaki rakam"
        return ("info", f"[{step:03d}] Parca {data.get('piece_id')} secildi. Simdi {what} okunuyor.")
    if typ == "edge_analyzed":
        cls = data.get("piece_class")
        if cls == "number_square":
            return ("info", f"[{step:03d}] Parca {data.get('piece_id')} kare olarak algilandi; 4 kenar da duz.")
        if cls == "dot_square":
            return ("info", f"[{step:03d}] Parca {data.get('piece_id')} kare olarak algilandi; kirmizi noktalar aranacak.")
        if cls in ("image_square", "known_image_square"):
            return ("info", f"[{step:03d}] Parca {data.get('piece_id')} kare olarak algilandi; 4 kenar rengi orneklendi.")
        return ("info", f"[{step:03d}] Parca {data.get('piece_id')} incelendi: {cls}, duz kenar={data.get('flat_count')}")
    if typ == "candidates_ranked":
        cands = data.get("candidates", [])[:4]
        parts = []
        for c in cands:
            label = c.get("geometric_status")
            if isinstance(label, str) and label.startswith("digit="):
                label = label.replace("digit=", "rakam ").replace(" rot=", ", donus ")
                parts.append(f"{c['rank']}. {label}, hata={c['total_score']:.4f}")
            elif isinstance(label, str) and label.startswith("dots="):
                label = label.replace("dots=", "").replace(" rot=", ", donus ")
                count, rot = label.split(", donus ")
                parts.append(f"{c['rank']}. {count} nokta, donus {rot}, hata={c['total_score']:.4f}")
            elif isinstance(label, str) and label.startswith("cell="):
                parts.append(f"{c['rank']}. parca {c.get('other_piece_id')}, {label}, skor={c['total_score']:.2f}")
            else:
                parts.append(f"{c['rank']}. parca {c.get('other_piece_id')}, skor={c['total_score']:.3f}")
        if cands and isinstance(cands[0].get("geometric_status"), str) and cands[0]["geometric_status"].startswith("dots="):
            prefix = "64 ihtimal denendi (16 nokta deseni x 4 donus)."
        elif cands and isinstance(cands[0].get("geometric_status"), str) and cands[0]["geometric_status"].startswith("cell="):
            if data.get("uses_source_image"):
                prefix = "Bu parca icin kaynak gorseldeki hucreler ve 4 donus karsilastirildi."
            else:
                prefix = "Bu hucre icin kalan parcalar ve 4 donus denendi. Kaynak resme bakilmadi."
        else:
            prefix = "36 ihtimal denendi (9 rakam x 4 donus)."
        if len(cands) >= 2:
            best = cands[0]["total_score"]
            second = cands[1]["total_score"]
            ratio = second / max(best, 1e-9)
            prefix += f" En iyi hata {best:.4f}; ikinci aday {ratio:.1f} kat daha kotu."
        return ("info", f"[{step:03d}] {prefix} Adaylar: " + " | ".join(parts))
    if typ == "match_rejected":
        reason = data.get("reason")
        if reason == "digit_template_score_worse":
            proposed = data.get("proposed") or {}
            return ("reject", f"[{step:03d}] Aday elendi: rakam {proposed.get('number')} daha kotu eslesti.")
        if reason == "dot_template_score_worse":
            proposed = data.get("proposed") or {}
            return ("reject", f"[{step:03d}] Aday elendi: {proposed.get('count')} nokta deseni daha kotu eslesti.")
        if reason in ("not_best_image_continuity", "image_template_score_worse"):
            proposed = data.get("proposed") or {}
            why = "piksel farki" if reason == "image_template_score_worse" else "kenar skoru"
            return ("reject", f"[{step:03d}] Aday elendi: hucre ({proposed.get('row')},{proposed.get('col')}) icin {why} daha kotu.")
        return ("reject", f"[{step:03d}] Aday elendi: {data.get('detail')}")
    if typ == "match_accepted":
        mode = data.get("mode")
        if mode == "digit_read":
            number = str(data.get("matched_direction", "")).replace("NUMBER_", "")
            return ("accept", f"[{step:03d}] Kabul: Parca {data.get('piece_a')} rakam {number} olarak okundu. Hata={data.get('total_score'):.4f}")
        if mode == "dot_read":
            count = str(data.get("matched_direction", "")).replace("DOTS_", "")
            return ("accept", f"[{step:03d}] Kabul: Parca {data.get('piece_a')} {count} nokta olarak okundu. Hata={data.get('total_score'):.4f}")
        if mode in ("image_continuity", "image_template"):
            cell = str(data.get("matched_direction", "")).replace("CELL_", "").replace("_", ",")
            why = "goruntu farkini" if mode == "image_template" else "kenar uyumunu"
            return ("accept", f"[{step:03d}] Kabul: Parca {data.get('piece_a')} hucre ({cell}) icin en iyi {why} verdi. Skor={data.get('total_score'):.2f}")
        return ("accept", f"[{step:03d}] Kabul: parca {data.get('piece_a')} ile parca {data.get('piece_b')} eslesti.")
    if typ == "rotation_applied":
        deg = data.get("angle_deg")
        if deg == 0:
            return ("warn", f"[{step:03d}] Parca {data.get('piece_id')} zaten dogru yonde; dondurme yok.")
        return ("warn", f"[{step:03d}] Parca {data.get('piece_id')} {deg} derece donduruldu.")
    if typ == "piece_placed":
        gp = data.get("grid_pos", {})
        row = gp.get("row")
        col = gp.get("col")
        return ("accept", f"[{step:03d}] Parca {data.get('piece_id')} hedefe kondu: {row + 1}. satir, {col + 1}. sutun.")
    if typ == "solver_finished":
        return ("accept", f"[{step:03d}] Bitti: {data.get('largest_component')} parcanin tamami yerlestirildi.")
    return ("info", f"[{step:03d}] Olay: {typ}")


def render_scene_panel(state: TraceState) -> np.ndarray:
    return render_raw_scene_panel(state)


def component_groups(state: TraceState):
    groups = {}
    for pid, pos in state.placements.items():
        cid = state.component_by_piece.get(pid, 0)
        groups.setdefault(cid, {})[pid] = pos
    return sorted(groups.values(), key=lambda g: -len(g))


def board_display_group(state: TraceState, group: dict[int, tuple[int, int, int]]) -> dict[int, tuple[int, int, int]]:
    if state.placements_are_display_coords:
        return group
    if state.mode != "jigsaw_image_grid" and not is_edge_grid_mode(state):
        return group
    rows = [p[0] for p in group.values()]
    cols = [p[1] for p in group.values()]
    r1 = max(rows)
    c1 = max(cols)
    # Match build_solution's display/export convention so intermediate
    # components spread in the same orientation as the evaluated solution.
    return {pid: (c1 - c, r1 - r, rot) for pid, (r, c, rot) in group.items()}


def render_board_panel(state: TraceState, temp_rot: tuple[int, int] | None = None) -> np.ndarray:
    panel = np.full((BOARD_H, BOARD_W, 3), COLORS["panel"], np.uint8)
    placed_count = len(set(state.placements) | set(state.board_piece_positions))
    total_rows = state.rows or 3
    total_cols = state.cols or 3
    total_cells = max(1, total_rows * total_cols)
    draw_panel_frame(panel, "Cozum Tahtasi", f"{placed_count}/{total_cells} parca")
    if getattr(state, "graphics_items_mode", False):
        cv2.putText(panel, "Buffer", (BOARD_W - 126, 78), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, COLORS["muted"], 1, cv2.LINE_AA)
        for sx, sy, sw, sh in board_buffer_slots(state):
            px, py = sx - BOARD_X, sy - BOARD_Y
            cv2.rectangle(panel, (px, py), (px + sw, py + sh), (246, 248, 250), -1)
            cv2.rectangle(panel, (px, py), (px + sw, py + sh), COLORS["border"], 1)
    groups = component_groups(state)
    if not groups:
        geom = board_grid_geometry(state)
        if geom is not None:
            x0, y0, cell_w, cell_h, rows, cols = geom
            x, y = x0 - BOARD_X, y0 - BOARD_Y
            cv2.rectangle(panel, (x - 7, y - 7), (x + cols * cell_w + 7, y + rows * cell_h + 7),
                          (232, 237, 243), -1)
            cv2.rectangle(panel, (x - 7, y - 7), (x + cols * cell_w + 7, y + rows * cell_h + 7),
                          COLORS["border"], 1)
            for k in range(cols + 1):
                gx = x + k * cell_w
                cv2.line(panel, (gx, y), (gx, y + rows * cell_h), (210, 217, 226), 1)
            for k in range(rows + 1):
                gy = y + k * cell_h
                cv2.line(panel, (x, gy), (x + cols * cell_w, gy), (210, 217, 226), 1)
        return panel

    fixed_grid = is_square_grid_mode(state) and not (state.mode == "jigsaw_image_grid" and len(groups) > 1)

    if fixed_grid:
        geom = board_grid_geometry(state)
        if geom is None:
            return panel
        gx0, gy0, cell_w, cell_h, _rows, _cols = geom
        cell = max(cell_w, cell_h)
        gap, inset = 0, 0
    else:
        avail_w = BOARD_W - 40
        avail_h = BOARD_H - 70
        max_dim = max(total_rows, total_cols)
        cell = max(18, min(82, avail_w // max(total_cols, 1), avail_h // max(total_rows, 1)))
        cell_w, cell_h = cell, cell
        gap, inset = 8 if max_dim <= 6 else 2, 3 if cell >= 40 else 1
    x, y, row_h = 14, 54, 0
    for group in groups:
        group = board_display_group(state, group)
        rows = [p[0] for p in group.values()]
        cols = [p[1] for p in group.values()]
        r0, c0 = min(rows), min(cols)
        h, w = max(rows) - r0 + 1, max(cols) - c0 + 1
        gw, gh = w * cell_w + gap, h * cell_h + gap
        if fixed_grid:
            h, w = total_rows, total_cols
            gw, gh = w * cell_w + gap, h * cell_h + gap
            x = gx0 - BOARD_X
            y = gy0 - BOARD_Y
        if x + gw > BOARD_W and x > 12:
            x, y = 12, y + row_h + 18
            row_h = 0
        if y + gh > BOARD_H:
            break
        cv2.rectangle(panel, (x - 7, y - 7), (x + w * cell_w + 7, y + h * cell_h + 7),
                      (232, 237, 243), -1)
        cv2.rectangle(panel, (x - 7, y - 7), (x + w * cell_w + 7, y + h * cell_h + 7),
                      COLORS["border"], 1)
        for pid, (r, c, rot) in group.items():
            if temp_rot and temp_rot[0] == pid:
                rot = temp_rot[1]
            piece = state.pieces[pid]
            if is_edge_grid_mode(state) or state.mode == "jigsaw_image_grid":
                if state.mode == "jigsaw_image_grid":
                    crop, alpha, off_x, off_y = piece_warped_to_cell(
                        state, pid, rot, cell_w, cell_h,
                        reflected_display=not state.placements_are_display_coords)
                else:
                    obj_size = max(1, cell - 2 * inset)
                    crop, alpha = piece_object_image(state, pid, size=obj_size, upright=True)
                    if rot:
                        crop = np.ascontiguousarray(np.rot90(crop, k=rot))
                        alpha = np.ascontiguousarray(np.rot90(alpha, k=rot))
            elif is_rect_grid_mode(state):
                crop = warp_rect_piece(state.scene, piece,
                                       int(state.puzzle_meta.get("piece_width", 128)),
                                       int(state.puzzle_meta.get("piece_height", 128)))
                crop = np.ascontiguousarray(np.rot90(crop, k=rot))
                crop = cv2.resize(crop, (cell_w - 2 * inset, cell_h - 2 * inset),
                                  interpolation=cv2.INTER_AREA)
                alpha = None
            else:
                crop = render_piece_crop(state, piece, rot, cell - 2 * inset)
                alpha = None
            if fixed_grid:
                draw_r, draw_c = r, c
            else:
                draw_r, draw_c = r - r0, c - c0
            if alpha is not None and state.mode == "jigsaw_image_grid":
                px = x + draw_c * cell_w + off_x
                py = y + draw_r * cell_h + off_y
            else:
                px, py = x + draw_c * cell_w + inset, y + draw_r * cell_h + inset
            if alpha is not None:
                blit_alpha(panel, crop, alpha, px, py)
            else:
                blit_clipped(panel, crop, px, py)
            if not fixed_grid:
                color = COLORS["accent"] if pid == state.current_piece else COLORS["text"]
                cv2.putText(panel, str(pid), (px + 4, py + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        if fixed_grid:
            for k in range(total_cols + 1):
                gx = x + k * cell_w
                cv2.line(panel, (gx, y), (gx, y + total_rows * cell_h), (210, 217, 226), 1)
            for k in range(total_rows + 1):
                gy = y + k * cell_h
                cv2.line(panel, (x, gy), (x + total_cols * cell_w, gy), (210, 217, 226), 1)
        x += gw + 18
        row_h = max(row_h, gh)
    return panel


def event_lines(ev: dict | None):
    if ev is None:
        return ["No event"]
    typ, data = ev["type"], ev.get("data", {})
    lines = [f"step {ev['step']}  {typ}"]

    def fmt_score(value):
        if value is None:
            return "-"
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return str(value)

    if typ == "manual_piece_selected":
        lines.append(f"parca {data.get('piece_id')} sahneden tiklandi")
    elif typ == "basket_sort_started":
        counts = data.get("counts", {})
        lines.append(f"sepetleme basladi: kose={counts.get('corners', 0)} kenar={counts.get('borders', 0)} ic={counts.get('inners', 0)}")
        if data.get("warnings"):
            lines.append(f"uyarilar: {data.get('warnings')}")
    elif typ == "basket_piece_selected":
        lines.append(f"parca {data.get('piece_id')} sahneden secildi")
    elif typ == "basket_piece_analyzed":
        lines.extend(basket_analysis_text(data))
    elif typ == "basket_piece_placed":
        counts = data.get("current_counts", {})
        lines.append(f"parca {data.get('piece_id')} -> {data.get('basket')}")
        lines.append(f"su an: kose={counts.get('corners', 0)} kenar={counts.get('borders', 0)} ic={counts.get('inners', 0)}")
    elif typ == "basket_sort_finished":
        counts = data.get("counts", {})
        lines.append(f"sepetleme bitti: kose={counts.get('corners', 0)} kenar={counts.get('borders', 0)} ic={counts.get('inners', 0)}")
    elif typ == "piece_selected":
        basket = data.get("source_basket_tr")
        if basket:
            lines.append(f"parca {data.get('piece_id')} {basket} sepetinden alindi")
            lines.append(f"faz={data.get('solve_phase_tr', '-')} edge={data.get('candidate_edge')} score={fmt_score(data.get('candidate_score'))}")
        else:
            lines.append(f"piece {data.get('piece_id')} selected: {data.get('reason')} edge={data.get('candidate_edge')} score={fmt_score(data.get('candidate_score'))}")
    elif typ == "edge_analyzed":
        lines.append(f"piece {data.get('piece_id')} is {data.get('piece_class')}  flats={data.get('flat_count')}  types={data.get('edge_types')}")
    elif typ == "candidates_ranked":
        lines.append(f"top candidates for piece {data.get('piece_id')} edge {data.get('edge')}:")
        for c in data.get("candidates", [])[:8]:
            lines.append(f"  #{c['rank']} p{c['other_piece_id']} e{c['other_edge']}  shape={c['shape_score']:.4f} color={c['color_score']:.2f} total={c['total_score']:.3f}  {c['geometric_status']}")
    elif typ == "match_rejected":
        lines.append(f"rejected p{data.get('piece_a')}e{data.get('edge_a')} <-> p{data.get('piece_b')}e{data.get('edge_b')}: {data.get('reason')}")
        lines.append(str(data.get("detail")))
    elif typ == "match_accepted":
        lines.append(f"accepted p{data.get('piece_a')}e{data.get('edge_a')} <-> p{data.get('piece_b')}e{data.get('edge_b')}  {data.get('matched_direction')}")
        lines.append(f"shape={data.get('shape_score'):.4f} color={data.get('color_score'):.2f} total={data.get('total_score'):.3f} mode={data.get('mode')}")
    elif typ == "rotation_applied":
        lines.append(f"rotate piece {data.get('piece_id')}: {data.get('from_rot')} -> {data.get('to_rot')} ({data.get('angle_deg')} deg)")
        lines.append(data.get("reason", ""))
    elif typ == "piece_placed":
        gp = data.get("grid_pos", {})
        lines.append(f"placed piece {data.get('piece_id')} at row={gp.get('row')} col={gp.get('col')} rot={gp.get('rot')}")
    elif typ == "solver_finished":
        lines.append(f"accepted={data.get('accepted')} rejected={data.get('rejected')} components={data.get('components')} largest={data.get('largest_component')}")
    else:
        lines.append(json.dumps(data, ensure_ascii=False)[:400])
    return lines


def draw_text_panel(canvas: np.ndarray, state: TraceState,
                    basket_visible_ids: set[int] | None = None):
    cv2.rectangle(canvas, (TEXT_X, TEXT_Y), (TEXT_X + TEXT_W, TEXT_Y + TEXT_H), COLORS["panel"], -1)
    cv2.rectangle(canvas, (TEXT_X, TEXT_Y), (TEXT_X + TEXT_W, TEXT_Y + TEXT_H), COLORS["border"], 1)
    cv2.rectangle(canvas, (TEXT_X + 1, TEXT_Y + 1), (TEXT_X + TEXT_W - 1, TEXT_Y + 38),
                  COLORS["panel_alt"], -1)
    cv2.line(canvas, (TEXT_X + 1, TEXT_Y + 39), (TEXT_X + TEXT_W - 1, TEXT_Y + 39),
             COLORS["border"], 1)
    title = "Karar Gecmisi"
    if state.history_scroll:
        title += f"  ({state.history_scroll} satir yukarida)"
    cv2.putText(canvas, title, (TEXT_X + 16, TEXT_Y + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.76, COLORS["text"], 2, cv2.LINE_AA)

    detail_x = TEXT_X + TEXT_W - 680
    cv2.rectangle(canvas, (detail_x - 12, TEXT_Y + 46), (TEXT_X + TEXT_W - 12, TEXT_Y + TEXT_H - 14),
                  (252, 253, 254), -1)
    cv2.rectangle(canvas, (detail_x - 12, TEXT_Y + 46), (TEXT_X + TEXT_W - 12, TEXT_Y + TEXT_H - 14),
                  COLORS["border"], 1)
    if state.baskets is not None:
        render_basket_detail(canvas, state,
                             (detail_x - 12, TEXT_Y + 46,
                              TEXT_X + TEXT_W - detail_x, TEXT_H - 60),
                             basket_visible_ids)
    else:
        render_digit_pipeline(canvas, state, (detail_x, TEXT_Y + 96))
        render_edge_pipeline(canvas, state, (detail_x, TEXT_Y + 86))

    expanded = []
    for kind, line in state.history:
        for wrapped in textwrap.wrap(line, width=102) or [""]:
            expanded.append((kind, wrapped))
    row_step = 35
    visible_count = max(6, (TEXT_H - 82) // row_step)
    max_scroll = max(0, len(expanded) - visible_count)
    state.history_scroll = min(state.history_scroll, max_scroll)
    end = len(expanded) - state.history_scroll
    start = max(0, end - visible_count)
    visible = expanded[start:end]
    y = TEXT_Y + 68
    kind_color = {
        "info": COLORS["accent"],
        "accept": COLORS["accept"],
        "reject": COLORS["reject"],
        "warn": COLORS["warn"],
    }
    for kind, line in visible:
        color = kind_color.get(kind, COLORS["accent"])
        cv2.rectangle(canvas, (TEXT_X + 12, y - 23), (detail_x - 24, y + 10),
                      (247, 249, 251), -1)
        cv2.rectangle(canvas, (TEXT_X + 15, y - 20), (TEXT_X + 23, y + 7), color, -1)
        cv2.putText(canvas, line, (TEXT_X + 30, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, COLORS["text"], 1, cv2.LINE_AA)
        y += row_step


def render_frame(state: TraceState, temp_rot: tuple[int, int] | None = None,
                 scene_panel_override: np.ndarray | None = None,
                 basket_visible_ids: set[int] | None = None,
                 moving_overlay: tuple | None = None,
                 drag_overlay: tuple | None = None) -> np.ndarray:
    canvas = np.full((CANVAS_H, CANVAS_W, 3), COLORS["bg"], np.uint8)
    draw_app_header(canvas, state)
    scene_panel = scene_panel_override if scene_panel_override is not None else render_scene_panel(state)
    board_panel = render_board_panel(state, temp_rot)
    canvas[TOP_Y:TOP_Y + SCENE_H, MARGIN:MARGIN + SCENE_W] = scene_panel
    canvas[BOARD_Y:BOARD_Y + BOARD_H, BOARD_X:BOARD_X + BOARD_W] = board_panel
    draw_text_panel(canvas, state, basket_visible_ids)
    if moving_overlay:
        pid, sx, sy, tx, ty, size, t, *rest = moving_overlay
        fill_color = rest[0] if rest else COLORS["panel"]
        x = int(round(sx + (tx - sx) * t))
        y = int(round(sy + (ty - sy) * t))
        draw_piece_thumb(canvas, state, pid, x, y, size, fill_color=fill_color, outline=False)
    if drag_overlay:
        pid, x, y, size = drag_overlay
        draw_piece_thumb(canvas, state, pid, int(x - size / 2), int(y - size / 2), size,
                         fill_color=COLORS["panel"], outline=True)
    cv2.rectangle(canvas, (0, CANVAS_H - 34), (CANVAS_W, CANVAS_H), (248, 250, 252), -1)
    cv2.line(canvas, (0, CANVAS_H - 34), (CANVAS_W, CANVAS_H - 34), COLORS["border"], 1)
    cv2.putText(canvas, "mouse: parcayi surukle    d: 90 derece dondur    space / sag ok / k: ileri    sol ok / j: geri    r: yeniden baslat    w-s: log    a: otomatik    q: cik",
                (22, CANVAS_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62, COLORS["muted"], 1, cv2.LINE_AA)
    return canvas


def render_progress_overlay(frame: np.ndarray, title: str, current: int, total: int) -> np.ndarray:
    out = frame.copy()
    total = max(1, total)
    pct = max(0.0, min(1.0, current / total))
    box_w, box_h = 620, 128
    x = (CANVAS_W - box_w) // 2
    y = (CANVAS_H - box_h) // 2
    cv2.rectangle(out, (x, y), (x + box_w, y + box_h), (255, 255, 255), -1)
    cv2.rectangle(out, (x, y), (x + box_w, y + box_h), COLORS["border"], 1)
    cv2.putText(out, title, (x + 28, y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, COLORS["text"], 2, cv2.LINE_AA)
    cv2.rectangle(out, (x + 28, y + 72), (x + box_w - 28, y + 96), (226, 232, 238), -1)
    cv2.rectangle(out, (x + 28, y + 72), (x + 28 + int((box_w - 56) * pct), y + 96), COLORS["accent"], -1)
    cv2.rectangle(out, (x + 28, y + 72), (x + box_w - 28, y + 96), COLORS["border"], 1)
    cv2.putText(out, f"{current}/{total}", (x + box_w - 112, y + 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, COLORS["muted"], 1, cv2.LINE_AA)
    return out


def rotation_frames(state_before: TraceState, ev: dict, n: int = 10):
    data = ev.get("data", {})
    pid = data.get("piece_id")
    if pid is None:
        return []
    from_rot = int(data.get("from_rot", 0))
    to_rot = int(data.get("to_rot", from_rot))
    frames = []
    temp_state = state_before.copy()
    temp_state.last_event = ev
    for k in range(n):
        t = (k + 1) / n
        rot = int(round(from_rot + ((to_rot - from_rot) * t))) % 4
        frames.append(render_frame(temp_state, (pid, rot)))
    return frames


def basket_start_xy(state: TraceState, pid: int, thumb: int):
    content_y = 48
    scene_small, scale = fit_image(state.scene, SCENE_W - 34, SCENE_H - content_y - 18)
    ox = MARGIN + (SCENE_W - scene_small.shape[1]) // 2
    oy = TOP_Y + content_y + (SCENE_H - content_y - scene_small.shape[0]) // 2
    cx, cy = state.pieces[pid]["centroid"]
    return int(cx * scale + ox - thumb / 2), int(cy * scale + oy - thumb / 2)


def basket_detail_rect():
    detail_x = TEXT_X + TEXT_W - 680
    return (detail_x - 12, TEXT_Y + 46, TEXT_X + TEXT_W - detail_x, TEXT_H - 60)


def basket_events_block(events: list[dict], start_idx: int):
    block = []
    i = start_idx
    while i < len(events):
        ev = events[i]
        if not ev["type"].startswith("basket_"):
            break
        block.append(ev)
        i += 1
        if ev["type"] == "basket_sort_finished":
            break
    return block, i


def final_baskets_from_block(block: list[dict]) -> dict:
    start = block[0].get("data", {}) if block else {}
    out = {
        "counts": start.get("counts", {}),
        "expected_counts": start.get("expected_counts"),
        "warnings": start.get("warnings") or [],
        "corners": [],
        "borders": [],
        "inners": [],
        "by_counts": {},
        "by_pattern": {},
        "pieces": [],
    }
    for ev in block:
        data = ev.get("data", {})
        if ev["type"] == "basket_piece_placed":
            basket = data.get("basket")
            pid = data.get("piece_id")
            if basket in ("corners", "borders", "inners") and pid is not None:
                out[basket].append(pid)
                out["pieces"].append({k: data.get(k) for k in ("piece_id", "group", "basket", "flat_count", "tab_count", "blank_count", "pattern")})
        elif ev["type"] == "basket_sort_finished":
            out.update(data)
    return out


def append_event_history(state: TraceState, ev: dict):
    line = history_line(ev)
    if line:
        state.history.append(line)
        state.history_scroll = 0


def basket_sort_frames(state_before: TraceState, block: list[dict], n: int = 8, progress=None):
    if not block:
        return []
    data = final_baskets_from_block(block)
    temp = state_before.copy()
    temp.last_event = block[0]
    temp.baskets = {
        "counts": block[0].get("data", {}).get("counts", {}),
        "expected_counts": block[0].get("data", {}).get("expected_counts"),
        "warnings": block[0].get("data", {}).get("warnings") or [],
        "corners": [],
        "borders": [],
        "inners": [],
    }
    append_event_history(temp, block[0])

    frames = []
    placed: set[int] = set()
    total_to_place = sum(1 for ev in block if ev["type"] == "basket_piece_placed")
    placed_count = 0
    if progress:
        progress(placed_count, total_to_place, render_frame(temp, basket_visible_ids=placed))
    frames.append(render_frame(temp, basket_visible_ids=placed))
    for ev in block[1:]:
        typ = ev["type"]
        ev_data = ev.get("data", {})
        if typ == "basket_sort_finished":
            temp.apply(ev)
            frames.append(render_frame(temp))
            continue
        if typ == "basket_piece_selected":
            temp.apply(ev)
            pid = ev_data.get("piece_id")
            frames.append(render_frame(temp, scene_panel_override=render_raw_scene_panel(temp, selected_pid=pid)))
            continue
        if typ == "basket_piece_analyzed":
            temp.apply(ev)
            frames.extend([render_frame(temp, scene_panel_override=render_basket_analysis_panel(temp, ev)) for _ in range(2)])
            continue
        if typ != "basket_piece_placed":
            temp.apply(ev)
            frames.append(render_frame(temp))
            continue

        pid = ev_data.get("piece_id")
        if pid not in temp.pieces:
            temp.apply(ev)
            placed_count += 1
            if progress:
                progress(placed_count, total_to_place, render_frame(temp, basket_visible_ids=placed))
            continue
        placed_with_current = set(placed)
        placed_with_current.add(pid)
        bx, by, bw, bh = basket_detail_rect()
        thumb_size = scene_piece_thumb_size(temp)
        _layout, targets = basket_detail_layout(data, bx + 8, by + 44, bw - 16, bh - 52,
                                                placed_with_current, thumb=thumb_size, scroll=temp.basket_scroll)
        if pid not in targets:
            temp.apply(ev)
            placed.add(pid)
            placed_count += 1
            if progress:
                progress(placed_count, total_to_place, render_frame(temp, basket_visible_ids=placed))
            continue
        tx, ty, thumb = targets[pid]
        fill_color = COLORS["panel"]
        basket = ev_data.get("basket")
        for section in _layout:
            if section["key"] == basket:
                fill_color = section["bg"]
                break
        sx, sy = basket_start_xy(temp, pid, thumb)
        temp.basketed_piece_ids.add(int(pid))
        for k in range(n):
            t = (k + 1) / n
            frames.append(render_frame(temp, basket_visible_ids=placed,
                                       moving_overlay=(pid, sx, sy, tx, ty, thumb, t, fill_color)))
        temp.apply(ev)
        placed.add(pid)
        placed_count += 1
        if progress:
            progress(placed_count, total_to_place, render_frame(temp, basket_visible_ids=placed))

    return frames


def qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def frame_to_pixmap(frame: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(image)


def color_to_qcolor(color):
    b, g, r = color
    from PySide6.QtGui import QColor
    return QColor(int(r), int(g), int(b))


def piece_pixmap_and_path(state: TraceState, pid: int):
    piece = state.pieces[pid]
    scale, ox, oy = scene_panel_transform(state)
    straightened = int(pid) in getattr(state, "straightened_piece_ids", set())
    crop, alpha = piece_object_image(state, pid, upright=straightened)
    h, w = crop.shape[:2]
    sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    crop_small = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA)
    alpha_small = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
    rot = int(state.rot_by_piece.get(pid, 0)) % 4
    if rot:
        crop_small = np.ascontiguousarray(np.rot90(crop_small, k=rot))
        alpha_small = np.ascontiguousarray(np.rot90(alpha_small, k=rot))
    ph, pw = crop_small.shape[:2]
    rgba = cv2.cvtColor(crop_small, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = alpha_small
    image = QImage(rgba.data, pw, ph, 4 * pw, QImage.Format_RGBA8888).copy()
    pixmap = QPixmap.fromImage(image)

    x0, y0, _x1, _y1, pts = piece_bbox_with_pad(state, piece)
    path = QPainterPath()
    if straightened:
        alpha_path = (alpha_small > 24).astype(np.uint8) * 255
        contours, _ = cv2.findContours(alpha_path, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
            path.moveTo(float(contour[0][0]), float(contour[0][1]))
            for pt in contour[1:]:
                path.lineTo(float(pt[0]), float(pt[1]))
            path.closeSubpath()
    else:
        local = (pts - np.array([x0, y0], dtype=np.float32)) * scale
        if rot == 1:
            local = np.column_stack([local[:, 1], sw - local[:, 0]])
        elif rot == 2:
            local = np.column_stack([sw - local[:, 0], sh - local[:, 1]])
        elif rot == 3:
            local = np.column_stack([sh - local[:, 1], local[:, 0]])
        if len(local):
            path.moveTo(float(local[0][0]), float(local[0][1]))
            for pt in local[1:]:
                path.lineTo(float(pt[0]), float(pt[1]))
            path.closeSubpath()
    x = MARGIN + int(round(x0 * scale + ox))
    y = TOP_Y + int(round(y0 * scale + oy))
    return pixmap, path, x, y


def image_alpha_to_pixmap(crop: np.ndarray, alpha: np.ndarray) -> QPixmap:
    h, w = crop.shape[:2]
    rgba = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = np.ascontiguousarray(alpha)
    image = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
    return QPixmap.fromImage(image)


def piece_pixmap_and_path_for_box(state: TraceState, pid: int, box_w: int, box_h: int,
                                  apply_piece_rotation: bool = True):
    box_w = max(1, int(box_w))
    box_h = max(1, int(box_h))
    rot = int(state.rot_by_piece.get(pid, 0)) if apply_piece_rotation else 0
    piece = state.pieces[pid]

    if is_rect_grid_mode(state):
        pw = int(state.puzzle_meta.get("piece_width", 128))
        ph = int(state.puzzle_meta.get("piece_height", 128))
        crop = warp_rect_piece(state.scene, piece, pw, ph)
        crop = np.ascontiguousarray(np.rot90(crop, k=rot))
        crop = cv2.resize(crop, (box_w, box_h), interpolation=cv2.INTER_AREA)
        alpha = np.full((box_h, box_w), 255, np.uint8)
        path = QPainterPath()
        path.addRect(QRectF(0, 0, box_w, box_h))
        return image_alpha_to_pixmap(crop, alpha), path

    if is_square_grid_mode(state):
        crop = warp_square_piece(state.scene, piece, max(box_w, box_h))
        crop = np.ascontiguousarray(np.rot90(crop, k=rot))
        crop = cv2.resize(crop, (box_w, box_h), interpolation=cv2.INTER_AREA)
        alpha = np.full((box_h, box_w), 255, np.uint8)
        path = QPainterPath()
        path.addRect(QRectF(0, 0, box_w, box_h))
        return image_alpha_to_pixmap(crop, alpha), path

    crop, alpha = piece_object_image(state, pid, upright=False)
    h, w = crop.shape[:2]
    scale = min(box_w / max(w, 1), box_h / max(h, 1))
    draw_w = max(1, int(round(w * scale)))
    draw_h = max(1, int(round(h * scale)))
    crop = cv2.resize(crop, (draw_w, draw_h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (draw_w, draw_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((box_h, box_w, 3), np.uint8)
    alpha_canvas = np.zeros((box_h, box_w), np.uint8)
    ox = (box_w - draw_w) // 2
    oy = (box_h - draw_h) // 2
    canvas[oy:oy + draw_h, ox:ox + draw_w] = crop
    alpha_canvas[oy:oy + draw_h, ox:ox + draw_w] = alpha
    path = QPainterPath()
    path.addRect(QRectF(ox, oy, draw_w, draw_h))
    return image_alpha_to_pixmap(canvas, alpha_canvas), path


def box_for_board_piece_position(state: TraceState, x: int, y: int) -> tuple[int, int] | None:
    for sx, sy, sw, sh in board_buffer_slots(state):
        if abs(int(x) - int(sx)) < 4 and abs(int(y) - int(sy)) < 4:
            return int(sw), int(sh)
    geom = board_grid_geometry(state)
    if geom is None:
        return None
    _gx, _gy, cell_w, cell_h, _rows, _cols = geom
    return int(cell_w), int(cell_h)


def is_buffer_piece_position(state: TraceState, x: int, y: int) -> bool:
    for sx, sy, _sw, _sh in base_board_buffer_slots(state):
        if abs(int(x) - int(sx)) < 4 and abs(int(y) - int(sy)) < 4:
            return True
    return False


class CanvasGraphicsView(QGraphicsView):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMouseTracking(True)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def mousePressEvent(self, event):
        self.owner.mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self.owner.mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self.owner.mouseReleaseEvent(event)

    def wheelEvent(self, event):
        self.owner.wheelEvent(event)


class PieceGraphicsItem(QGraphicsPixmapItem):
    def __init__(self, pid: int):
        super().__init__()
        self.pid = int(pid)
        self.path = QPainterPath()
        self.selected_piece = False
        self.setZValue(10)
        self.setShapeMode(QGraphicsPixmapItem.BoundingRectShape)
        self.setAcceptedMouseButtons(Qt.NoButton)

    def set_piece_path(self, path: QPainterPath):
        self.path = path

    def shape(self):
        return self.path if not self.path.isEmpty() else super().shape()

    def boundingRect(self):
        return super().boundingRect()

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        if self.path.isEmpty():
            return
        color = COLORS["accent"] if self.selected_piece else (142, 151, 163)
        width = 2 if self.selected_piece else 1
        painter.setPen(QPen(color_to_qcolor(color), width))
        painter.drawPath(self.path)


class BoardCellGraphicsItem(QGraphicsRectItem):
    def __init__(self, row: int, col: int):
        super().__init__()
        self.row = int(row)
        self.col = int(col)
        self.piece_id = None
        self.setZValue(2)
        self.setPen(QPen(color_to_qcolor(COLORS["border"]), 1))
        self.setBrush(Qt.NoBrush)
        self.setAcceptedMouseButtons(Qt.NoButton)


class BufferSlotGraphicsItem(QGraphicsRectItem):
    def __init__(self, index: int):
        super().__init__()
        self.index = int(index)
        self.piece_id = None
        self.setZValue(2)
        self.setPen(QPen(color_to_qcolor(COLORS["warn"]), 1))
        self.setBrush(Qt.NoBrush)
        self.setAcceptedMouseButtons(Qt.NoButton)


class FrameWindow(QMainWindow):
    def __init__(self, title: str = WIN):
        super().__init__()
        self.setWindowTitle(title)
        self.scene2d = QGraphicsScene(self)
        self.view = CanvasGraphicsView(self)
        self.view.setScene(self.scene2d)
        self.view.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.view.setMinimumSize(CANVAS_W, CANVAS_H)
        self.bg_item = QGraphicsPixmapItem()
        self.bg_item.setZValue(0)
        self.scene2d.addItem(self.bg_item)
        self.piece_items: dict[int, PieceGraphicsItem] = {}
        self.board_cells: dict[tuple[int, int], BoardCellGraphicsItem] = {}
        self.buffer_slots: dict[int, BufferSlotGraphicsItem] = {}
        self.setCentralWidget(self.view)
        self.resize(CANVAS_W, CANVAS_H)

    def show_frame(self, frame: np.ndarray, state: TraceState | None = None):
        self.bg_item.setPixmap(frame_to_pixmap(frame))
        self.scene2d.setSceneRect(0, 0, CANVAS_W, CANVAS_H)
        self.sync_board_containers(state)
        self.sync_piece_items(state)

    def sync_board_containers(self, state: TraceState | None):
        if state is None or not getattr(state, "graphics_items_mode", False):
            for item in self.board_cells.values():
                item.setVisible(False)
            for item in self.buffer_slots.values():
                item.setVisible(False)
            return
        geom = board_grid_geometry(state)
        active_keys = set()
        if geom is not None:
            x0, y0, cell_w, cell_h, rows, cols = geom
            occupancy = {(int(r), int(c)): int(pid) for pid, (r, c, _rot) in state.placements.items()}
            for row in range(rows):
                for col in range(cols):
                    key = (row, col)
                    active_keys.add(key)
                    item = self.board_cells.get(key)
                    if item is None:
                        item = BoardCellGraphicsItem(row, col)
                        self.board_cells[key] = item
                        self.scene2d.addItem(item)
                    item.setRect(QRectF(x0 + col * cell_w, y0 + row * cell_h, cell_w, cell_h))
                    item.piece_id = occupancy.get(key)
                    item.setVisible(True)
        for key, item in self.board_cells.items():
            if key not in active_keys:
                item.setVisible(False)

        slots = board_buffer_slots(state)
        for idx, (x, y, sw, sh) in enumerate(slots):
            item = self.buffer_slots.get(idx)
            if item is None:
                item = BufferSlotGraphicsItem(idx)
                self.buffer_slots[idx] = item
                self.scene2d.addItem(item)
            item.setRect(QRectF(x, y, sw, sh))
            item.piece_id = None
            for pid, slot_idx in state.board_buffer_piece_slots.items():
                if int(slot_idx) == idx and int(pid) in state.board_piece_positions:
                    item.piece_id = int(pid)
                    state.board_piece_positions[int(pid)] = (int(x), int(y))
                    break
            item.setVisible(True)
        for idx, item in self.buffer_slots.items():
            if idx >= len(slots):
                item.setVisible(False)

    def sync_piece_items(self, state: TraceState | None):
        if state is None or not getattr(state, "graphics_items_mode", False):
            for item in self.piece_items.values():
                item.setVisible(False)
            return
        for pid in state.pieces:
            item = self.piece_items.get(pid)
            if item is None:
                item = PieceGraphicsItem(pid)
                self.piece_items[pid] = item
                self.scene2d.addItem(item)
            visible = pid not in state.basketed_piece_ids and (pid not in state.placements or pid in state.board_piece_positions)
            item.setVisible(visible)
            if not visible:
                continue
            if pid in state.board_piece_positions:
                x, y = state.board_piece_positions[pid]
                if pid in state.board_buffer_piece_slots:
                    pixmap, path, _x, _y = piece_pixmap_and_path(state, pid)
                else:
                    box = box_for_board_piece_position(state, x, y)
                    if box is None:
                        pixmap, path, _x, _y = piece_pixmap_and_path(state, pid)
                    else:
                        pixmap, path = piece_pixmap_and_path_for_box(state, pid, box[0], box[1])
            else:
                pixmap, path, x, y = piece_pixmap_and_path(state, pid)
                x, y = state.scene_piece_positions.get(pid, (x, y))
            item.setPixmap(pixmap)
            item.set_piece_path(path)
            item.setPos(x, y)
            item.selected_piece = pid == state.current_piece
            item.update()


class LiveTraceWindow:
    def __init__(self, run_dir: str, pieces: dict, scene: np.ndarray, start_paused: bool = True):
        self.app = qt_app()
        self.state = TraceState(run_dir, pieces, scene)
        self.window = FrameWindow(f"{WIN} live")
        self.window.show()
        self.window.raise_()
        self.window.activateWindow()
        self.window.show_frame(render_frame(self.state))
        self.app.processEvents()

    def handle_event(self, ev: dict):
        self.state.apply(ev)
        self.window.show_frame(render_frame(self.state))
        self.app.processEvents()

    def close(self):
        self.window.show_frame(render_frame(self.state))
        self.app.processEvents()


def build_state_until(run_dir: str, pieces: dict, scene: np.ndarray, events: list[dict], end: int):
    state = TraceState(run_dir, pieces, scene)
    for ev in events[:end]:
        state.apply(ev)
    return state


def handle_common_key(key: int | str, state: TraceState, delay_ms: int, auto: bool):
    if key in (ord("a"), "a"):
        auto = not auto
    elif key in (ord("+"), ord("="), "+", "="):
        delay_ms = max(30, int(delay_ms * 0.7))
    elif key in (ord("-"), ord("_"), "-", "_"):
        delay_ms = min(2000, int(delay_ms * 1.4))
    elif key in (2490368, 82, ord("w"), "up", "w"):
        state.history_scroll += 1
    elif key in (2621440, 84, ord("s"), "down", "s"):
        state.history_scroll = max(0, state.history_scroll - 1)
    return delay_ms, auto


def export_video(run_dir: str, events: list[dict], pieces: dict, scene: np.ndarray, start: int, export: str):
    idx = max(0, min(start, len(events) - 1))
    state = build_state_until(run_dir, pieces, scene, events, idx)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(export, fourcc, 8.0, (CANVAS_W, CANVAS_H))
    while 0 <= idx < len(events):
        ev = events[idx]
        before = state.copy()
        if ev["type"] == "basket_sort_started":
            block, next_idx = basket_events_block(events, idx)
            for frame in basket_sort_frames(before, block, 8):
                writer.write(frame)
            for block_ev in block:
                state.apply(block_ev)
            idx = next_idx
            continue
        frames = rotation_frames(before, ev, 10) if ev["type"] == "rotation_applied" else []
        state.apply(ev)
        frames.append(render_frame(state))
        for frame in frames:
            writer.write(frame)
        idx += 1
    writer.release()


class TraceViewer(FrameWindow):
    def __init__(self, run_dir: str, events: list[dict], pieces: dict, scene: np.ndarray, start: int):
        super().__init__(WIN)
        self.run_dir = run_dir
        self.events = events
        self.pieces = pieces
        self.scene = scene
        self.idx = max(0, min(start, len(events) - 1))
        self.state = build_state_until(run_dir, pieces, scene, self.events, self.idx)
        self.state.graphics_items_mode = True
        self.auto = False
        self.delay_ms = 350
        self.animation_ms = 16
        self.last_auto_time = time.time()
        self.pending_frames: list[np.ndarray] = []
        self.after_pending = None
        self.pending_rotation: list[tuple[int, int]] = []
        self.hold_ticks = 0
        self.hold_frame = None
        self.waiting_basket = False
        self.waiting_block: list[dict] = []
        self.waiting_next_idx = self.idx
        self.basket_playing = False
        self.basket_event_idx = 0
        self.basket_final_data = None
        self.basket_visible_ids: set[int] = set()
        self.active_move = None
        self.prompt_state: TraceState | None = None
        self.drag_piece_id = None
        self.drag_pos = None
        self.drag_thumb = 72
        self.drag_origin = None
        self.pending_drag_piece_id = None
        self.pending_drag_start = None
        self.pending_drag_origin = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.on_timer)
        self.timer.start(self.animation_ms)
        QTimer.singleShot(0, self.step_forward)

    def show_frame(self, frame: np.ndarray, state: TraceState | None = None):
        super().show_frame(frame, state or self.state)

    def set_delay(self, delay_ms: int):
        self.delay_ms = delay_ms

    def display_state(self):
        state = self.state
        if self.drag_piece_id is not None and self.drag_pos is not None:
            state = self.state.copy()
            pid = int(self.drag_piece_id)
            pixmap, _path, _old_x, _old_y = piece_pixmap_and_path(state, pid)
            state.scene_piece_positions[pid] = (
                int(self.drag_pos[0] - pixmap.width() / 2),
                int(self.drag_pos[1] - pixmap.height() / 2),
            )
            state.board_piece_positions.pop(pid, None)
            state.board_buffer_piece_slots.pop(pid, None)
        self.show_frame(render_frame(state), state)

    def display_prompt(self):
        if self.prompt_state is not None:
            self.prompt_state.graphics_items_mode = True
            self.show_frame(render_frame(self.prompt_state), self.prompt_state)

    def reset_to_index(self, idx: int):
        self.idx = max(0, min(idx, len(self.events)))
        self.state = build_state_until(self.run_dir, self.pieces, self.scene, self.events, self.idx)
        self.state.graphics_items_mode = True
        self.pending_frames = []
        self.after_pending = None
        self.pending_rotation = []
        self.hold_ticks = 0
        self.hold_frame = None
        self.waiting_basket = False
        self.basket_playing = False
        self.active_move = None
        self.prompt_state = None
        self.drag_piece_id = None
        self.drag_pos = None
        self.drag_origin = None
        self.pending_drag_piece_id = None
        self.pending_drag_start = None
        self.pending_drag_origin = None
        self.display_state()

    def step_forward(self):
        if self.pending_frames:
            return
        if self.waiting_basket:
            for ev in self.waiting_block:
                self.state.apply(ev)
            self.idx = self.waiting_next_idx
            self.waiting_basket = False
            self.prompt_state = None
            self.display_state()
            return
        while self.idx < len(self.events) and is_background_solver_event(self.events[self.idx], self.state.mode):
            self.idx += 1
        if self.idx >= len(self.events):
            self.display_state()
            return
        ev = self.events[self.idx]
        before = self.state.copy()
        if ev["type"] == "basket_sort_started":
            block, next_idx = basket_events_block(self.events, self.idx)
            prompt = before.copy()
            prompt.last_event = ev
            prompt.apply(ev)
            self.waiting_basket = True
            self.waiting_block = block
            self.waiting_next_idx = next_idx
            self.prompt_state = prompt
            self.display_prompt()
            return
        frames = rotation_frames(before, ev, 10) if ev["type"] == "rotation_applied" else []
        self.state.apply(ev)
        frames.append(render_frame(self.state))
        self.pending_frames = frames
        self.show_next_pending_frame()
        self.idx += 1

    def play_basket_animation(self):
        if not self.waiting_basket:
            return
        self.basket_playing = True
        self.basket_event_idx = 0
        self.basket_visible_ids = set()
        self.basket_final_data = final_baskets_from_block(self.waiting_block)
        self.active_move = None
        self.hold_ticks = 0
        self.hold_frame = None
        self.state = build_state_until(self.run_dir, self.pieces, self.scene, self.events, self.idx)
        self.state.graphics_items_mode = True
        self.process_basket_events_until_move()

    def process_basket_events_until_move(self):
        while self.basket_playing and self.basket_event_idx < len(self.waiting_block):
            ev = self.waiting_block[self.basket_event_idx]
            self.basket_event_idx += 1
            typ = ev["type"]
            if typ == "basket_piece_placed":
                pid = ev.get("data", {}).get("piece_id")
                if pid in self.state.pieces:
                    placed_with_current = set(self.basket_visible_ids)
                    placed_with_current.add(pid)
                    bx, by, bw, bh = basket_detail_rect()
                    thumb_size = scene_piece_thumb_size(self.state)
                    _layout, targets = basket_detail_layout(
                        self.basket_final_data, bx + 8, by + 44, bw - 16, bh - 52,
                        placed_with_current, thumb=thumb_size, scroll=self.state.basket_scroll
                    )
                    if pid in targets:
                        tx, ty, thumb = targets[pid]
                        fill_color = COLORS["panel"]
                        basket = ev.get("data", {}).get("basket")
                        for section in _layout:
                            if section["key"] == basket:
                                fill_color = section["bg"]
                                break
                        sx, sy = basket_start_xy(self.state, pid, thumb)
                        self.state.basketed_piece_ids.add(int(pid))
                        self.active_move = {
                            "event": ev,
                            "piece_id": pid,
                            "sx": sx,
                            "sy": sy,
                            "tx": tx,
                            "ty": ty,
                            "thumb": thumb,
                            "tick": 0,
                            "ticks": 26,
                            "base_frame": render_frame(self.state, basket_visible_ids=self.basket_visible_ids),
                            "fill_color": fill_color,
                        }
                        self.show_basket_frame()
                        return
                self.state.apply(ev)
                if pid is not None:
                    self.basket_visible_ids.add(int(pid))
                continue
            self.state.apply(ev)
            if typ == "basket_piece_selected":
                self.hold_frame = render_frame(
                    self.state,
                    scene_panel_override=render_raw_scene_panel(self.state, selected_pid=ev.get("data", {}).get("piece_id")),
                    basket_visible_ids=self.basket_visible_ids,
                )
                self.hold_ticks = 10
                self.show_frame(self.hold_frame)
                return
            if typ == "basket_piece_analyzed":
                self.hold_frame = render_frame(
                    self.state,
                    scene_panel_override=render_basket_analysis_panel(self.state, ev),
                    basket_visible_ids=self.basket_visible_ids,
                )
                self.hold_ticks = 18
                self.show_frame(self.hold_frame)
                return
        if self.basket_playing:
            self.finish_basket_animation()

    def show_basket_frame(self):
        if not self.active_move:
            self.show_frame(render_frame(self.state, basket_visible_ids=self.basket_visible_ids))
            return
        move = self.active_move
        raw_t = min(1.0, move["tick"] / max(1, move["ticks"]))
        t = raw_t * raw_t * (3.0 - 2.0 * raw_t)
        frame = move["base_frame"].copy()
        x = int(round(move["sx"] + (move["tx"] - move["sx"]) * t))
        y = int(round(move["sy"] + (move["ty"] - move["sy"]) * t))
        thumb = move["thumb"]
        draw_piece_thumb(frame, self.state, move["piece_id"], x, y, thumb,
                         fill_color=move.get("fill_color", COLORS["panel"]), outline=False)
        self.show_frame(frame)

    def advance_basket_animation(self):
        if self.hold_ticks > 0:
            self.hold_ticks -= 1
            if self.hold_frame is not None:
                self.show_frame(self.hold_frame)
            if self.hold_ticks > 0:
                return
            self.hold_frame = None
            self.process_basket_events_until_move()
            return
        if self.active_move:
            self.active_move["tick"] += 1
            if self.active_move["tick"] <= self.active_move["ticks"]:
                self.show_basket_frame()
                return
            ev = self.active_move["event"]
            pid = self.active_move["piece_id"]
            self.state.apply(ev)
            self.basket_visible_ids.add(int(pid))
            self.active_move = None
        self.process_basket_events_until_move()

    def finish_basket_animation(self):
        self.idx = self.waiting_next_idx
        self.waiting_basket = False
        self.basket_playing = False
        self.prompt_state = None
        self.active_move = None
        self.display_state()

    def show_next_pending_frame(self):
        if self.pending_frames:
            self.show_frame(self.pending_frames.pop(0))
            return
        if self.after_pending:
            callback = self.after_pending
            self.after_pending = None
            callback()

    def on_timer(self):
        if self.basket_playing:
            self.advance_basket_animation()
            return
        if self.pending_frames:
            self.show_next_pending_frame()
            return
        if self.auto and (time.time() - self.last_auto_time) * 1000 >= self.delay_ms:
            self.last_auto_time = time.time()
            self.step_forward()

    def rotate_selected_piece(self):
        pid = self.drag_piece_id if self.drag_piece_id is not None else self.state.current_piece
        if pid is None or int(pid) not in self.state.pieces:
            self.state.history.append(("warn", f"[{len(self.state.history):03d}] Once bir parca sec."))
            self.state.history_scroll = 0
            self.display_state()
            return
        pid = int(pid)
        if pid not in self.state.straightened_piece_ids:
            old_pixmap, _old_path, old_x, old_y = piece_pixmap_and_path(self.state, pid)
            old_x, old_y = self.state.scene_piece_positions.get(pid, (old_x, old_y))
            old_center = (old_x + old_pixmap.width() / 2, old_y + old_pixmap.height() / 2)

            self.state.straightened_piece_ids.add(pid)
            self.state.rot_by_piece[pid] = 0
            if pid in self.state.placements:
                row, col, _rot = self.state.placements[pid]
                self.state.placements[pid] = (row, col, 0)
            elif pid not in self.state.board_piece_positions:
                new_pixmap, _new_path, _new_x, _new_y = piece_pixmap_and_path(self.state, pid)
                self.state.scene_piece_positions[pid] = (
                    int(old_center[0] - new_pixmap.width() / 2),
                    int(old_center[1] - new_pixmap.height() / 2),
                )
            self.state.current_piece = pid
            self.state.history.append(("warn", f"[{len(self.state.history):03d}] Parca {pid} diklestirildi."))
            self.state.history_scroll = 0
            self.display_state()
            return

        old_rot = int(self.state.rot_by_piece.get(pid, 0)) % 4
        new_rot = (old_rot + 1) % 4
        self.state.rot_by_piece[pid] = new_rot
        if pid in self.state.placements:
            row, col, _rot = self.state.placements[pid]
            self.state.placements[pid] = (row, col, new_rot)
        self.state.current_piece = pid
        ev = {
            "step": len(self.state.history),
            "type": "manual_piece_rotated",
            "data": {"piece_id": pid, "from_rot": old_rot, "to_rot": new_rot},
        }
        line = history_line(ev)
        if line:
            self.state.history.append(line)
            self.state.history_scroll = 0
        self.display_state()

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        text = event.text().lower()
        if key in (Qt.Key_Q, Qt.Key_Escape):
            self.close()
            return
        if key == Qt.Key_D:
            self.rotate_selected_piece()
            return
        if key == Qt.Key_G:
            self.play_basket_animation()
            return
        if key == Qt.Key_R:
            self.auto = False
            self.reset_to_index(0)
            return
        if key in (Qt.Key_Right, Qt.Key_Space, Qt.Key_K):
            if self.basket_playing:
                self.advance_basket_animation()
                return
            self.step_forward()
            return
        if key in (Qt.Key_Left, Qt.Key_J):
            self.reset_to_index(max(0, self.idx - 1))
            return
        if key in (Qt.Key_Up, Qt.Key_W):
            target = self.prompt_state if self.waiting_basket and not self.basket_playing and self.prompt_state is not None else self.state
            self.delay_ms, self.auto = handle_common_key("up", target, self.delay_ms, self.auto)
            self.display_prompt() if target is self.prompt_state else self.display_state()
            return
        if key in (Qt.Key_Down, Qt.Key_S):
            target = self.prompt_state if self.waiting_basket and not self.basket_playing and self.prompt_state is not None else self.state
            self.delay_ms, self.auto = handle_common_key("down", target, self.delay_ms, self.auto)
            self.display_prompt() if target is self.prompt_state else self.display_state()
            return
        if key == Qt.Key_A:
            self.auto = not self.auto
            self.last_auto_time = time.time()
            return
        if text in ("+", "=", "-", "_"):
            self.delay_ms, self.auto = handle_common_key(text, self.state, self.delay_ms, self.auto)
            self.set_delay(self.delay_ms)

    def canvas_pos_from_event(self, event):
        p = self.view.mapToScene(event.position().toPoint())
        return float(p.x()), float(p.y())

    def board_cell_at(self, x: float, y: float):
        p = QPointF(float(x), float(y))
        for key, item in self.board_cells.items():
            if item.isVisible() and item.rect().contains(p):
                return key
        return None

    def board_piece_at(self, x: float, y: float):
        p = QPointF(float(x), float(y))
        for idx, item in self.buffer_slots.items():
            if item.isVisible() and item.piece_id is not None and item.rect().contains(p):
                return int(item.piece_id), -1, -1, int(self.state.rot_by_piece.get(item.piece_id, 0))
        for (row, col), item in self.board_cells.items():
            if item.isVisible() and item.piece_id is not None and item.rect().contains(p):
                return int(item.piece_id), int(row), int(col), int(self.state.rot_by_piece.get(item.piece_id, 0))
        return None

    def buffer_slot_at(self, x: float, y: float):
        p = QPointF(float(x), float(y))
        for idx, item in self.buffer_slots.items():
            if item.isVisible() and item.rect().contains(p):
                return int(idx)
        return None

    def restore_drag_origin(self, pid: int, origin):
        if origin and origin[0] == "board_grid":
            _src, old_row, old_col, old_rot = origin
            if old_row >= 0 and old_col >= 0:
                self.state.placements[pid] = (old_row, old_col, old_rot)
                self.state.rot_by_piece[pid] = old_rot
                self.state.component_by_piece[pid] = 0
        elif origin and origin[0] == "board_free":
            _src, old_x, old_y, old_rot, old_buffer_slot = origin
            self.state.board_piece_positions[pid] = (old_x, old_y)
            self.state.rot_by_piece[pid] = old_rot
            if old_buffer_slot is not None:
                self.state.board_buffer_piece_slots[pid] = int(old_buffer_slot)

    def begin_pending_drag(self, x: float, y: float):
        if self.pending_drag_piece_id is None or self.pending_drag_origin is None:
            return
        pid = int(self.pending_drag_piece_id)
        origin = self.pending_drag_origin
        if origin[0] == "scene" and pid not in self.state.straightened_piece_ids:
            self.state.straightened_piece_ids.add(pid)
            self.state.rot_by_piece[pid] = 0
            self.state.history.append(("warn", f"[{len(self.state.history):03d}] Parca {pid} diklestirildi."))
            self.state.history_scroll = 0
        if origin[0] == "board_grid":
            self.state.placements.pop(pid, None)
            self.state.component_by_piece.pop(pid, None)
        elif origin[0] == "board_free":
            self.state.board_piece_positions.pop(pid, None)
            self.state.board_buffer_piece_slots.pop(pid, None)
            self.state.component_by_piece.pop(pid, None)
        self.drag_piece_id = pid
        self.drag_pos = (x, y)
        self.drag_thumb = scene_piece_thumb_size(self.state)
        self.drag_origin = origin
        self.pending_drag_piece_id = None
        self.pending_drag_start = None
        self.pending_drag_origin = None

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or self.basket_playing:
            super().mousePressEvent(event)
            return
        x, y = self.canvas_pos_from_event(event)
        target = self.prompt_state if self.waiting_basket and self.prompt_state is not None else self.state
        pid = scene_hit_test(target, x, y)
        origin = None
        if pid is None:
            board_hit = self.board_piece_at(x, y) if target is self.state else None
            if board_hit is None:
                super().mousePressEvent(event)
                return
            pid, row, col, rot = board_hit
            old_board_pos = self.state.board_piece_positions.get(pid)
            old_buffer_slot = self.state.board_buffer_piece_slots.get(pid)
            if old_board_pos is not None:
                origin = ("board_free", old_board_pos[0], old_board_pos[1], rot, old_buffer_slot)
            else:
                origin = ("board_grid", row, col, rot)
        else:
            if target is self.state and pid not in self.state.placements:
                origin = ("scene",)
        if origin is not None and target is self.state:
            self.pending_drag_piece_id = int(pid)
            self.pending_drag_start = (x, y)
            self.pending_drag_origin = origin
            self.auto = False
        target.current_piece = pid
        target.current_edge = None
        target.last_event = {
            "step": "-",
            "type": "manual_piece_selected",
            "data": {"piece_id": pid, "reason": "sahneden tiklandi"},
        }
        line = history_line(target.last_event)
        if line:
            target.history.append(line)
            target.history_scroll = 0
        if target is self.prompt_state:
            self.display_prompt()
        else:
            self.display_state()

    def mouseMoveEvent(self, event):
        x, y = self.canvas_pos_from_event(event)
        if self.drag_piece_id is None and self.pending_drag_piece_id is not None:
            sx, sy = self.pending_drag_start or (x, y)
            if math.hypot(x - sx, y - sy) >= 6:
                self.begin_pending_drag(x, y)
            else:
                return
        if self.drag_piece_id is None:
            super().mouseMoveEvent(event)
            return
        self.drag_pos = (x, y)
        self.display_state()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        if self.drag_piece_id is None:
            if self.pending_drag_piece_id is not None:
                self.pending_drag_piece_id = None
                self.pending_drag_start = None
                self.pending_drag_origin = None
                self.display_state()
                return
            super().mouseReleaseEvent(event)
            return
        x, y = self.canvas_pos_from_event(event)
        pid = int(self.drag_piece_id)
        origin = self.drag_origin
        self.drag_piece_id = None
        self.drag_pos = None
        self.drag_origin = None
        pixmap, _path, _old_x, _old_y = piece_pixmap_and_path(self.state, pid)
        scene_x = x - MARGIN
        scene_y = y - TOP_Y
        board_x = x - BOARD_X
        board_y = y - BOARD_Y
        target_buffer = self.buffer_slot_at(x, y)
        if target_buffer is not None:
            slot_item = self.buffer_slots.get(target_buffer)
            if slot_item is not None and slot_item.piece_id is not None and int(slot_item.piece_id) != pid:
                self.restore_drag_origin(pid, origin)
                self.state.history.append(("warn", f"[{len(self.state.history):03d}] Buffer {target_buffer + 1} dolu; parca eski yerine geri kondu."))
                self.state.history_scroll = 0
                self.display_state()
                return
            sx, sy, _sw, _sh = board_buffer_slots(self.state)[target_buffer]
            self.state.placements.pop(pid, None)
            self.state.component_by_piece.pop(pid, None)
            self.state.scene_piece_positions.pop(pid, None)
            self.state.board_piece_positions[pid] = (sx, sy)
            self.state.board_buffer_piece_slots[pid] = int(target_buffer)
            self.state.straightened_piece_ids.add(pid)
            self.state.rot_by_piece[pid] = int(self.state.rot_by_piece.get(pid, 0)) % 4
            self.state.current_piece = pid
            self.state.history.append(("info", f"[{len(self.state.history):03d}] Parca {pid} buffer {target_buffer + 1}'e kondu."))
            self.state.history_scroll = 0
            self.display_state()
            return
        target_cell = self.board_cell_at(x, y)
        if target_cell is not None:
            row, col = target_cell
            occupied = [
                int(other) for other, pos in self.state.placements.items()
                if int(other) != pid and int(pos[0]) == int(row) and int(pos[1]) == int(col)
            ]
            if occupied:
                self.restore_drag_origin(pid, origin)
                self.state.history.append(("warn", f"[{len(self.state.history):03d}] Hedef hucre dolu; parca eski yerine geri kondu."))
                self.state.history_scroll = 0
                self.display_state()
                return
            self.state.placements.pop(pid, None)
            self.state.component_by_piece.pop(pid, None)
            self.state.scene_piece_positions.pop(pid, None)
            self.state.board_piece_positions.pop(pid, None)
            self.state.board_buffer_piece_slots.pop(pid, None)
            self.state.straightened_piece_ids.add(pid)

            rot = int(self.state.rot_by_piece.get(pid, 0))
            ev = {
                "step": len(self.state.history),
                "type": "piece_placed",
                "data": {
                    "piece_id": pid,
                    "component_id": 0,
                    "grid_pos": {"row": row, "col": col, "rot": rot},
                    "manual": True,
                },
            }
            self.state.apply(ev)
            self.state.current_piece = pid
            self.state.current_edge = None
            self.display_state()
            return
        if 0 <= board_x < BOARD_W and 0 <= board_y < BOARD_H:
            self.restore_drag_origin(pid, origin)
            self.display_state()
            return
        if 0 <= scene_x < SCENE_W and 0 <= scene_y < SCENE_H:
            self.state.placements.pop(pid, None)
            self.state.component_by_piece.pop(pid, None)
            self.state.board_piece_positions.pop(pid, None)
            self.state.board_buffer_piece_slots.pop(pid, None)
            self.state.scene_piece_positions[pid] = (
                int(x - pixmap.width() / 2),
                int(y - pixmap.height() / 2),
            )
            self.state.current_piece = pid
            self.display_state()
            return
        self.restore_drag_origin(pid, origin)
        self.display_state()

    def max_basket_scroll(self) -> int:
        if self.basket_playing and self.basket_final_data:
            data = self.basket_final_data
        elif self.waiting_basket and self.prompt_state is not None:
            data = self.prompt_state.baskets
        else:
            data = self.state.baskets
        if not data:
            return 0
        bx, by, bw, bh = basket_detail_rect()
        thumb = scene_piece_thumb_size(self.state)
        layout, _targets = basket_detail_layout(data, bx + 8, by + 44, bw - 16, bh - 52,
                                                None, thumb=thumb, scroll=0)
        visible_rows = max(1, (bh - 52 - 38) // max(thumb + 8, 1))
        max_rows = max((section.get("rows", 1) for section in layout), default=1)
        return max(0, max_rows - visible_rows)

    def wheelEvent(self, event):
        pos = event.position()
        bx, by, bw, bh = basket_detail_rect()
        target = self.prompt_state if self.waiting_basket and not self.basket_playing and self.prompt_state is not None else self.state
        if bx <= pos.x() <= bx + bw and by <= pos.y() <= by + bh and target.baskets is not None:
            delta = event.angleDelta().y()
            step = -1 if delta > 0 else 1
            target.basket_scroll = max(0, min(self.max_basket_scroll(), target.basket_scroll + step))
            if target is not self.state:
                self.state.basket_scroll = target.basket_scroll
            if self.basket_playing:
                self.basket_visible_ids = set(self.basket_visible_ids)
                self.show_basket_frame()
            elif target is self.prompt_state:
                self.display_prompt()
            else:
                self.display_state()
            return
        super().wheelEvent(event)


def play_qt(run_dir: str, events: list[dict], pieces: dict, scene: np.ndarray, start: int):
    app = qt_app()
    viewer = TraceViewer(run_dir, events, pieces, scene, start)
    viewer.show()
    viewer.raise_()
    viewer.activateWindow()
    app.exec()


def play(run_dir: str, events: list[dict], pieces: dict, scene: np.ndarray, start: int, export: str | None):
    if export:
        export_video(run_dir, events, pieces, scene, start, export)
        return
    play_qt(run_dir, events, pieces, scene, start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--export", default=None)
    args = ap.parse_args()

    trace_path = args.trace or os.path.join(args.run_dir, "trace.jsonl")
    pieces = pm.load_pieces(os.path.join(args.run_dir, "pieces.json"))
    scene = cv2.imread(os.path.join(args.run_dir, "scene.png"))
    if scene is None:
        raise SystemExit(f"scene.png okunamadi: {args.run_dir}")
    events = read_events(trace_path)
    if not events:
        raise SystemExit(f"trace bos: {trace_path}")
    play(args.run_dir, events, pieces, scene, args.start, args.export)
    if args.export:
        print(f"video -> {args.export}")


if __name__ == "__main__":
    main()
