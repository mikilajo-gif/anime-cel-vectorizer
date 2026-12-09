"""
Centerline Skeleton -> Junction-Aware Polyline Tracer -> Smooth Cubic Bézier SVG Engine.

Converts binary lineart and shadow-trace masks into clean, uniform-thin Japanese
anime Douga (動画) style pure stroke SVG paths (<path fill="none" stroke="..."/>),
eliminating jagged pixel outlines and thick black ink blotches while preserving
continuous, unbroken curves through junctions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize


# 8-connected neighbor offsets
_OFFSETS_8 = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


@dataclass
class StrokeCurve:
    points: np.ndarray        # [N, 2] float32 (x, y)
    closed: bool
    width: float              # Representative Douga stroke width (px)
    svg_d: str                # Smooth cubic Bézier SVG path string


def _prune_spurs(skel: np.ndarray, max_spur_len: int = 6) -> np.ndarray:
    """
    Iteratively remove short dead-end skeleton twigs (spurs) attached to junctions
    without breaking main curves or erasing standalone valid short strokes.
    """
    if max_spur_len <= 0:
        return skel

    out = skel.copy()
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)

    for _ in range(2):
        deg = cv2.filter2D(out.astype(np.uint8), cv2.CV_16S, kernel) * out
        endpoints = np.argwhere((out > 0) & (deg == 1))
        if len(endpoints) == 0:
            break

        h, w = out.shape
        to_remove = []
        for ey, ex in endpoints:
            path = [(int(ey), int(ex))]
            cy, cx = int(ey), int(ex)
            py, px = -1, -1
            hit_junction = False

            for _step in range(max_spur_len):
                nbrs = []
                for dy, dx in _OFFSETS_8:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and out[ny, nx] > 0:
                        if (ny, nx) != (py, px):
                            nbrs.append((ny, nx))
                if len(nbrs) == 0:
                    break
                if len(nbrs) >= 2:
                    hit_junction = True
                    break
                ny, nx = nbrs[0]
                if deg[ny, nx] >= 3:
                    hit_junction = True
                    break
                path.append((ny, nx))
                py, px = cy, cx
                cy, cx = ny, nx

            if hit_junction and len(path) <= max_spur_len:
                to_remove.extend(path)

        if not to_remove:
            break
        for ry, rx in to_remove:
            out[ry, rx] = 0

    return out


def _extract_skeleton_segments(skel: np.ndarray) -> List[Tuple[np.ndarray, bool]]:
    """
    Decompose a 1px 8-connected skeleton into elementary chains (between endpoints
    and junctions) plus closed loops.
    Returns list of (points_xy [N, 2] float32, is_closed).
    """
    h, w = skel.shape
    if not np.any(skel):
        return []

    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel.astype(np.uint8), cv2.CV_16S, kernel) * skel

    # Build adjacency map for skeleton pixels
    ys, xs = np.where(skel > 0)
    pix_set = set(zip(ys.tolist(), xs.tolist()))
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for y, x in pix_set:
        nbrs = []
        for dy, dx in _OFFSETS_8:
            nb = (y + dy, x + dx)
            if nb in pix_set:
                nbrs.append(nb)
        adj[(y, x)] = nbrs

    nodes = {p for p, nbs in adj.items() if len(nbs) != 2}
    visited_edges = set()

    def edge_key(a: Tuple[int, int], b: Tuple[int, int]):
        return (a, b) if a <= b else (b, a)

    segments: List[Tuple[np.ndarray, bool]] = []

    # 1. Trace all open chains starting from endpoints or junctions
    for start in nodes:
        for nxt in adj[start]:
            ek = edge_key(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start, nxt]
            prev, curr = start, nxt
            while curr not in nodes:
                nbs = adj[curr]
                next_cand = nbs[0] if nbs[1] == prev else nbs[1]
                ek2 = edge_key(curr, next_cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(next_cand)
                prev, curr = curr, next_cand
                if curr == start:
                    break
            is_closed = (len(chain) >= 4 and chain[0] == chain[-1])
            pts = np.array([[x, y] for (y, x) in chain], dtype=np.float32)
            segments.append((pts, is_closed))

    # 2. Trace remaining pure closed loops (every pixel has deg == 2)
    for p in pix_set:
        for nxt in adj[p]:
            ek = edge_key(p, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [p, nxt]
            prev, curr = p, nxt
            while True:
                nbs = adj[curr]
                if len(nbs) < 2:
                    break
                next_cand = nbs[0] if nbs[1] == prev else nbs[1]
                ek2 = edge_key(curr, next_cand)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(next_cand)
                prev, curr = curr, next_cand
                if curr == p:
                    break
            is_closed = (len(chain) >= 4 and (chain[0] == chain[-1] or p in adj[curr]))
            pts = np.array([[x, y] for (y, x) in chain], dtype=np.float32)
            segments.append((pts, is_closed))

    return segments


def _end_tangent(pts: np.ndarray, at_start: bool, lookahead: int = 7) -> np.ndarray:
    """Unit tangent vector pointing OUTWARD from the start or end of a polyline."""
    n = len(pts)
    if n < 2:
        return np.array([1.0, 0.0], dtype=np.float32)
    k = min(n - 1, lookahead)
    if at_start:
        v = pts[0] - pts[k]
    else:
        v = pts[-1] - pts[-1 - k]
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float32)
    return v / norm


def _merge_chains_at_junctions(
    segments: List[Tuple[np.ndarray, bool]],
    max_turn_deg: float = 55.0,
) -> List[Tuple[np.ndarray, bool]]:
    """
    O(N log N) junction-aware chain merger:
    Collects all endpoint pairs meeting within 2.8px with turning angle <= max_turn_deg,
    sorts by tangent smoothness descending, and greedily stitches chains into long,
    unbroken curves (each endpoint used at most once).
    """
    cos_thresh = float(np.cos(np.radians(max_turn_deg)))
    closed_list = [s for s in segments if s[1]]
    open_list = [s[0] for s in segments if not s[1] and len(s[0]) >= 2]
    n = len(open_list)
    if n <= 1:
        return list(closed_list) + [(p, False) for p in open_list]

    # 1. Precompute outward tangents & spatial hash buckets (2px cells)
    tangents_start = [_end_tangent(p, True) for p in open_list]
    tangents_end = [_end_tangent(p, False) for p in open_list]

    buckets: Dict[Tuple[int, int], List[Tuple[int, bool]]] = {}
    for idx, pts in enumerate(open_list):
        for is_start, pt in ((True, pts[0]), (False, pts[-1])):
            gx, gy = int(round(pt[0] / 2.0)), int(round(pt[1] / 2.0))
            buckets.setdefault((gx, gy), []).append((idx, is_start))

    # 2. Collect all valid smooth candidate endpoint pairs in O(N)
    candidates: List[Tuple[float, int, bool, int, bool]] = []
    seen_pairs = set()
    for (gx, gy), cell_items in buckets.items():
        # Gather items in this cell and its 8 neighbors (only check neighbor cells >= current)
        nearby = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb = buckets.get((gx + dx, gy + dy))
                if nb:
                    nearby.extend(nb)
        for idx_a, sa in cell_items:
            pa = open_list[idx_a][0] if sa else open_list[idx_a][-1]
            ta = tangents_start[idx_a] if sa else tangents_end[idx_a]
            for idx_b, sb in nearby:
                if idx_b <= idx_a:
                    continue
                pk = (idx_a, sa, idx_b, sb)
                if pk in seen_pairs:
                    continue
                pb = open_list[idx_b][0] if sb else open_list[idx_b][-1]
                if abs(float(pa[0] - pb[0])) > 2.8 or abs(float(pa[1] - pb[1])) > 2.8:
                    continue
                if float(np.linalg.norm(pa - pb)) > 2.8:
                    continue
                tb = tangents_start[idx_b] if sb else tangents_end[idx_b]
                alignment = float(-np.dot(ta, tb))
                if alignment > cos_thresh:
                    seen_pairs.add(pk)
                    candidates.append((alignment, idx_a, sa, idx_b, sb))

    # 3. Sort smoothest continuations first and greedily link endpoints
    candidates.sort(key=lambda x: x[0], reverse=True)
    # Track which endpoints are already connected: key = (chain_idx, is_start)
    # Value = (other_chain_idx, other_is_start)
    link: Dict[Tuple[int, bool], Tuple[int, bool]] = {}
    for _score, i, sa, j, sb in candidates:
        ka = (i, sa)
        kb = (j, sb)
        if ka in link or kb in link:
            continue
        link[ka] = kb
        link[kb] = ka

    # 4. Walk linked chains to assemble final continuous polylines
    visited_chains = [False] * n
    result = list(closed_list)

    def _walk_from(start_idx: int, enter_at_start: bool) -> Tuple[np.ndarray, bool]:
        pieces: List[np.ndarray] = []
        curr = start_idx
        at_start = enter_at_start
        is_closed_loop = False
        while True:
            visited_chains[curr] = True
            pts = open_list[curr]
            ordered = pts if at_start else pts[::-1]
            if pieces and float(np.linalg.norm(pieces[-1][-1] - ordered[0])) < 1.1 and len(ordered) > 1:
                pieces.append(ordered[1:])
            else:
                pieces.append(ordered)
            exit_is_start = not at_start
            nxt = link.get((curr, exit_is_start))
            if nxt is None:
                break
            nxt_idx, nxt_enter_start = nxt
            if nxt_idx == start_idx:
                is_closed_loop = True
                break
            if visited_chains[nxt_idx]:
                break
            curr, at_start = nxt_idx, nxt_enter_start
        merged = np.vstack(pieces) if len(pieces) > 1 else pieces[0]
        if not is_closed_loop and len(merged) >= 6 and float(np.linalg.norm(merged[0] - merged[-1])) <= 2.2:
            is_closed_loop = True
        return merged, is_closed_loop

    # First walk all open chains starting from unlinked ends
    for i in range(n):
        if visited_chains[i]:
            continue
        start_linked = (i, True) in link
        end_linked = (i, False) in link
        if not start_linked:
            result.append(_walk_from(i, True))
        elif not end_linked:
            result.append(_walk_from(i, False))

    # Then walk any remaining pure cycles
    for i in range(n):
        if not visited_chains[i]:
            result.append(_walk_from(i, True))

    return result


def _smooth_polyline(pts: np.ndarray, closed: bool, passes: int = 2) -> np.ndarray:
    """Gentle Laplacian / Chaikin-like coordinate smoothing that preserves endpoints."""
    n = len(pts)
    if n < 4:
        return pts
    arr = pts.astype(np.float32).copy()
    for _ in range(passes):
        nxt = arr.copy()
        if closed:
            nxt = 0.25 * np.roll(arr, 1, axis=0) + 0.50 * arr + 0.25 * np.roll(arr, -1, axis=0)
        else:
            nxt[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
        arr = nxt
    return arr


def _rdp_simplify(pts: np.ndarray, epsilon: float = 1.15, closed: bool = False) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification via OpenCV approxPolyDP."""
    if len(pts) <= 2:
        return pts
    contour = pts.reshape(-1, 1, 2).astype(np.float32)
    approx = cv2.approxPolyDP(contour, epsilon=epsilon, closed=closed)
    out = approx.reshape(-1, 2)
    if len(out) < 2:
        return pts[[0, -1]]
    return out


def _polyline_to_cubic_bezier_svg_d(
    pts: np.ndarray,
    closed: bool = False,
    tension: float = 0.22,
    corner_deg: float = 65.0,
) -> str:
    """
    Convert a simplified polyline into a silky-smooth Catmull-Rom cubic Bézier
    SVG `d` path string, keeping sharp corners crisp when turning angle > corner_deg.
    """
    n = len(pts)
    if n < 2:
        return ""
    if n == 2:
        return f"M{pts[0,0]:.2f},{pts[0,1]:.2f}L{pts[1,0]:.2f},{pts[1,1]:.2f}"

    # Remove consecutive duplicate points
    clean = [pts[0]]
    for i in range(1, n):
        if float(np.linalg.norm(pts[i] - clean[-1])) >= 0.4:
            clean.append(pts[i])
    if closed and len(clean) >= 3 and float(np.linalg.norm(clean[0] - clean[-1])) < 0.8:
        clean.pop()
    p = np.array(clean, dtype=np.float32)
    m = len(p)
    if m < 2:
        return ""
    if m == 2:
        return f"M{p[0,0]:.2f},{p[0,1]:.2f}L{p[1,0]:.2f},{p[1,1]:.2f}"

    cos_corner = float(np.cos(np.radians(180.0 - corner_deg)))

    def is_corner(idx: int) -> bool:
        if not closed and (idx == 0 or idx == m - 1):
            return True
        prev_p = p[(idx - 1) % m]
        curr_p = p[idx]
        next_p = p[(idx + 1) % m]
        v1 = curr_p - prev_p
        v2 = next_p - curr_p
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-5 or n2 < 1e-5:
            return True
        # Sharp turn if dot(v1/n1, v2/n2) < cos(corner_deg)
        return float(np.dot(v1 / n1, v2 / n2)) < float(np.cos(np.radians(corner_deg)))

    corners = [is_corner(i) for i in range(m)]
    parts = [f"M{p[0,0]:.2f},{p[0,1]:.2f}"]
    seg_count = m if closed else m - 1

    for i in range(seg_count):
        i0 = (i - 1) % m if closed else max(0, i - 1)
        i1 = i
        i2 = (i + 1) % m
        i3 = (i + 2) % m if closed else min(m - 1, i + 2)

        p0, p1, p2, p3 = p[i0], p[i1], p[i2], p[i3]
        seg_len = float(np.linalg.norm(p2 - p1))
        if seg_len < 1e-4:
            continue

        if corners[i1]:
            c1 = p1 + (p2 - p1) * 0.25
        else:
            t1 = (p2 - p0) * tension
            # Clamp handle length to <= 0.45 * seg_len to prevent overshoot loops
            t1_len = float(np.linalg.norm(t1))
            if t1_len > 0.45 * seg_len:
                t1 = t1 * (0.45 * seg_len / t1_len)
            c1 = p1 + t1

        if corners[i2]:
            c2 = p2 - (p2 - p1) * 0.25
        else:
            t2 = (p3 - p1) * tension
            t2_len = float(np.linalg.norm(t2))
            if t2_len > 0.45 * seg_len:
                t2 = t2 * (0.45 * seg_len / t2_len)
            c2 = p2 - t2

        parts.append(
            f"C{c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {p2[0]:.2f},{p2[1]:.2f}"
        )

    if closed:
        parts.append("Z")
    return "".join(parts)


def mask_to_centerline_strokes(
    mask_u8: np.ndarray,
    width_reference_mask: Optional[np.ndarray] = None,
    min_path_length: float = 5.0,
    spur_len: int = 5,
    smooth_passes: int = 2,
    simplify_eps: float = 1.15,
    min_stroke_w: float = 1.15,
    max_stroke_w: float = 2.2,
    fixed_stroke_w: Optional[float] = None,
) -> List[StrokeCurve]:
    """
    Full centerline pipeline:
      Binary mask -> 1px skeleton -> spur pruning -> junction-aware tracing ->
      Laplacian smoothing -> RDP simplification -> smooth cubic Bézier SVG paths.
    """
    if mask_u8 is None or not np.any(mask_u8 > 0):
        return []

    binary = mask_u8 > 0
    skel = skeletonize(binary).astype(np.uint8)
    skel = _prune_spurs(skel, max_spur_len=spur_len)

    # Distance transform for subtle, natural anime pen width modulation
    edt = None
    if fixed_stroke_w is None:
        ref = width_reference_mask if width_reference_mask is not None else mask_u8
        edt = cv2.distanceTransform((ref > 0).astype(np.uint8), cv2.DIST_L2, 5)

    raw_segments = _extract_skeleton_segments(skel)
    merged_segments = _merge_chains_at_junctions(raw_segments, max_turn_deg=55.0)

    strokes: List[StrokeCurve] = []
    h, w = mask_u8.shape[:2]

    for pts, is_closed in merged_segments:
        # Compute arc length
        if len(pts) < 2:
            continue
        diffs = np.diff(pts, axis=0)
        arc_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        if arc_len < min_path_length:
            continue

        # Measure natural stroke width along centerline (clamped to clean Douga range)
        if fixed_stroke_w is not None:
            stroke_w = float(fixed_stroke_w)
        else:
            xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
            radii = edt[ys, xs]
            med_diam = float(np.median(radii)) * 1.65
            stroke_w = float(np.clip(med_diam, min_stroke_w, max_stroke_w))

        sm = _smooth_polyline(pts, closed=is_closed, passes=smooth_passes)
        simp = _rdp_simplify(sm, epsilon=simplify_eps, closed=is_closed)
        svg_d = _polyline_to_cubic_bezier_svg_d(simp, closed=is_closed)
        if svg_d:
            strokes.append(
                StrokeCurve(
                    points=sm,
                    closed=is_closed,
                    width=round(stroke_w, 2),
                    svg_d=svg_d,
                )
            )

    return strokes


def render_strokes_to_rgb(
    strokes: List[StrokeCurve],
    canvas_rgb: np.ndarray,
    color_rgb: Tuple[int, int, int],
    antialiased: bool = True,
    width_scale: float = 1.0,
) -> np.ndarray:
    """
    Render smooth centerline StrokeCurves directly onto an RGB canvas.
    Uses 2x supersampling when antialiased=True for crisp, studio-grade line previews,
    or exact LINE_8 binary rendering when antialiased=False (RETAS/PaintMan mode).
    """
    if not strokes:
        return canvas_rgb

    h, w = canvas_rgb.shape[:2]
    if not antialiased:
        out = canvas_rgb.copy()
        col = tuple(int(c) for c in color_rgb)
        for st in strokes:
            pts_i = np.round(st.points).astype(np.int32).reshape(-1, 1, 2)
            thick = max(1, int(round(st.width * width_scale)))
            cv2.polylines(out, [pts_i], isClosed=st.closed, color=col, thickness=thick, lineType=cv2.LINE_8)
        return out

    # 2x supersampled anti-aliased rendering for ultra-clean Douga visual preview
    ss = 2
    canvas_hi = cv2.resize(canvas_rgb, (w * ss, h * ss), interpolation=cv2.INTER_NEAREST)
    col = tuple(int(c) for c in color_rgb)
    for st in strokes:
        pts_hi = np.round(st.points * ss).astype(np.int32).reshape(-1, 1, 2)
        thick = max(1, int(round(st.width * width_scale * ss)))
        cv2.polylines(canvas_hi, [pts_hi], isClosed=st.closed, color=col, thickness=thick, lineType=cv2.LINE_AA)
    return cv2.resize(canvas_hi, (w, h), interpolation=cv2.INTER_AREA)


def render_strokes_to_mask(
    strokes: List[StrokeCurve],
    height: int,
    width: int,
    thickness_override: Optional[int] = None,
) -> np.ndarray:
    """Render StrokeCurves into a clean strictly-binary uint8 mask (0 or 255)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for st in strokes:
        pts_i = np.round(st.points).astype(np.int32).reshape(-1, 1, 2)
        thick = thickness_override if thickness_override is not None else max(1, int(round(st.width)))
        cv2.polylines(mask, [pts_i], isClosed=st.closed, color=255, thickness=thick, lineType=cv2.LINE_8)
    return mask
