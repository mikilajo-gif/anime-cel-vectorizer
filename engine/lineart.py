"""
Stage 3 (v2): Complete Anime Douga Main Lineart Extraction (纯矢量黑色主线).

Combines:
  1. Small-kernel morphological Black-Hat + XDoG dark-ridge detection for
     complete, unbroken thin contours (hair strands, facial features, seams).
  2. Specular-highlight halo suppression so bright hair glints never create
     false black blotches on adjacent brown hair.
  3. Thick dark-pocket hollowing (vlm-judged-pen-trace §3.4 style): solid black
     clumps > 6px wide are hollowed into clean 2px contour bands (preserving
     expressive small eye pupils) before centerline skeletonization.
  4. Smooth centerline cubic Bézier stroke extraction for uniform-thin Japanese
     anime Douga (動画) line quality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .centerline import StrokeCurve, mask_to_centerline_strokes, render_strokes_to_mask


@dataclass
class LineartResult:
    raw_ink_mask: np.ndarray       # [H, W] uint8 (0 or 255) cleaned ink mask (for cel Voronoi underfill)
    douga_mask: np.ndarray         # [H, W] uint8 (0 or 255) clean uniform-thin Douga line mask
    strokes: List[StrokeCurve]     # Pure centerline cubic Bézier SVG strokes


def _hollow_thick_clumps(ink_mask: np.ndarray, max_radius: float = 3.2, band_px: float = 2.0) -> np.ndarray:
    """
    Convert thick solid black ink clumps (e.g., deep dark shadows under hair/chin)
    into clean contour bands while preserving compact high-detail features like pupils.
    """
    bin_u8 = (ink_mask > 0).astype(np.uint8)
    edt = cv2.distanceTransform(bin_u8, cv2.DIST_L2, 5)

    deep_interior = (edt > band_px)
    # Only hollow regions that actually exceed max_radius somewhere inside the same pocket
    seed_thick = (edt > max_radius).astype(np.uint8)
    if not np.any(seed_thick):
        return ink_mask

    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(deep_interior.astype(np.uint8), connectivity=8)
    hollow_mask = np.zeros_like(deep_interior)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        # Keep compact expressive features (eye pupils, upper eyelashes, eyebrows) intact
        if area < 240:
            continue
        comp = cc_map == cid
        if np.any(seed_thick[comp]):
            hollow_mask |= comp

    result = ink_mask.copy()
    result[hollow_mask] = 0
    return result


def extract_main_lineart(
    rgb: np.ndarray,
    sensitivity: float = 0.55,
    min_component_area: int = 6,
    line_thickness_boost: int = 0,
) -> np.ndarray:
    """Backward-compatible wrapper returning the clean binary ink mask."""
    return extract_main_lineart_v2(
        rgb,
        sensitivity=sensitivity,
        min_component_area=min_component_area,
        line_thickness_boost=line_thickness_boost,
    ).raw_ink_mask


def extract_main_lineart_v2(
    rgb: np.ndarray,
    sensitivity: float = 0.55,
    min_component_area: int = 6,
    line_thickness_boost: int = 0,
) -> LineartResult:
    """
    Extract complete, unbroken anime ink lineart + smooth Douga centerline strokes.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma = np.sqrt(a * a + b * b)

    # 1. Multi-scale small Black-Hat (captures crisp 1-4px ink strokes cleanly)
    scale = max(0.65, min(2.0, max(h, w) / 1024.0))
    k1 = max(5, int(round(5 * scale)) | 1)
    k2 = max(7, int(round(7 * scale)) | 1)
    se1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))
    se2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))

    bh1 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se1).astype(np.float32)
    bh2 = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se2).astype(np.float32)
    bh = np.maximum(bh1, 0.78 * bh2)

    # 2. Difference-of-Gaussians (DoG) dark ridge detector — great for thin,
    # continuous hair strands & fine facial contours where Black-Hat can fade!
    g_narrow = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=0.85 * scale)
    g_wide = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=2.1 * scale)
    dog_valley = np.maximum(0.0, g_wide - g_narrow) * 2.4

    # Combine Black-Hat and DoG valley
    valley = np.maximum(bh, dog_valley)

    # 3. Specular-highlight halo suppression:
    # A bright specular highlight (L > 68) sitting inside a dark material (median L < 45)
    # causes Black-Hat / DoG to falsely fire on the normal dark hair pixels next to it!
    local_min_L = cv2.erode(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    local_max_L = cv2.dilate(L, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # Pixels in a high-contrast bright-on-dark transition zone that are NOT truly dark ink
    hl_transition_zone = (local_max_L > 68.0) & (local_min_L < 46.0) & (L > 26.0) & (chroma > 13.0)

    # Darkness & chroma weighting (true ink is dark and relatively neutral)
    darkness_weight = np.clip((152.0 - gray_f) / 92.0, 0.0, 1.0)
    chroma_weight = np.clip(1.0 - np.maximum(0.0, chroma - 15.0) / 42.0, 0.28, 1.0)
    ink_score = valley * darkness_weight * chroma_weight
    # Strongly damp false responses in specular highlight halos
    ink_score[hl_transition_zone] *= 0.28

    # Adaptive hysteresis thresholds controlled by sensitivity (0..1)
    sens = float(np.clip(sensitivity, 0.0, 1.0))
    high_thresh = 34.0 - 18.0 * sens   # ~24.1 at 0.55 (more complete!)
    low_thresh = 14.5 - 7.5 * sens     # ~10.4 at 0.55 (connects fine strokes!)

    # Genuine near-black low-chroma ink core (pupils, lashes, crisp black outlines)
    max_rgb = np.max(rgb, axis=2)
    dark_core_max = 38.0 + 16.0 * sens
    strong_dark = (max_rgb < dark_core_max) & (chroma < 13.0)

    strong_mask = (ink_score >= high_thresh) | strong_dark
    weak_mask = (ink_score >= low_thresh) | ((max_rgb < dark_core_max + 20.0) & (chroma < 15.0))

    # Hysteresis connectivity: keep all weak strokes connected to strong seeds
    _n_lbl, labels = cv2.connectedComponents(weak_mask.astype(np.uint8), connectivity=8)
    strong_ids = np.unique(labels[strong_mask])
    strong_ids = strong_ids[strong_ids > 0]
    raw_ink = np.isin(labels, strong_ids).astype(np.uint8) * 255

    # Bridge tiny 1px breaks along thin lines
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    raw_ink = cv2.morphologyEx(raw_ink, cv2.MORPH_CLOSE, se_close, iterations=1)

    # Remove tiny isolated dust specks
    if min_component_area > 1:
        n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(raw_ink, connectivity=8)
        cleaned = np.zeros_like(raw_ink)
        for i in range(1, n_cc):
            if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
                cleaned[cc_labels == i] = 255
        raw_ink = cleaned

    # 4. Hollow only large solid black shadow pockets (>11px wide) into clean contour bands
    hollowed = _hollow_thick_clumps(raw_ink, max_radius=5.5 * scale, band_px=2.2 * scale)

    # 5. Extract smooth, continuous Douga centerline cubic Bézier strokes!
    base_min_w = 1.25 + 0.35 * int(line_thickness_boost)
    base_max_w = 2.45 + 0.45 * int(line_thickness_boost)
    strokes = mask_to_centerline_strokes(
        hollowed,
        width_reference_mask=raw_ink,
        min_path_length=4.5,
        spur_len=5,
        smooth_passes=2,
        simplify_eps=1.05,
        min_stroke_w=base_min_w,
        max_stroke_w=base_max_w,
    )

    douga_mask = render_strokes_to_mask(strokes, h, w)
    # Keep tiny filled eye pupils/glints in douga_mask & raw_ink cleanly
    if line_thickness_boost > 0:
        se_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        douga_mask = cv2.dilate(douga_mask, se_dil, iterations=int(line_thickness_boost))

    return LineartResult(
        raw_ink_mask=raw_ink,
        douga_mask=douga_mask,
        strokes=strokes,
    )
