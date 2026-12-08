"""
Stage 3: Pure Black Main Lineart Extraction (純ベクター黒本線).

Uses multi-scale morphological Black-Hat filtering combined with low-chroma dark
core detection and hysteresis thresholding so dark ink lines inside deep shadows
are preserved while solid dark shadow fills and cel step-edges are NOT falsely
captured as ink.
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_main_lineart(
    rgb: np.ndarray,
    sensitivity: float = 0.55,
    min_component_area: int = 8,
    line_thickness_boost: int = 0,
) -> np.ndarray:
    """
    Extract a crisp, strictly binary (0 or 255) main ink lineart mask.

    Args:
        rgb: Input image [H, W, 3] uint8 RGB.
        sensitivity: 0.0 (strict/thin) to 1.0 (sensitive/captures finer lines).
        min_component_area: Connected components smaller than this (px) are removed.
        line_thickness_boost: Optional morphological dilation iterations (0..2).

    Returns:
        Binary uint8 mask [H, W] where 255 = black ink line, 0 = non-ink.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]  # 0..255 in OpenCV 8-bit Lab
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma = np.sqrt(a * a + b * b)

    # Scale kernel sizes proportionally to image resolution (calibrated for ~1024px)
    scale = max(0.6, min(2.2, max(h, w) / 1024.0))
    k_small = max(5, int(round(5 * scale)) | 1)
    k_large = max(7, int(round(9 * scale)) | 1)

    se_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
    se_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_large, k_large))

    # Morphological Black-Hat finds dark valleys (ink strokes) while ignoring
    # flat dark regions AND clean cel-shading step edges!
    bh_small = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se_small).astype(np.float32)
    bh_large = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se_large).astype(np.float32)
    bh = np.maximum(bh_small, 0.72 * bh_large)

    # Suppress black-hat on mid/bright colored pixels (prevents brown hair between
    # bright specular highlights from triggering as black ink!)
    darkness_weight = np.clip((135.0 - gray.astype(np.float32)) / 85.0, 0.0, 1.0)
    # Favor lower-chroma pixels (true ink is dark neutral/charcoal, whereas
    # dark brown hair or deep teal shadow retains noticeable chroma)
    chroma_weight = np.clip(1.0 - np.maximum(0.0, chroma - 14.0) / 38.0, 0.25, 1.0)
    ink_score = bh * darkness_weight * chroma_weight

    # Adaptive thresholds controlled by sensitivity (0..1)
    sens = float(np.clip(sensitivity, 0.0, 1.0))
    high_thresh = 40.0 - 18.0 * sens   # ~30.1 at 0.55
    low_thresh = 19.0 - 9.0 * sens     # ~14.0 at 0.55

    # Strong dark-neutral core ONLY for truly near-black low-chroma ink
    # (pupils, eyelashes, thick black outlines — NOT dark brown hair 2-shadow!)
    max_rgb = np.max(rgb, axis=2)
    dark_core_max = 36.0 + 16.0 * sens  # ~44.8 at 0.55
    strong_dark = (max_rgb < dark_core_max) & (chroma < 12.0)

    # Hysteresis: strong seed + weak connected strokes
    strong_mask = (ink_score >= high_thresh) | strong_dark
    weak_mask = (ink_score >= low_thresh) | ((max_rgb < dark_core_max + 18.0) & (chroma < 14.0))

    # Keep only weak pixels connected to strong seeds
    num_labels, labels = cv2.connectedComponents(weak_mask.astype(np.uint8), connectivity=8)
    strong_label_ids = np.unique(labels[strong_mask])
    strong_label_ids = strong_label_ids[strong_label_ids > 0]
    ink_mask = np.isin(labels, strong_label_ids).astype(np.uint8) * 255

    # Close microscopic 1px gaps along thin ink lines
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, se_close, iterations=1)

    # Remove tiny isolated dust specks
    if min_component_area > 1:
        n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
        cleaned = np.zeros_like(ink_mask)
        for i in range(1, n_cc):
            if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
                cleaned[cc_labels == i] = 255
        ink_mask = cleaned

    if line_thickness_boost > 0:
        se_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink_mask = cv2.dilate(ink_mask, se_dil, iterations=int(line_thickness_boost))

    return ink_mask
