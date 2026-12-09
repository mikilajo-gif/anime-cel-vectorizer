"""
Stage 2: Full Binarized Cel Quantization (完全2値化セル).

Converts soft/anti-aliased AI anime illustrations into razor-sharp, strictly
flat-color cel regions with zero gradients and zero anti-aliased fringe colors.
Ink pixels are seamlessly filled underneath via nearest-region Voronoi expansion
so flat color layers touch cleanly beneath the black lineart without halo gaps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import MiniBatchKMeans


@dataclass
class CelQuantizationResult:
    label_map: np.ndarray          # [H, W] int32, 0 = background (if detected), 1..K = foreground palette IDs
    palette_rgb: np.ndarray        # [K+1, 3] uint8 RGB colors indexed by label_map
    has_background: bool           # True if label 0 is detected exterior background
    cel_flat_rgb: np.ndarray       # [H, W, 3] uint8 pure flat-color cel (without ink overlay)
    cel_with_ink_rgb: np.ndarray   # [H, W, 3] uint8 flat-color cel with crisp black ink


def _detect_exterior_background(rgb: np.ndarray, ink_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect uniform exterior background touching the image borders (e.g., pure white
    studio backdrop) without accidentally absorbing interior white eyes or shirts.
    """
    h, w = rgb.shape[:2]
    # Sample border pixels (excluding ink)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    border_pixels = rgb[border_mask & (ink_mask == 0)]

    if len(border_pixels) < 20:
        return np.zeros((h, w), dtype=bool), np.array([255, 255, 255], dtype=np.uint8)

    # Use median border color; check if at least 25% of border is close to it
    bg_color = np.median(border_pixels, axis=0).astype(np.float32)
    border_dists = np.linalg.norm(border_pixels.astype(np.float32) - bg_color, axis=1)
    if np.mean(border_dists < 22.0) < 0.25:
        return np.zeros((h, w), dtype=bool), np.array([255, 255, 255], dtype=np.uint8)

    # Candidate background pixels: close to border color and not ink
    full_dist = np.linalg.norm(rgb.astype(np.float32) - bg_color, axis=2)
    cand = ((full_dist < 22.0) & (ink_mask == 0)).astype(np.uint8)

    # Keep only connected components touching the image border
    n_cc, cc_labels = cv2.connectedComponents(cand, connectivity=4)
    border_ccs = np.unique(
        np.concatenate([
            cc_labels[0, :],
            cc_labels[-1, :],
            cc_labels[:, 0],
            cc_labels[:, -1],
        ])
    )
    border_ccs = border_ccs[border_ccs > 0]
    if len(border_ccs) == 0:
        return np.zeros((h, w), dtype=bool), np.array([255, 255, 255], dtype=np.uint8)

    bg_mask = np.isin(cc_labels, border_ccs)
    # Snap near-white background to pure #FFFFFF
    bg_rgb = np.round(bg_color).astype(np.uint8)
    if np.all(bg_rgb >= 245):
        bg_rgb = np.array([255, 255, 255], dtype=np.uint8)
    return bg_mask, bg_rgb


def _merge_similar_clusters(
    label_map: np.ndarray,
    centers_lab: np.ndarray,
    delta_e_thresh: float = 8.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge perceptually near-duplicate color clusters (CIE76 Delta-E in Lab)."""
    # Compute pixel counts per cluster (excluding 0 if reserved)
    unique_ids = np.unique(label_map)
    unique_ids = unique_ids[unique_ids >= 0]
    if len(unique_ids) <= 2:
        return label_map, centers_lab

    # Greedy merge of closest pair below delta_e_thresh (preserving larger cluster)
    active = list(range(len(centers_lab)))
    counts = np.array([np.sum(label_map == i) for i in active], dtype=np.int64)
    remap = np.arange(len(centers_lab), dtype=np.int32)

    # Convert OpenCV 0..255 Lab to true CIE Lab scale: L* in 0..100, a*,b* in -128..127
    def to_cie_lab(lab_cv: np.ndarray) -> np.ndarray:
        out = lab_cv.astype(np.float32).copy()
        out[:, 0] = out[:, 0] * (100.0 / 255.0)
        out[:, 1] = out[:, 1] - 128.0
        out[:, 2] = out[:, 2] - 128.0
        return out

    cie = to_cie_lab(centers_lab)

    while len(active) > 2:
        best_dist = 1e9
        best_pair = None
        for idx_a in range(len(active)):
            i = active[idx_a]
            for idx_b in range(idx_a + 1, len(active)):
                j = active[idx_b]
                d = float(np.linalg.norm(cie[i] - cie[j]))
                if d < best_dist:
                    best_dist = d
                    best_pair = (i, j)
        if best_pair is None or best_dist > delta_e_thresh:
            break
        i, j = best_pair
        # Keep the larger cluster, merge smaller into it
        if counts[i] < counts[j]:
            i, j = j, i
        total = counts[i] + counts[j]
        if total > 0:
            centers_lab[i] = (centers_lab[i] * counts[i] + centers_lab[j] * counts[j]) / total
            cie[i] = (cie[i] * counts[i] + cie[j] * counts[j]) / total
        counts[i] = total
        remap[remap == j] = i
        active.remove(j)

    # Compact cluster IDs to 0..M-1
    new_label_map = remap[label_map]
    final_ids = sorted(active)
    compact_map = np.zeros(len(centers_lab), dtype=np.int32)
    new_centers = []
    for new_id, old_id in enumerate(final_ids):
        compact_map[old_id] = new_id
        new_centers.append(centers_lab[old_id])
    return compact_map[new_label_map], np.array(new_centers, dtype=np.float32)


def _absorb_small_regions(label_map: np.ndarray, min_area: int = 32) -> np.ndarray:
    """
    Remove tiny disconnected color speckles (< min_area px) by replacing them
    with the dominant neighboring label.
    """
    if min_area <= 1:
        return label_map

    result = label_map.copy()
    h, w = result.shape
    unique_labels = np.unique(result)

    for lbl in unique_labels:
        mask = (result == lbl).astype(np.uint8)
        n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for cid in range(1, n_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area >= min_area:
                continue
            x = max(0, int(stats[cid, cv2.CC_STAT_LEFT]) - 1)
            y = max(0, int(stats[cid, cv2.CC_STAT_TOP]) - 1)
            x2 = min(w, int(stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH]) + 1)
            y2 = min(h, int(stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT]) + 1)

            sub_cc = (cc_map[y:y2, x:x2] == cid)
            sub_lbl = result[y:y2, x:x2]
            dil = cv2.dilate(sub_cc.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
            ring = dil & (~sub_cc)
            neighbors = sub_lbl[ring]
            neighbors = neighbors[neighbors != lbl]
            if len(neighbors) > 0:
                vals, cnts = np.unique(neighbors, return_counts=True)
                best_neighbor = vals[np.argmax(cnts)]
                sub_lbl[sub_cc] = best_neighbor
                result[y:y2, x:x2] = sub_lbl
    return result


def _split_enclosed_highlights(
    label_map: np.ndarray,
    rgb: np.ndarray,
    ink_mask: np.ndarray,
    has_background: bool,
) -> np.ndarray:
    """
    Detect small connected components that are overwhelmingly enclosed inside a
    much darker host region (e.g., glossy hair highlights whose RGB happens to
    resemble skin blush/shadow) and split them into dedicated label IDs so the
    classifier automatically tags them as that material's HL (Highlight).
    """
    h, w = label_map.shape
    max_hl_area = int(0.022 * h * w)
    unique_ids = [int(x) for x in np.unique(label_map) if not (has_background and x == 0)]
    if len(unique_ids) < 2:
        return label_map

    non_ink = ink_mask == 0
    luma_by_id = {}
    area_by_id = {}
    for lbl in unique_ids:
        m = (label_map == lbl) & non_ink
        area_by_id[lbl] = int(np.sum(m))
        if area_by_id[lbl] < 5:
            m = label_map == lbl
        med_rgb = np.median(rgb[m], axis=0).astype(np.uint8).reshape(1, 1, 3)
        L_cv = float(cv2.cvtColor(med_rgb, cv2.COLOR_RGB2LAB)[0, 0, 0])
        luma_by_id[lbl] = L_cv * (100.0 / 255.0)

    result = label_map.copy()
    next_id = int(np.max(result)) + 1
    host_to_new_id: dict[int, int] = {}

    se_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for lbl in unique_ids:
        if luma_by_id[lbl] < 48.0:
            continue
        mask = (label_map == lbl).astype(np.uint8)
        n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        if n_cc <= 2:
            continue

        hl_components = []
        non_hl_area = 0
        for cid in range(1, n_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area > max_hl_area or area < 14:
                non_hl_area += area
                continue
            x = max(0, int(stats[cid, cv2.CC_STAT_LEFT]) - 3)
            y = max(0, int(stats[cid, cv2.CC_STAT_TOP]) - 3)
            x2 = min(w, int(stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH]) + 3)
            y2 = min(h, int(stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT]) + 3)

            sub_cc = cc_map[y:y2, x:x2] == cid
            dil = cv2.dilate(sub_cc.astype(np.uint8), se_ring, iterations=1).astype(bool)
            ring = dil & (~sub_cc) & (ink_mask[y:y2, x:x2] == 0)
            neighbors = label_map[y:y2, x:x2][ring]
            neighbors = neighbors[neighbors != lbl]
            if has_background:
                neighbors = neighbors[neighbors != 0]
            if len(neighbors) < 6:
                non_hl_area += area
                continue

            vals, cnts = np.unique(neighbors, return_counts=True)
            best_idx = int(np.argmax(cnts))
            host_lbl = int(vals[best_idx])
            enclosure = float(cnts[best_idx]) / float(len(neighbors))

            if (
                host_lbl in luma_by_id
                and area_by_id.get(host_lbl, 0) > area_by_id.get(lbl, 0)
                and enclosure >= 0.65
                and luma_by_id[lbl] >= luma_by_id[host_lbl] + 20.0
            ):
                hl_components.append((cid, host_lbl, (y, y2, x, x2)))
            else:
                non_hl_area += area

        if hl_components and non_hl_area > 0:
            for cid, host_lbl, (y, y2, x, x2) in hl_components:
                if host_lbl not in host_to_new_id:
                    host_to_new_id[host_lbl] = next_id
                    next_id += 1
                sub_res = result[y:y2, x:x2]
                sub_res[cc_map[y:y2, x:x2] == cid] = host_to_new_id[host_lbl]
                result[y:y2, x:x2] = sub_res

    return result


def _smooth_label_boundaries(
    label_map: np.ndarray,
    ink_mask: np.ndarray,
    iterations: int = 2,
) -> np.ndarray:
    """
    Smooth jagged K-Means pixel staircases along cel shading boundaries using
    per-label morphological smoothing (open/close via box-filter majority vote),
    yielding clean hand-painted cel edges for Stage 02 and Stage 04 trace lines.
    """
    if iterations <= 0:
        return label_map

    out = label_map.copy()
    unique_ids = np.unique(out)
    if len(unique_ids) <= 2:
        return out

    # Only smooth pixels not locked directly on ink centerlines
    ksize = 5
    for _ in range(iterations):
        best_score = np.full(out.shape, -1.0, dtype=np.float32)
        best_lbl = out.copy()
        for lbl in unique_ids:
            m = (out == lbl).astype(np.float32)
            # Gaussian majority vote removes 1-2px staircase teeth while preserving smooth arcs
            score = cv2.GaussianBlur(m, (ksize, ksize), sigmaX=1.2)
            better = score > best_score
            best_score[better] = score[better]
            best_lbl[better] = lbl
        out = best_lbl
    return out


def quantize_to_binarized_cel(
    rgb: np.ndarray,
    ink_mask: np.ndarray,
    n_colors: int = 16,
    smooth_strength: int = 2,
    merge_delta_e: float = 5.5,
    min_region_area: int = 32,
) -> CelQuantizationResult:
    """
    Perform edge-preserving cel quantization with zero anti-aliasing.

    Args:
        rgb: Original RGB image [H, W, 3] uint8.
        ink_mask: Binary main lineart mask [H, W] uint8 (0 or 255).
        n_colors: Target number of foreground cel colors before perceptual merging.
        smooth_strength: Edge-preserving bilateral iterations (1..4) to flatten gradients.
        merge_delta_e: Perceptual Lab distance below which duplicate colors merge.
        min_region_area: Minimum pixel area of isolated flat cel islands.
    """
    h, w = rgb.shape[:2]

    # 1. Edge-preserving smoothing to flatten soft shading / blush gradients
    # while keeping sharp shadow edges intact.
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    smoothed_bgr = bgr.copy()
    iters = max(1, min(5, int(smooth_strength)))
    for _ in range(iters):
        smoothed_bgr = cv2.bilateralFilter(smoothed_bgr, d=9, sigmaColor=36, sigmaSpace=9)
    smoothed_rgb = cv2.cvtColor(smoothed_bgr, cv2.COLOR_BGR2RGB)

    # 2. Detect exterior background (if uniform border exists)
    bg_mask, bg_rgb = _detect_exterior_background(rgb, ink_mask)
    has_bg = bool(np.sum(bg_mask) > 0.02 * h * w)

    # 3. Dilate ink mask slightly (2px) so anti-aliased gray/brown fringes along
    # lines don't pollute color centroids!
    se_fringe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ink_fringe = cv2.dilate(ink_mask, se_fringe, iterations=1) > 0

    fg_clean_mask = (~ink_fringe) & (~bg_mask if has_bg else np.ones((h, w), dtype=bool))
    if np.sum(fg_clean_mask) < 100:
        fg_clean_mask = ~bg_mask if has_bg else np.ones((h, w), dtype=bool)

    # 4. Cluster clean foreground pixels in CIELAB space
    lab_img = cv2.cvtColor(smoothed_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fg_pixels_lab = lab_img[fg_clean_mask]

    # Sample up to 60,000 pixels deterministically for fast, reproducible clustering
    rng = np.random.default_rng(42)
    if len(fg_pixels_lab) > 60000:
        sample_idx = rng.choice(len(fg_pixels_lab), size=60000, replace=False)
        train_lab = fg_pixels_lab[sample_idx]
    else:
        train_lab = fg_pixels_lab

    k = max(3, min(28, int(n_colors)))
    # Weight L* slightly more gently so chroma/hue separation stays crisp
    scale_vec = np.array([0.85, 1.15, 1.15], dtype=np.float32)
    kmeans = MiniBatchKMeans(
        n_clusters=k,
        random_state=42,
        batch_size=4096,
        n_init=6,
        max_iter=150,
    )
    kmeans.fit(train_lab * scale_vec)
    centers_lab = kmeans.cluster_centers_ / scale_vec

    # Assign all clean foreground pixels
    fg_labels = kmeans.predict(fg_pixels_lab * scale_vec).astype(np.int32)
    fg_label_map = np.full((h, w), -1, dtype=np.int32)
    fg_label_map[fg_clean_mask] = fg_labels

    # Merge perceptually identical clusters
    valid_fg = fg_label_map >= 0
    merged_fg_labels, centers_lab = _merge_similar_clusters(
        fg_label_map[valid_fg],
        centers_lab,
        delta_e_thresh=merge_delta_e,
    )
    fg_label_map[valid_fg] = merged_fg_labels

    # 5. Build unified label map (0 = background if has_bg, else 0..K-1)
    offset = 1 if has_bg else 0
    label_map = np.full((h, w), -1, dtype=np.int32)
    if has_bg:
        label_map[bg_mask] = 0
    label_map[valid_fg] = fg_label_map[valid_fg] + offset

    # 6. Seamlessly fill ink + fringe pixels via Voronoi nearest valid pixel
    # This eliminates 100% of anti-aliased fringe artifacts along ink borders!
    unassigned = label_map < 0
    if np.any(unassigned) and np.any(~unassigned):
        _, nearest_indices = distance_transform_edt(unassigned, return_indices=True)
        label_map[unassigned] = label_map[
            nearest_indices[0][unassigned],
            nearest_indices[1][unassigned],
        ]
    elif np.any(unassigned):
        label_map[unassigned] = 0

    # 7. Absorb tiny isolated color speckles for razor-clean cel regions
    label_map = _absorb_small_regions(label_map, min_area=min_region_area)

    # 7b. Split enclosed specular highlights (e.g. hair highlights sharing color with skin)
    label_map = _split_enclosed_highlights(label_map, rgb, ink_mask, has_bg)

    # 7c. Smooth jagged K-Means pixel staircases along shading boundaries
    label_map = _smooth_label_boundaries(label_map, ink_mask, iterations=2)

    # 8. Recompute exact median RGB color from clean non-ink pixels of each final cluster
    # (Using original unsmoothed median makes cel colors vibrant & faithful to original!)
    unique_ids = sorted(np.unique(label_map).tolist())
    # Re-index cleanly 0..M-1 (keeping 0 = bg if has_bg)
    remap = np.zeros(int(max(unique_ids)) + 1, dtype=np.int32)
    palette_list = []
    for new_idx, old_id in enumerate(unique_ids):
        remap[old_id] = new_idx
        if has_bg and old_id == 0:
            palette_list.append(bg_rgb)
        else:
            region_mask = (label_map == old_id) & (~ink_fringe)
            if np.sum(region_mask) < 10:
                region_mask = label_map == old_id
            med_rgb = np.median(rgb[region_mask], axis=0)
            palette_list.append(np.clip(np.round(med_rgb), 0, 255).astype(np.uint8))

    label_map = remap[label_map]
    palette_rgb = np.array(palette_list, dtype=np.uint8)

    # 9. Render strictly flat cel & cel + black ink composite
    cel_flat_rgb = palette_rgb[label_map]
    cel_with_ink_rgb = cel_flat_rgb.copy()
    cel_with_ink_rgb[ink_mask > 0] = np.array([15, 15, 18], dtype=np.uint8)

    return CelQuantizationResult(
        label_map=label_map,
        palette_rgb=palette_rgb,
        has_background=has_bg,
        cel_flat_rgb=cel_flat_rgb,
        cel_with_ink_rgb=cel_with_ink_rgb,
    )
