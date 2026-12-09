"""
Stage 4 (v2): Smooth Centerline Shadow & Highlight Trace Line Extraction (阴影指定线提取).

Extracts Japanese anime cel-production standard trace lines as clean, continuous
cubic Bézier centerline strokes:
  - Pure Black (#000000): Main ink contour lineart (黑色主线)
  - Pure Blue  (#005CFF / #0000FF): 1-Shadow boundary trace line (1影指定线)
  - Cyan-Blue  (#00AEEF / #0000FF): 2-Shadow boundary trace line (2影指定线)
  - Pure Red   (#FF2A2A / #FF0000): Highlight boundary trace line (高光指定线)

Outputs both anti-aliased Douga preview AND strict zero-AA 4-color RETAS/PaintMan PNG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np

from .centerline import (
    StrokeCurve,
    mask_to_centerline_strokes,
    render_strokes_to_mask,
    render_strokes_to_rgb,
)
from .color_classifier import PaletteColorEntry


@dataclass
class TraceLinesResult:
    shadow1_mask: np.ndarray        # [H, W] uint8 (0 or 255) - Blue 1-shadow boundary
    shadow2_mask: np.ndarray        # [H, W] uint8 (0 or 255) - Cyan-blue 2-shadow boundary
    highlight_mask: np.ndarray      # [H, W] uint8 (0 or 255) - Red highlight boundary
    main_line_mask: np.ndarray      # [H, W] uint8 (0 or 255) - Black main ink line
    shadow1_strokes: List[StrokeCurve]
    shadow2_strokes: List[StrokeCurve]
    highlight_strokes: List[StrokeCurve]
    main_line_strokes: List[StrokeCurve]
    retas_binarized_rgb: np.ndarray  # [H, W, 3] uint8 strict 4-color zero-AA RETAS/PaintMan image
    trace_preview_rgb: np.ndarray    # [H, W, 3] uint8 silky-smooth Douga preview


def extract_trace_lines(
    label_map: np.ndarray,
    ink_mask: np.ndarray,
    palette_entries: List[PaletteColorEntry],
    main_line_strokes: List[StrokeCurve],
    trace_thickness: int = 2,
    min_trace_length: int = 8,
    distinguish_shadow2_color: bool = True,
) -> TraceLinesResult:
    """
    Extract smooth centerline shadow & highlight trace lines along boundaries
    between cel color regions that are NOT already covered by black main lineart.
    """
    h, w = label_map.shape
    max_id = max((e.id for e in palette_entries), default=0) + 1

    family_lut = np.zeros(max_id, dtype=np.int32)
    role_code_lut = np.zeros(max_id, dtype=np.int32)
    code_map = {"background": 0, "base": 1, "shadow1": 2, "shadow2": 3, "highlight": 4}
    for e in palette_entries:
        family_lut[e.id] = e.family_id
        role_code_lut[e.id] = code_map.get(e.role, 1)

    fam_map = family_lut[label_map]
    role_map = role_code_lut[label_map]

    # Exclude a clean 3px buffer around black main ink so trace lines meet black
    # lines cleanly without creating parallel double-edge ghosts!
    se_ink = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ink_excl = cv2.dilate(ink_mask, se_ink, iterations=1) > 0

    hl_boundary = np.zeros((h, w), dtype=bool)
    sh1_boundary = np.zeros((h, w), dtype=bool)
    sh2_boundary = np.zeros((h, w), dtype=bool)

    def _accumulate_pairs(
        lbl_a: np.ndarray,
        lbl_b: np.ndarray,
        fam_a: np.ndarray,
        fam_b: np.ndarray,
        rol_a: np.ndarray,
        rol_b: np.ndarray,
        y_slice_a: slice,
        x_slice_a: slice,
    ) -> None:
        diff = lbl_a != lbl_b
        not_bg = (rol_a != 0) & (rol_b != 0)
        same_fam = (fam_a == fam_b) & (fam_a > 0)
        valid = diff & not_bg & same_fam

        is_hl = valid & ((rol_a == 4) | (rol_b == 4))
        is_sh2 = valid & (~is_hl) & ((rol_a == 3) | (rol_b == 3))
        is_sh1 = valid & (~is_hl) & (~is_sh2) & ((rol_a == 2) | (rol_b == 2))

        hl_boundary[y_slice_a, x_slice_a] |= is_hl
        sh2_boundary[y_slice_a, x_slice_a] |= is_sh2
        sh1_boundary[y_slice_a, x_slice_a] |= is_sh1

    _accumulate_pairs(
        label_map[:, :-1], label_map[:, 1:],
        fam_map[:, :-1], fam_map[:, 1:],
        role_map[:, :-1], role_map[:, 1:],
        slice(None), slice(0, w - 1),
    )
    _accumulate_pairs(
        label_map[:-1, :], label_map[1:, :],
        fam_map[:-1, :], fam_map[1:, :],
        role_map[:-1, :], role_map[1:, :],
        slice(0, h - 1), slice(None),
    )

    # Mask out main ink zones & enforce priority: highlight > shadow2 > shadow1
    hl_boundary &= ~ink_excl
    sh2_boundary &= ~(ink_excl | hl_boundary)
    sh1_boundary &= ~(ink_excl | hl_boundary | sh2_boundary)

    # Convert each trace boundary into smooth cubic Bézier centerline strokes!
    trace_w = float(max(1.0, min(3.5, trace_thickness * 0.72)))
    min_len = float(max(7.0, min_trace_length))

    hl_strokes = mask_to_centerline_strokes(
        hl_boundary.astype(np.uint8) * 255,
        min_path_length=max(6.5, min_len * 0.8),
        spur_len=4,
        smooth_passes=3,
        simplify_eps=1.25,
        fixed_stroke_w=trace_w,
    )
    sh1_strokes = mask_to_centerline_strokes(
        sh1_boundary.astype(np.uint8) * 255,
        min_path_length=min_len,
        spur_len=4,
        smooth_passes=3,
        simplify_eps=1.25,
        fixed_stroke_w=trace_w,
    )
    sh2_strokes = mask_to_centerline_strokes(
        sh2_boundary.astype(np.uint8) * 255,
        min_path_length=min_len,
        spur_len=4,
        smooth_passes=3,
        simplify_eps=1.25,
        fixed_stroke_w=trace_w,
    )

    # Render clean binary masks from the smooth strokes (used for PSD layers & RETAS)
    bin_thick = max(1, int(trace_thickness))
    hl_mask = render_strokes_to_mask(hl_strokes, h, w, thickness_override=bin_thick)
    sh2_mask = render_strokes_to_mask(sh2_strokes, h, w, thickness_override=bin_thick)
    sh1_mask = render_strokes_to_mask(sh1_strokes, h, w, thickness_override=bin_thick)

    ink_bool = ink_mask > 0
    hl_mask[ink_bool] = 0
    sh2_mask[ink_bool] = 0
    sh1_mask[ink_bool] = 0

    # --- Strict 4-color zero-AA RETAS/PaintMan image ---
    retas_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    retas_rgb[sh1_mask > 0] = np.array([0, 0, 255], dtype=np.uint8)
    retas_rgb[sh2_mask > 0] = np.array([0, 0, 255], dtype=np.uint8)
    retas_rgb[hl_mask > 0] = np.array([255, 0, 0], dtype=np.uint8)
    retas_rgb[ink_bool] = np.array([0, 0, 0], dtype=np.uint8)

    # --- Silky-smooth 2x supersampled Douga preview ---
    preview_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    preview_rgb = render_strokes_to_rgb(sh1_strokes, preview_rgb, (0, 92, 255), antialiased=True)
    sh2_col = (0, 174, 239) if distinguish_shadow2_color else (0, 92, 255)
    preview_rgb = render_strokes_to_rgb(sh2_strokes, preview_rgb, sh2_col, antialiased=True)
    preview_rgb = render_strokes_to_rgb(hl_strokes, preview_rgb, (255, 42, 42), antialiased=True)
    preview_rgb = render_strokes_to_rgb(main_line_strokes, preview_rgb, (14, 14, 18), antialiased=True)

    return TraceLinesResult(
        shadow1_mask=sh1_mask,
        shadow2_mask=sh2_mask,
        highlight_mask=hl_mask,
        main_line_mask=ink_mask.copy(),
        shadow1_strokes=sh1_strokes,
        shadow2_strokes=sh2_strokes,
        highlight_strokes=hl_strokes,
        main_line_strokes=main_line_strokes,
        retas_binarized_rgb=retas_rgb,
        trace_preview_rgb=preview_rgb,
    )
