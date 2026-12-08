"""
Stage 4: Shadow & Highlight Trace Line Extraction (影トレス線抽出).

Extracts Japanese anime cel-production standard trace lines with ZERO anti-aliasing:
  - Pure Black (#000000): Main ink contour lineart (黒本線 / 主線)
  - Pure Blue  (#0000FF): 1-Shadow boundary trace line (1影トレス線)
  - Deep Cyan  (#0088FF) or Pure Blue (#0000FF): 2-Shadow boundary trace line (2影トレス線)
  - Pure Red   (#FF0000): Highlight boundary trace line (ハイライトトレス線)

Compatible with RETAS STUDIO / PaintMan / Clip Studio Paint binarized animation workflows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np

from .color_classifier import PaletteColorEntry


@dataclass
class TraceLinesResult:
    shadow1_mask: np.ndarray       # [H, W] uint8 (0 or 255) - Blue 1-shadow boundary
    shadow2_mask: np.ndarray       # [H, W] uint8 (0 or 255) - 2-shadow boundary
    highlight_mask: np.ndarray     # [H, W] uint8 (0 or 255) - Red highlight boundary
    main_line_mask: np.ndarray     # [H, W] uint8 (0 or 255) - Black main ink line
    retas_binarized_rgb: np.ndarray  # [H, W, 3] uint8 strict pure-color RETAS/PaintMan image
    trace_preview_rgb: np.ndarray    # [H, W, 3] uint8 crisp preview (with optional 2-shadow color distinction)


def _clean_trace_mask(mask_bool: np.ndarray, min_len_px: int = 6, thickness: int = 1) -> np.ndarray:
    """Remove tiny noisy trace dots and apply crisp binary line thickness."""
    u8 = mask_bool.astype(np.uint8) * 255
    if min_len_px > 1:
        n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        cleaned = np.zeros_like(u8)
        for i in range(1, n_cc):
            if stats[i, cv2.CC_STAT_AREA] >= min_len_px:
                cleaned[cc_labels == i] = 255
        u8 = cleaned

    if thickness >= 2:
        k = int(min(4, thickness))
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        u8 = cv2.dilate(u8, se, iterations=1)
    return u8


def extract_trace_lines(
    label_map: np.ndarray,
    ink_mask: np.ndarray,
    palette_entries: List[PaletteColorEntry],
    trace_thickness: int = 2,
    min_trace_length: int = 6,
    distinguish_shadow2_color: bool = True,
) -> TraceLinesResult:
    """
    Extract crisp shadow & highlight trace lines along boundaries between cel
    color regions that are NOT already covered by black main lineart.
    """
    h, w = label_map.shape
    max_id = max((e.id for e in palette_entries), default=0) + 1

    # Lookup tables indexed by label_map ID
    role_lut: Dict[int, str] = {e.id: e.role for e in palette_entries}
    family_lut = np.zeros(max_id, dtype=np.int32)
    role_code_lut = np.zeros(max_id, dtype=np.int32)
    # Role integer codes: 0=background, 1=base, 2=shadow1, 3=shadow2, 4=highlight
    code_map = {"background": 0, "base": 1, "shadow1": 2, "shadow2": 3, "highlight": 4}
    for e in palette_entries:
        family_lut[e.id] = e.family_id
        role_code_lut[e.id] = code_map.get(e.role, 1)

    fam_map = family_lut[label_map]
    role_map = role_code_lut[label_map]

    # Exclude pixels right on top of main black ink (so shadow trace lines connect
    # cleanly up to the black line without creating double borders beside it).
    se_ink = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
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
        # Ignore background borders (those should be main black lineart)
        not_bg = (rol_a != 0) & (rol_b != 0)
        # Same material family OR either side is a highlight (highlights can sit on shadow or base)
        same_fam = (fam_a == fam_b) & (fam_a > 0)
        valid = diff & not_bg & same_fam

        # Highlight boundary: one side is highlight (4) and the other is not
        is_hl = valid & ((rol_a == 4) | (rol_b == 4))
        # 2-Shadow boundary: one side is shadow2 (3) and neither is highlight
        is_sh2 = valid & (~is_hl) & ((rol_a == 3) | (rol_b == 3))
        # 1-Shadow boundary: one side is shadow1 (2) and other is base (1) (or different shadow1)
        is_sh1 = valid & (~is_hl) & (~is_sh2) & ((rol_a == 2) | (rol_b == 2))

        hl_boundary[y_slice_a, x_slice_a] |= is_hl
        sh2_boundary[y_slice_a, x_slice_a] |= is_sh2
        sh1_boundary[y_slice_a, x_slice_a] |= is_sh1

    # Horizontal 4-connected boundaries
    _accumulate_pairs(
        label_map[:, :-1], label_map[:, 1:],
        fam_map[:, :-1], fam_map[:, 1:],
        role_map[:, :-1], role_map[:, 1:],
        slice(None), slice(0, w - 1),
    )
    # Vertical 4-connected boundaries
    _accumulate_pairs(
        label_map[:-1, :], label_map[1:, :],
        fam_map[:-1, :], fam_map[1:, :],
        role_map[:-1, :], role_map[1:, :],
        slice(0, h - 1), slice(None),
    )

    # Mask out main ink zones so trace lines never collide with black lineart
    hl_boundary &= ~ink_excl
    sh2_boundary &= ~ink_excl
    sh1_boundary &= ~ink_excl

    # Priority: highlight > shadow2 > shadow1
    sh2_boundary &= ~hl_boundary
    sh1_boundary &= ~(hl_boundary | sh2_boundary)

    hl_mask = _clean_trace_mask(hl_boundary, min_len_px=min_trace_length, thickness=trace_thickness)
    sh2_mask = _clean_trace_mask(sh2_boundary, min_len_px=min_trace_length, thickness=trace_thickness)
    sh1_mask = _clean_trace_mask(sh1_boundary, min_len_px=min_trace_length, thickness=trace_thickness)

    # Re-mask against raw ink_mask so black main lines always win cleanly on top
    ink_bool = ink_mask > 0
    hl_mask[ink_bool] = 0
    sh2_mask[ink_bool] = 0
    sh1_mask[ink_bool] = 0

    # --- Build strict RETAS/PaintMan binarized image (pure #FFFFFF, #0000FF, #FF0000, #000000) ---
    retas_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    retas_rgb[sh1_mask > 0] = np.array([0, 0, 255], dtype=np.uint8)       # Pure Blue
    retas_rgb[sh2_mask > 0] = np.array([0, 0, 255], dtype=np.uint8)       # Pure Blue (RETAS standard)
    retas_rgb[hl_mask > 0] = np.array([255, 0, 0], dtype=np.uint8)        # Pure Red
    retas_rgb[ink_bool] = np.array([0, 0, 0], dtype=np.uint8)             # Pure Black

    # --- Build studio preview (optionally distinguishes 2-shadow in cyan-blue #00A0E9) ---
    preview_rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    preview_rgb[sh1_mask > 0] = np.array([0, 92, 255], dtype=np.uint8)    # Vibrant Blue (1影)
    if distinguish_shadow2_color:
        preview_rgb[sh2_mask > 0] = np.array([0, 174, 239], dtype=np.uint8)  # Cyan-Blue (2影)
    else:
        preview_rgb[sh2_mask > 0] = np.array([0, 92, 255], dtype=np.uint8)
    preview_rgb[hl_mask > 0] = np.array([255, 42, 42], dtype=np.uint8)    # Vibrant Red (HL)
    preview_rgb[ink_bool] = np.array([12, 12, 16], dtype=np.uint8)        # Deep Black (主線)

    return TraceLinesResult(
        shadow1_mask=sh1_mask,
        shadow2_mask=sh2_mask,
        highlight_mask=hl_mask,
        main_line_mask=ink_mask.copy(),
        retas_binarized_rgb=retas_rgb,
        trace_preview_rgb=preview_rgb,
    )
