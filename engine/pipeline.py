"""
End-to-End 5-Stage Anime Cel Vectorization & Shadow Trace Extraction Pipeline.

Stages:
  01 オリジナル原画     (Original RGB Keyframe)
  02 完全2値化セル      (Anti-alias-free Binarized Cel Flat Colors)
  03 純ベクター黒本線   (Pure Vector Black Main Lineart)
  04 影トレス線抽出     (Black Main + Blue Shadow + Red Highlight Trace Lines)
  05 レイヤー分け合成   (Semantic Multi-Layer Composite + Role Color Map + PSD/SVG)
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .cel_quantizer import CelQuantizationResult, quantize_to_binarized_cel
from .centerline import render_strokes_to_rgb
from .color_classifier import PaletteColorEntry, classify_palette
from .lineart import LineartResult, extract_main_lineart_v2
from .psd_writer import write_layered_psd
from .trace_lines import TraceLinesResult, extract_trace_lines
from .vectorizer import build_all_svgs


@dataclass
class PipelineConfig:
    max_dimension: int = 1280
    n_colors: int = 16
    smooth_strength: int = 2
    merge_delta_e: float = 5.5
    min_region_area: int = 32
    line_sensitivity: float = 0.55
    line_min_area: int = 8
    line_thickness_boost: int = 0
    trace_thickness: int = 2
    trace_min_length: int = 6
    distinguish_shadow2_color: bool = True
    role_overrides: Dict[int, str] = field(default_factory=dict)
    family_overrides: Dict[int, int] = field(default_factory=dict)


@dataclass
class PipelineResult:
    width: int
    height: int
    elapsed_ms: float
    palette: List[PaletteColorEntry]
    vector_stats: Dict[str, int]

    # Core intermediate data (for fast re-classification & exports)
    original_rgb: np.ndarray
    label_map: np.ndarray
    quant_result: CelQuantizationResult
    trace_result: TraceLinesResult

    # Stage raster images (RGB uint8)
    stage01_original_rgb: np.ndarray
    stage02_cel_rgb: np.ndarray
    stage03_lineart_rgb: np.ndarray
    stage04_trace_rgb: np.ndarray
    stage04_retas_rgb: np.ndarray
    stage05_role_map_rgb: np.ndarray     # Anime role-colored overlay (Yellow HL / Sky 1影 / DeepBlue 2影)
    stage05_composite_rgb: np.ndarray    # Full cel + trace + black lineart

    # Individual transparent RGBA layers (for interactive toggling & PSD export)
    layers_rgba: Dict[str, np.ndarray]

    # Pure Vector SVGs
    stage03_lineart_svg: str
    stage04_trace_svg: str
    stage05_layered_svg: str


def _resize_if_needed(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if max_dim > 0 and longest > max_dim:
        scale = max_dim / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb


def _build_layers_and_stage05(
    quant: CelQuantizationResult,
    palette: List[PaletteColorEntry],
    trace: TraceLinesResult,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Build per-role RGBA transparent layers plus Stage 05 visualizations:
      - stage05_role_map_rgb: Anime production inspection map where
        Base = soft original cel, 1影 = light sky blue, 2影 = deep indigo-blue,
        HL = vivid golden yellow, overlaid with crisp black lineart.
      - stage05_composite_rgb: Flat cel + subtle trace guide + black lineart.
    """
    h, w = quant.label_map.shape
    label_map = quant.label_map
    palette_rgb = quant.palette_rgb
    ink_bool = trace.main_line_mask > 0

    role_ids: Dict[str, List[int]] = {
        "background": [],
        "base": [],
        "shadow1": [],
        "shadow2": [],
        "highlight": [],
    }
    for e in palette:
        role_ids.setdefault(e.role, []).append(e.id)

    def _make_color_layer(ids: List[int]) -> np.ndarray:
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        if not ids:
            return rgba
        mask = np.isin(label_map, ids)
        rgba[mask, :3] = palette_rgb[label_map[mask]]
        rgba[mask, 3] = 255
        return rgba

    def _make_mask_layer(mask_u8: np.ndarray, color_rgb: Tuple[int, int, int]) -> np.ndarray:
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        m = mask_u8 > 0
        rgba[m, 0] = color_rgb[0]
        rgba[m, 1] = color_rgb[1]
        rgba[m, 2] = color_rgb[2]
        rgba[m, 3] = 255
        return rgba

    bg_layer = _make_color_layer(role_ids["background"])
    if not role_ids["background"]:
        bg_layer[:, :, :3] = 255
        bg_layer[:, :, 3] = 255

    layers_rgba = {
        "background": bg_layer,
        "base": _make_color_layer(role_ids["base"]),
        "shadow1": _make_color_layer(role_ids["shadow1"]),
        "shadow2": _make_color_layer(role_ids["shadow2"]),
        "highlight": _make_color_layer(role_ids["highlight"]),
        "trace_shadow1": _make_mask_layer(trace.shadow1_mask, (0, 92, 255)),
        "trace_shadow2": _make_mask_layer(trace.shadow2_mask, (0, 174, 239)),
        "trace_highlight": _make_mask_layer(trace.highlight_mask, (255, 42, 42)),
        "lineart": _make_mask_layer(trace.main_line_mask, (0, 0, 0)),
    }

    # --- Stage 05 Role Inspection Map (matches @sekimiya's layered cel inspection look) ---
    role_map_rgb = quant.cel_flat_rgb.copy()
    # Slightly desaturate base so shadow/highlight overlays pop clearly
    base_mask = np.isin(label_map, role_ids["base"])
    if np.any(base_mask):
        base_f = role_map_rgb[base_mask].astype(np.float32)
        gray_b = np.mean(base_f, axis=1, keepdims=True)
        role_map_rgb[base_mask] = np.clip(base_f * 0.72 + gray_b * 0.28, 0, 255).astype(np.uint8)

    sh1_mask = np.isin(label_map, role_ids["shadow1"])
    sh2_mask = np.isin(label_map, role_ids["shadow2"])
    hl_mask = np.isin(label_map, role_ids["highlight"])

    # Vivid anime cel layer diagnostic colors (blended 78% with flat cel for clarity)
    if np.any(sh1_mask):
        role_map_rgb[sh1_mask] = (
            role_map_rgb[sh1_mask].astype(np.float32) * 0.22
            + np.array([56, 189, 248], dtype=np.float32) * 0.78
        ).astype(np.uint8)
    if np.any(sh2_mask):
        role_map_rgb[sh2_mask] = (
            role_map_rgb[sh2_mask].astype(np.float32) * 0.22
            + np.array([37, 99, 235], dtype=np.float32) * 0.78
        ).astype(np.uint8)
    if np.any(hl_mask):
        role_map_rgb[hl_mask] = (
            role_map_rgb[hl_mask].astype(np.float32) * 0.15
            + np.array([250, 204, 21], dtype=np.float32) * 0.85
        ).astype(np.uint8)

    # Trace guides + crisp Douga centerline black main lineart on top
    role_map_rgb = render_strokes_to_rgb(trace.shadow1_strokes, role_map_rgb, (0, 92, 255), antialiased=True)
    role_map_rgb = render_strokes_to_rgb(trace.shadow2_strokes, role_map_rgb, (29, 78, 216), antialiased=True)
    role_map_rgb = render_strokes_to_rgb(trace.highlight_strokes, role_map_rgb, (239, 68, 68), antialiased=True)
    role_map_rgb = render_strokes_to_rgb(trace.main_line_strokes, role_map_rgb, (14, 14, 18), antialiased=True)

    # --- Stage 05 Clean Cel + Trace Composite ---
    comp_rgb = quant.cel_flat_rgb.copy()
    comp_rgb = render_strokes_to_rgb(trace.shadow1_strokes, comp_rgb, (0, 92, 255), antialiased=True)
    comp_rgb = render_strokes_to_rgb(trace.shadow2_strokes, comp_rgb, (0, 174, 239), antialiased=True)
    comp_rgb = render_strokes_to_rgb(trace.highlight_strokes, comp_rgb, (255, 42, 42), antialiased=True)
    comp_rgb = render_strokes_to_rgb(trace.main_line_strokes, comp_rgb, (14, 14, 18), antialiased=True)

    return layers_rgba, role_map_rgb, comp_rgb


def process_anime_image(
    rgb: np.ndarray,
    config: Optional[PipelineConfig] = None,
) -> PipelineResult:
    """Run the complete 5-stage v2 pipeline on an RGB uint8 numpy image."""
    t0 = time.perf_counter()
    cfg = config or PipelineConfig()

    work_rgb = _resize_if_needed(rgb, cfg.max_dimension)
    h, w = work_rgb.shape[:2]

    # Stage 3 core (v2): Complete Douga centerline strokes + clean ink mask
    line_res: LineartResult = extract_main_lineart_v2(
        work_rgb,
        sensitivity=cfg.line_sensitivity,
        min_component_area=cfg.line_min_area,
        line_thickness_boost=cfg.line_thickness_boost,
    )

    # Stage 2 core: Full binarized anti-alias-free cel quantization
    quant = quantize_to_binarized_cel(
        work_rgb,
        ink_mask=line_res.raw_ink_mask,
        n_colors=cfg.n_colors,
        smooth_strength=cfg.smooth_strength,
        merge_delta_e=cfg.merge_delta_e,
        min_region_area=cfg.min_region_area,
    )

    # Auto Color-Spec Palette Classification (Base / 1影 / 2影 / HL)
    palette = classify_palette(
        label_map=quant.label_map,
        palette_rgb=quant.palette_rgb,
        ink_mask=line_res.douga_mask,
        has_background=quant.has_background,
        role_overrides=cfg.role_overrides or None,
        family_overrides=cfg.family_overrides or None,
    )

    # Stage 4 core (v2): Smooth centerline shadow & highlight trace strokes
    trace = extract_trace_lines(
        label_map=quant.label_map,
        ink_mask=line_res.douga_mask,
        palette_entries=palette,
        main_line_strokes=line_res.strokes,
        trace_thickness=cfg.trace_thickness,
        min_trace_length=cfg.trace_min_length,
        distinguish_shadow2_color=cfg.distinguish_shadow2_color,
    )

    # Stage 2 raster preview (smooth flat cel + clean Douga black strokes)
    stage02_rgb = render_strokes_to_rgb(
        line_res.strokes, quant.cel_flat_rgb.copy(), (14, 14, 18), antialiased=True
    )

    # Stage 3 raster preview (crisp Douga black centerline strokes on pure white)
    stage03_rgb = render_strokes_to_rgb(
        line_res.strokes, np.full((h, w, 3), 255, dtype=np.uint8), (14, 14, 18), antialiased=True
    )

    # Stage 5 layers & inspection maps
    layers_rgba, stage05_role_rgb, stage05_comp_rgb = _build_layers_and_stage05(
        quant, palette, trace
    )

    # Pure Vector SVG generation (Stage 3, Stage 4, Stage 5)
    vec_out = build_all_svgs(
        label_map=quant.label_map,
        palette_entries=palette,
        trace_result=trace,
        width=w,
        height=h,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return PipelineResult(
        width=w,
        height=h,
        elapsed_ms=elapsed_ms,
        palette=palette,
        vector_stats=vec_out["stats"],
        original_rgb=work_rgb,
        label_map=quant.label_map,
        quant_result=quant,
        trace_result=trace,
        stage01_original_rgb=work_rgb,
        stage02_cel_rgb=stage02_rgb,
        stage03_lineart_rgb=stage03_rgb,
        stage04_trace_rgb=trace.trace_preview_rgb,
        stage04_retas_rgb=trace.retas_binarized_rgb,
        stage05_role_map_rgb=stage05_role_rgb,
        stage05_composite_rgb=stage05_comp_rgb,
        layers_rgba=layers_rgba,
        stage03_lineart_svg=vec_out["stage03_lineart_svg"],
        stage04_trace_svg=vec_out["stage04_trace_svg"],
        stage05_layered_svg=vec_out["stage05_layered_svg"],
    )


def reclassify_result(
    prev: PipelineResult,
    role_overrides: Dict[int, str],
    trace_thickness: int = 2,
    trace_min_length: int = 8,
    distinguish_shadow2_color: bool = True,
) -> PipelineResult:
    """
    Fast re-run of palette classification, Stage 04 trace lines, Stage 05 layers,
    and vector SVGs without repeating expensive smoothing or K-Means clustering.
    """
    t0 = time.perf_counter()
    ink_mask = prev.trace_result.main_line_mask
    main_strokes = prev.trace_result.main_line_strokes
    quant = prev.quant_result

    palette = classify_palette(
        label_map=quant.label_map,
        palette_rgb=quant.palette_rgb,
        ink_mask=ink_mask,
        has_background=quant.has_background,
        role_overrides=role_overrides or None,
    )

    trace = extract_trace_lines(
        label_map=quant.label_map,
        ink_mask=ink_mask,
        palette_entries=palette,
        main_line_strokes=main_strokes,
        trace_thickness=trace_thickness,
        min_trace_length=trace_min_length,
        distinguish_shadow2_color=distinguish_shadow2_color,
    )

    layers_rgba, stage05_role_rgb, stage05_comp_rgb = _build_layers_and_stage05(
        quant, palette, trace
    )

    vec_out = build_all_svgs(
        label_map=quant.label_map,
        palette_entries=palette,
        trace_result=trace,
        width=prev.width,
        height=prev.height,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return PipelineResult(
        width=prev.width,
        height=prev.height,
        elapsed_ms=elapsed_ms,
        palette=palette,
        vector_stats=vec_out["stats"],
        original_rgb=prev.original_rgb,
        label_map=prev.label_map,
        quant_result=quant,
        trace_result=trace,
        stage01_original_rgb=prev.stage01_original_rgb,
        stage02_cel_rgb=prev.stage02_cel_rgb,
        stage03_lineart_rgb=prev.stage03_lineart_rgb,
        stage04_trace_rgb=trace.trace_preview_rgb,
        stage04_retas_rgb=trace.retas_binarized_rgb,
        stage05_role_map_rgb=stage05_role_rgb,
        stage05_composite_rgb=stage05_comp_rgb,
        layers_rgba=layers_rgba,
        stage03_lineart_svg=vec_out["stage03_lineart_svg"],
        stage04_trace_svg=vec_out["stage04_trace_svg"],
        stage05_layered_svg=vec_out["stage05_layered_svg"],
    )


def build_color_highlight_rgba(result: PipelineResult, color_id: int) -> np.ndarray:
    """Create a semi-transparent highlight overlay isolating a single palette color ID."""
    h, w = result.label_map.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    mask = (result.label_map == color_id) & (result.trace_result.main_line_mask == 0)
    # Dim everything outside the selected color, brighten & outline the selected color
    overlay[~mask] = np.array([10, 14, 22, 165], dtype=np.uint8)
    # Crisp bright outline around selected region
    m_u8 = mask.astype(np.uint8) * 255
    edge = cv2.dilate(m_u8, np.ones((3, 3), np.uint8), iterations=1) - m_u8
    overlay[edge > 0] = np.array([56, 189, 248, 255], dtype=np.uint8)
    return overlay


def export_psd_bytes(result: PipelineResult) -> bytes:
    """Export all semantic layers of a PipelineResult as a valid .psd file."""
    ordered_layers = [
        ("01_背景", result.layers_rgba["background"]),
        ("02_基础色", result.layers_rgba["base"]),
        ("03_1影", result.layers_rgba["shadow1"]),
        ("04_2影", result.layers_rgba["shadow2"]),
        ("05_高光", result.layers_rgba["highlight"]),
        ("06_1影指定线_蓝", result.layers_rgba["trace_shadow1"]),
        ("07_2影指定线_浅蓝", result.layers_rgba["trace_shadow2"]),
        ("08_高光指定线_红", result.layers_rgba["trace_highlight"]),
        ("09_黑色主线", result.layers_rgba["lineart"]),
    ]
    h, w = result.stage02_cel_rgb.shape[:2]
    comp_rgba = np.empty((h, w, 4), dtype=np.uint8)
    comp_rgba[:, :, :3] = result.stage02_cel_rgb
    comp_rgba[:, :, 3] = 255
    return write_layered_psd(ordered_layers, comp_rgba)


def encode_png_bytes(img: np.ndarray) -> bytes:
    """Encode an RGB or RGBA uint8 numpy array to lossless PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", compress_level=6)
    return buf.getvalue()
