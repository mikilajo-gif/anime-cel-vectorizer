"""
Pure Vector SVG Generator (v2 — True Centerline Stroke + Spline Fill SVG Engine).

- Main lineart & shadow/highlight trace lines are emitted as TRUE editable
  centerline cubic Bézier strokes (<path fill="none" stroke="..." stroke-width="..."/>),
  giving crisp, uniform-thin Japanese anime Douga (動画) quality.
- Flat cel color fills are vectorized via Rust-backed VTracer binary spline mode
  organized into semantic <g> layers.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import vtracer

from .centerline import StrokeCurve
from .color_classifier import PaletteColorEntry
from .trace_lines import TraceLinesResult


_PATH_D_RE = re.compile(r'<path\s+[^>]*d="([^"]+)"[^>]*/>')


def vectorize_binary_mask_paths(
    mask_u8: np.ndarray,
    filter_speckle: int = 4,
    corner_threshold: int = 58,
    length_threshold: float = 4.0,
    splice_threshold: int = 45,
    path_precision: int = 2,
) -> List[str]:
    """Convert a binary region mask into smooth VTracer spline fill SVG paths."""
    if mask_u8 is None or not np.any(mask_u8 > 0):
        return []

    h, w = mask_u8.shape[:2]
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    fg = mask_u8 > 0
    rgba[fg, 0] = 0
    rgba[fg, 1] = 0
    rgba[fg, 2] = 0

    cfg = vtracer.Config(
        clustering="binary",
        mode="spline",
        filter_speckle=int(filter_speckle),
        corner_threshold=int(corner_threshold),
        length_threshold=float(length_threshold),
        splice_threshold=int(splice_threshold),
        path_precision=int(path_precision),
        binary_threshold=128,
        optimize=1,
    )
    svg_str = vtracer.convert_pixels(rgba.tobytes(), w, h, config=cfg)
    return _PATH_D_RE.findall(svg_str)


def _render_fill_group(
    group_id: str,
    label: str,
    colored_paths: List[Tuple[str, str]],
    extra_attrs: str = "",
) -> str:
    lines = [f'  <g id="{group_id}" data-label="{label}"{extra_attrs}>']
    for fill_hex, d_str in colored_paths:
        lines.append(f'    <path d="{d_str}" fill="{fill_hex}"/>')
    lines.append("  </g>")
    return "\n".join(lines)


def _render_stroke_group(
    group_id: str,
    label: str,
    strokes: List[StrokeCurve],
    stroke_hex: str,
    extra_attrs: str = "",
) -> str:
    lines = [
        f'  <g id="{group_id}" data-label="{label}" fill="none" '
        f'stroke="{stroke_hex}" stroke-linecap="round" stroke-linejoin="round"{extra_attrs}>'
    ]
    for st in strokes:
        lines.append(f'    <path d="{st.svg_d}" stroke-width="{st.width:.2f}"/>')
    lines.append("  </g>")
    return "\n".join(lines)


def build_all_svgs(
    label_map: np.ndarray,
    palette_entries: List[PaletteColorEntry],
    trace_result: TraceLinesResult,
    width: int,
    height: int,
    region_speckle: int = 6,
) -> Dict[str, object]:
    """
    Assemble Stage 03, Stage 04, and Stage 05 pure vector SVGs using true
    centerline cubic Bézier strokes for all line layers and VTracer splines
    for all flat cel color layers.
    """
    black_strokes = trace_result.main_line_strokes
    sh1_strokes = trace_result.shadow1_strokes
    sh2_strokes = trace_result.shadow2_strokes
    hl_strokes = trace_result.highlight_strokes

    # Vectorize color fill regions grouped by semantic role
    role_paths: Dict[str, List[Tuple[str, str]]] = {
        "background": [],
        "base": [],
        "shadow1": [],
        "shadow2": [],
        "highlight": [],
    }
    for entry in palette_entries:
        if entry.role == "background":
            role_paths["background"].append((entry.hex, f"M0,0H{width}V{height}H0Z"))
            continue
        mask_u8 = (label_map == entry.id).astype(np.uint8) * 255
        paths = vectorize_binary_mask_paths(
            mask_u8,
            filter_speckle=region_speckle,
            corner_threshold=60,
            length_threshold=4.0,
        )
        target_role = entry.role if entry.role in role_paths else "base"
        for d_str in paths:
            role_paths[target_role].append((entry.hex, d_str))

    svg_header = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" shape-rendering="geometricPrecision">\n'
    )

    # --- Stage 03: Pure Vector Black Main Lineart (Centerline Strokes) ---
    stage03_svg = (
        svg_header
        + f'  <rect width="{width}" height="{height}" fill="#FFFFFF"/>\n'
        + _render_stroke_group(
            "layer-lineart-black",
            "03_纯矢量黑色主线",
            black_strokes,
            "#0E0E12",
        )
        + "\n</svg>\n"
    )

    # --- Stage 04: Shadow & Highlight Trace Line Vector (Centerline Strokes) ---
    stage04_svg = (
        svg_header
        + f'  <rect width="{width}" height="{height}" fill="#FFFFFF"/>\n'
        + _render_stroke_group(
            "layer-trace-shadow1",
            "1影指定线 (蓝)",
            sh1_strokes,
            "#005CFF",
        )
        + "\n"
        + _render_stroke_group(
            "layer-trace-shadow2",
            "2影指定线 (浅蓝)",
            sh2_strokes,
            "#00AEEF",
        )
        + "\n"
        + _render_stroke_group(
            "layer-trace-highlight",
            "高光指定线 (红)",
            hl_strokes,
            "#FF2A2A",
        )
        + "\n"
        + _render_stroke_group(
            "layer-lineart-black",
            "黑色主线",
            black_strokes,
            "#0E0E12",
        )
        + "\n</svg>\n"
    )

    # --- Stage 05: Full Multi-Layer Composite SVG ---
    bg_fill = role_paths["background"][0][0] if role_paths["background"] else "#FFFFFF"
    stage05_parts = [
        svg_header,
        f'  <g id="layer-background" data-label="01_背景">\n    <rect width="{width}" height="{height}" fill="{bg_fill}"/>\n  </g>',
        _render_fill_group("layer-base", "02_基础色", role_paths["base"]),
        _render_fill_group("layer-shadow1", "03_1影", role_paths["shadow1"]),
        _render_fill_group("layer-shadow2", "04_2影", role_paths["shadow2"]),
        _render_fill_group("layer-highlight", "05_高光", role_paths["highlight"]),
        _render_stroke_group(
            "layer-trace-shadow1",
            "06_1影指定线",
            sh1_strokes,
            "#005CFF",
            extra_attrs=' opacity="0.88"',
        ),
        _render_stroke_group(
            "layer-trace-shadow2",
            "07_2影指定线",
            sh2_strokes,
            "#00AEEF",
            extra_attrs=' opacity="0.88"',
        ),
        _render_stroke_group(
            "layer-trace-highlight",
            "08_高光指定线",
            hl_strokes,
            "#FF2A2A",
            extra_attrs=' opacity="0.88"',
        ),
        _render_stroke_group(
            "layer-lineart-black",
            "09_黑色主线",
            black_strokes,
            "#0E0E12",
        ),
        "</svg>\n",
    ]
    stage05_svg = "\n".join(stage05_parts)

    total_fill_paths = sum(
        len(role_paths[k]) for k in ("base", "shadow1", "shadow2", "highlight")
    )
    stats = {
        "lineart_paths": len(black_strokes),
        "trace_shadow1_paths": len(sh1_strokes),
        "trace_shadow2_paths": len(sh2_strokes),
        "trace_highlight_paths": len(hl_strokes),
        "fill_paths": total_fill_paths,
        "total_paths": (
            len(black_strokes)
            + len(sh1_strokes)
            + len(sh2_strokes)
            + len(hl_strokes)
            + total_fill_paths
        ),
    }

    return {
        "stage03_lineart_svg": stage03_svg,
        "stage04_trace_svg": stage04_svg,
        "stage05_layered_svg": stage05_svg,
        "stats": stats,
    }
