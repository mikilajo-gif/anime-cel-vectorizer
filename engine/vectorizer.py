"""
Pure Vector SVG Generator (純ベクター化エンジン).

Uses Rust-backed VTracer in binary spline mode per semantic cel region and line
mask so every color block, black main line, blue shadow trace line, and red
highlight trace line becomes clean cubic Bézier SVG paths organized into named
<g> layers ready for Illustrator, Inkscape, Clip Studio Paint, or After Effects.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import vtracer

from .color_classifier import PaletteColorEntry
from .trace_lines import TraceLinesResult


_PATH_D_RE = re.compile(r'<path\s+[^>]*d="([^"]+)"[^>]*/>')


def vectorize_binary_mask_paths(
    mask_u8: np.ndarray,
    filter_speckle: int = 3,
    corner_threshold: int = 55,
    length_threshold: float = 3.5,
    splice_threshold: int = 45,
    path_precision: int = 2,
) -> List[str]:
    """
    Convert a binary uint8 mask (255 = foreground, 0 = background) into a list
    of SVG `d` path strings using VTracer binary spline mode.
    """
    if mask_u8 is None or not np.any(mask_u8 > 0):
        return []

    h, w = mask_u8.shape[:2]
    # VTracer binary mode traces DARK pixels (< binary_threshold) as foreground!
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


def _render_paths_group(
    group_id: str,
    label: str,
    colored_paths: List[Tuple[str, str]],
    extra_attrs: str = "",
) -> str:
    """Render an SVG <g> layer containing (fill_hex, d_str) pairs."""
    lines = [f'  <g id="{group_id}" data-label="{label}"{extra_attrs}>']
    for fill_hex, d_str in colored_paths:
        lines.append(f'    <path d="{d_str}" fill="{fill_hex}"/>')
    lines.append("  </g>")
    return "\n".join(lines)


def build_all_svgs(
    label_map: np.ndarray,
    palette_entries: List[PaletteColorEntry],
    trace_result: TraceLinesResult,
    width: int,
    height: int,
    line_speckle: int = 3,
    region_speckle: int = 6,
) -> Dict[str, object]:
    """
    Vectorize all layers and produce:
      - stage03_lineart_svg: Pure vector black main lineart SVG
      - stage04_trace_svg:   Pure vector black + blue shadow + red highlight trace SVG
      - stage05_layered_svg: Full multi-layer vector SVG (fills + trace + black lineart)
      - stats:               Path counts per layer
    """
    # 1. Vectorize black main lineart
    black_paths = vectorize_binary_mask_paths(
        trace_result.main_line_mask,
        filter_speckle=line_speckle,
        corner_threshold=50,
        length_threshold=3.0,
    )

    # 2. Vectorize trace lines (1-shadow blue, 2-shadow cyan-blue, highlight red)
    sh1_paths = vectorize_binary_mask_paths(
        trace_result.shadow1_mask,
        filter_speckle=max(2, line_speckle - 1),
        corner_threshold=55,
        length_threshold=3.5,
    )
    sh2_paths = vectorize_binary_mask_paths(
        trace_result.shadow2_mask,
        filter_speckle=max(2, line_speckle - 1),
        corner_threshold=55,
        length_threshold=3.5,
    )
    hl_paths = vectorize_binary_mask_paths(
        trace_result.highlight_mask,
        filter_speckle=max(2, line_speckle - 1),
        corner_threshold=55,
        length_threshold=3.5,
    )

    # 3. Vectorize color fill regions grouped by semantic role
    role_paths: Dict[str, List[Tuple[str, str]]] = {
        "background": [],
        "base": [],
        "shadow1": [],
        "shadow2": [],
        "highlight": [],
    }
    for entry in palette_entries:
        if entry.role == "background":
            # Background is simply a full-canvas rect for cleanliness & zero cracks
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

    # --- Stage 03: Pure Vector Black Main Lineart ---
    stage03_svg = (
        svg_header
        + f'  <rect width="{width}" height="{height}" fill="#FFFFFF"/>\n'
        + _render_paths_group(
            "layer-lineart-black",
            "03_纯矢量黑色主线",
            [("#000000", d) for d in black_paths],
        )
        + "\n</svg>\n"
    )

    # --- Stage 04: Shadow & Highlight Trace Line Vector ---
    stage04_svg = (
        svg_header
        + f'  <rect width="{width}" height="{height}" fill="#FFFFFF"/>\n'
        + _render_paths_group(
            "layer-trace-shadow1",
            "1影指定线 (蓝)",
            [("#005CFF", d) for d in sh1_paths],
        )
        + "\n"
        + _render_paths_group(
            "layer-trace-shadow2",
            "2影指定线 (浅蓝)",
            [("#00AEEF", d) for d in sh2_paths],
        )
        + "\n"
        + _render_paths_group(
            "layer-trace-highlight",
            "高光指定线 (红)",
            [("#FF2A2A", d) for d in hl_paths],
        )
        + "\n"
        + _render_paths_group(
            "layer-lineart-black",
            "黑色主线",
            [("#000000", d) for d in black_paths],
        )
        + "\n</svg>\n"
    )

    # --- Stage 05: Full Multi-Layer Composite SVG ---
    bg_fill = role_paths["background"][0][0] if role_paths["background"] else "#FFFFFF"
    stage05_parts = [
        svg_header,
        f'  <g id="layer-background" data-label="01_背景">\n    <rect width="{width}" height="{height}" fill="{bg_fill}"/>\n  </g>',
        _render_paths_group("layer-base", "02_基础色", role_paths["base"]),
        _render_paths_group("layer-shadow1", "03_1影", role_paths["shadow1"]),
        _render_paths_group("layer-shadow2", "04_2影", role_paths["shadow2"]),
        _render_paths_group("layer-highlight", "05_高光", role_paths["highlight"]),
        _render_paths_group(
            "layer-trace-shadow1",
            "06_1影指定线",
            [("#005CFF", d) for d in sh1_paths],
            extra_attrs=' opacity="0.85"',
        ),
        _render_paths_group(
            "layer-trace-shadow2",
            "07_2影指定线",
            [("#00AEEF", d) for d in sh2_paths],
            extra_attrs=' opacity="0.85"',
        ),
        _render_paths_group(
            "layer-trace-highlight",
            "08_高光指定线",
            [("#FF2A2A", d) for d in hl_paths],
            extra_attrs=' opacity="0.85"',
        ),
        _render_paths_group(
            "layer-lineart-black",
            "09_黑色主线",
            [("#000000", d) for d in black_paths],
        ),
        "</svg>\n",
    ]
    stage05_svg = "\n".join(stage05_parts)

    total_fill_paths = sum(
        len(role_paths[k]) for k in ("base", "shadow1", "shadow2", "highlight")
    )
    stats = {
        "lineart_paths": len(black_paths),
        "trace_shadow1_paths": len(sh1_paths),
        "trace_shadow2_paths": len(sh2_paths),
        "trace_highlight_paths": len(hl_paths),
        "fill_paths": total_fill_paths,
        "total_paths": (
            len(black_paths)
            + len(sh1_paths)
            + len(sh2_paths)
            + len(hl_paths)
            + total_fill_paths
        ),
    }

    return {
        "stage03_lineart_svg": stage03_svg,
        "stage04_trace_svg": stage04_svg,
        "stage05_layered_svg": stage05_svg,
        "stats": stats,
    }
