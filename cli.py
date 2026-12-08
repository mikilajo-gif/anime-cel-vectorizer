#!/usr/bin/env python3
"""
CLI Batch & Single-Image Processor for Anime Cel Vectorizer & Shadow Trace Extractor.

Examples:
  python cli.py samples/demo_portrait.jpg -o output/
  python cli.py ./frames_folder/ -o ./out_frames/ --colors 14 --psd
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from engine.pipeline import PipelineConfig, export_psd_bytes, process_anime_image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def process_one(src: Path, out_dir: Path, cfg: PipelineConfig, save_psd: bool) -> None:
    stem = src.stem
    target = out_dir / stem
    target.mkdir(parents=True, exist_ok=True)

    rgb = np.array(Image.open(src).convert("RGB"))
    res = process_anime_image(rgb, cfg)

    Image.fromarray(res.stage02_cel_rgb).save(target / "02_binarized_cel.png")
    Image.fromarray(res.stage03_lineart_rgb).save(target / "03_lineart_black.png")
    Image.fromarray(res.stage04_trace_rgb).save(target / "04_trace_preview.png")
    Image.fromarray(res.stage04_retas_rgb).save(target / "04_trace_retas_binarized.png")
    Image.fromarray(res.stage05_role_map_rgb).save(target / "05_layer_role_map.png")

    (target / "03_lineart_vector.svg").write_text(res.stage03_lineart_svg, encoding="utf-8")
    (target / "04_trace_vector.svg").write_text(res.stage04_trace_svg, encoding="utf-8")
    (target / "05_layered_vector.svg").write_text(res.stage05_layered_svg, encoding="utf-8")

    # Individual transparent PNG layers
    layers_dir = target / "layers"
    layers_dir.mkdir(exist_ok=True)
    for lname, lrgba in res.layers_rgba.items():
        Image.fromarray(lrgba).save(layers_dir / f"{lname}.png")

    # Color-spec palette metadata JSON
    meta = {
        "source": str(src),
        "width": res.width,
        "height": res.height,
        "elapsed_ms": res.elapsed_ms,
        "vector_stats": res.vector_stats,
        "palette": [e.to_dict() for e in res.palette],
    }
    (target / "palette_spec.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if save_psd:
        (target / f"{stem}_layered.psd").write_bytes(export_psd_bytes(res))

    print(
        f"[OK] {src.name} -> {target} "
        f"({res.width}x{res.height}, {len(res.palette)} colors, "
        f"{res.vector_stats['total_paths']} SVG paths, {res.elapsed_ms} ms)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Anime Cel Vectorizer & Shadow Trace Line Extractor (CLI)"
    )
    parser.add_argument("input", type=Path, help="Input image file or directory of animation frames")
    parser.add_argument("-o", "--output", type=Path, default=Path("./output"), help="Output directory")
    parser.add_argument("--max-dim", type=int, default=1280, help="Max image dimension (0 = keep original)")
    parser.add_argument("--colors", type=int, default=14, help="Target foreground cel colors")
    parser.add_argument("--smooth", type=int, default=2, help="Edge-preserving smooth iterations (1-5)")
    parser.add_argument("--line-sens", type=float, default=0.55, help="Main lineart sensitivity (0.0-1.0)")
    parser.add_argument("--trace-width", type=int, default=2, help="Shadow/HL trace line thickness (1-4)")
    parser.add_argument("--psd", action="store_true", help="Also export layered .psd file")
    args = parser.parse_args()

    cfg = PipelineConfig(
        max_dimension=args.max_dim,
        n_colors=args.colors,
        smooth_strength=args.smooth,
        line_sensitivity=args.line_sens,
        trace_thickness=args.trace_width,
    )

    files: List[Path] = []
    if args.input.is_file():
        files = [args.input]
    elif args.input.is_dir():
        files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else:
        raise SystemExit(f"Input not found: {args.input}")

    if not files:
        raise SystemExit("No image files found.")

    args.output.mkdir(parents=True, exist_ok=True)
    for f in files:
        process_one(f, args.output, cfg, save_psd=args.psd)


if __name__ == "__main__":
    main()
