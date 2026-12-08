"""
FastAPI Backend for CEL·TRACE STUDIO (Anime Cel Vectorizer & Shadow Trace Extractor).

Endpoints:
  GET  /                               -> Studio Web UI
  POST /api/demo                       -> Load & process built-in sample portrait
  POST /api/process                    -> Upload image + params -> returns job_id & palette/stats
  POST /api/jobs/{job_id}/reprocess    -> Re-run full pipeline with updated parameters
  POST /api/jobs/{job_id}/roles        -> Fast reclassify with user role overrides
  GET  /api/jobs/{job_id}/stage/{name} -> Stage raster PNG (original, cel, lineart, trace, retas, role_map, composite)
  GET  /api/jobs/{job_id}/svg/{name}   -> Pure vector SVG (lineart, trace, layered)
  GET  /api/jobs/{job_id}/layer/{name} -> Individual transparent RGBA PNG layer
  GET  /api/jobs/{job_id}/highlight/{color_id} -> Region isolation overlay PNG
  GET  /api/jobs/{job_id}/export/psd   -> Download 9-layer .psd file (CSP / Photoshop ready)
  GET  /api/jobs/{job_id}/export/palette -> Download palette_spec.json
"""

from __future__ import annotations

import io
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from engine.pipeline import (
    PipelineConfig,
    PipelineResult,
    build_color_highlight_rgba,
    encode_png_bytes,
    export_psd_bytes,
    process_anime_image,
    reclassify_result,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEMO_IMAGE_PATH = BASE_DIR / "samples" / "demo_portrait.jpg"

app = FastAPI(title="CEL·TRACE STUDIO — Anime Cel Vectorizer & Shadow Trace Extractor")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@dataclass
class JobRecord:
    job_id: str
    filename: str
    raw_rgb: np.ndarray
    config: PipelineConfig
    result: PipelineResult
    role_overrides: Dict[int, str]
    version: int = 1


# Keep most recent 12 jobs in memory
MAX_JOBS = 12
JOBS: "OrderedDict[str, JobRecord]" = OrderedDict()


def _store_job(rec: JobRecord) -> None:
    JOBS[rec.job_id] = rec
    JOBS.move_to_end(rec.job_id)
    while len(JOBS) > MAX_JOBS:
        JOBS.popitem(last=False)


def _get_job(job_id: str) -> JobRecord:
    rec = JOBS.get(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    JOBS.move_to_end(job_id)
    return rec


def _job_summary(rec: JobRecord) -> dict:
    r = rec.result
    return {
        "job_id": rec.job_id,
        "version": rec.version,
        "filename": rec.filename,
        "width": r.width,
        "height": r.height,
        "elapsed_ms": r.elapsed_ms,
        "vector_stats": r.vector_stats,
        "config": {
            "n_colors": rec.config.n_colors,
            "smooth_strength": rec.config.smooth_strength,
            "line_sensitivity": rec.config.line_sensitivity,
            "trace_thickness": rec.config.trace_thickness,
            "distinguish_shadow2_color": rec.config.distinguish_shadow2_color,
        },
        "palette": [e.to_dict() for e in r.palette],
    }


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/demo")
async def load_demo() -> JSONResponse:
    # Reuse cached demo job if already computed with default config
    for rec in JOBS.values():
        if rec.filename == "demo_portrait.jpg" and not rec.role_overrides and rec.version == 1:
            return JSONResponse(_job_summary(rec))

    if not DEMO_IMAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo portrait not found")

    raw_rgb = np.array(Image.open(DEMO_IMAGE_PATH).convert("RGB"))
    cfg = PipelineConfig(max_dimension=1024, n_colors=16)
    res = process_anime_image(raw_rgb, cfg)
    job_id = uuid.uuid4().hex[:12]
    rec = JobRecord(
        job_id=job_id,
        filename="demo_portrait.jpg",
        raw_rgb=raw_rgb,
        config=cfg,
        result=res,
        role_overrides={},
        version=1,
    )
    _store_job(rec)
    return JSONResponse(_job_summary(rec))


@app.post("/api/process")
async def upload_and_process(
    file: UploadFile = File(...),
    n_colors: int = Form(16),
    smooth_strength: int = Form(2),
    line_sensitivity: float = Form(0.55),
    trace_thickness: int = Form(2),
    max_dimension: int = Form(1024),
) -> JSONResponse:
    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        # Composite transparent PNGs onto pure white studio backdrop
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = pil_img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)
            raw_rgb = np.array(bg.convert("RGB"))
        else:
            raw_rgb = np.array(pil_img.convert("RGB"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    cfg = PipelineConfig(
        max_dimension=max(256, min(2048, int(max_dimension))),
        n_colors=max(4, min(28, int(n_colors))),
        smooth_strength=max(1, min(5, int(smooth_strength))),
        line_sensitivity=max(0.1, min(0.95, float(line_sensitivity))),
        trace_thickness=max(1, min(4, int(trace_thickness))),
    )
    res = process_anime_image(raw_rgb, cfg)
    job_id = uuid.uuid4().hex[:12]
    rec = JobRecord(
        job_id=job_id,
        filename=file.filename or "upload.png",
        raw_rgb=raw_rgb,
        config=cfg,
        result=res,
        role_overrides={},
        version=1,
    )
    _store_job(rec)
    return JSONResponse(_job_summary(rec))


class ReprocessRequest(BaseModel):
    n_colors: int = 16
    smooth_strength: int = 2
    line_sensitivity: float = 0.55
    trace_thickness: int = 2
    distinguish_shadow2_color: bool = True


@app.post("/api/jobs/{job_id}/reprocess")
async def reprocess_job(job_id: str, body: ReprocessRequest) -> JSONResponse:
    rec = _get_job(job_id)
    cfg = PipelineConfig(
        max_dimension=rec.config.max_dimension,
        n_colors=max(4, min(28, int(body.n_colors))),
        smooth_strength=max(1, min(5, int(body.smooth_strength))),
        line_sensitivity=max(0.1, min(0.95, float(body.line_sensitivity))),
        trace_thickness=max(1, min(4, int(body.trace_thickness))),
        distinguish_shadow2_color=bool(body.distinguish_shadow2_color),
    )
    rec.config = cfg
    rec.role_overrides = {}
    rec.result = process_anime_image(rec.raw_rgb, cfg)
    rec.version += 1
    return JSONResponse(_job_summary(rec))


class RolesOverrideRequest(BaseModel):
    role_overrides: Dict[str, str]


@app.post("/api/jobs/{job_id}/roles")
async def update_roles(job_id: str, body: RolesOverrideRequest) -> JSONResponse:
    rec = _get_job(job_id)
    parsed: Dict[int, str] = {}
    for k, v in body.role_overrides.items():
        if v in ("base", "shadow1", "shadow2", "highlight", "background"):
            parsed[int(k)] = v
    rec.role_overrides = parsed
    rec.result = reclassify_result(
        rec.result,
        role_overrides=parsed,
        trace_thickness=rec.config.trace_thickness,
        distinguish_shadow2_color=rec.config.distinguish_shadow2_color,
    )
    rec.version += 1
    return JSONResponse(_job_summary(rec))


@app.get("/api/jobs/{job_id}/stage/{stage_name}")
async def get_stage_png(job_id: str, stage_name: str) -> Response:
    rec = _get_job(job_id)
    r = rec.result
    mapping = {
        "original": r.stage01_original_rgb,
        "cel": r.stage02_cel_rgb,
        "lineart": r.stage03_lineart_rgb,
        "trace": r.stage04_trace_rgb,
        "retas": r.stage04_retas_rgb,
        "role_map": r.stage05_role_map_rgb,
        "composite": r.stage05_composite_rgb,
    }
    img = mapping.get(stage_name)
    if img is None:
        raise HTTPException(status_code=404, detail=f"Unknown stage: {stage_name}")
    return Response(
        content=encode_png_bytes(img),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}/svg/{svg_name}")
async def get_stage_svg(job_id: str, svg_name: str, download: Optional[int] = 0) -> Response:
    rec = _get_job(job_id)
    r = rec.result
    mapping = {
        "lineart": (r.stage03_lineart_svg, "03_lineart_vector.svg"),
        "trace": (r.stage04_trace_svg, "04_trace_vector.svg"),
        "layered": (r.stage05_layered_svg, "05_layered_vector.svg"),
    }
    item = mapping.get(svg_name)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Unknown SVG: {svg_name}")
    svg_text, fname = item
    headers = {"Cache-Control": "no-store"}
    if download:
        stem = Path(rec.filename).stem
        headers["Content-Disposition"] = f'attachment; filename="{stem}_{fname}"'
    return Response(content=svg_text.encode("utf-8"), media_type="image/svg+xml", headers=headers)


@app.get("/api/jobs/{job_id}/layer/{layer_name}")
async def get_layer_png(job_id: str, layer_name: str) -> Response:
    rec = _get_job(job_id)
    rgba = rec.result.layers_rgba.get(layer_name)
    if rgba is None:
        raise HTTPException(status_code=404, detail=f"Unknown layer: {layer_name}")
    return Response(
        content=encode_png_bytes(rgba),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}/highlight/{color_id}")
async def get_color_highlight(job_id: str, color_id: int) -> Response:
    rec = _get_job(job_id)
    overlay = build_color_highlight_rgba(rec.result, color_id)
    return Response(
        content=encode_png_bytes(overlay),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}/export/psd")
async def download_psd(job_id: str) -> Response:
    rec = _get_job(job_id)
    psd_bytes = export_psd_bytes(rec.result)
    stem = Path(rec.filename).stem
    return Response(
        content=psd_bytes,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{stem}_cel_layered.psd"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/jobs/{job_id}/export/retas")
async def download_retas_png(job_id: str) -> Response:
    rec = _get_job(job_id)
    stem = Path(rec.filename).stem
    return Response(
        content=encode_png_bytes(rec.result.stage04_retas_rgb),
        media_type="image/png",
        headers={
            "Content-Disposition": f'attachment; filename="{stem}_retas_binarized.png"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/jobs/{job_id}/export/palette")
async def download_palette_json(job_id: str) -> JSONResponse:
    rec = _get_job(job_id)
    stem = Path(rec.filename).stem
    return JSONResponse(
        content=_job_summary(rec),
        headers={
            "Content-Disposition": f'attachment; filename="{stem}_palette_spec.json"',
        },
    )
