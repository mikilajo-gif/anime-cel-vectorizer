"""
Pure-Python Adobe Photoshop (.psd) Layered Exporter.

Writes standard PSD v1 (8-bit RGB/RGBA with PackBits RLE compression) containing
named transparent layers ready to open in Clip Studio Paint, Photoshop, or Krita.
"""

from __future__ import annotations

import io
import struct
from typing import List, Tuple

import numpy as np


def _packbits_encode_row(row_bytes: bytes) -> bytes:
    """Encode a single scanline using Apple PackBits RLE."""
    n = len(row_bytes)
    out = bytearray()
    i = 0
    while i < n:
        # Check for run of identical bytes (min length 3)
        run_len = 1
        while i + run_len < n and run_len < 128 and row_bytes[i + run_len] == row_bytes[i]:
            run_len += 1
        if run_len >= 3:
            out.append((257 - run_len) & 0xFF)
            out.append(row_bytes[i])
            i += run_len
        else:
            # Literal run
            lit_start = i
            lit_len = 0
            while i < n and lit_len < 128:
                # Stop literal run if a repeat run of >= 3 starts here
                if (
                    i + 2 < n
                    and row_bytes[i] == row_bytes[i + 1] == row_bytes[i + 2]
                ):
                    break
                i += 1
                lit_len += 1
            out.append(lit_len - 1)
            out.extend(row_bytes[lit_start : lit_start + lit_len])
    return bytes(out)


def _encode_channel_rle(channel_2d: np.ndarray) -> bytes:
    """Encode a 2D uint8 channel array as PSD compression type 1 (RLE)."""
    h, _w = channel_2d.shape
    encoded_rows = []
    row_lengths = []
    for y in range(h):
        enc = _packbits_encode_row(channel_2d[y].tobytes())
        encoded_rows.append(enc)
        row_lengths.append(len(enc))

    buf = io.BytesIO()
    buf.write(struct.pack(">H", 1))  # Compression = 1 (RLE)
    for length in row_lengths:
        buf.write(struct.pack(">H", length))
    for enc in encoded_rows:
        buf.write(enc)
    return buf.getvalue()


def _pascal_string_padded4(name: str) -> bytes:
    """PSD layer name: Pascal string padded to a multiple of 4 bytes."""
    raw = name.encode("latin-1", errors="replace")[:255]
    data = bytes([len(raw)]) + raw
    pad = (4 - (len(data) % 4)) % 4
    return data + (b"\x00" * pad)


def write_layered_psd(
    layers: List[Tuple[str, np.ndarray]],
    composite_rgba: np.ndarray,
) -> bytes:
    """
    Build a multi-layer RGBA .psd file in memory.

    Args:
        layers: List of (layer_name, rgba_uint8_array[H, W, 4]) ordered bottom-to-top.
        composite_rgba: Merged preview image [H, W, 4] uint8.

    Returns:
        Raw bytes of a valid .psd file.
    """
    h, w = composite_rgba.shape[:2]

    # --- 1. File Header Section (26 bytes) ---
    header = struct.pack(
        ">4sH6sHIIHH",
        b"8BPS",  # Signature
        1,        # Version (PSD)
        b"\x00" * 6,
        4,        # Channels (R, G, B, A)
        h,
        w,
        8,        # Depth (8-bit)
        3,        # Color Mode = 3 (RGB)
    )

    # --- 2. Color Mode Data Section (empty for RGB) ---
    color_mode_data = struct.pack(">I", 0)

    # --- 3. Image Resources Section (empty) ---
    image_resources = struct.pack(">I", 0)

    # --- 4. Layer and Mask Information Section ---
    layer_records_buf = io.BytesIO()
    channel_data_blobs: List[bytes] = []

    # Channel IDs in PSD: -1 = Alpha, 0 = Red, 1 = Green, 2 = Blue
    channel_order = [(-1, 3), (0, 0), (1, 1), (2, 2)]

    for name, rgba in layers:
        assert rgba.shape == (h, w, 4), f"Layer {name} shape mismatch: {rgba.shape}"
        rgba_u8 = np.ascontiguousarray(rgba, dtype=np.uint8)

        encoded_channels: List[Tuple[int, bytes]] = []
        for ch_id, ch_idx in channel_order:
            blob = _encode_channel_rle(rgba_u8[:, :, ch_idx])
            encoded_channels.append((ch_id, blob))
            channel_data_blobs.append(blob)

        # Layer rectangle: top, left, bottom, right
        layer_records_buf.write(struct.pack(">iiii", 0, 0, h, w))
        # Number of channels
        layer_records_buf.write(struct.pack(">H", len(encoded_channels)))
        # Channel info: (id: int16, data_length: uint32)
        for ch_id, blob in encoded_channels:
            layer_records_buf.write(struct.pack(">hI", ch_id, len(blob)))
        # Blend mode signature + key ('norm') + opacity (255) + clipping (0) + flags (0) + filler (0)
        layer_records_buf.write(struct.pack(">4s4sBBBB", b"8BIM", b"norm", 255, 0, 0, 0))

        # Extra data field: layer mask (0) + blending ranges (0) + pascal name + unicode name tag
        extra_buf = io.BytesIO()
        extra_buf.write(struct.pack(">I", 0))  # Layer mask data length = 0
        extra_buf.write(struct.pack(">I", 0))  # Layer blending ranges length = 0
        extra_buf.write(_pascal_string_padded4(name))

        # Additional layer info: Unicode layer name ('luni') so Japanese/Chinese names display properly!
        utf16_bytes = name.encode("utf-16-be")
        luni_data = struct.pack(">I", len(name)) + utf16_bytes
        if len(luni_data) % 4 != 0:
            luni_data += b"\x00" * (4 - (len(luni_data) % 4))
        extra_buf.write(struct.pack(">4s4sI", b"8BIM", b"luni", len(luni_data)))
        extra_buf.write(luni_data)

        extra_bytes = extra_buf.getvalue()
        layer_records_buf.write(struct.pack(">I", len(extra_bytes)))
        layer_records_buf.write(extra_bytes)

    # Assemble Layer Info block
    layer_info_body = io.BytesIO()
    # Positive layer count (or negative if first alpha channel is merged transparency)
    layer_info_body.write(struct.pack(">h", len(layers)))
    layer_info_body.write(layer_records_buf.getvalue())
    for blob in channel_data_blobs:
        layer_info_body.write(blob)

    layer_info_bytes = layer_info_body.getvalue()
    if len(layer_info_bytes) % 2 != 0:
        layer_info_bytes += b"\x00"

    layer_and_mask_body = io.BytesIO()
    layer_and_mask_body.write(struct.pack(">I", len(layer_info_bytes)))
    layer_and_mask_body.write(layer_info_bytes)
    layer_and_mask_body.write(struct.pack(">I", 0))  # Global layer mask info = 0
    layer_and_mask_bytes = layer_and_mask_body.getvalue()
    layer_and_mask_section = struct.pack(">I", len(layer_and_mask_bytes)) + layer_and_mask_bytes

    # --- 5. Merged Image Data Section (RLE compressed planar R, G, B, A) ---
    comp_u8 = np.ascontiguousarray(composite_rgba, dtype=np.uint8)
    merged_buf = io.BytesIO()
    merged_buf.write(struct.pack(">H", 1))  # Compression = 1 (RLE)
    all_row_lengths = []
    all_encoded_rows = []
    for ch_idx in (0, 1, 2, 3):
        ch = comp_u8[:, :, ch_idx]
        for y in range(h):
            enc = _packbits_encode_row(ch[y].tobytes())
            all_row_lengths.append(len(enc))
            all_encoded_rows.append(enc)
    for length in all_row_lengths:
        merged_buf.write(struct.pack(">H", length))
    for enc in all_encoded_rows:
        merged_buf.write(enc)

    return header + color_mode_data + image_resources + layer_and_mask_section + merged_buf.getvalue()
