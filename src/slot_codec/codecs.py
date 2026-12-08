"""Compression codecs for llama.cpp slot state (.bin) files.

Implements all 5 codecs from docs/KV_VIDEO_CODEC_SPEC.md behind one uniform container:
  - raw           : uncompressed passthrough
  - zstd          : plain zstd -3 on the raw slot binary
  - bitplane-zstd : lossless f16 byte-shuffle (exponent/mantissa split) + zstd -3
  - q8-zstd       : per-channel int8 quantization of f16 KV blocks + zstd -3
  - lut4-zstd     : E-Ink-inspired 16-level non-uniform LUT (4-bit palette per layer) + zstd -3
  - lut4-modos    : Modos regional mixed precision (exact f16 sinks/tail) + dithered 4-bit LUT + zstd -3
  - lut4-errdiff  : temporal Floyd-Steinberg error-diffusion along token axis (V/K) + periodic reset + zstd -3
  - progressive   : single-file 3-phase progressive slot (read 25%=4-bit, 50%=8-bit, 100%=bit-exact f16)
  - hevc10        : per-channel normalized 10-bit luma HEVC on Apple's Media Engine
                    (ffmpeg hevc_videotoolbox, zero chroma subsampling)

All headers, token arrays, cell metadata, non-F16 tensors, and hybrid recurrent/MTP
tails are ALWAYS stored bit-for-byte losslessly.
"""

from __future__ import annotations

import json
import math
import mmap
import shutil
import struct
import subprocess
import threading
import warnings
import zlib
from pathlib import Path

import numpy as np

from .slot_format import KVBlock, ParsedSlot, parse_slot
from .vt_native import native_videotoolbox_available, vt_decode_y10, vt_encode_y10

_LAST_DECODE: dict[str, str | None] = {"backend": None}

CONTAINER_MAGIC = b"CTXV01\x00\x00"  # ctxvid KV-slot container v1

# Legacy limited-range 10-bit luma mapping (kept for decoding older containers)
LUMA10_CENTER = 502.0
LUMA10_HALF = 438.0  # maps [-1, 1] -> [64, 940]
# Full-range 10-bit luma mapping (+15% quantization precision across [0..1023])
LUMA10_FULL_CENTER = 511.5
LUMA10_FULL_HALF = 511.5

_NORM_LUT_LIMITED = ((np.arange(1024, dtype=np.float32) - LUMA10_CENTER) / LUMA10_HALF).astype(np.float32)
_NORM_LUT_FULL = ((np.arange(1024, dtype=np.float32) - LUMA10_FULL_CENTER) / LUMA10_FULL_HALF).astype(np.float32)

# Empirically validated compression presets (M4 Pro: Qwen3-4B dense + Qwen4-35B hybrid)
PRESETS: dict[str, tuple[str, int | None, str]] = {
    "balanced": ("hevc10", 65, "~3.5-4.3x KV on Media Engine/NVENC (0% GPU); 95.5% top-1 dense, 11/11 Qwen4"),
    "high": ("hevc10", 75, "~2.8-3.3x KV on Media Engine/NVENC (0% GPU); +1.67% WikiText-2 ΔPPL, 98.4% top-1"),
    "ultra": ("hevc10", 50, "~5.8-9.0x KV past the 4-bit floor (11/11 on Qwen4 hybrid; +14.3% dense ΔPPL)"),
    "q4": ("q4-block32-zstd", None, "~4.24x KV offline GGML Q4_0 + zstd, pure CPU, +2.58% WikiText-2 ΔPPL"),
    "near-lossless": ("q8-zstd", None, "~2.29x KV, pure CPU, +0.08% WikiText-2 ΔPPL, 99.2% top-1"),
    "lossless": ("bitplane-zstd", None, "~1.18x KV, 100% bit-exact f16 round-trip"),
}


def zstd_available() -> bool:
    return shutil.which("zstd") is not None


def _ffmpeg_encoders() -> bytes:
    if shutil.which("ffmpeg") is None:
        return b""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.stdout


def hevc_videotoolbox_available() -> bool:
    return native_videotoolbox_available() or (b"hevc_videotoolbox" in _ffmpeg_encoders())


def hevc_nvenc_available() -> bool:
    return b"hevc_nvenc" in _ffmpeg_encoders()


def available_backends() -> dict[str, bool]:
    encs = _ffmpeg_encoders()
    vt_native = native_videotoolbox_available()
    return {
        "videotoolbox": vt_native or (b"hevc_videotoolbox" in encs),
        "videotoolbox_native": vt_native,
        "nvenc": b"hevc_nvenc" in encs,
        "libx265": b"libx265" in encs,
        "zstd": zstd_available(),
    }


def probe_nvidia_hevc(timeout: float = 60.0) -> dict:
    """Prove NVENC encode and NVDEC decode actually work, not just that ffmpeg was built with them.

    ``available_backends()`` only checks that ffmpeg lists ``hevc_nvenc``. A Linux/CUDA image can
    list it and still be missing ``libnvidia-encode.so`` or ``libnvcuvid.so`` at run time. This runs
    a short 10-bit Main10 encode through ``hevc_nvenc`` and decodes it with ``hevc_cuvid``, which
    fails outright instead of quietly using a software decoder the way ``-hwaccel cuda`` does.
    """
    out: dict = {
        "ffmpeg": shutil.which("ffmpeg"),
        "ffmpeg_lists_hevc_nvenc": False,
        "nvenc_encode_ok": False,
        "nvdec_decode_ok": False,
        "nvenc_error": None,
        "nvdec_error": None,
    }
    if out["ffmpeg"] is None:
        out["nvenc_error"] = out["nvdec_error"] = "ffmpeg not found"
        return out
    out["ffmpeg_lists_hevc_nvenc"] = hevc_nvenc_available()
    ver = subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, check=False)
    out["ffmpeg_version"] = ver.stdout.decode("utf-8", "ignore").splitlines()[0] if ver.stdout else None

    src = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=256x256:rate=30",
           "-frames:v", "8", "-pix_fmt", "p010le"]
    try:
        enc = subprocess.run(
            [*src, "-c:v", "hevc_nvenc", "-profile:v", "main10", "-rc", "constqp", "-qp", "22", "-f", "hevc", "pipe:1"],
            capture_output=True, timeout=timeout, check=False,
        )
        out["nvenc_encode_ok"] = enc.returncode == 0 and len(enc.stdout) > 0
        if not out["nvenc_encode_ok"]:
            out["nvenc_error"] = enc.stderr.decode("utf-8", "ignore").strip()[-400:] or f"rc={enc.returncode}"
        bitstream = enc.stdout if out["nvenc_encode_ok"] else b""
    except subprocess.TimeoutExpired:
        out["nvenc_error"] = "timeout"
        bitstream = b""

    if not bitstream:
        # Still check NVDEC with a CPU-encoded clip so the two failures are reported separately.
        cpu = subprocess.run([*src, "-c:v", "libx265", "-profile:v", "main10", "-f", "hevc", "pipe:1"],
                             capture_output=True, timeout=timeout, check=False)
        bitstream = cpu.stdout if cpu.returncode == 0 else b""
    if not bitstream:
        out["nvdec_error"] = "no HEVC test clip available to decode"
        return out
    try:
        dec = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-c:v", "hevc_cuvid", "-f", "hevc", "-i", "pipe:0",
             "-f", "null", "-"],
            input=bitstream, capture_output=True, timeout=timeout, check=False,
        )
        out["nvdec_decode_ok"] = dec.returncode == 0
        if not out["nvdec_decode_ok"]:
            out["nvdec_error"] = dec.stderr.decode("utf-8", "ignore").strip()[-400:] or f"rc={dec.returncode}"
    except subprocess.TimeoutExpired:
        out["nvdec_error"] = "timeout"
    return out


def detect_hevc_backend(preferred: str = "auto") -> str:
    """Resolve hardware HEVC backend ('videotoolbox', 'nvenc', or 'cpu')."""
    if preferred not in ("auto", "videotoolbox", "nvenc", "cpu"):
        raise ValueError(f"Unknown backend: {preferred!r}")
    if preferred != "auto":
        return preferred
    avail = available_backends()
    if avail["videotoolbox"]:
        return "videotoolbox"
    if avail["nvenc"]:
        return "nvenc"
    return "cpu"


def inspect_container(blob: bytes) -> dict:
    """Inspect a CTXV01 container header and section byte sizes without decoding."""
    header, payload_a, payload_b = _unpack_container(blob)
    total_raw = header.get("total_bytes")
    return {
        "codec": header.get("codec"),
        "quality": header.get("quality"),
        "backend": header.get("backend"),
        "total_raw_bytes": total_raw,
        "compressed_bytes": len(blob),
        "shell_compressed_bytes": len(payload_a),
        "kv_compressed_bytes": len(payload_b),
        "ratio": round(total_raw / max(1, len(blob)), 3) if total_raw else None,
        "n_blocks": len(header.get("blocks", [])),
        "total_frames": header.get("total_frames"),
        "frame_size": [header.get("width"), header.get("height")] if header.get("width") else None,
    }


def _zstd_compress(data: bytes, level: int = 3) -> bytes:
    if not data:
        return b""
    proc = subprocess.run(
        ["zstd", f"-{level}", "-T0", "-c"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def _zstd_decompress(data: bytes) -> bytes:
    if not data:
        return b""
    proc = subprocess.run(
        ["zstd", "-d", "-T0", "-c"],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def _pack_container(header: dict, payload_a: bytes, payload_b: bytes = b"") -> bytes:
    crc = zlib.crc32(payload_a)
    if payload_b:
        crc = zlib.crc32(payload_b, crc)
    hdr_with_crc = dict(header)
    hdr_with_crc["crc32"] = crc & 0xFFFFFFFF
    hdr_bytes = json.dumps(hdr_with_crc, separators=(",", ":")).encode("utf-8")
    return (
        CONTAINER_MAGIC
        + struct.pack("<IQQ", len(hdr_bytes), len(payload_a), len(payload_b))
        + hdr_bytes
        + payload_a
        + payload_b
    )


def _unpack_container(blob: bytes) -> tuple[dict, bytes, bytes]:
    if not blob.startswith(CONTAINER_MAGIC):
        raise ValueError("Invalid Coldpage slot container magic")
    hdr_len, len_a, len_b = struct.unpack_from("<IQQ", blob, len(CONTAINER_MAGIC))
    pos = len(CONTAINER_MAGIC) + struct.calcsize("<IQQ")
    header = json.loads(blob[pos : pos + hdr_len].decode("utf-8"))
    pos += hdr_len
    payload_a = blob[pos : pos + len_a]
    pos += len_a
    payload_b = blob[pos : pos + len_b]
    expected_crc = header.get("crc32")
    if expected_crc is not None:
        actual_crc = zlib.crc32(payload_a)
        if payload_b:
            actual_crc = zlib.crc32(payload_b, actual_crc)
        if (actual_crc & 0xFFFFFFFF) != int(expected_crc):
            raise ValueError("Slot container CRC32 mismatch (corrupt or truncated archive)")
    return header, payload_a, payload_b


def _extract_lossless_shell(blob: bytes | memoryview, parsed: ParsedSlot) -> tuple[list[list[int]], bytes]:
    spans = parsed.lossless_segments(blob)
    view = memoryview(blob)
    raw = b"".join(bytes(view[s:e]) for s, e in spans)
    return [[s, e] for s, e in spans], raw


def _rebuild_from_shell(
    total_bytes: int,
    spans: list[list[int]],
    shell_raw: bytes,
    kv_placements: list[tuple[int, int, bytes]],
) -> bytes:
    out = bytearray(total_bytes)
    cursor = 0
    for start, end in spans:
        seg_len = end - start
        out[start:end] = shell_raw[cursor : cursor + seg_len]
        cursor += seg_len
    for offset, length, data in kv_placements:
        if len(data) != length:
            raise ValueError(f"KV placement mismatch at {offset}: {len(data)} != {length}")
        out[offset : offset + length] = data
    return bytes(out)


# ------------------------------------------------------------------ raw & zstd


def encode_raw(blob: bytes) -> bytes:
    return blob


def decode_raw(blob: bytes) -> bytes:
    return blob


def encode_zstd(blob: bytes, level: int = 3) -> bytes:
    return _pack_container({"codec": "zstd", "level": level}, _zstd_compress(blob, level))


def decode_zstd(blob: bytes) -> bytes:
    header, payload, _ = _unpack_container(blob)
    if header.get("codec") != "zstd":
        raise ValueError(f"Expected zstd container, got {header.get('codec')}")
    return _zstd_decompress(payload)


# ------------------------------------------------------------------ bitplane-zstd (100% lossless)


def encode_bitplane_zstd(blob: bytes, parsed: ParsedSlot | None = None, level: int = 3) -> bytes:
    """Lossless f16 byte-shuffle (separate high sign/exponent bytes from low mantissa bytes) + zstd."""
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=level)

    spans, shell_raw = _extract_lossless_shell(blob, parsed)
    view = memoryview(blob)

    high_parts: list[bytes] = []
    low_parts: list[bytes] = []
    meta_blocks = []
    for blk in blocks:
        raw = np.frombuffer(view[blk.byte_offset : blk.byte_offset + blk.byte_length], dtype=np.uint8)
        pairs = raw.reshape(-1, 2)
        # Little-endian f16: byte 0 = low mantissa, byte 1 = sign + 5-bit exponent + 2-bit mantissa
        low_parts.append(pairs[:, 0].tobytes())
        high_parts.append(pairs[:, 1].tobytes())
        meta_blocks.append([blk.byte_offset, blk.byte_length])

    shuffled_kv = b"".join(high_parts) + b"".join(low_parts)
    header = {
        "codec": "bitplane-zstd",
        "total_bytes": parsed.total_bytes,
        "spans": spans,
        "blocks": meta_blocks,
    }
    return _pack_container(
        header,
        _zstd_compress(shell_raw, level),
        _zstd_compress(shuffled_kv, level),
    )


def decode_bitplane_zstd(blob: bytes) -> bytes:
    header, comp_shell, comp_kv = _unpack_container(blob)
    if header.get("codec") == "zstd":
        return _zstd_decompress(comp_shell)
    if header.get("codec") != "bitplane-zstd":
        raise ValueError(f"Expected bitplane-zstd container, got {header.get('codec')}")

    shell_raw = _zstd_decompress(comp_shell)
    shuffled_kv = _zstd_decompress(comp_kv)
    half = len(shuffled_kv) // 2
    high_all = np.frombuffer(shuffled_kv, dtype=np.uint8, count=half, offset=0)
    low_all = np.frombuffer(shuffled_kv, dtype=np.uint8, count=half, offset=half)

    placements: list[tuple[int, int, bytes]] = []
    elem_cursor = 0
    for offset, length in header["blocks"]:
        n_elem = length // 2
        rebuilt = np.empty((n_elem, 2), dtype=np.uint8)
        rebuilt[:, 0] = low_all[elem_cursor : elem_cursor + n_elem]
        rebuilt[:, 1] = high_all[elem_cursor : elem_cursor + n_elem]
        placements.append((offset, length, rebuilt.tobytes()))
        elem_cursor += n_elem

    return _rebuild_from_shell(header["total_bytes"], header["spans"], shell_raw, placements)


# ------------------------------------------------------------------ q8-zstd (per-channel int8)


def encode_q8_zstd(blob: bytes, parsed: ParsedSlot | None = None, level: int = 3) -> bytes:
    """Per-channel symmetric int8 quantization of f16 KV blocks + zstd."""
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=level)

    spans, shell_raw = _extract_lossless_shell(blob, parsed)
    scales_parts: list[bytes] = []
    quant_parts: list[bytes] = []
    meta_blocks = []

    for blk in blocks:
        arr = blk.as_f16_array(blob).astype(np.float32)  # (R, C)
        chan_max = np.max(np.abs(arr), axis=0)  # (C,)
        scales = np.where(chan_max > 0, chan_max / 127.0, 1.0).astype("<f2")
        inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
        q = np.clip(np.rint(arr * inv_scale[None, :]), -127, 127).astype(np.int8)
        scales_parts.append(scales.tobytes())
        quant_parts.append(q.tobytes())
        meta_blocks.append([blk.byte_offset, blk.byte_length, blk.rows, blk.cols_f16])

    kv_payload = b"".join(scales_parts) + b"".join(quant_parts)
    header = {
        "codec": "q8-zstd",
        "total_bytes": parsed.total_bytes,
        "spans": spans,
        "blocks": meta_blocks,
        "scales_bytes": sum(len(s) for s in scales_parts),
    }
    return _pack_container(
        header,
        _zstd_compress(shell_raw, level),
        _zstd_compress(kv_payload, level),
    )


def decode_q8_zstd(blob: bytes, *, out_path: Path | None = None) -> bytes:
    header, comp_shell, comp_kv = _unpack_container(blob)
    if header.get("codec") == "zstd":
        raw = _zstd_decompress(comp_shell)
        if out_path is not None:
            out_path.write_bytes(raw)
            return b""
        return raw
    if header.get("codec") != "q8-zstd":
        raise ValueError(f"Expected q8-zstd container, got {header.get('codec')}")

    shell_raw = _zstd_decompress(comp_shell)
    kv_payload = _zstd_decompress(comp_kv)
    scales_buf = memoryview(kv_payload)[: header["scales_bytes"]]
    quant_buf = memoryview(kv_payload)[header["scales_bytes"] :]

    mm_file = mm_obj = out_buf = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mm_file = out_path.open("w+b")
        mm_file.truncate(header["total_bytes"])
        mm_obj = mmap.mmap(mm_file.fileno(), header["total_bytes"], access=mmap.ACCESS_WRITE)
        out_view = memoryview(mm_obj)
    else:
        out_buf = bytearray(header["total_bytes"])
        out_view = memoryview(out_buf)

    try:
        cursor = 0
        for start, end in header["spans"]:
            seg_len = end - start
            out_view[start:end] = shell_raw[cursor : cursor + seg_len]
            cursor += seg_len
        s_pos = 0
        q_pos = 0
        for offset, length, rows, cols in header["blocks"]:
            scales = np.frombuffer(scales_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
            s_pos += cols * 2
            q = np.frombuffer(quant_buf[q_pos : q_pos + rows * cols], dtype=np.int8).reshape(rows, cols)
            q_pos += rows * cols
            f16 = (q.astype(np.float32) * scales[None, :]).astype("<f2")
            out_view[offset : offset + length] = memoryview(f16).cast("B")
    finally:
        out_view.release()
        if mm_obj is not None:
            mm_obj.flush()
            mm_obj.close()
        if mm_file is not None:
            mm_file.close()

    if out_path is not None:
        return b""
    assert out_buf is not None
    return bytes(out_buf)


# ------------------------------------------------------------------ lut4-zstd (16-level non-uniform LUT)


def encode_lut4_zstd(blob: bytes, parsed: ParsedSlot | None = None, level: int = 3) -> bytes:
    """Per-channel scaled, 16-level non-uniform quantile LUT (4-bit palette per block) + zstd.

    Inspired by E-Ink 16-grayscale waveform LUTs: concentrates levels where KV mass lives
    while keeping per-channel outlier scales exact in f16, packing two 4-bit indices per byte.
    """
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=level)

    spans, shell_raw = _extract_lossless_shell(blob, parsed)
    scales_parts: list[bytes] = []
    luts_parts: list[bytes] = []
    packed_parts: list[bytes] = []
    meta_blocks = []

    q_grid = np.linspace(1.0 / 32.0, 31.0 / 32.0, 16, dtype=np.float32)

    for blk in blocks:
        arr = blk.as_f16_array(blob).astype(np.float32)  # (R, C)
        rows, cols = arr.shape
        chan_max = np.max(np.abs(arr), axis=0)
        scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
        inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
        norm = np.clip(arr * inv_scale[None, :], -1.0, 1.0)

        # Build a 16-entry non-uniform LUT adapted to this block's empirical distribution
        flat = norm.ravel()
        stride = max(1, flat.size // 65536)
        lut = np.quantile(flat[::stride], q_grid).astype("<f2")
        lut_f32 = lut.astype(np.float32)
        mids = 0.5 * (lut_f32[:-1] + lut_f32[1:])

        idx = np.searchsorted(mids, flat).astype(np.uint8)
        if idx.size % 2 == 1:
            idx = np.concatenate([idx, np.zeros(1, dtype=np.uint8)])
        packed = ((idx[0::2] << 4) | idx[1::2]).astype(np.uint8)

        scales_parts.append(scales.tobytes())
        luts_parts.append(lut.tobytes())
        packed_parts.append(packed.tobytes())
        meta_blocks.append([blk.byte_offset, blk.byte_length, rows, cols, len(packed)])

    scales_raw = b"".join(scales_parts)
    luts_raw = b"".join(luts_parts)
    packed_raw = b"".join(packed_parts)
    header = {
        "codec": "lut4-zstd",
        "total_bytes": parsed.total_bytes,
        "spans": spans,
        "blocks": meta_blocks,
        "scales_bytes": len(scales_raw),
        "luts_bytes": len(luts_raw),
    }
    return _pack_container(
        header,
        _zstd_compress(shell_raw, level),
        _zstd_compress(scales_raw + luts_raw + packed_raw, level),
    )


def decode_lut4_zstd(blob: bytes) -> bytes:
    header, comp_shell, comp_kv = _unpack_container(blob)
    if header.get("codec") == "zstd":
        return _zstd_decompress(comp_shell)
    if header.get("codec") != "lut4-zstd":
        raise ValueError(f"Expected lut4-zstd container, got {header.get('codec')}")

    shell_raw = _zstd_decompress(comp_shell)
    kv_payload = _zstd_decompress(comp_kv)
    s_end = header["scales_bytes"]
    l_end = s_end + header["luts_bytes"]
    scales_buf = memoryview(kv_payload)[:s_end]
    luts_buf = memoryview(kv_payload)[s_end:l_end]
    packed_buf = memoryview(kv_payload)[l_end:]

    placements: list[tuple[int, int, bytes]] = []
    s_pos = 0
    l_pos = 0
    p_pos = 0
    for offset, length, rows, cols, packed_len in header["blocks"]:
        scales = np.frombuffer(scales_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
        s_pos += cols * 2
        lut = np.frombuffer(luts_buf[l_pos : l_pos + 16 * 2], dtype="<f2").astype(np.float32)
        l_pos += 16 * 2
        packed = np.frombuffer(packed_buf[p_pos : p_pos + packed_len], dtype=np.uint8)
        p_pos += packed_len

        n_elem = rows * cols
        idx = np.empty(packed.size * 2, dtype=np.uint8)
        idx[0::2] = packed >> 4
        idx[1::2] = packed & 0x0F
        vals = lut[idx[:n_elem]].reshape(rows, cols)
        f16 = (vals * scales[None, :]).astype("<f2")
        placements.append((offset, length, f16.tobytes()))

    return _rebuild_from_shell(header["total_bytes"], header["spans"], shell_raw, placements)


# ------------------------------------------------------------------ lut4-modos (regional precision + dithering)


def encode_lut4_modos(
    blob: bytes,
    parsed: ParsedSlot | None = None,
    *,
    keep_sinks: int = 8,
    keep_tail: int = 128,
    dither: bool = True,
    level: int = 3,
) -> bytes:
    """Modos-inspired regional mixed-precision + unbiased dithered 4-bit LUT codec.

    - First `keep_sinks` tokens (attention sinks) and last `keep_tail` tokens (recent working
      context) stay bit-exact f16 (regional GC16 mode).
    - Middle bulk tokens use per-channel scaling + 16-level empirical quantile LUT with
      unbiased stochastic dithering so expected attention dot products stay unbiased.
    """
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=level)

    spans, shell_raw = _extract_lossless_shell(blob, parsed)
    rng = np.random.default_rng(1337)
    q_grid = np.linspace(1.0 / 32.0, 31.0 / 32.0, 16, dtype=np.float32)

    verbatim_parts: list[bytes] = []
    scales_parts: list[bytes] = []
    luts_parts: list[bytes] = []
    packed_parts: list[bytes] = []
    meta_blocks = []

    for blk in blocks:
        arr_f16 = blk.as_f16_array(blob)  # (R, C) <f2
        rows, cols = arr_f16.shape
        # Only split along rows when not transposed and enough rows exist for a middle bulk
        if blk.transposed or rows <= keep_sinks + keep_tail + 16:
            raw_v = arr_f16.tobytes()
            verbatim_parts.append(raw_v)
            meta_blocks.append(
                {
                    "offset": blk.byte_offset,
                    "length": blk.byte_length,
                    "rows": rows,
                    "cols": cols,
                    "mode": "verbatim",
                    "v_len": len(raw_v),
                }
            )
            continue

        sinks_raw = arr_f16[:keep_sinks, :].tobytes()
        tail_raw = arr_f16[rows - keep_tail :, :].tobytes()
        verbatim_parts.append(sinks_raw)
        verbatim_parts.append(tail_raw)

        mid = arr_f16[keep_sinks : rows - keep_tail, :].astype(np.float32)
        chan_max = np.max(np.abs(mid), axis=0)
        scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
        inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
        norm = np.clip(mid * inv_scale[None, :], -1.0, 1.0)

        flat = norm.ravel()
        stride = max(1, flat.size // 65536)
        lut = np.quantile(flat[::stride], q_grid).astype("<f2")
        lut_f32 = lut.astype(np.float32)

        if dither:
            # Unbiased stochastic dithering between adjacent LUT levels l[lo] <= x <= l[hi]
            hi = np.clip(np.searchsorted(lut_f32, flat, side="right"), 1, 15)
            lo = hi - 1
            l_lo = lut_f32[lo]
            l_hi = lut_f32[hi]
            denom = np.maximum(l_hi - l_lo, 1e-7)
            prob_hi = np.clip((flat - l_lo) / denom, 0.0, 1.0)
            u = rng.random(flat.size, dtype=np.float32)
            idx = np.where(u < prob_hi, hi, lo).astype(np.uint8)
        else:
            mids = 0.5 * (lut_f32[:-1] + lut_f32[1:])
            idx = np.searchsorted(mids, flat).astype(np.uint8)

        if idx.size % 2 == 1:
            idx = np.concatenate([idx, np.zeros(1, dtype=np.uint8)])
        packed = ((idx[0::2] << 4) | idx[1::2]).astype(np.uint8)

        scales_parts.append(scales.tobytes())
        luts_parts.append(lut.tobytes())
        packed_parts.append(packed.tobytes())
        meta_blocks.append(
            {
                "offset": blk.byte_offset,
                "length": blk.byte_length,
                "rows": rows,
                "cols": cols,
                "mode": "mixed",
                "sinks": keep_sinks,
                "tail": keep_tail,
                "sinks_len": len(sinks_raw),
                "tail_len": len(tail_raw),
                "packed_len": len(packed),
            }
        )

    verbatim_raw = b"".join(verbatim_parts)
    scales_raw = b"".join(scales_parts)
    luts_raw = b"".join(luts_parts)
    packed_raw = b"".join(packed_parts)
    header = {
        "codec": "lut4-modos",
        "total_bytes": parsed.total_bytes,
        "spans": spans,
        "blocks": meta_blocks,
        "verbatim_bytes": len(verbatim_raw),
        "scales_bytes": len(scales_raw),
        "luts_bytes": len(luts_raw),
    }
    return _pack_container(
        header,
        _zstd_compress(shell_raw, level),
        _zstd_compress(verbatim_raw + scales_raw + luts_raw + packed_raw, level),
    )


def decode_lut4_modos(blob: bytes) -> bytes:
    header, comp_shell, comp_kv = _unpack_container(blob)
    if header.get("codec") == "zstd":
        return _zstd_decompress(comp_shell)
    if header.get("codec") != "lut4-modos":
        raise ValueError(f"Expected lut4-modos container, got {header.get('codec')}")

    shell_raw = _zstd_decompress(comp_shell)
    kv_payload = _zstd_decompress(comp_kv)
    v_end = header["verbatim_bytes"]
    s_end = v_end + header["scales_bytes"]
    l_end = s_end + header["luts_bytes"]

    v_buf = memoryview(kv_payload)[:v_end]
    s_buf = memoryview(kv_payload)[v_end:s_end]
    l_buf = memoryview(kv_payload)[s_end:l_end]
    p_buf = memoryview(kv_payload)[l_end:]

    placements: list[tuple[int, int, bytes]] = []
    v_pos = s_pos = l_pos = p_pos = 0
    for meta in header["blocks"]:
        if meta["mode"] == "verbatim":
            v_len = meta["v_len"]
            placements.append((meta["offset"], meta["length"], bytes(v_buf[v_pos : v_pos + v_len])))
            v_pos += v_len
            continue

        rows, cols = meta["rows"], meta["cols"]
        sinks_len = meta["sinks_len"]
        tail_len = meta["tail_len"]
        sinks_bytes = bytes(v_buf[v_pos : v_pos + sinks_len])
        v_pos += sinks_len
        tail_bytes = bytes(v_buf[v_pos : v_pos + tail_len])
        v_pos += tail_len

        scales = np.frombuffer(s_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
        s_pos += cols * 2
        lut = np.frombuffer(l_buf[l_pos : l_pos + 16 * 2], dtype="<f2").astype(np.float32)
        l_pos += 16 * 2
        packed_len = meta["packed_len"]
        packed = np.frombuffer(p_buf[p_pos : p_pos + packed_len], dtype=np.uint8)
        p_pos += packed_len

        mid_rows = rows - meta["sinks"] - meta["tail"]
        n_elem = mid_rows * cols
        idx = np.empty(packed.size * 2, dtype=np.uint8)
        idx[0::2] = packed >> 4
        idx[1::2] = packed & 0x0F
        mid_f16 = (lut[idx[:n_elem]].reshape(mid_rows, cols) * scales[None, :]).astype("<f2")
        placements.append((meta["offset"], meta["length"], sinks_bytes + mid_f16.tobytes() + tail_bytes))

    return _rebuild_from_shell(header["total_bytes"], header["spans"], shell_raw, placements)


# ------------------------------------------------------------------ lut4-errdiff (temporal error diffusion)


def encode_lut4_errdiff(
    blob: bytes,
    parsed: ParsedSlot | None = None,
    *,
    diffusion: float = 0.75,
    reset_period: int = 64,
    keep_sinks: int = 8,
    level: int = 3,
) -> bytes:
    """Temporal 1D error-diffusion along the token axis (E-Ink Floyd-Steinberg twist for KV).

    Diffuses each token's 4-bit quantization residual forward into token t+1 (vectorized across
    all channels simultaneously), resetting every `reset_period` tokens (anti-ghosting anchor)
    so rounding errors cancel across adjacent tokens inside attention weighted sums.
    """
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=level)

    spans, shell_raw = _extract_lossless_shell(blob, parsed)
    q_grid = np.linspace(1.0 / 32.0, 31.0 / 32.0, 16, dtype=np.float32)

    sinks_parts: list[bytes] = []
    scales_parts: list[bytes] = []
    luts_parts: list[bytes] = []
    packed_parts: list[bytes] = []
    meta_blocks = []

    for blk in blocks:
        arr_f16 = blk.as_f16_array(blob)
        rows, cols = arr_f16.shape
        s_rows = min(keep_sinks, rows) if not blk.transposed else 0
        sinks_raw = arr_f16[:s_rows, :].tobytes() if s_rows > 0 else b""
        sinks_parts.append(sinks_raw)

        body = arr_f16[s_rows:, :].astype(np.float32)
        b_rows = body.shape[0]
        if b_rows == 0:
            meta_blocks.append(
                {
                    "offset": blk.byte_offset,
                    "length": blk.byte_length,
                    "rows": rows,
                    "cols": cols,
                    "sinks": s_rows,
                    "sinks_len": len(sinks_raw),
                    "packed_len": 0,
                }
            )
            continue

        chan_max = np.max(np.abs(body), axis=0)
        scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
        inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
        norm = np.clip(body * inv_scale[None, :], -1.0, 1.0)

        flat = norm.ravel()
        stride = max(1, flat.size // 65536)
        lut = np.quantile(flat[::stride], q_grid).astype("<f2")
        lut_f32 = lut.astype(np.float32)
        mids = 0.5 * (lut_f32[:-1] + lut_f32[1:])

        # Temporal 1D error-diffusion along token axis.
        # Vectorized across all reset-period chunks simultaneously (bit-exact with sequential loop
        # whenever reset_period > 0: only `reset_period` iterations instead of `b_rows`!).
        if reset_period > 0:
            n_chunks = math.ceil(b_rows / reset_period)
            pad_rows = n_chunks * reset_period - b_rows
            if pad_rows > 0:
                norm_pad = np.pad(norm, ((0, pad_rows), (0, 0)), mode="constant")
            else:
                norm_pad = norm
            chunks = norm_pad.reshape(n_chunks, reset_period, cols)
            idx_chunks = np.empty((n_chunks, reset_period, cols), dtype=np.uint8)
            err = np.zeros((n_chunks, cols), dtype=np.float32)
            for step in range(reset_period):
                target = np.clip(chunks[:, step, :] + diffusion * err, -1.0, 1.0)
                q_idx = np.searchsorted(mids, target).astype(np.uint8)
                idx_chunks[:, step, :] = q_idx
                err = target - lut_f32[q_idx]
            idx_mat = idx_chunks.reshape(n_chunks * reset_period, cols)[:b_rows]
        else:
            idx_mat = np.empty((b_rows, cols), dtype=np.uint8)
            err = np.zeros(cols, dtype=np.float32)
            for t in range(b_rows):
                target = np.clip(norm[t] + diffusion * err, -1.0, 1.0)
                q_idx = np.searchsorted(mids, target).astype(np.uint8)
                idx_mat[t] = q_idx
                err = target - lut_f32[q_idx]

        idx_flat = idx_mat.ravel()
        if idx_flat.size % 2 == 1:
            idx_flat = np.concatenate([idx_flat, np.zeros(1, dtype=np.uint8)])
        packed = ((idx_flat[0::2] << 4) | idx_flat[1::2]).astype(np.uint8)

        scales_parts.append(scales.tobytes())
        luts_parts.append(lut.tobytes())
        packed_parts.append(packed.tobytes())
        meta_blocks.append(
            {
                "offset": blk.byte_offset,
                "length": blk.byte_length,
                "rows": rows,
                "cols": cols,
                "sinks": s_rows,
                "sinks_len": len(sinks_raw),
                "packed_len": len(packed),
            }
        )

    sinks_all = b"".join(sinks_parts)
    scales_all = b"".join(scales_parts)
    luts_all = b"".join(luts_parts)
    packed_all = b"".join(packed_parts)
    header = {
        "codec": "lut4-errdiff",
        "total_bytes": parsed.total_bytes,
        "spans": spans,
        "blocks": meta_blocks,
        "sinks_bytes": len(sinks_all),
        "scales_bytes": len(scales_all),
        "luts_bytes": len(luts_all),
    }
    return _pack_container(
        header,
        _zstd_compress(shell_raw, level),
        _zstd_compress(sinks_all + scales_all + luts_all + packed_all, level),
    )


def decode_lut4_errdiff(blob: bytes) -> bytes:
    header, comp_shell, comp_kv = _unpack_container(blob)
    if header.get("codec") == "zstd":
        return _zstd_decompress(comp_shell)
    if header.get("codec") != "lut4-errdiff":
        raise ValueError(f"Expected lut4-errdiff container, got {header.get('codec')}")

    shell_raw = _zstd_decompress(comp_shell)
    kv_payload = _zstd_decompress(comp_kv)
    sk_end = header["sinks_bytes"]
    sc_end = sk_end + header["scales_bytes"]
    lu_end = sc_end + header["luts_bytes"]

    sk_buf = memoryview(kv_payload)[:sk_end]
    sc_buf = memoryview(kv_payload)[sk_end:sc_end]
    lu_buf = memoryview(kv_payload)[sc_end:lu_end]
    pk_buf = memoryview(kv_payload)[lu_end:]

    placements: list[tuple[int, int, bytes]] = []
    sk_pos = sc_pos = lu_pos = pk_pos = 0
    for meta in header["blocks"]:
        rows, cols = meta["rows"], meta["cols"]
        sinks_len = meta["sinks_len"]
        sinks_bytes = bytes(sk_buf[sk_pos : sk_pos + sinks_len]) if sinks_len else b""
        sk_pos += sinks_len
        b_rows = rows - meta["sinks"]
        if b_rows == 0:
            placements.append((meta["offset"], meta["length"], sinks_bytes))
            continue

        scales = np.frombuffer(sc_buf[sc_pos : sc_pos + cols * 2], dtype="<f2").astype(np.float32)
        sc_pos += cols * 2
        lut = np.frombuffer(lu_buf[lu_pos : lu_pos + 16 * 2], dtype="<f2").astype(np.float32)
        lu_pos += 16 * 2
        packed_len = meta["packed_len"]
        packed = np.frombuffer(pk_buf[pk_pos : pk_pos + packed_len], dtype=np.uint8)
        pk_pos += packed_len

        n_elem = b_rows * cols
        idx = np.empty(packed.size * 2, dtype=np.uint8)
        idx[0::2] = packed >> 4
        idx[1::2] = packed & 0x0F
        body_f16 = (lut[idx[:n_elem]].reshape(b_rows, cols) * scales[None, :]).astype("<f2")
        placements.append((meta["offset"], meta["length"], sinks_bytes + body_f16.tobytes()))

    return _rebuild_from_shell(header["total_bytes"], header["spans"], shell_raw, placements)


# ------------------------------------------------------------------ progressive (single-file 4b / 8b / f16)


def encode_progressive(blob: bytes, parsed: ParsedSlot | None = None, level: int = 3) -> bytes:
    """Single-file 3-phase progressive slot container (inspired by E-Ink waveform phases).

    Stores KV tensors in 3 independently readable sequential layers inside one file:
      - Phase 1 (4-bit coarse): per-channel 4-bit uniform quant (top nibble of int8)
      - Phase 2 (8-bit refine): lower 4-bit nibble -> exact per-channel int8
      - Phase 3 (f16 exact)   : exact XOR residual vs reconstructed f16 -> 100% bit-exact f16

    Readers can stop after Phase 1 (~25% of file), Phase 2 (~50%), or read all 3 (100% lossless).
    """
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=level)

    spans, shell_raw = _extract_lossless_shell(blob, parsed)
    scales_parts: list[bytes] = []
    hi4_parts: list[bytes] = []
    lo4_parts: list[bytes] = []
    res_hi_parts: list[bytes] = []
    res_lo_parts: list[bytes] = []
    meta_blocks = []

    for blk in blocks:
        arr_f16 = blk.as_f16_array(blob)
        arr_f32 = arr_f16.astype(np.float32)
        rows, cols = arr_f16.shape
        chan_max = np.max(np.abs(arr_f32), axis=0)
        scales = np.where(chan_max > 0, chan_max / 127.0, 1.0).astype("<f2")
        inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)

        # Unsigned 8-bit [0..254] mapped from signed [-127..127] so top 4 bits = coarse 4-bit!
        q8_signed = np.clip(np.rint(arr_f32 * inv_scale[None, :]), -127, 127).astype(np.int16)
        u8 = (q8_signed + 127).astype(np.uint8).ravel()
        if u8.size % 2 == 1:
            u8 = np.concatenate([u8, np.zeros(1, dtype=np.uint8)])

        hi_nib = u8 >> 4
        lo_nib = u8 & 0x0F
        hi_packed = ((hi_nib[0::2] << 4) | hi_nib[1::2]).astype(np.uint8)
        lo_packed = ((lo_nib[0::2] << 4) | lo_nib[1::2]).astype(np.uint8)

        # Exact XOR residual between true f16 bits and q8-reconstructed f16 bits (shuffled high/low bytes)
        recon_f16 = (q8_signed.astype(np.float32) * scales.astype(np.float32)[None, :]).astype("<f2")
        xor_u16 = np.bitwise_xor(arr_f16.view(np.uint16), recon_f16.view(np.uint16))
        xor_bytes = xor_u16.view(np.uint8).reshape(-1, 2)
        res_lo_parts.append(xor_bytes[:, 0].tobytes())
        res_hi_parts.append(xor_bytes[:, 1].tobytes())

        scales_parts.append(scales.tobytes())
        hi4_parts.append(hi_packed.tobytes())
        lo4_parts.append(lo_packed.tobytes())
        meta_blocks.append([blk.byte_offset, blk.byte_length, rows, cols, len(hi_packed)])

    p1 = _zstd_compress(b"".join(scales_parts) + b"".join(hi4_parts), level)
    p2 = _zstd_compress(b"".join(lo4_parts), level)
    p3 = _zstd_compress(b"".join(res_hi_parts) + b"".join(res_lo_parts), level)

    header = {
        "codec": "progressive",
        "total_bytes": parsed.total_bytes,
        "spans": spans,
        "blocks": meta_blocks,
        "scales_bytes": sum(len(s) for s in scales_parts),
        "phase_sizes": [len(p1), len(p2), len(p3)],
    }
    return _pack_container(header, _zstd_compress(shell_raw, level), p1 + p2 + p3)


def decode_progressive(blob: bytes, *, precision: str = "f16") -> bytes:
    """Decode a progressive slot container at '4bit', '8bit', or 'f16' (bit-exact) precision."""
    if precision not in ("4bit", "8bit", "f16"):
        raise ValueError("precision must be '4bit', '8bit', or 'f16'")
    header, comp_shell, phases = _unpack_container(blob)
    if header.get("codec") == "zstd":
        return _zstd_decompress(comp_shell)
    if header.get("codec") != "progressive":
        raise ValueError(f"Expected progressive container, got {header.get('codec')}")

    shell_raw = _zstd_decompress(comp_shell)
    sz1, sz2, sz3 = header["phase_sizes"]

    # Phase 1 is always read (4-bit coarse)
    p1_raw = _zstd_decompress(phases[:sz1])
    s_bytes = header["scales_bytes"]
    s_buf = memoryview(p1_raw)[:s_bytes]
    hi_buf = memoryview(p1_raw)[s_bytes:]

    lo_buf = memoryview(_zstd_decompress(phases[sz1 : sz1 + sz2])) if precision in ("8bit", "f16") else None
    p3_raw = _zstd_decompress(phases[sz1 + sz2 : sz1 + sz2 + sz3]) if precision == "f16" else None
    res_hi = res_lo = None
    if p3_raw is not None:
        half = len(p3_raw) // 2
        res_hi = np.frombuffer(p3_raw, dtype=np.uint8, count=half, offset=0)
        res_lo = np.frombuffer(p3_raw, dtype=np.uint8, count=half, offset=half)

    placements: list[tuple[int, int, bytes]] = []
    s_pos = p_pos = elem_pos = 0
    for offset, length, rows, cols, packed_len in header["blocks"]:
        scales = np.frombuffer(s_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
        s_pos += cols * 2
        hi_pk = np.frombuffer(hi_buf[p_pos : p_pos + packed_len], dtype=np.uint8)
        n_elem = rows * cols
        hi_nib = np.empty(hi_pk.size * 2, dtype=np.uint8)
        hi_nib[0::2] = hi_pk >> 4
        hi_nib[1::2] = hi_pk & 0x0F

        if precision == "4bit":
            # Midpoint of each 16-wide bucket: (hi << 4) + 8
            u8 = np.minimum((hi_nib[:n_elem] << 4) + 8, 254)
        else:
            lo_pk = np.frombuffer(lo_buf[p_pos : p_pos + packed_len], dtype=np.uint8)
            lo_nib = np.empty(lo_pk.size * 2, dtype=np.uint8)
            lo_nib[0::2] = lo_pk >> 4
            lo_nib[1::2] = lo_pk & 0x0F
            u8 = (hi_nib[:n_elem] << 4) | lo_nib[:n_elem]
        p_pos += packed_len

        q8_signed = u8.astype(np.int16) - 127
        recon_f16 = (q8_signed.reshape(rows, cols).astype(np.float32) * scales[None, :]).astype("<f2")

        if precision == "f16":
            xor_bytes = np.empty((n_elem, 2), dtype=np.uint8)
            xor_bytes[:, 0] = res_lo[elem_pos : elem_pos + n_elem]
            xor_bytes[:, 1] = res_hi[elem_pos : elem_pos + n_elem]
            xor_u16 = xor_bytes.view(np.uint16).reshape(rows, cols)
            exact_f16 = np.bitwise_xor(recon_f16.view(np.uint16), xor_u16).view("<f2")
            placements.append((offset, length, exact_f16.tobytes()))
        else:
            placements.append((offset, length, recon_f16.tobytes()))
        elem_pos += n_elem

    return _rebuild_from_shell(header["total_bytes"], header["spans"], shell_raw, placements)


# ------------------------------------------------------------------ q4-block32-zstd (GGML Q4_0 offline baseline)


def encode_q4_block32_zstd(
    blob: bytes,
    parsed: ParsedSlot | None = None,
    *,
    zstd_level: int = 3,
    compress_nibbles: bool = True,
) -> bytes:
    """Offline GGML-style block-32 symmetric 4-bit quantization (Q4_0 math) + zstd.

    Set `compress_nibbles=False` for faster restore when skipping zstd on packed 4-bit nibbles.
    """
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=zstd_level)

    spans, shell_raw = _extract_lossless_shell(blob, parsed)
    scales_parts: list[bytes] = []
    packed_parts: list[bytes] = []
    block_meta: list[dict] = []

    for blk in blocks:
        arr = blk.as_f16_array(blob).astype(np.float32)  # (R, C)
        rows, cols = arr.shape
        flat = arr.reshape(-1)
        n_elem = flat.size
        pad = (-n_elem) % 32
        if pad:
            flat = np.pad(flat, (0, pad), mode="constant")
        groups = flat.reshape(-1, 32)  # (G, 32)
        gmax = np.max(np.abs(groups), axis=1)  # (G,)
        scales = np.where(gmax > 0, gmax / 7.5, 1.0).astype("<f2")
        inv_s = np.where(gmax > 0, 1.0 / scales.astype(np.float32), 0.0)
        q4 = np.clip(np.rint(groups * inv_s[:, None]), -8, 7).astype(np.int16) + 8  # [0..15]
        q4_u8 = q4.reshape(-1).astype(np.uint8)
        packed = ((q4_u8[0::2] << 4) | q4_u8[1::2]).astype(np.uint8)

        scales_parts.append(scales.tobytes())
        packed_parts.append(packed.tobytes())
        block_meta.append(
            {
                "offset": blk.byte_offset,
                "length": blk.byte_length,
                "rows": rows,
                "cols": cols,
                "n_groups": int(groups.shape[0]),
            }
        )

    scales_raw = b"".join(scales_parts)
    packed_raw = b"".join(packed_parts)
    comp_shell = _zstd_compress(struct.pack("<Q", len(shell_raw)) + shell_raw + scales_raw, level=zstd_level)
    comp_kv = _zstd_compress(packed_raw, level=zstd_level) if compress_nibbles else packed_raw
    header = {
        "codec": "q4-block32-zstd",
        "kv_raw": not compress_nibbles,
        "total_bytes": parsed.total_bytes,
        "spans": spans,
        "blocks": block_meta,
    }
    return _pack_container(header, comp_shell, comp_kv)


def decode_q4_block32_zstd(blob: bytes, *, out_path: Path | None = None) -> bytes:
    header, comp_shell, comp_kv = _unpack_container(blob)
    if header.get("codec") == "zstd":
        raw = _zstd_decompress(comp_shell)
        if out_path is not None:
            out_path.write_bytes(raw)
            return b""
        return raw
    if header.get("codec") != "q4-block32-zstd":
        raise ValueError(f"Expected q4-block32-zstd container, got {header.get('codec')}")

    lossless_raw = _zstd_decompress(comp_shell)
    shell_len = struct.unpack_from("<Q", lossless_raw, 0)[0]
    shell_raw = lossless_raw[8 : 8 + shell_len]
    scales_buf = memoryview(lossless_raw)[8 + shell_len :]
    packed_buf = memoryview(comp_kv) if header.get("kv_raw", False) else memoryview(_zstd_decompress(comp_kv))

    mm_file = mm_obj = out_buf = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mm_file = out_path.open("w+b")
        mm_file.truncate(header["total_bytes"])
        mm_obj = mmap.mmap(mm_file.fileno(), header["total_bytes"], access=mmap.ACCESS_WRITE)
        out_view = memoryview(mm_obj)
    else:
        out_buf = bytearray(header["total_bytes"])
        out_view = memoryview(out_buf)

    try:
        cursor = 0
        for start, end in header["spans"]:
            seg_len = end - start
            out_view[start:end] = shell_raw[cursor : cursor + seg_len]
            cursor += seg_len
        s_pos = 0
        p_pos = 0
        for meta in header["blocks"]:
            rows, cols, n_groups = meta["rows"], meta["cols"], meta["n_groups"]
            scales = np.frombuffer(scales_buf[s_pos : s_pos + n_groups * 2], dtype="<f2").astype(np.float32)
            s_pos += n_groups * 2
            packed_len = n_groups * 16  # 32 nibbles = 16 bytes per group
            pk = np.frombuffer(packed_buf[p_pos : p_pos + packed_len], dtype=np.uint8)
            p_pos += packed_len
            q4 = np.empty(n_groups * 32, dtype=np.int16)
            q4[0::2] = (pk >> 4).astype(np.int16) - 8
            q4[1::2] = (pk & 0x0F).astype(np.int16) - 8
            recon = (q4.reshape(n_groups, 32).astype(np.float32) * scales[:, None]).reshape(-1)[: rows * cols]
            f16 = recon.reshape(rows, cols).astype("<f2")
            out_view[meta["offset"] : meta["offset"] + meta["length"]] = memoryview(f16).cast("B")
    finally:
        out_view.release()
        if mm_obj is not None:
            mm_obj.flush()
            mm_obj.close()
        if mm_file is not None:
            mm_file.close()

    if out_path is not None:
        return b""
    assert out_buf is not None
    return bytes(out_buf)


# ------------------------------------------------------------------ hevc10 (Apple Media Engine)


def _pad64(n: int, minimum: int = 64) -> int:
    return max(minimum, ((n + 63) // 64) * 64)


def _choose_hevc_frame_dims(max_cols: int, max_rows: int, frame_h: int = 512) -> tuple[int, int]:
    """Choose 64x64 HEVC CTU-aligned frame dimensions inside Apple Silicon's ~0.65 MPix sweet spot."""
    width = _pad64(max_cols, minimum=64)
    # Keep width * height <= 655,360 (512x1280 / 1024x640 / 2048x320) to avoid the 3.3x
    # hardware decoder throughput cliff on oversized single frames.
    sweet_h = max(64, (655360 // width // 64) * 64)
    height = _pad64(min(frame_h, sweet_h, max_rows), minimum=64)
    return width, height


def _pack_blocks_to_p010_frames(
    blob: bytes | memoryview, blocks: list[KVBlock], frame_h: int = 512
) -> tuple[int, int, list[dict], bytes, bytes]:
    """Normalize f16 KV blocks per channel and pack strictly into 10-bit Y-plane p010le frames."""
    max_cols = max(b.cols_f16 for b in blocks)
    max_rows = max(b.rows for b in blocks)
    width, height = _choose_hevc_frame_dims(max_cols, max_rows, frame_h=frame_h)

    # Neutral UV plane for p010le: (height // 2) x width uint16 all set to 512 << 6 (0x8000)
    neutral_uv = np.full((height // 2, width), 512 << 6, dtype="<u2").tobytes()

    scales_parts: list[bytes] = []
    frame_parts: list[bytes] = []
    block_meta: list[dict] = []
    frame_cursor = 0

    for blk in blocks:
        arr = blk.as_f16_array(blob).astype(np.float32)  # (R, C)
        rows, cols = arr.shape
        chan_max = np.max(np.abs(arr), axis=0)  # (C,)
        scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
        inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
        norm = np.clip(arr * inv_scale[None, :], -1.0, 1.0)

        # Map [-1, 1] -> safe 10-bit luma [64, 940], then shift left 6 bits for p010le
        y10 = np.clip(np.rint(norm * LUMA10_HALF + LUMA10_CENTER), 0, 1023).astype(np.uint16)
        y_p010 = (y10 << 6).astype("<u2")

        n_frames = max(1, math.ceil(rows / height))
        for f_idx in range(n_frames):
            r0 = f_idx * height
            r1 = min(rows, r0 + height)
            y_frame = np.full((height, width), int(LUMA10_CENTER) << 6, dtype="<u2")
            y_frame[: r1 - r0, :cols] = y_p010[r0:r1, :]
            frame_parts.append(y_frame.tobytes())
            frame_parts.append(neutral_uv)

        scales_parts.append(scales.tobytes())
        block_meta.append(
            {
                "offset": blk.byte_offset,
                "length": blk.byte_length,
                "rows": rows,
                "cols": cols,
                "frame_start": frame_cursor,
                "n_frames": n_frames,
            }
        )
        frame_cursor += n_frames

    return width, height, block_meta, b"".join(scales_parts), b"".join(frame_parts)


def _hevc_encode_cmd(width: int, height: int, quality: int, backend: str) -> list[str]:
    base = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "p010le",
        "-color_range",
        "pc",
        "-s",
        f"{width}x{height}",
        "-r",
        "30",
        "-i",
        "pipe:0",
    ]
    if backend == "videotoolbox":
        enc = [
            "-c:v",
            "hevc_videotoolbox",
            "-profile:v",
            "main10",
            "-bf",
            "0",
            "-color_range",
            "pc",
            "-q:v",
            str(int(quality)),
            "-allow_sw",
            "0",
        ]
    elif backend == "nvenc":
        # Map VideoToolbox quality [0..100] -> NVENC constant QP [51..6] (q65 -> QP 22).
        # Use constqp rather than vbr/-cq so NVENC never clamps to its default VBR bitrate cap.
        qp = max(6, min(51, round(51.0 - float(quality) * 0.45)))
        enc = [
            "-c:v",
            "hevc_nvenc",
            "-profile:v",
            "main10",
            "-bf",
            "0",
            "-color_range",
            "pc",
            "-rc",
            "constqp",
            "-qp",
            str(qp),
            "-preset",
            "p4",
        ]
    elif backend == "cpu":
        crf = max(6, min(51, round(51.0 - float(quality) * 0.45)))
        enc = [
            "-c:v",
            "libx265",
            "-profile:v",
            "main10",
            "-bf",
            "0",
            "-color_range",
            "pc",
            "-crf",
            str(crf),
            "-preset",
            "fast",
        ]
    else:
        raise ValueError(f"Unsupported HEVC backend: {backend!r}")
    return [*base, *enc, "-f", "hevc", "pipe:1"]


def _hevc_decode_cmd(backend: str) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if backend == "videotoolbox":
        cmd.extend(["-hwaccel", "videotoolbox"])
    elif backend == "nvenc":
        cmd.extend(["-hwaccel", "cuda"])
    cmd.extend(["-f", "hevc", "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "p010le", "pipe:1"])
    return cmd


def encode_hevc10(
    blob: bytes,
    parsed: ParsedSlot | None = None,
    *,
    quality: int = 65,
    frame_h: int = 512,
    sink_tokens: int = 4,
    per_tile_scales: bool = True,
    zstd_level: int = 3,
    backend: str = "auto",
    save_video_path: Path | None = None,
    use_native: bool = True,
) -> bytes:
    """Encode f16 KV blocks as 10-bit monochrome HEVC frames on hardware Media Engine / NVENC.

    Preserves the first `sink_tokens` (BOS / attention sinks) bit-exact in F16, uses full-range
    10-bit luma ([0..1023]), aligns frames to 64x64 HEVC CTUs inside Apple Silicon's 0.65 MPix
    sweet spot, and uses the native macOS VideoToolbox library when available (zero ffmpeg/pipes).
    """
    parsed = parsed or parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    if not blocks:
        return encode_zstd(blob, level=zstd_level)

    resolved_backend = detect_hevc_backend(backend)
    spans, shell_raw = _extract_lossless_shell(blob, parsed)

    max_cols = max(b.cols_f16 for b in blocks)
    max_rows = max(b.rows for b in blocks)
    width, height = _choose_hevc_frame_dims(max_cols, max_rows, frame_h=frame_h)

    scales_parts: list[bytes] = []
    sink_parts: list[bytes] = []
    block_meta: list[dict] = []
    frame_cursor = 0
    used_native_vt = False

    if resolved_backend == "videotoolbox" and use_native and native_videotoolbox_available():
        # Fast native macOS VideoToolbox path: build (N, H, W) uint16 [0..1023] directly in RAM,
        # force IDR keyframes at every KV-block boundary (preventing cross-layer P-frame drift),
        # and encode across 2 hardware Media Engine threads with zero ffmpeg/pipe/UV overhead.
        total_frames_est = 0
        for blk in blocks:
            sink_r = sink_tokens if (sink_tokens > 0 and not blk.transposed and blk.rows > sink_tokens) else 0
            total_frames_est += max(1, math.ceil((blk.rows - sink_r) / height))

        y_stack = np.full((total_frames_est, height, width), int(round(LUMA10_FULL_CENTER)), dtype="<u2")
        kf_flags = np.zeros(total_frames_est, dtype=np.uint8)

        for blk in blocks:
            raw_f16 = blk.as_f16_array(blob)
            rows, cols = raw_f16.shape
            sink_r = sink_tokens if (sink_tokens > 0 and not blk.transposed and rows > sink_tokens) else 0
            if sink_r > 0:
                sink_parts.append(raw_f16[:sink_r, :].tobytes())
                body = raw_f16[sink_r:, :].astype(np.float32)
            else:
                body = raw_f16.astype(np.float32)

            body_rows = body.shape[0]
            n_frames = max(1, math.ceil(body_rows / height))
            kf_flags[frame_cursor] = 1

            if not per_tile_scales:
                chan_max = np.max(np.abs(body), axis=0)
                scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
                inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
                norm = np.clip(body * inv_scale[None, :], -1.0, 1.0)
                y10 = np.clip(np.rint(norm * LUMA10_FULL_HALF + LUMA10_FULL_CENTER), 0, 1023).astype("<u2")
                scales_parts.append(scales.tobytes())
                for f_idx in range(n_frames):
                    r0 = f_idx * height
                    r1 = min(body_rows, r0 + height)
                    y_stack[frame_cursor + f_idx, : r1 - r0, :cols] = y10[r0:r1, :]
            else:
                for f_idx in range(n_frames):
                    r0 = f_idx * height
                    r1 = min(body_rows, r0 + height)
                    tile = body[r0:r1, :]
                    chan_max = np.max(np.abs(tile), axis=0)
                    scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
                    inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
                    norm = np.clip(tile * inv_scale[None, :], -1.0, 1.0)
                    y10 = np.clip(np.rint(norm * LUMA10_FULL_HALF + LUMA10_FULL_CENTER), 0, 1023).astype("<u2")
                    y_stack[frame_cursor + f_idx, : r1 - r0, :cols] = y10
                    scales_parts.append(scales.tobytes())

            block_meta.append(
                {
                    "offset": blk.byte_offset,
                    "length": blk.byte_length,
                    "rows": rows,
                    "cols": cols,
                    "sink_rows": sink_r,
                    "frame_start": frame_cursor,
                    "n_frames": n_frames,
                }
            )
            frame_cursor += n_frames

        hevc_stream = vt_encode_y10(y_stack, quality=quality, keyframe_flags=kf_flags)
        used_native_vt = True
    else:
        neutral_uv = np.full((height // 2, width), 512 << 6, dtype="<u2").tobytes()
        cmd = _hevc_encode_cmd(width, height, quality, resolved_backend)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        write_exc: list[BaseException] = []

        def _feed_frames() -> None:
            nonlocal frame_cursor
            try:
                for blk in blocks:
                    raw_f16 = blk.as_f16_array(blob)
                    rows, cols = raw_f16.shape
                    sink_r = sink_tokens if (sink_tokens > 0 and not blk.transposed and rows > sink_tokens) else 0
                    if sink_r > 0:
                        sink_parts.append(raw_f16[:sink_r, :].tobytes())
                        body = raw_f16[sink_r:, :].astype(np.float32)
                    else:
                        body = raw_f16.astype(np.float32)

                    body_rows = body.shape[0]
                    n_frames = max(1, math.ceil(body_rows / height))

                    if not per_tile_scales:
                        chan_max = np.max(np.abs(body), axis=0)
                        scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
                        inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
                        norm = np.clip(body * inv_scale[None, :], -1.0, 1.0)
                        y10 = np.clip(np.rint(norm * LUMA10_FULL_HALF + LUMA10_FULL_CENTER), 0, 1023).astype(np.uint16)
                        y_p010 = (y10 << 6).astype("<u2")
                        scales_parts.append(scales.tobytes())
                        for f_idx in range(n_frames):
                            r0 = f_idx * height
                            r1 = min(body_rows, r0 + height)
                            y_frame = np.full((height, width), int(round(LUMA10_FULL_CENTER)) << 6, dtype="<u2")
                            y_frame[: r1 - r0, :cols] = y_p010[r0:r1, :]
                            proc.stdin.write(y_frame.tobytes())
                            proc.stdin.write(neutral_uv)
                    else:
                        for f_idx in range(n_frames):
                            r0 = f_idx * height
                            r1 = min(body_rows, r0 + height)
                            tile = body[r0:r1, :]
                            chan_max = np.max(np.abs(tile), axis=0)
                            scales = np.where(chan_max > 0, chan_max, 1.0).astype("<f2")
                            inv_scale = np.where(chan_max > 0, 1.0 / scales.astype(np.float32), 0.0)
                            norm = np.clip(tile * inv_scale[None, :], -1.0, 1.0)
                            y10 = np.clip(np.rint(norm * LUMA10_FULL_HALF + LUMA10_FULL_CENTER), 0, 1023).astype(np.uint16)
                            y_frame = np.full((height, width), int(round(LUMA10_FULL_CENTER)) << 6, dtype="<u2")
                            y_frame[: r1 - r0, :cols] = (y10 << 6).astype("<u2")
                            proc.stdin.write(y_frame.tobytes())
                            proc.stdin.write(neutral_uv)
                            scales_parts.append(scales.tobytes())

                    block_meta.append(
                        {
                            "offset": blk.byte_offset,
                            "length": blk.byte_length,
                            "rows": rows,
                            "cols": cols,
                            "sink_rows": sink_r,
                            "frame_start": frame_cursor,
                            "n_frames": n_frames,
                        }
                    )
                    frame_cursor += n_frames
            except BaseException as exc:
                write_exc.append(exc)
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        feeder = threading.Thread(target=_feed_frames, daemon=True)
        feeder.start()
        hevc_stream = proc.stdout.read()
        stderr_bytes = proc.stderr.read()
        proc.stdout.close()
        proc.stderr.close()
        feeder.join()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"hevc10 ({resolved_backend}) encode failed: {stderr_bytes.decode('utf-8', 'ignore')[:400]}"
            )
        if write_exc:
            raise write_exc[0]

    scales_raw = b"".join(scales_parts)
    sink_raw = b"".join(sink_parts)

    if save_video_path is not None:
        save_video_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-r",
                "30",
                "-f",
                "hevc",
                "-i",
                "pipe:0",
                "-c:v",
                "copy",
                "-tag:v",
                "hvc1",
                str(save_video_path),
            ],
            input=hevc_stream,
            check=True,
        )

    lossless_bundle = _zstd_compress(
        struct.pack("<QQ", len(shell_raw), len(scales_raw)) + shell_raw + scales_raw + sink_raw,
        level=zstd_level,
    )
    header = {
        "codec": "hevc10",
        "backend": resolved_backend,
        "vt_native": used_native_vt,
        "no_bframes": True,
        "luma_range": "full",
        "quality": quality,
        "scale_mode": "per_tile" if per_tile_scales else "global",
        "sink_tokens": sink_tokens,
        "bundle_v": 2,
        "total_bytes": parsed.total_bytes,
        "width": width,
        "height": height,
        "total_frames": sum(m["n_frames"] for m in block_meta),
        "spans": spans,
        "blocks": block_meta,
    }
    return _pack_container(header, lossless_bundle, hevc_stream)


def _read_exact(stream, n: int) -> bytes:
    """Read exactly `n` bytes from a buffered binary pipe, returning fewer only on EOF."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def decode_hevc10(blob: bytes, *, backend: str = "auto", out_path: Path | None = None) -> bytes:
    """Streaming frame-by-frame hardware HEVC decode directly into memory or an mmap file on disk."""
    header, comp_lossless, hevc_stream = _unpack_container(blob)
    if header.get("codec") == "zstd":
        raw = _zstd_decompress(comp_lossless)
        if out_path is not None:
            out_path.write_bytes(raw)
            return b""
        return raw
    if header.get("codec") != "hevc10":
        raise ValueError(f"Expected hevc10 container, got {header.get('codec')}")

    resolved_backend = detect_hevc_backend(backend)
    lossless_raw = _zstd_decompress(comp_lossless)
    if header.get("bundle_v", 1) >= 2:
        shell_len, scales_len = struct.unpack_from("<QQ", lossless_raw, 0)
        shell_raw = lossless_raw[16 : 16 + shell_len]
        scales_buf = memoryview(lossless_raw)[16 + shell_len : 16 + shell_len + scales_len]
        sink_buf = memoryview(lossless_raw)[16 + shell_len + scales_len :]
    else:
        shell_len = struct.unpack_from("<Q", lossless_raw, 0)[0]
        shell_raw = lossless_raw[8 : 8 + shell_len]
        scales_buf = memoryview(lossless_raw)[8 + shell_len :]
        sink_buf = memoryview(b"")
    scale_mode = header.get("scale_mode", "global")

    # Allocate output buffer: mmap-backed file on disk when out_path is given (near-zero RAM),
    # or a single bytearray in memory otherwise.
    mm_file = None
    mm_obj = None
    out_buf = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mm_file = out_path.open("w+b")
        mm_file.truncate(header["total_bytes"])
        mm_obj = mmap.mmap(mm_file.fileno(), header["total_bytes"], access=mmap.ACCESS_WRITE)
        out_view = memoryview(mm_obj)
    else:
        out_buf = bytearray(header["total_bytes"])
        out_view = memoryview(out_buf)

    cursor = 0
    for start, end in header["spans"]:
        seg_len = end - start
        out_view[start:end] = shell_raw[cursor : cursor + seg_len]
        cursor += seg_len

    width = header["width"]
    height = header["height"]
    norm_lut = _NORM_LUT_FULL if header.get("luma_range") == "full" else _NORM_LUT_LIMITED

    # Fast native macOS VideoToolbox decode path (4-thread Media Engine, zero ffmpeg/pipes/UV).
    if resolved_backend == "videotoolbox" and header.get("no_bframes", False) and native_videotoolbox_available():
        try:
            y_all = vt_decode_y10(
                hevc_stream,
                expected_frames=header["total_frames"],
                width=width,
                height=height,
            )
            s_pos = 0
            sink_pos = 0
            f_cursor = 0
            for meta in header["blocks"]:
                rows = meta["rows"]
                cols = meta["cols"]
                sink_r = meta.get("sink_rows", 0)
                body_rows = rows - sink_r
                blk_out = np.frombuffer(
                    out_view[meta["offset"] : meta["offset"] + meta["length"]], dtype="<f2"
                ).reshape(rows, cols)

                if sink_r > 0:
                    sink_bytes = sink_r * cols * 2
                    blk_out[:sink_r, :] = np.frombuffer(
                        sink_buf[sink_pos : sink_pos + sink_bytes], dtype="<f2"
                    ).reshape(sink_r, cols)
                    sink_pos += sink_bytes

                global_scales = None
                if scale_mode != "per_tile":
                    global_scales = np.frombuffer(scales_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
                    s_pos += cols * 2

                for f_rel in range(meta["n_frames"]):
                    if scale_mode == "per_tile":
                        scales = np.frombuffer(scales_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
                        s_pos += cols * 2
                    else:
                        scales = global_scales
                    r0 = f_rel * height
                    r1 = min(body_rows, r0 + height)
                    y10 = y_all[f_cursor, : r1 - r0, :cols]
                    f_cursor += 1
                    blk_out[sink_r + r0 : sink_r + r1, :] = (norm_lut[y10] * scales[None, :]).astype("<f2")
                del blk_out
        finally:
            out_view.release()
            if mm_obj is not None:
                mm_obj.flush()
                mm_obj.close()
            if mm_file is not None:
                mm_file.close()

        _LAST_DECODE["backend"] = "videotoolbox_native"
        if out_path is not None:
            return b""
        assert out_buf is not None
        return bytes(out_buf)

    y_bytes = width * height * 2
    uv_bytes = width * (height // 2) * 2
    frame_stride = y_bytes + uv_bytes

    cmd = _hevc_decode_cmd(resolved_backend)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    write_exc: list[BaseException] = []

    def _feed_bitstream() -> None:
        try:
            mv = memoryview(hevc_stream)
            step = 1024 * 1024
            for off in range(0, len(mv), step):
                proc.stdin.write(mv[off : off + step])
        except BrokenPipeError:
            pass
        except BaseException as exc:
            write_exc.append(exc)
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    feeder = threading.Thread(target=_feed_bitstream, daemon=True)
    feeder.start()

    s_pos = 0
    sink_pos = 0
    frames_read = 0
    read_exc: BaseException | None = None
    try:
        for meta in header["blocks"]:
            rows = meta["rows"]
            cols = meta["cols"]
            sink_r = meta.get("sink_rows", 0)
            body_rows = rows - sink_r

            blk_out = np.frombuffer(
                out_view[meta["offset"] : meta["offset"] + meta["length"]], dtype="<f2"
            ).reshape(rows, cols)

            if sink_r > 0:
                sink_bytes = sink_r * cols * 2
                blk_out[:sink_r, :] = np.frombuffer(
                    sink_buf[sink_pos : sink_pos + sink_bytes], dtype="<f2"
                ).reshape(sink_r, cols)
                sink_pos += sink_bytes

            global_scales = None
            if scale_mode != "per_tile":
                global_scales = np.frombuffer(scales_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
                s_pos += cols * 2

            for f_rel in range(meta["n_frames"]):
                frame_raw = _read_exact(proc.stdout, frame_stride)
                if len(frame_raw) < frame_stride:
                    raise RuntimeError(
                        f"Decoded p010le truncated at frame {frames_read}/{header['total_frames']}: "
                        f"got {len(frame_raw)}/{frame_stride} bytes"
                    )
                frames_read += 1
                if scale_mode == "per_tile":
                    scales = np.frombuffer(scales_buf[s_pos : s_pos + cols * 2], dtype="<f2").astype(np.float32)
                    s_pos += cols * 2
                else:
                    scales = global_scales
                y_plane = np.frombuffer(frame_raw, dtype="<u2", count=width * height).reshape(height, width)
                r0 = f_rel * height
                r1 = min(body_rows, r0 + height)
                y10 = y_plane[: r1 - r0, :cols] >> 6
                blk_out[sink_r + r0 : sink_r + r1, :] = (norm_lut[y10] * scales[None, :]).astype("<f2")
            del blk_out
    except RuntimeError as exc:
        read_exc = exc
    finally:
        # Drain any trailing bytes before closing stdout so ffmpeg exits cleanly
        try:
            proc.stdout.read()
        except Exception:
            pass
        stderr_bytes = proc.stderr.read()
        proc.stdout.close()
        proc.stderr.close()
        feeder.join()
        rc = proc.wait()
        out_view.release()
        if mm_obj is not None:
            mm_obj.flush()
            mm_obj.close()
        if mm_file is not None:
            mm_file.close()

    if (rc != 0 or read_exc is not None) and resolved_backend == "nvenc":
        # Some Linux/Colab containers ship libnvidia-encode (NVENC) without libnvcuvid (NVDEC).
        # Fall back cleanly to CPU HEVC decode so NVENC-encoded archives still decode everywhere,
        # but say so: benchmark decode timings must not be labelled as NVDEC when they were CPU.
        warnings.warn(
            "hevc10 NVDEC decode failed; falling back to CPU decode. "
            + stderr_bytes.decode("utf-8", "ignore")[:200],
            RuntimeWarning,
            stacklevel=2,
        )
        result = decode_hevc10(blob, backend="cpu", out_path=out_path)
        _LAST_DECODE["backend"] = "cpu (fallback from nvenc)"
        return result
    if rc != 0:
        raise RuntimeError(f"hevc10 ({resolved_backend}) decode failed: {stderr_bytes.decode('utf-8', 'ignore')[:400]}")
    if read_exc is not None:
        raise read_exc
    if write_exc:
        raise write_exc[0]

    _LAST_DECODE["backend"] = resolved_backend
    if out_path is not None:
        return b""
    assert out_buf is not None
    return bytes(out_buf)


def last_decode_backend() -> str | None:
    """Backend the most recent ``decode_hevc10`` call actually used in this process.

    ``"cpu (fallback from nvenc)"`` means the NVDEC path failed and the frames were decoded on CPU.
    Note that ffmpeg's ``-hwaccel cuda`` can also fall back to software silently with exit code 0;
    use ``probe_nvidia_hevc()['nvdec_decode_ok']`` to know whether NVDEC is usable at all.
    """
    return _LAST_DECODE["backend"]


def decode_slot_to_file(codec: str, encoded: bytes, out_path: Path, *, backend: str = "auto") -> None:
    """Decode an encoded slot directly to disk with minimal host RAM overhead."""
    if codec == "hevc10":
        decode_hevc10(encoded, backend=backend, out_path=out_path)
        return
    if codec == "q8-zstd":
        decode_q8_zstd(encoded, out_path=out_path)
        return
    if codec == "q4-block32-zstd":
        decode_q4_block32_zstd(encoded, out_path=out_path)
        return
    data = decode_slot(codec, encoded, backend=backend)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)


# ------------------------------------------------------------------ Registry


def encode_slot(
    codec: str,
    blob: bytes,
    parsed: ParsedSlot | None = None,
    *,
    hevc_quality: int = 65,
    backend: str = "auto",
    save_video_path: Path | None = None,
) -> bytes:
    if codec == "raw":
        return encode_raw(blob)
    if codec == "zstd":
        return encode_zstd(blob)
    if codec == "bitplane-zstd":
        return encode_bitplane_zstd(blob, parsed=parsed)
    if codec == "q8-zstd":
        return encode_q8_zstd(blob, parsed=parsed)
    if codec == "q4-block32-zstd":
        return encode_q4_block32_zstd(blob, parsed=parsed)
    if codec == "lut4-zstd":
        return encode_lut4_zstd(blob, parsed=parsed)
    if codec == "lut4-modos":
        return encode_lut4_modos(blob, parsed=parsed)
    if codec == "lut4-errdiff":
        return encode_lut4_errdiff(blob, parsed=parsed)
    if codec == "progressive":
        return encode_progressive(blob, parsed=parsed)
    if codec == "hevc10":
        return encode_hevc10(
            blob,
            parsed=parsed,
            quality=hevc_quality,
            backend=backend,
            save_video_path=save_video_path,
        )
    raise ValueError(f"Unknown codec: {codec!r}")


def decode_slot(codec: str, encoded: bytes, *, backend: str = "auto") -> bytes:
    if codec == "raw":
        return decode_raw(encoded)
    if codec == "zstd":
        return decode_zstd(encoded)
    if codec == "bitplane-zstd":
        return decode_bitplane_zstd(encoded)
    if codec == "q8-zstd":
        return decode_q8_zstd(encoded)
    if codec == "q4-block32-zstd":
        return decode_q4_block32_zstd(encoded)
    if codec == "lut4-zstd":
        return decode_lut4_zstd(encoded)
    if codec == "lut4-modos":
        return decode_lut4_modos(encoded)
    if codec == "lut4-errdiff":
        return decode_lut4_errdiff(encoded)
    if codec == "progressive":
        return decode_progressive(encoded, precision="f16")
    if codec == "hevc10":
        return decode_hevc10(encoded, backend=backend)
    raise ValueError(f"Unknown codec: {codec!r}")


def auto_decode_slot(encoded: bytes, *, backend: str = "auto") -> bytes:
    """Auto-detect codec from CTXV01 container header and decode back to raw llama.cpp .bin."""
    if not encoded.startswith(CONTAINER_MAGIC):
        return encoded
    hdr_len, _, _ = struct.unpack_from("<IQQ", encoded, len(CONTAINER_MAGIC))
    pos = len(CONTAINER_MAGIC) + struct.calcsize("<IQQ")
    header = json.loads(encoded[pos : pos + hdr_len].decode("utf-8"))
    codec = header.get("codec")
    if not codec:
        raise ValueError("Missing 'codec' field in CTXV01 header")
    return decode_slot(codec, encoded, backend=backend)
