"""Phase 3 Experiment: H.265 I-Frame / P-Frame Cross-Conversation Prefix Deduplication.

Tests two multi-conversation scenarios on real 30k-token Qwen4 KV tensors using
Apple Silicon's hardware Media Engine (`hevc_videotoolbox`):
  1. Exact shared prefix: Conv A (30k tokens) + Conv B (same first 28k tokens + 2k new tail)
     encoded as interleaved `(Frame_A_i, Frame_B_i)` pairs in one HEVC stream.
  2. Shifted prefix (16-token system prompt insertion): Conv B shifts all shared tokens
     down by 16 rows — breaking naive chunk-hash dedup — testing whether HEVC's hardware
     motion estimator (`mv_y = +16`) still deduplicates Conv B via P-frame motion vectors!
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from slot_codec.codecs import LUMA10_CENTER, LUMA10_HALF
from slot_codec.slot_format import parse_slot


def _encode_p010(raw_p010: bytes, width: int, height: int, quality: int) -> tuple[bytes, float]:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "p010le", "-s", f"{width}x{height}", "-r", "30",
        "-i", "pipe:0",
        "-c:v", "hevc_videotoolbox", "-profile:v", "main10", "-q:v", str(quality), "-allow_sw", "0",
        "-f", "hevc", "pipe:1",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, input=raw_p010, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return proc.stdout, (time.perf_counter() - t0) * 1000.0


def _block_to_p010_frames(arr_f16: np.ndarray, scales: np.ndarray, width: int, height: int) -> list[bytes]:
    rows, cols = arr_f16.shape
    inv_scale = np.where(scales > 0, 1.0 / scales, 0.0)
    norm = np.clip(arr_f16.astype(np.float32) * inv_scale[None, :], -1.0, 1.0)
    y10 = np.clip(np.rint(norm * LUMA10_HALF + LUMA10_CENTER), 0, 1023).astype(np.uint16)
    y_p010 = (y10 << 6).astype("<u2")
    neutral_uv = np.full((height // 2, width), 512 << 6, dtype="<u2").tobytes()
    n_frames = max(1, math.ceil(rows / height))
    frames = []
    for f_idx in range(n_frames):
        r0 = f_idx * height
        r1 = min(rows, r0 + height)
        y_frame = np.full((height, width), int(LUMA10_CENTER) << 6, dtype="<u2")
        y_frame[: r1 - r0, :cols] = y_p010[r0:r1, :]
        frames.append(y_frame.tobytes() + neutral_uv)
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description="H.265 I/P-frame prefix sharing benchmark.")
    ap.add_argument("--file", type=Path, required=True, help="Real llama-server slot .bin file")
    ap.add_argument("--quality", type=int, default=65, help="HEVC quality (default: 65)")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/prefix_pframe.json"))
    args = ap.parse_args()

    blob = args.file.read_bytes()
    parsed = parse_slot(blob)
    blocks = parsed.f16_kv_blocks
    width, height = 512, 512
    quality = args.quality
    mb = 1024 * 1024
    rng = np.random.default_rng(7)

    frames_a_all: list[bytes] = []
    interleaved_exact: list[bytes] = []
    interleaved_shifted: list[bytes] = []

    for blk in blocks:
        arr_a = blk.as_f16_array(blob)
        rows, cols = arr_a.shape
        scales = np.max(np.abs(arr_a.astype(np.float32)), axis=0)
        scales = np.where(scales > 0, scales, 1.0).astype("<f2").astype(np.float32)

        # Conv B (exact shared 28k prefix + realistic 2k diverged tail drawn from same layer stats)
        arr_b_exact = arr_a.copy()
        split = max(0, rows - 2048)
        perm = rng.permutation(rows - split)
        arr_b_exact[split:, :] = arr_a[split:, :][perm]

        # Conv B_shifted: insert 16 new tokens at row 0 (shifts entire 30k tensor down by 16 rows!)
        arr_b_shift = np.roll(arr_a, 16, axis=0)

        fa = _block_to_p010_frames(arr_a, scales, width, height)
        fb_exact = _block_to_p010_frames(arr_b_exact, scales, width, height)
        fb_shift = _block_to_p010_frames(arr_b_shift, scales, width, height)

        frames_a_all.extend(fa)
        for x, y in zip(fa, fb_exact):
            interleaved_exact.append(x)
            interleaved_exact.append(y)
        for x, y in zip(fa, fb_shift):
            interleaved_shifted.append(x)
            interleaved_shifted.append(y)

    s_a, t_a = _encode_p010(b"".join(frames_a_all), width, height, quality)
    s_exact, t_exact = _encode_p010(b"".join(interleaved_exact), width, height, quality)
    s_shift, t_shift = _encode_p010(b"".join(interleaved_shifted), width, height, quality)

    kv_raw_mb = parsed.f16_kv_bytes / mb
    a_mb = len(s_a) / mb
    exact_total_mb = len(s_exact) / mb
    exact_marginal_mb = exact_total_mb - a_mb
    shift_total_mb = len(s_shift) / mb
    shift_marginal_mb = shift_total_mb - a_mb

    report = {
        "quality": quality,
        "single_conv_raw_kv_mib": round(kv_raw_mb, 2),
        "single_conv_hevc10_mib": round(a_mb, 2),
        "single_conv_encode_ms": round(t_a, 1),
        "exact_shared_28k_prefix": {
            "two_convs_raw_kv_mib": round(2 * kv_raw_mb, 2),
            "two_convs_hevc10_mib": round(exact_total_mb, 2),
            "marginal_conv_b_mib": round(exact_marginal_mb, 2),
            "marginal_ratio_vs_raw": round(kv_raw_mb / max(0.01, exact_marginal_mb), 1),
            "marginal_pct_of_conv_a": round(100.0 * exact_marginal_mb / a_mb, 1),
            "encode_ms": round(t_exact, 1),
        },
        "shifted_16tok_prefix_motion_comp": {
            "two_convs_raw_kv_mib": round(2 * kv_raw_mb, 2),
            "two_convs_hevc10_mib": round(shift_total_mb, 2),
            "marginal_conv_b_mib": round(shift_marginal_mb, 2),
            "marginal_ratio_vs_raw": round(kv_raw_mb / max(0.01, shift_marginal_mb), 1),
            "marginal_pct_of_conv_a": round(100.0 * shift_marginal_mb / a_mb, 1),
            "encode_ms": round(t_shift, 1),
        },
    }
    print(json.dumps(report, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
