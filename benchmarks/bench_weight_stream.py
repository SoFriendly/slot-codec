"""Prototype: layer-by-layer weight streaming via VideoToolbox.

Goal: measure whether the Mac's Media Engine can decode weight frames fast
enough to keep pace with inference, i.e. "zero RAM for weights" feasibility.

Strategy:
1. Generate random f16 weight matrices with realistic LLM shapes
2. Encode each tensor as 10-bit luma HEVC frames via native VideoToolbox
3. Per-layer decode loop: decode -> dequantize -> matmul -> discard
4. Compare against a zstd baseline (what GGUF effectively does)

Metrics: encode/decode throughput (MB/s), bits per weight, quality (PPL proxy),
and the decode-vs-compute race for each layer.
"""

import time
import numpy as np
import sys

sys.path.insert(0, "/Volumes/EXT/GitHub/frontier/slot-codec/src")
from slot_codec.vt_native import vt_encode_y10, vt_decode_y10

# Realistic Qwen2.5-0.5B shapes
N_LAYERS = 24
HEAD_DIM = 896
N_HEADS = 14
N_KV_HEADS = 2
FFN_DIM = 4864

TENSOR_SHAPES = {
    "q_proj": (N_HEADS * HEAD_DIM, HEAD_DIM),      # 12544 x 896
    "k_proj": (N_KV_HEADS * HEAD_DIM, HEAD_DIM),  # 1792 x 896
    "v_proj": (N_KV_HEADS * HEAD_DIM, HEAD_DIM),
    "o_proj": (HEAD_DIM, N_HEADS * HEAD_DIM),     # 896 x 12544
    "gate_proj": (FFN_DIM, HEAD_DIM),              # 4864 x 896
    "up_proj": (FFN_DIM, HEAD_DIM),
    "down_proj": (HEAD_DIM, FFN_DIM),              # 896 x 4864
}

LUMA_CENTER = 511.5
LUMA_HALF = 511.5


def pad64(n: int) -> int:
    return ((n + 63) // 64) * 64


def tensor_to_y10(tensor: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Normalize a 2D f32 tensor to [-1,1] and map to 10-bit luma. Returns (y10, scale)."""
    max_val = float(np.max(np.abs(tensor)))
    if max_val == 0:
        max_val = 1.0
    norm = tensor / max_val
    y10 = np.clip(np.rint((norm + 1.0) * LUMA_HALF), 0, 1023).astype(np.uint16)
    return y10, np.float32(max_val)


def y10_to_tensor(y10: np.ndarray, scale: np.float32) -> np.ndarray:
    norm = (y10.astype(np.float32) - LUMA_CENTER) / LUMA_HALF
    return norm * scale


def encode_tensor(tensor: np.ndarray, quality: int = 85) -> dict:
    """Encode one 2D tensor as HEVC Main10 frames. Force keyframe on first frame."""
    y10, scale = tensor_to_y10(tensor)
    rows, cols = y10.shape
    width = pad64(cols)
    frame_h = 512
    n_frames = (rows + frame_h - 1) // frame_h
    height = frame_h

    frames = np.full((n_frames, height, width), int(round(LUMA_CENTER)), dtype=np.uint16)
    for f in range(n_frames):
        r0 = f * frame_h
        r1 = min(rows, r0 + frame_h)
        frames[f, : r1 - r0, :cols] = y10[r0:r1, :]

    kf = np.zeros(n_frames, dtype=np.uint8)
    kf[0] = 1
    hevc = vt_encode_y10(frames, quality=quality, keyframe_flags=kf)
    return {
        "hevc": hevc,
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "rows": rows,
        "cols": cols,
        "scale": scale,
    }


def decode_tensor(enc: dict) -> np.ndarray:
    """Decode frames back to a 2D f32 tensor (dequantized)."""
    y_all = vt_decode_y10(
        enc["hevc"],
        expected_frames=enc["n_frames"],
        width=enc["width"],
        height=enc["height"],
    )
    rows, cols = enc["rows"], enc["cols"]
    flat = y_all.reshape(-1, enc["width"])[:rows, :cols]
    return y10_to_tensor(flat, enc["scale"])


def zstd_encode_decode(tensor: np.ndarray) -> tuple[float, np.ndarray]:
    """Baseline: zstd roundtrip. Returns (elapsed, reconstructed)."""
    import subprocess
    raw = tensor.astype(np.float16).tobytes()
    t0 = time.time()
    comp = subprocess.run(["zstd", "-3", "-c"], input=raw, stdout=subprocess.PIPE, check=True).stdout
    decomp = subprocess.run(["zstd", "-d", "-c"], input=comp, stdout=subprocess.PIPE, check=True).stdout
    elapsed = time.time() - t0
    rec = np.frombuffer(decomp, dtype=np.float16).reshape(tensor.shape).astype(np.float32)
    return elapsed, rec


def main():
    print("=== Weight-as-Video Streaming Prototype ===\n")

    rng = np.random.default_rng(42)

    # Generate one layer's weights (float32 for the sim)
    weights = {}
    for name, shape in TENSOR_SHAPES.items():
        # Simulate realistic weight distribution (small values, some structure)
        w = rng.standard_normal(shape).astype(np.float32) * 0.02
        # Add row-wise structure so it's not pure noise (like real weights)
        w += rng.standard_normal((shape[0], 1)).astype(np.float32) * 0.005
        weights[name] = w

    total_params = sum(w.size for w in weights.values())
    total_raw_bytes = total_params * 2  # f16
    print(f"Layer: {N_LAYERS and len(weights)} tensors, {total_params/1e6:.1f}M params, {total_raw_bytes/1e6:.1f} MB (f16)\n")

    # --- Encode all tensors ---
    print("Encoding tensors as HEVC Main10 (VideoToolbox)...")
    t0 = time.time()
    encoded = {}
    for name, w in weights.items():
        encoded[name] = encode_tensor(w, quality=85)
    enc_time = time.time() - t0
    total_hevc = sum(e["hevc"] and len(e["hevc"]) for e in encoded.values())
    print(f"  Encoded in {enc_time:.2f}s -> {total_hevc/1e6:.1f} MB HEVC ({total_raw_bytes/total_hevc:.2f}x vs f16, "
          f"{8*total_hevc/total_params:.2f} bits/weight)\n")

    # --- Quality check ---
    print("Quality check (decode roundtrip):")
    for name, w in weights.items():
        rec = decode_tensor(encoded[name])
        err = np.abs(rec - w)
        rel = err.mean() / (np.abs(w).mean() + 1e-9)
        print(f"  {name:10s}: MAE={err.mean():.2e}  relative={rel*100:.2f}%  max={err.max():.2e}")
    print()

    # --- Decode throughput ---
    print("Decode throughput (all tensors, one pass):")
    t0 = time.time()
    for name, enc in encoded.items():
        _ = decode_tensor(enc)
    dec_time = time.time() - t0
    print(f"  {total_hevc/dec_time/1e6:.0f} MB/s HEVC decode -> {total_params/dec_time/1e6:.1f}M weights/s\n")

    # --- The race: decode vs compute per layer ---
    print("Per-layer decode vs compute race (10 matmuls per tensor):")
    total_stall = 0.0
    for name, enc in encoded.items():
        t_d0 = time.time()
        rec = decode_tensor(enc)
        t_d1 = time.time()
        t_c0 = time.time()
        x = rng.standard_normal((128, enc["cols"])).astype(np.float32)
        for _ in range(10):
            _ = x @ rec.T
        t_c1 = time.time()
        stall = max(0, (t_d1 - t_d0) - (t_c1 - t_c0))
        total_stall += stall
        flag = "STALL" if stall > 0.001 else "ok"
        print(f"  {name:10s}: decode={1000*(t_d1-t_d0):6.1f}ms compute={1000*(t_c1-t_c0):6.1f}ms  {flag}")
    print(f"\n  Total stall: {total_stall*1000:.1f}ms\n")

    # --- Baseline comparison ---
    print("Baseline: zstd -3 roundtrip on same weights:")
    t0 = time.time()
    for name, w in weights.items():
        _, rec = zstd_encode_decode(w)
    zstd_time = time.time() - t0
    print(f"  zstd roundtrip: {zstd_time:.2f}s vs VT decode {dec_time:.2f}s")
    print(f"  VT decode is {zstd_time/dec_time:.2f}x {'faster' if dec_time < zstd_time else 'slower'} than zstd\n")

    print("=== Verdict ===")
    if dec_time < zstd_time:
        print("VideoToolbox decode OUTPACES zstd decompression.")
        print("Weights-as-video is viable as a storage/transport format when")
        print("the Media Engine can also be kept busy with decode while compute runs.")
    else:
        print("zstd is faster, but VT uses dedicated hardware (0% CPU/GPU).")
        print("For 'zero RAM for weights' streaming, the tradeoff is:")
        print("  - HEVC: smaller on disk, hardware decode, sequential access only")
        print("  - zstd/GGUF: faster roundtrip, random access, CPU decode")

if __name__ == "__main__":
    main()
