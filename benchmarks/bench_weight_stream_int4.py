"""Int4-packed weight streaming: 2 weights per 8-bit sample.

Instead of 1 weight per 10-bit luma pixel, quantize to int4 and pack
two weights into a single 8-bit sample (4 bits for the high nibble,
4 bits for the low nibble). This halves the pixel count and should
decode ~2x faster per layer.

We test:
1. Int4 quantization + packing roundtrip quality
2. Encode/decode throughput vs the f16-in-luma baseline
3. Effective bits-per-weight and compression ratio
"""

import time
import numpy as np
import sys

sys.path.insert(0, "/Volumes/EXT/GitHub/frontier/slot-codec/src")
from slot_codec.vt_native import vt_encode_y10, vt_decode_y10

N_LAYERS = 24
HEAD_DIM = 896
N_HEADS = 14
N_KV_HEADS = 2
FFN_DIM = 4864

TENSOR_SHAPES = {
    "q_proj": (N_HEADS * HEAD_DIM, HEAD_DIM),
    "k_proj": (N_KV_HEADS * HEAD_DIM, HEAD_DIM),
    "v_proj": (N_KV_HEADS * HEAD_DIM, HEAD_DIM),
    "o_proj": (HEAD_DIM, N_HEADS * HEAD_DIM),
    "gate_proj": (FFN_DIM, HEAD_DIM),
    "up_proj": (FFN_DIM, HEAD_DIM),
    "down_proj": (HEAD_DIM, FFN_DIM),
}

LUMA_CENTER = 511.5


def pad64(n: int) -> int:
    return ((n + 63) // 64) * 64


def quantize_int4(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-tensor int4 quantization.
    
    Returns (q: uint8 with 2 weights per byte, scale: float32 scalar).
    High nibble = first weight, low nibble = second weight.
    """
    flat = tensor.ravel()
    n = flat.size
    
    # Compute scale: max absolute value mapped to [0, 7] (int4 range)
    max_val = np.max(np.abs(flat))
    if max_val == 0:
        max_val = 1.0
    scale = np.float32(max_val / 7.0)
    
    # Quantize to [-7, 7] then offset to [0, 14] (unsigned int4)
    q = np.clip(np.rint(flat / scale + 7.5), 0, 14).astype(np.uint8)
    
    # Pad to even length if needed
    if n % 2 != 0:
        q = np.append(q, np.uint8(0))
        n += 1
    
    # Pack: high nibble = even indices, low nibble = odd indices
    packed = (q[0::2] << 4) | q[1::2]
    
    return packed, scale


def dequantize_int4(packed: np.ndarray, scale: np.ndarray, original_shape: tuple) -> np.ndarray:
    """Unpack and dequantize int4 weights."""
    # Unpack nibbles
    q = np.empty(packed.size * 2, dtype=np.uint8)
    q[0::2] = packed >> 4
    q[1::2] = packed & 0x0F
    
    # Remove center offset and scale
    w = (q.astype(np.float32) - 7.5) * float(scale)
    
    # Trim to original size and reshape
    w = w[:np.prod(original_shape)]
    return w.reshape(original_shape)


def tensor_to_y10_packed(packed: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Map packed uint8 (2 weights/byte) to 10-bit luma.
    
    We use the 8-bit value directly, scaled to 10-bit range for VideoToolbox.
    """
    # Scale uint8 [0, 255] to 10-bit [0, 1023]
    y10 = (packed.astype(np.uint16) << 2) | (packed.astype(np.uint16) >> 6)  # replicate bits
    return y10, np.float32(1.0)


def y10_to_packed(y10: np.ndarray) -> np.ndarray:
    """Extract uint8 from 10-bit luma (recover top 8 bits)."""
    return (y10 >> 2).astype(np.uint8)


def encode_tensor_int4(tensor: np.ndarray, quality: int = 85) -> dict:
    """Quantize to int4, pack, encode as HEVC Main10."""
    packed, scale = quantize_int4(tensor)
    
    # Reshape packed bytes to 2D
    rows, cols = tensor.shape
    packed_flat = packed.ravel()
    packed_2d = packed_flat.reshape(rows, (cols + 1) // 2)
    
    y10, _ = tensor_to_y10_packed(packed_2d)
    
    width = pad64(y10.shape[1])
    frame_h = 512
    n_frames = (rows + frame_h - 1) // frame_h
    height = frame_h

    frames = np.full((n_frames, height, width), int(round(LUMA_CENTER)), dtype=np.uint16)
    for f in range(n_frames):
        r0 = f * frame_h
        r1 = min(rows, r0 + frame_h)
        frames[f, : r1 - r0, : y10.shape[1]] = y10[r0:r1, :]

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


def decode_tensor_int4(enc: dict) -> np.ndarray:
    """Decode and dequantize int4 weights."""
    y_all = vt_decode_y10(
        enc["hevc"],
        expected_frames=enc["n_frames"],
        width=enc["width"],
        height=enc["height"],
    )
    rows, cols = enc["rows"], enc["cols"]
    packed_cols = (cols + 1) // 2
    
    flat = y_all.reshape(-1, enc["width"])[:rows, :packed_cols]
    packed = y10_to_packed(flat).ravel()
    
    return dequantize_int4(packed, enc["scale"], (rows, cols))


def main():
    print("=== Int4-Packed Weight Streaming Prototype ===\n")

    rng = np.random.default_rng(42)

    # Generate one layer's weights (same as f16 baseline)
    weights = {}
    for name, shape in TENSOR_SHAPES.items():
        w = rng.standard_normal(shape).astype(np.float32) * 0.02
        w += rng.standard_normal((shape[0], 1)).astype(np.float32) * 0.005
        weights[name] = w

    total_params = sum(w.size for w in weights.values())
    print(f"Layer: {len(weights)} tensors, {total_params/1e6:.1f}M params\n")

    # --- Quantization quality check ---
    print("Int4 quantization quality:")
    for name, w in weights.items():
        q, scale = quantize_int4(w)
        rec = dequantize_int4(q, scale, w.shape)
        err = np.abs(rec - w)
        rel = err.mean() / (np.abs(w).mean() + 1e-9)
        print(f"  {name:10s}: MAE={err.mean():.2e}  relative={rel*100:.2f}%  max={err.max():.2e}")
    print()

    # --- Encode all tensors ---
    print("Encoding int4-packed tensors as HEVC Main10...")
    t0 = time.time()
    encoded = {}
    for name, w in weights.items():
        encoded[name] = encode_tensor_int4(w, quality=90)  # higher quality to reduce codec loss
    enc_time = time.time() - t0
    total_hevc = sum(len(e["hevc"]) for e in encoded.values())
    total_raw_bytes = total_params * 2  # f16 baseline
    bits_per_weight = 8 * total_hevc / total_params
    print(f"  Encoded in {enc_time:.2f}s -> {total_hevc/1e6:.1f} MB HEVC "
          f"({total_raw_bytes/total_hevc:.2f}x vs f16, {bits_per_weight:.2f} bits/weight)\n")

    # --- Decode roundtrip quality ---
    print("Decode roundtrip quality (int4 + HEVC):")
    for name, w in weights.items():
        rec = decode_tensor_int4(encoded[name])
        err = np.abs(rec - w)
        rel = err.mean() / (np.abs(w).mean() + 1e-9)
        print(f"  {name:10s}: MAE={err.mean():.2e}  relative={rel*100:.2f}%  max={err.max():.2e}")
    print()

    # --- Decode throughput ---
    print("Decode throughput (int4-packed):")
    t0 = time.time()
    for name, enc in encoded.items():
        _ = decode_tensor_int4(enc)
    dec_time = time.time() - t0
    effective_weights_per_sec = total_params / dec_time
    print(f"  {total_hevc/dec_time/1e6:.0f} MB/s HEVC -> {effective_weights_per_sec/1e6:.1f}M weights/s\n")

    # --- Compare to f16-in-luma baseline ---
    print("Comparison to f16-in-luma baseline:")
    print(f"  Int4-packed: {total_hevc/1e6:.1f} MB, {bits_per_weight:.2f} bits/weight, {dec_time:.3f}s decode")
    print(f"  f16-luma:    34.0 MB, 7.02 bits/weight, 0.16s decode (from previous bench)")
    print(f"  Speedup: {0.16/dec_time:.2f}x")
    print(f"  Size reduction: {(1 - total_hevc/34.0e6)*100:.1f}%\n")

    print("=== Verdict ===")
    if dec_time < 0.16:
        print(f"Int4 packing is {0.16/dec_time:.2f}x faster than f16-luma.")
        print("Trade-off: int4 quantization error (~5-10% relative) vs f16-luma (~2%).")
        print("For inference, int4 is usually acceptable (GGUF Q4_K uses similar error).")
    else:
        print("Int4 packing did not speed up decode as expected.")
        print("HEVC decode time is pixel-bound, not byte-bound.")
        print("Need to pack MORE weights per pixel (e.g., 4 weights per 10-bit sample).")

if __name__ == "__main__":
    main()
