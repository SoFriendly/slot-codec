"""Test larger frames: 1080p and 4K row heights.

Smaller frames (512 rows) have high per-frame overhead. Larger frames
should amortize that overhead and better match what the Media Engine
is optimized for (it does 4K60 in hardware).

We test frame heights: 512, 1080, 2160 (4K)
Same layer data, different frame packing.
"""

import time
import numpy as np
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, "/Volumes/EXT/GitHub/frontier/slot-codec/src")
from slot_codec.vt_native import vt_encode_y10, vt_decode_y10

LUMA_CENTER = 511.5

def pad64(n: int) -> int:
    return ((n + 63) // 64) * 64

def generate_test_layer(seed: int = 42) -> np.ndarray:
    """Generate a realistic weight matrix (q_proj shape: 12544x896)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((12544, 896)).astype(np.float32) * 0.02
    w += rng.standard_normal((12544, 1)).astype(np.float32) * 0.005
    return w

def tensor_to_frames(tensor: np.ndarray, frame_height: int) -> tuple[np.ndarray, np.float32]:
    """Normalize to [-1,1], map to 10-bit luma, pack into frames of given height."""
    max_val = float(np.max(np.abs(tensor)))
    if max_val == 0:
        max_val = 1.0
    norm = tensor / max_val
    y10 = np.clip(np.rint((norm + 1.0) * LUMA_CENTER), 0, 1023).astype(np.uint16)
    
    rows, cols = y10.shape
    width = pad64(cols)
    n_frames = (rows + frame_height - 1) // frame_height
    height = frame_height

    frames = np.full((n_frames, height, width), int(round(LUMA_CENTER)), dtype=np.uint16)
    for f in range(n_frames):
        r0 = f * frame_height
        r1 = min(rows, r0 + frame_height)
        frames[f, : r1 - r0, :cols] = y10[r0:r1, :]
    
    return frames, np.float32(max_val)

def encode_layer(tensor: np.ndarray, frame_height: int) -> dict:
    """Encode one layer as HEVC Main10 with specified frame height."""
    frames, scale = tensor_to_frames(tensor, frame_height)
    n_frames = frames.shape[0]
    
    kf = np.zeros(n_frames, dtype=np.uint8)
    kf[0] = 1
    hevc = vt_encode_y10(frames, quality=85, keyframe_flags=kf)
    
    return {
        "hevc": hevc,
        "n_frames": n_frames,
        "width": frames.shape[2],
        "height": frames.shape[1],
        "rows": tensor.shape[0],
        "cols": tensor.shape[1],
        "scale": scale,
        "frame_height": frame_height,
    }

def decode_layer(enc: dict) -> np.ndarray:
    """Decode one layer back to f32."""
    y_all = vt_decode_y10(
        enc["hevc"],
        expected_frames=enc["n_frames"],
        width=enc["width"],
        height=enc["height"],
    )
    rows, cols = enc["rows"], enc["cols"]
    flat = y_all.reshape(-1, enc["width"])[:rows, :cols]
    
    # Dequantize
    norm = (flat.astype(np.float32) - LUMA_CENTER) / LUMA_CENTER
    return norm * enc["scale"]

def decode_single(enc: dict) -> tuple[float, np.ndarray]:
    """Decode and return (elapsed, result)."""
    t0 = time.time()
    result = decode_layer(enc)
    return time.time() - t0, result

def benchmark_frame_height(frame_height: int, tensor: np.ndarray) -> dict:
    """Benchmark encode + decode for a specific frame height."""
    # Encode
    t0 = time.time()
    enc = encode_layer(tensor, frame_height)
    enc_time = time.time() - t0
    
    # Decode (single-threaded)
    t0 = time.time()
    result = decode_layer(enc)
    dec_time = time.time() - t0
    
    # Verify
    max_err = np.abs(result - tensor).max()
    
    hevc_size = len(enc["hevc"])
    throughput = hevc_size / dec_time / 1e6
    
    return {
        "frame_height": frame_height,
        "n_frames": enc["n_frames"],
        "enc_time": enc_time,
        "dec_time": dec_time,
        "throughput": throughput,
        "hevc_mb": hevc_size / 1e6,
        "max_error": max_err,
    }

def main():
    print("=== Frame Height Benchmark ===\n")
    print("Testing frame heights: 512, 1080, 2160 (4K)\n")
    
    # Generate one test layer
    tensor = generate_test_layer()
    print(f"Test layer: {tensor.shape[0]}x{tensor.shape[1]} = {tensor.size/1e6:.1f}M params\n")
    
    # Benchmark each frame height
    frame_heights = [512, 1080, 2160]
    results = []
    
    for fh in frame_heights:
        print(f"Frame height {fh}:")
        result = benchmark_frame_height(fh, tensor)
        results.append(result)
        
        print(f"  Frames: {result['n_frames']}")
        print(f"  Encode: {result['enc_time']*1000:.1f}ms")
        print(f"  Decode: {result['dec_time']*1000:.1f}ms")
        print(f"  Throughput: {result['throughput']:.0f} MB/s")
        print(f"  HEVC size: {result['hevc_mb']:.1f} MB")
        print(f"  Max error: {result['max_error']:.2e}")
        print()
    
    # Summary table
    print("=== Summary ===")
    print(f"{'Frame H':>8} | {'Frames':>6} | {'Dec Time':>10} | {'Throughput':>12} | {'Speedup':>8}")
    print("-" * 60)
    
    baseline = results[0]["throughput"]
    for r in results:
        speedup = r["throughput"] / baseline
        print(f"{r['frame_height']:>8} | {r['n_frames']:>6} | {r['dec_time']*1000:>8.1f}ms | "
              f"{r['throughput']:>10.0f} MB/s | {speedup:>6.2f}x")
    
    print()
    best = max(results, key=lambda r: r["throughput"])
    print(f"Best: frame height {best['frame_height']} at {best['throughput']:.0f} MB/s "
          f"({best['throughput']/baseline:.2f}x vs 512)")
    
    if best["throughput"] >= 400:
        print("\n✓ Larger frames hit target throughput (400+ MB/s).")
        print("  VideoToolbox performance improves with frame size.")
    elif best["throughput"] >= 300:
        print("\n✓ Partial improvement. Consider 1080p frames for production.")
    else:
        print("\n✗ Frame height didn't help much.")
        print("  Bottleneck may be elsewhere (session overhead, Python binding, etc).")

if __name__ == "__main__":
    main()
