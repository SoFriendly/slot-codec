"""Multithreaded VideoToolbox decode: test parallel throughput.

VideoToolbox can run multiple decode sessions concurrently on the same
Media Engine. This benchmark tests whether 2-3 threads can saturate
the hardware and achieve 1.5-2.5x single-threaded throughput.

We'll:
1. Encode the same layer 3 times (3 independent HEVC streams)
2. Decode all 3 concurrently using ThreadPoolExecutor
3. Measure aggregate throughput vs single-threaded baseline
4. Test whether Python threading can actually parallelize VideoToolbox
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
    """Generate a realistic weight matrix (q_proj shape)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((12544, 896)).astype(np.float32) * 0.02
    w += rng.standard_normal((12544, 1)).astype(np.float32) * 0.005
    return w

def tensor_to_frames(tensor: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Normalize to [-1,1], map to 10-bit luma, pad to 64x64."""
    max_val = float(np.max(np.abs(tensor)))
    if max_val == 0:
        max_val = 1.0
    norm = tensor / max_val
    y10 = np.clip(np.rint((norm + 1.0) * LUMA_CENTER), 0, 1023).astype(np.uint16)
    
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
    
    return frames, np.float32(max_val)

def encode_layer(tensor: np.ndarray, seed: int) -> dict:
    """Encode one layer as HEVC Main10."""
    frames, scale = tensor_to_frames(tensor)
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
        "seed": seed,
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

def main():
    print("=== Multithreaded VideoToolbox Decode Benchmark ===\n")
    
    # Generate 3 independent test layers
    print("Generating 3 test layers (q_proj shape: 12544x896)...")
    layers = [generate_test_layer(seed=i) for i in range(3)]
    print(f"  Total: {sum(l.size for l in layers)/1e6:.1f}M params, "
          f"{sum(l.nbytes for l in layers)/1e6:.1f} MB (f32)\n")
    
    # Encode all 3
    print("Encoding 3 layers as HEVC Main10...")
    t0 = time.time()
    encoded = [encode_layer(l, seed=i) for i, l in enumerate(layers)]
    enc_time = time.time() - t0
    total_hevc = sum(len(e["hevc"]) for e in encoded)
    print(f"  Encoded in {enc_time:.2f}s -> {total_hevc/1e6:.1f} MB HEVC\n")
    
    # --- Single-threaded baseline ---
    print("Single-threaded decode (baseline):")
    t0 = time.time()
    results_st = []
    for enc in encoded:
        elapsed, result = decode_single(enc)
        results_st.append(result)
    st_time = time.time() - t0
    st_throughput = total_hevc / st_time / 1e6
    print(f"  3 layers in {st_time:.3f}s -> {st_throughput:.0f} MB/s\n")
    
    # --- 2-thread parallel ---
    print("2-thread parallel decode:")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(decode_single, enc) for enc in encoded]
        results_2t = [f.result()[1] for f in as_completed(futures)]
    t2_time = time.time() - t0
    t2_throughput = total_hevc / t2_time / 1e6
    print(f"  3 layers in {t2_time:.3f}s -> {t2_throughput:.0f} MB/s "
          f"({t2_throughput/st_throughput:.2f}x speedup)\n")
    
    # --- 3-thread parallel ---
    print("3-thread parallel decode:")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(decode_single, enc) for enc in encoded]
        results_3t = [f.result()[1] for f in as_completed(futures)]
    t3_time = time.time() - t0
    t3_throughput = total_hevc / t3_time / 1e6
    print(f"  3 layers in {t3_time:.3f}s -> {t3_throughput:.0f} MB/s "
          f"({t3_throughput/st_throughput:.2f}x speedup)\n")
    
    # --- Verify correctness ---
    print("Verification (all 3 methods should produce identical results):")
    for i in range(3):
        diff_st = np.abs(results_st[i] - layers[i]).max()
        diff_2t = np.abs(results_2t[i] - layers[i]).max()
        diff_3t = np.abs(results_3t[i] - layers[i]).max()
        print(f"  Layer {i}: st={diff_st:.2e}  2t={diff_2t:.2e}  3t={diff_3t:.2e}")
    print()
    
    # --- Summary ---
    print("=== Summary ===")
    print(f"Single-thread:  {st_throughput:6.0f} MB/s  ({st_time:.3f}s)")
    print(f"2-thread:       {t2_throughput:6.0f} MB/s  ({t2_time:.3f}s)  {t2_throughput/st_throughput:.2f}x")
    print(f"3-thread:       {t3_throughput:6.0f} MB/s  ({t3_time:.3f}s)  {t3_throughput/st_throughput:.2f}x")
    print(f"\nTarget: 400-600 MB/s (40-60% of 4K60 hardware capability)")
    
    if t3_throughput >= 400:
        print("✓ Multithreaded decode hits target throughput.")
        print("  VideoToolbox can parallelize across Media Engine units.")
    elif t3_throughput >= 300:
        print("✓ Partial success. Multithreading helps but doesn't fully saturate hardware.")
        print("  Consider larger frames or lower-level API access.")
    else:
        print("✗ Multithreading did not help significantly.")
        print("  VideoToolbox may serialize decode requests internally.")
        print("  Need to investigate: larger frames, session reuse, or Metal compute decode.")

if __name__ == "__main__":
    main()
