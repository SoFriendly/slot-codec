"""1080p frames + multithreaded decode: test the combo.

1080p single-thread: 289 MB/s (from previous benchmark)
3-thread on 512-row: 274 MB/s (1.45x over 190 MB/s single-thread)

Test: 1080p frames with 2-3 concurrent decode threads.
Expected: 400+ MB/s if parallelism scales.
"""

import time
import numpy as np
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, "/Volumes/EXT/GitHub/frontier/slot-codec/src")
from slot_codec.vt_native import vt_encode_y10, vt_decode_y10

LUMA_CENTER = 511.5
FRAME_HEIGHT = 1080  # sweet spot from previous benchmark

def pad64(n: int) -> int:
    return ((n + 63) // 64) * 64

def generate_test_layer(seed: int = 42) -> np.ndarray:
    """Generate a realistic weight matrix (q_proj shape: 12544x896)."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((12544, 896)).astype(np.float32) * 0.02
    w += rng.standard_normal((12544, 1)).astype(np.float32) * 0.005
    return w

def tensor_to_frames(tensor: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Normalize to [-1,1], map to 10-bit luma, pack into 1080p frames."""
    max_val = float(np.max(np.abs(tensor)))
    if max_val == 0:
        max_val = 1.0
    norm = tensor / max_val
    y10 = np.clip(np.rint((norm + 1.0) * LUMA_CENTER), 0, 1023).astype(np.uint16)
    
    rows, cols = y10.shape
    width = pad64(cols)
    n_frames = (rows + FRAME_HEIGHT - 1) // FRAME_HEIGHT
    height = FRAME_HEIGHT

    frames = np.full((n_frames, height, width), int(round(LUMA_CENTER)), dtype=np.uint16)
    for f in range(n_frames):
        r0 = f * FRAME_HEIGHT
        r1 = min(rows, r0 + FRAME_HEIGHT)
        frames[f, : r1 - r0, :cols] = y10[r0:r1, :]
    
    return frames, np.float32(max_val)

def encode_layer(tensor: np.ndarray, seed: int) -> dict:
    """Encode one layer as HEVC Main10 with 1080p frames."""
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

def decode_single(enc: dict) -> tuple[int, float, np.ndarray]:
    """Decode and return (seed, elapsed, result)."""
    t0 = time.time()
    result = decode_layer(enc)
    return enc["seed"], time.time() - t0, result

def main():
    print("=== 1080p Frames + Multithreaded Decode ===\n")
    
    # Generate 3 independent test layers
    print("Generating 3 test layers (q_proj shape: 12544x896)...")
    layers = [generate_test_layer(seed=i) for i in range(3)]
    print(f"  Total: {sum(l.size for l in layers)/1e6:.1f}M params\n")
    
    # Encode all 3 with 1080p frames
    print(f"Encoding 3 layers as HEVC Main10 (frame height: {FRAME_HEIGHT})...")
    t0 = time.time()
    encoded = [encode_layer(l, seed=i) for i, l in enumerate(layers)]
    enc_time = time.time() - t0
    total_hevc = sum(len(e["hevc"]) for e in encoded)
    print(f"  Encoded in {enc_time:.2f}s -> {total_hevc/1e6:.1f} MB HEVC\n")
    
    # --- Single-threaded baseline ---
    print("Single-threaded decode (1080p frames):")
    t0 = time.time()
    results_st = {}
    for enc in encoded:
        seed, elapsed, result = decode_single(enc)
        results_st[seed] = result
    st_time = time.time() - t0
    st_throughput = total_hevc / st_time / 1e6
    print(f"  3 layers in {st_time:.3f}s -> {st_throughput:.0f} MB/s\n")
    
    # --- 2-thread parallel ---
    print("2-thread parallel decode:")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(decode_single, enc) for enc in encoded]
        results_2t = {f.result()[0]: f.result()[2] for f in as_completed(futures)}
    t2_time = time.time() - t0
    t2_throughput = total_hevc / t2_time / 1e6
    print(f"  3 layers in {t2_time:.3f}s -> {t2_throughput:.0f} MB/s "
          f"({t2_throughput/st_throughput:.2f}x speedup)\n")
    
    # --- 3-thread parallel ---
    print("3-thread parallel decode:")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(decode_single, enc) for enc in encoded]
        results_3t = {f.result()[0]: f.result()[2] for f in as_completed(futures)}
    t3_time = time.time() - t0
    t3_throughput = total_hevc / t3_time / 1e6
    print(f"  3 layers in {t3_time:.3f}s -> {t3_throughput:.0f} MB/s "
          f"({t3_throughput/st_throughput:.2f}x speedup)\n")
    
    # --- Verify correctness (using seed-based lookup to avoid ordering issues) ---
    print("Verification:")
    for i in range(3):
        diff_st = np.abs(results_st[i] - layers[i]).max()
        diff_2t = np.abs(results_2t[i] - layers[i]).max()
        diff_3t = np.abs(results_3t[i] - layers[i]).max()
        print(f"  Layer {i}: st={diff_st:.2e}  2t={diff_2t:.2e}  3t={diff_3t:.2e}")
    print()
    
    # --- Summary ---
    print("=== Summary ===")
    print(f"Single-thread (1080p):  {st_throughput:6.0f} MB/s  ({st_time:.3f}s)")
    print(f"2-thread (1080p):       {t2_throughput:6.0f} MB/s  ({t2_time:.3f}s)  {t2_throughput/st_throughput:.2f}x")
    print(f"3-thread (1080p):       {t3_throughput:6.0f} MB/s  ({t3_time:.3f}s)  {t3_throughput/st_throughput:.2f}x")
    
    print(f"\nPrevious best (512-row, 3-thread): 274 MB/s")
    print(f"Target: 400+ MB/s (40% of 4K60 capability)")
    
    best = max(t2_throughput, t3_throughput)
    if best >= 400:
        print(f"\n✓✓ SUCCESS: {best:.0f} MB/s achieved!")
        print("  1080p frames + multithreading unlocks higher throughput.")
        print("  This is viable for streaming 7B+ models with zero RAM.")
    elif best >= 350:
        print(f"\n✓ Good progress: {best:.0f} MB/s")
        print("  Closer to target, but still below 400 MB/s.")
        print("  Consider: session reuse, lower-level API, or hybrid approach.")
    else:
        print(f"\n✗ Still below target: {best:.0f} MB/s")
        print("  Python VideoToolbox bindings may be the bottleneck.")
        print("  Need C/Swift implementation for full hardware utilization.")

if __name__ == "__main__":
    main()
