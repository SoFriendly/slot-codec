"""Test optimized native decoder with 512-row frames.

Previous best: 274 MB/s (512-row, 3-thread, original decoder)
Goal: beat that with session cache + NEON copies.
"""

import time
import numpy as np
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, "/Volumes/EXT/GitHub/frontier/slot-codec/src")
from slot_codec.vt_native import vt_encode_y10, vt_decode_y10

LUMA_CENTER = 511.5
FRAME_HEIGHT = 512  # back to original

def pad64(n: int) -> int:
    return ((n + 63) // 64) * 64

def generate_test_layer(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((12544, 896)).astype(np.float32) * 0.02
    w += rng.standard_normal((12544, 1)).astype(np.float32) * 0.005
    return w

def tensor_to_frames(tensor: np.ndarray) -> tuple[np.ndarray, np.float32]:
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
    y_all = vt_decode_y10(
        enc["hevc"],
        expected_frames=enc["n_frames"],
        width=enc["width"],
        height=enc["height"],
    )
    rows, cols = enc["rows"], enc["cols"]
    flat = y_all.reshape(-1, enc["width"])[:rows, :cols]
    
    norm = (flat.astype(np.float32) - LUMA_CENTER) / LUMA_CENTER
    return norm * enc["scale"]

def decode_single(enc: dict) -> tuple[int, float, np.ndarray]:
    t0 = time.time()
    result = decode_layer(enc)
    return enc["seed"], time.time() - t0, result

def main():
    print("=== Optimized Decoder: 512-row frames ===\n")
    
    layers = [generate_test_layer(seed=i) for i in range(3)]
    print(f"Generated 3 layers: {sum(l.size for l in layers)/1e6:.1f}M params\n")
    
    print(f"Encoding with {FRAME_HEIGHT}-row frames...")
    t0 = time.time()
    encoded = [encode_layer(l, seed=i) for i, l in enumerate(layers)]
    enc_time = time.time() - t0
    total_hevc = sum(len(e["hevc"]) for e in encoded)
    print(f"  {enc_time:.2f}s -> {total_hevc/1e6:.1f} MB HEVC\n")
    
    print("Single-threaded decode:")
    t0 = time.time()
    results_st = {}
    for enc in encoded:
        seed, elapsed, result = decode_single(enc)
        results_st[seed] = result
    st_time = time.time() - t0
    st_throughput = total_hevc / st_time / 1e6
    print(f"  {st_time:.3f}s -> {st_throughput:.0f} MB/s\n")
    
    print("3-thread parallel decode:")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(decode_single, enc) for enc in encoded]
        results_3t = {f.result()[0]: f.result()[2] for f in as_completed(futures)}
    t3_time = time.time() - t0
    t3_throughput = total_hevc / t3_time / 1e6
    print(f"  {t3_time:.3f}s -> {t3_throughput:.0f} MB/s ({t3_throughput/st_throughput:.2f}x)\n")
    
    print("Verification:")
    for i in range(3):
        diff = np.abs(results_3t[i] - layers[i]).max()
        print(f"  Layer {i}: {diff:.2e}")
    print()
    
    print("=== Comparison ===")
    print(f"Previous best (original decoder): 274 MB/s")
    print(f"Optimized decoder (this run):     {t3_throughput:.0f} MB/s")
    print(f"Change: {(t3_throughput/274 - 1)*100:+.1f}%")
    
    if t3_throughput >= 274:
        print("\n✓ Session cache + NEON copies improved throughput.")
    else:
        print("\n✗ No improvement or regression.")
        print("  Session cache misses (different param sets per layer).")
        print("  NEON copies may not be the bottleneck.")

if __name__ == "__main__":
    main()
