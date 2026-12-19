# Multithreaded Decode Spec

## Problem
Single-threaded VideoToolbox decode: 214 MB/s. For larger models (7B, 35B), this may not keep pace with GPU compute even with int4 packing.

## Solution: Multi-threaded hardware decode
VideoToolbox can run multiple decode sessions in parallel on the same Media Engine. Test whether 2-3 concurrent decode threads can sustain higher throughput.

### Architecture
- **Main thread**: GPU compute loop (Metal/MPS kernels)
- **Decode thread 1**: Pre-decodes layer N+1
- **Decode thread 2**: Pre-decodes layer N+2 (optional, for deeper pipeline)

Double-buffering: while GPU computes layer N, Media Engine decodes layer N+1 in background.

### Threading model
Python `threading` module is sufficient — VideoToolbox releases the GIL during decode, so Python threads can drive multiple hardware sessions concurrently.

Alternative: Use `concurrent.futures.ThreadPoolExecutor` with 2-3 worker threads.

## Test plan
1. Modify benchmark to run 2-3 decode sessions concurrently
2. Measure aggregate throughput (should be 1.5-2.5x single-threaded)
3. Test with realistic compute workload (simulated matmuls that take ~10ms/layer)
4. Verify that Media Engine doesn't become the bottleneck

## Expected results
- 2 threads: ~350-400 MB/s aggregate
- 3 threads: ~450-550 MB/s aggregate (diminishing returns)
- Media Engine saturation point: ~600 MB/s (hardware limit)

## Risks
- VideoToolbox may serialize decode requests internally (no parallel speedup)
- CPU overhead from Python threading may offset gains
- Memory pressure from multiple frame buffers

## Fallback
If multithreading doesn't help, consider:
- **Smaller frames**: Decode at 1/4 resolution, upscale in shader (trades quality for speed)
- **Lossless HEVC**: Faster encode/decode, but larger files (may still win on throughput)
- **Hybrid**: Use zstd for small models (<1B), HEVC for larger ones

## Next steps
1. Prototype 2-thread decode in benchmark
2. Measure actual speedup
3. If successful, integrate into real inference loop with double-buffering