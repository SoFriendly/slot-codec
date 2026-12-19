# Int4 Weight Packing Spec

## Problem
Current weight-as-video approach: 1 weight per 10-bit luma pixel = 7 bits/weight after HEVC compression. Decode throughput: 214 MB/s = 243M weights/s. For a 0.5B model this is marginal; larger models need more throughput.

## Solution: Pack 2 weights per 8-bit sample
Quantize weights to int4 (symmetric, per-tensor scale), then pack two int4 values into a single 8-bit sample before encoding as 10-bit luma.

### Quantization
- Symmetric per-tensor: `scale = max(|w|) / 7.0`
- Map weights to [0, 14] (unsigned int4 with center offset 7)
- High nibble = even-index weight, low nibble = odd-index weight
- Dequantize: `(q - 7.5) * scale`

### Packing
- Tensor shape (M, N) → packed shape (M, N/2)
- Each byte stores 2 weights
- Reshape to 2D, encode as HEVC Main10 frames

### Decode
- Extract top 8 bits from 10-bit luma (lossless for uint8 range)
- Unpack nibbles, dequantize

## Results (prototype benchmark)
- **Size**: 20.2 MB vs 34.0 MB f16-luma = 40.6% reduction
- **Bits/weight**: 4.17 vs 7.02 = 40% compression gain
- **Decode speed**: 1.36x faster (0.118s vs 0.16s)
- **Quality**: ~24% relative error vs ~2.3% for f16-luma

### Quality concern
Int4 quantization error (24% relative) is higher than expected. GGUF Q4_K typically achieves 5-10% error. This prototype uses naive symmetric int4 without:
- Per-channel or per-group scales
- K-means or importance-matrix quantization
- Residual correction

**Action**: Test with actual GGUF int4 weights to see if real-world quantization is better.

## Trade-offs
- **Pro**: 40% smaller, 1.36x faster decode
- **Con**: 10x worse reconstruction quality (24% vs 2.3% relative error)
- **Verdict**: Quality regression may be unacceptable for inference. Need better quantization scheme.

## Next steps
1. Test with real Q4_K GGUF weights (llama.cpp format)
2. If error still >10%, consider:
   - Int8 packing (1 weight per byte, 2x throughput, ~3% error)
   - Hybrid: int4 for attention, f16 for FFN
   - Per-group scales (group size 32 or 64)

## References
- `benchmarks/bench_weight_stream_int4.py` — prototype implementation
- GGUF quantization types: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md