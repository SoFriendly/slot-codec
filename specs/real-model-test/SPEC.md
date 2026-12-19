# Real Model Test Spec

## Goal
Validate weight-as-video streaming with an actual GGUF model (Qwen2.5-0.5B or similar small model) to measure:
1. Real inference throughput (tokens/sec) with layer-by-layer decode
2. Whether the Media Engine can keep pace with GPU/Metal compute
3. Actual memory footprint (should be ~1 layer in RAM, not full model)

## Approach

### Option A: Use llama.cpp with custom backend
Fork llama.cpp, replace GGUF mmap loader with VideoToolbox streaming decoder.
- Pros: Real inference loop, real compute kernels
- Cons: Complex integration, requires C++ changes

### Option B: Python + llama-cpp-python wrapper
Use llama-cpp-python but monkey-patch the weight loading path.
- Pros: Easier integration
- Cons: May not expose enough hooks for custom loader

### Option C: Minimal inference loop from scratch
Write a simple transformer inference loop in Python/Metal that:
- Loads Qwen2.5-0.5B weights as HEVC frames
- Decodes layer-by-layer
- Runs forward pass (attention + FFN) on GPU via MPS or Metal
- Measures end-to-end latency

**Recommended**: Start with Option A (llama.cpp fork) if time permits, otherwise Option C for a quick proof-of-concept.

## Test plan
1. Download Qwen2.5-0.5B-Instruct GGUF (Q4_K_M or F16)
2. Convert weights to HEVC frames (one video per layer)
3. Run inference with 100-token prompt
4. Measure:
   - Token generation rate (tokens/sec)
   - Time to first token
   - Peak RAM usage (should be ~1-2 layers, not full 0.5B model)
   - CPU/GPU/Media Engine utilization

## Success criteria
- Throughput ≥ 10 tokens/sec (acceptable for interactive use)
- RAM usage < 200 MB (vs 500+ MB for full model in RAM)
- Media Engine decode does not stall GPU compute by >20%

## Blockers
- Need a small GGUF model file (Qwen2.5-0.5B or smaller)
- May need to write Metal/MPS inference kernels if using Option C

## Next steps
1. Search for existing small GGUF models on disk or download
2. Prototype a minimal loader that reads GGUF and converts to HEVC
3. Test with simple forward pass before full inference loop