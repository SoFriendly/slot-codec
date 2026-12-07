# Requirements & Experiment Spec: Hardware Video-Codec & 4-Bit LUT KV Slot Compression

**Status:** Phase 1, Phase 2, and Phase 3 **COMPLETED** on real Qwen4-35B-A3B (1.35 GiB hybrid) and Qwen3-4B (4.18 GiB pure dense) slot `.bin` files — **`hevc10_q65` PASSED the accuracy & Pareto gate** (see `README.md` and `results_*.json`)
**Target component:** `coldpage.slots.SlotCache` (`--slot-cache` / `--slot-cache-archive`) — graduate to a standalone library/CLI if Phase 2 passes the ship gate
**Target hardware:** Apple Silicon (M4 Pro 48 GB) with idle hardware Media Engine (`hevc_videotoolbox` via `ffmpeg`) and CPU `zstd`

---

## 1. Problem

`SlotCache` restores a 30k-token Qwen4-35B-A3B conversation after a `llama-server` restart in **0.93 s** instead of **70.7 s**, but each saved `coldpage-*.bin` state file is **~1.42 GB** (~47 KB/token: `f16` KV cache, Gated DeltaNet recurrent state, sparse-attention index, and MTP draft cache).

- At 1.42 GB per conversation, a 16 GB fast SSD tier holds only ~11 active conversations before spilling to the archive tier, and moving uncompressed 1.42 GB blobs across slow external disks adds multi-second I/O overhead.
- Plain byte compressors (`gzip`, `zstd`) barely shrink raw `f16` tensors (~1.1×–1.2×) because the lower mantissa bits behave like uniform noise.

## 2. Core Hypothesis

Treat the 2D `f16` KV-cache tensors inside a `llama-server` slot state as **10-bit monochrome video frames** and compress/decompress them on **Apple Silicon's dedicated hardware Media Engine (`hevc_videotoolbox`)**, which sits 0% utilized while the GPU runs `llama-server`.

Specifically, test whether:
1. Per-channel-normalized **10-bit luma HEVC** (`p010le`, `Y` plane only — zero chroma subsampling) shrinks `coldpage-*.bin` files by **≥3×–8×** (1.42 GB → ~180–450 MB).
2. Hardware encode/decode stays fast enough (**<1.0 s** restore on M4 Pro) with **0% GPU contention**.
3. Restored slot states preserve downstream accuracy (**11/11** on `benchmarks/long_conversation/run.py` and **0** crash/corruption in `llama-server`).
4. Optional **I-frame / P-frame prefix sharing** (encoding a shared Zone-1 system prompt as the I-frame and conversation-specific turns as P-frames) yields cross-conversation deduplication natively inside H.265.

## 3. Non-Goals

- Do **not** modify `llama.cpp` internals or require a custom fork of `llama-server`. All compression happens strictly on the `.bin` files produced/consumed by `POST /slots/{id}?action=save|restore`.
- Do **not** ship this in core `coldpage` if it fails to beat simpler CPU baselines (`bit-plane + zstd` or `per-channel q8 + zstd`) on the size / restore-time / accuracy Pareto frontier.
- Do **not** apply lossy video compression to non-KV metadata or sensitive recurrent state (see Section 4.1).

## 4. Technical Architecture

### 4.1 Binary Slot Dissection (Critical First Step)

A `llama-server` slot file (`llama_state_seq_save_file`) is **not** a homogeneous flat `f16` array. It contains:
1. Header & version magic bytes, token IDs, cell metadata, positions.
2. **Attention KV tensors** (`f16` `[n_tokens × n_embd_k_gqa]` and `[n_tokens × n_embd_v_gqa]` per attention layer — the bulk of the file).
3. **Hybrid recurrent / auxiliary state** (on Qwen4: 30 Gated DeltaNet recurrent matrices, sparse-attention index buffers, MTP draft state).

**Hard requirement:** Parse the exact `llama.cpp` slot file layout first (`inspect_slot.py`).
- **Metadata, headers, token IDs, indices, and Gated DeltaNet recurrent state MUST be preserved bit-exact lossless** (raw or `zstd`). Touching recurrent state or pointer/index headers with lossy DCT will corrupt decoding or crash `llama-server`.
- **Only the 2D `f16` K and V tensor blocks** are routed through the video codec (or quantization baselines).

### 4.2 Protecting LLM Outlier Channels (Before Video Encoding)

Standard video codecs assume smooth pixel histograms and use 4:2:0 chroma subsampling + 8×8/16×16 DCT blocks. Feeding raw `f16` KV values directly into HEVC will smear attention-sink outlier channels and destroy perplexity.

Required preprocessing per KV tensor block `[T, C]` (tokens × channels):
1. **Per-channel outlier scaling:** Compute per-channel scale `s[c] = max(|X[:, c]|)` (or `absmax` per `[block, c]`) and store `s` losslessly in the sidecar header (`f16`, negligible bytes).
2. **Normalize to signed 10-bit integer range:** Map `X[:, c] / s[c]` from `[-1, 1]` into `[0, 1023]` (`uint16` shifted for `p010le` luma plane).
3. **Luma-only (`Y`) packing:** Pack normalized values strictly into the 10-bit **Y (luma)** plane (set U/V planes to constant neutral `512` so chroma encodes in ~0 bytes and **no 4:2:0 spatial subsampling** ever touches KV data).
4. **2D frame layout:** Reshape `[T, C]` into frames of width `C` (padded to multiple of 16) × height `H` (e.g. `H = 512` or `1024` tokens/frame, 1 frame per layer-chunk) so adjacent tokens remain vertically adjacent and channels remain horizontally aligned.

### 4.3 Hardware Encode / Decode Pipeline

- **Encode (on slot archive / cold sleep):**
  - Pipe raw 10-bit `p010le` luma frames into `ffmpeg -c:v hevc_videotoolbox -profile:v main10 -q:v <Q>` (sweep quality `Q` across `{65, 75, 85, 92, 98}` + lossless `ffv1` / `hevc` reference).
  - Package into a self-contained container (`.ctxvid` or tar/struct): `[lossless slot header + non-KV state (zstd)] + [per-channel f16 scales (zstd)] + [HEVC Annex-B / MP4 KV stream]`.
- **Decode (on slot restore / unarchive):**
  - Decode HEVC stream via hardware VideoToolbox (`ffmpeg -hwaccel videotoolbox`) back to `p010le`, un-normalize via stored per-channel `s[c]` back to exact `f16` byte layout, splice back into the exact `llama-server` `.bin` byte offsets, and hand the reconstructed `.bin` to `POST /slots/{id}?action=restore`.

### 4.4 Integration Hook in `SlotCache`

Target integration point is the **tier boundary** in `src/coldpage/slots.py` (`_archive_one` and `_unarchive`) — keeping the hot fast-tier save/restore completely uncompressed (223–311 ms) while compressing cold archived conversations in the background thread:
- Background `_archive_one`: raw `.bin` → compressed `.ctxvid` on archive disk (zero latency on the request path).
- On-demand `_unarchive`: `.ctxvid` → reconstructed `.bin` on fast tier before `llama-server` restores it.
- Optional opt-in CLI flag: `--slot-cache-codec {none,bitplane-zstd,q8-zstd,lut4-zstd,hevc10}`.

### 4.5 Non-Uniform 4-Bit Quantile LUT Baselines (`lut4-zstd` & `lut4-modos`)

To separate the benefit of **4-bit quantization** from **2D video transform coding (`hevc10`)**, we include two fast, cross-platform, zero-`ffmpeg` 4-bit baselines built on established prior art (**QLoRA NF4 / empirical quantile LUT quantization**, **KIVI** per-channel scaling, and **StreamingLLM** sink/tail retention):

1. **`lut4-zstd`:** Apply per-channel `absmax` scaling `s[c]` (`f16`, stored losslessly) so outlier channels stay intact, fit a 16-entry empirical quantile LUT per KV block, pack two 4-bit indices per byte, and compress with `zstd -3`. Decode is a single nibble unpack + 16-entry LUT gather + channel rescale.
2. **`lut4-modos`:** Extends `lut4-zstd` with two additions:
   - **Mixed-precision sink & tail retention:** Keep the first 8 attention-sink tokens and last 128 recent tokens in **bit-exact `f16`** (~0.5% of tokens at 30k context) while compressing the middle bulk at 4-bit LUT precision.
   - **Unbiased stochastic dithering:** Probabilistically interpolate between adjacent LUT levels `l_i <= x <= l_{i+1}` with `P(l_{i+1}) = (x - l_i)/(l_{i+1} - l_i)` so $\mathbb{E}[q \cdot \hat{k}] = q \cdot k$ remains unbiased across channels.
3. **Incremental dirty-chunk saves (Phase 3):** Split KV blocks into 512-token chunks so saving turn $N+1$ of a 30k-token chat only encodes the new tail chunk and reuses unchanged prefix chunks.

## 5. Required Baselines (Must Beat These Honestly)

Every experiment run MUST measure the exact same `coldpage-*.bin` file(s) across all 6 codecs:

| Codec | Lossless? | Description |
| :--- | :---: | :--- |
| `raw` | Yes | Uncompressed `llama-server` `.bin` (baseline: 1.42 GB) |
| `zstd` | Yes | Plain `zstd -3` on raw `.bin` |
| `bitplane-zstd` | Yes | Byte-shuffle (exponent/mantissa split) on `f16` KV blocks + `zstd -3` |
| `q8-zstd` | Near-lossless | Per-channel `int8` quantization of `f16` KV blocks + `zstd -3` |
| `lut4-zstd` | Lossy (4-bit LUT) | Per-channel scaled 16-level non-uniform quantile LUT (2 nibbles/byte) + `zstd -3` |
| `lut4-modos` | Mixed (`f16` sinks/tail + 4-bit LUT) | Modos regional precision (exact `f16` first 8 + last 128 tokens) + unbiased dithered 4-bit LUT on bulk |
| `hevc10` | Lossy (swept `Q`) | Per-channel normalized 10-bit luma HEVC via Apple `hevc_videotoolbox` |

### Synthetic Dry-Run Baseline (82.06 MB synthetic slot, 22.8× outlier channels, M4 Pro, 0% GPU)

*Caveat: synthetic correlated RoPE waves are friendlier to 2D DCT than real LLM KV noise; real Qwen4/Qwen2.5 `.bin` runs are required before shipping.*

| Codec | Size (MB) | Ratio | Encode | Decode | Lossless Shell | KV RMSE | KV Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw` | 82.06 | 1.00× | 0 ms | 0 ms | EXACT | 0.00000 | 1.000000 |
| `zstd` | 75.60 | 1.09× | 320 ms | 409 ms | EXACT | 0.00000 | 1.000000 |
| `bitplane-zstd` | 69.64 | 1.18× | 382 ms | 344 ms | EXACT | 0.00000 | 1.000000 |
| `q8-zstd` | 39.93 | 2.06× | 267 ms | 215 ms | EXACT | 0.01068 | 0.999981 |
| **`lut4-zstd`** | **18.77** | **4.37×** | 732 ms | **172 ms** | EXACT | 0.14442 | 0.996661 |
| **`hevc10_q65`** | **16.40** | **5.00×** | 654 ms | 386 ms | EXACT | 0.11249 | 0.997946 |
| `hevc10_q75` | 22.32 | 3.68× | 811 ms | 419 ms | EXACT | 0.05736 | 0.999469 |
| `hevc10_q85` | 29.32 | 2.80× | 728 ms | 435 ms | EXACT | 0.02547 | 0.999895 |
| `hevc10_q92` | 38.71 | 2.12× | 688 ms | 471 ms | EXACT | 0.00980 | 0.999984 |

## 6. Evaluation Metrics & Acceptance Gates

Test on **two real models/slot layouts** (at minimum Qwen4-35B-A3B 30k-token slot state from `benchmarks/slot_cache/restart.py`, plus a pure dense attention model like `qwen2.5:7b` on `llama-server` where KV cache is >95% of the slot file).

### Metrics recorded per codec & quality setting
1. **Compression ratio** (`raw_bytes / compressed_bytes`) and absolute MB saved.
2. **Encode time (ms)** and **Decode + splice time (ms)** on M4 Pro.
3. **Peak CPU % and GPU %** during encode/decode (verify Media Engine offloads off GPU).
4. **Reconstruction error on KV tensors:** RMSE, max abs error, and mean cosine similarity per layer.
5. **End-to-end LLM fidelity (non-negotiable):**
   - `benchmarks/long_conversation/run.py` after save → compress → decompress → restore: must score **11/11** (0 regressions vs `raw`).
   - Logprob / perplexity drift on a 512-token continuation from the restored slot (ΔPPL).
   - `llama-server` restore succeeds with `HTTP 200` and exact `cache_n` token reuse.

### Ship / Kill Criteria
- **Ship `hevc10`** (as a standalone repo + optional `coldpage` plugin) only if on real slot `.bin` files it:
  - Scores **11/11** on the restored long-conversation benchmark with ΔPPL **< 0.05** (or <1% relative),
  - Beats `lut4-zstd` on the size/accuracy Pareto curve (either smaller at equal fidelity, or materially higher fidelity at ≥3× compression), **AND**
  - Decode + splice latency stays **≤1.5 s** on a 1.4 GB slot file.
- **Ship `lut4-zstd` or `q8-zstd` instead** if `hevc10` degrades accuracy on real KV noise or fails to beat `lut4-zstd` / `q8-zstd` (which require no `ffmpeg` or platform-specific VideoToolbox).

## 7. Implementation Plan

1. **Phase 1 — Slot Inspector (`benchmarks/slot_codec/slot_format.py`) [Built]:**
   - Inspect a real Qwen4 `coldpage-*.bin` and a dense `qwen2.5:7b` `.bin` against `llama.cpp`'s `llama_state_seq_save_file` format.
   - Output exact byte-range breakdown: `% header/meta`, `% K tensors`, `% V tensors`, `% DeltaNet / recurrent`, `% MTP / other`.
   - *Gate:* Verify round-trip byte-for-byte identity (`sha256` match) after parse → splice before touching any codec.
2. **Phase 2 — Codec Benchmark Harness (`benchmarks/slot_codec/bench.py`, `codecs.py`) [Built]:**
   - Implemented `zstd`, `bitplane-zstd`, `q8-zstd`, `lut4-zstd`, and `hevc10` (`ffmpeg -c:v hevc_videotoolbox`) on parsed K/V regions with unit tests in `tests/test_slot_codec.py`.
   - Next (once GPU is idle): run on a real Qwen4 30k-token `.bin` + dense `qwen2.5:7b` `.bin` and verify restored 11/11 accuracy & ΔPPL.
3. **Phase 3 — Prefix I-Frame / P-Frame Experiment (Stretch):**
   - Save two conversations sharing a 12.5k-token system prompt; encode shared prefix as I-frame and conversation tail as P-frame; measure marginal bytes per additional conversation.
4. **Phase 4 — Decision & Packaging:**
   - Record raw results in `benchmarks/results/slot_codec_*.json` and `docs/BENCHMARKS.md`.
   - If the winning codec passes the ship gate, extract it into a standalone repo/package so `llama-server`, `LMCache`, and `MLX` users can adopt it without Coldpage, and wire it into `SlotCache._archive_one` / `_unarchive` as an optional plugin (`--slot-cache-codec`).

## 8. Open Risks

- **Slot binary format drift:** `llama.cpp` changes internal slot serialization across versions; the parser must validate version magic bytes and fall back gracefully to `raw` / `bitplane-zstd` on unknown versions so `SlotCache` never breaks a request.
- **Hybrid model KV fraction:** On Qwen4-35B-A3B (30 DeltaNet + 10 sparse-attention layers), if non-KV state turns out to be >50% of the 1.42 GB file, compressing only KV tensors will cap maximum total shrinkage (Phase 1's byte breakdown will reveal this immediately in 5 minutes!).
- **Temporal/spatial discontinuities in K/V layout:** If `llama.cpp` stores KV head-major vs token-major, reshaping incorrectly will look like white noise to HEVC; Phase 1 must verify exact tensor stride order before encoding frames.
