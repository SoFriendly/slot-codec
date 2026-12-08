# slot-codec

Compress `llama-server` `.bin` KV cache slot files into `.ctxvid` archives on disk, using Apple Silicon's hardware H.265 encoder (10-bit monochrome via VideoToolbox, 0% GPU) or offline GGML `Q4_0`/`Q8_0` + `zstd`.

Headers, token IDs, cell metadata, hybrid recurrent/DeltaNet states, and the first 4 attention-sink tokens of every KV block stay bit-exact `F16`. Only the attention K/V tensors are compressed.

Built and tested on **macOS (Apple Silicon M1–M4)** with an auto-compiled native C++ `VideoToolbox` library (`libslot_vt.dylib`, zero `ffmpeg` subprocess/pipe overhead, 4-thread hardware decode) and on **Linux/CUDA (NVIDIA L4 `hevc_nvenc -rc constqp -qp`)**. Pure-CPU `q8-zstd`, `q4-block32-zstd`, and `bitplane-zstd` work everywhere.

<p align="center">
  <img src="assets/qwen4_kv_frames_2x2.png" alt="Qwen4 30k-token K and V attention cache rendered as 10-bit monochrome video frames" width="680" />
</p>
<p align="center">
  <em>30,020-token Qwen4-35B-A3B KV cache exported as a 10-bit monochrome QuickTime movie (top: K layers 0–1; bottom: V layers 0–1). Vertical RoPE bands and per-channel stripes give HEVC spatial structure along the token axis.</em>
</p>

## When to use this vs `llama-server -ctk q4_0` / `q8_0`

If you want to cut **live VRAM** during inference, use `llama-server -ctk q8_0 -ctv q8_0` or `-ctk q4_0 -ctv q4_0`. `llama.cpp`'s native block-32 `q4_0` is strong (`3.56×` raw / `3.82×` with `zstd`, `+1.50%` WikiText-2 `ΔPPL`).

`slot-codec` is for **disk archiving** when you want to keep `F16` KV in VRAM while active:

- **Live `F16`, compressed cold slots:** keep active sessions unquantized in memory, compress parked `.bin` slots asynchronously in the background.
- **Per-slot quality choice without restarting `llama-server`:** `near-lossless` (`q8-zstd`, `2.29×`, `+0.08%` `ΔPPL`), `high` (`hevc10 q=75`, `2.80×`, `+1.67%` `ΔPPL`, `98.4%` top-1, 0% GPU), `q4` (offline GGML `Q4_0`, `4.24×`, `+2.58%` `ΔPPL`), or `ultra` (`hevc10 q=50`, `5.8–9.0×` past the ~4.2× 4-bit ceiling).
- **Shared-prefix P-frames (`42.6×`):** multiple conversations sharing a long system prompt or repo prefix can be stored as temporal HEVC delta frames (`13.8 MiB` vs `586 MiB` raw KV), which per-slot `q4_0 + zstd` can't do.

## WikiText-2 `ΔPPL` benchmark (`qwen3:4b`, 16k prefix, 100% `F16` KV)

Teacher-forced NLL, perplexity, and top-1 argmax agreement against raw `F16` over `512` held-out WikiText-2 test tokens conditioned on a restored `16,384`-token `qwen3:4b` KV cache (`2,304.3 MiB` raw `F16`). GPU slot 0 was erased before every restore and `cache_n = 16,383` was verified on every arm.

Raw data: [`wikitext2_ppl_v2_qwen3_4b.json`](benchmarks/results/wikitext2_ppl_v2_qwen3_4b.json) (current harness) · [`wikitext2_native_kv_qwen3_4b.json`](benchmarks/results/wikitext2_native_kv_qwen3_4b.json) · script: [`benchmarks/bench_ppl.py`](benchmarks/bench_ppl.py). An earlier run ([`wikitext2_ppl_qwen3_4b.json`](benchmarks/results/wikitext2_ppl_qwen3_4b.json)) predates the `logit_bias` teacher-forcing fix and is kept for reference only — v2 supersedes it.

| Codec / KV Mode | Size | Ratio | Encode | Decode | KV RMSE | Cosine | PPL | ΔPPL | % ΔPPL | Top-1 Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`llama.cpp -ctk/-ctv f16`) | `2,304.3 MiB` | `1.00×` | `0.0 s` | `0.0 s` | `0.0000` | `1.00000` | `7.7450` | `+0.0000` | `+0.00%` | `100.0%` |
| `zstd` (lossless) | `2,115.0 MiB` | `1.09×` | `13.5 s` | `13.0 s` | `0.0000` | `1.00000` | `7.7450` | `+0.0000` | `+0.00%` | `100.0%` |
| `llama.cpp -ctk/-ctv q8_0` (raw / +zstd) | `1,224.2` / `1,175.1 MiB` | `1.88×` / `1.96×` | *(runtime)* | — | — | — | `7.7387` | `−0.0062` | `−0.08%` | `99.8%` |
| `q8-zstd` (`--preset near-lossless`) | `1,004.6 MiB` | `2.29×` | `8.7 s` | `13.7 s` | `0.0186` | `0.99996` | `7.7508` | `+0.0058` | `+0.08%` | `99.2%` |
| `hevc10 q=85` (Media Engine) | `1,032.2 MiB` | `2.23×` | `4.2 s` | `8.1 s` | `0.0321` | `0.99989` | `7.7773` | `+0.0323` | `+0.42%` | `99.2%` |
| `hevc10 q=75` (`--preset high`) | `822.4 MiB` | `2.80×` | `4.0 s` | `7.1 s` | `0.0736` | `0.99941` | `7.8740` | `+0.1290` | `+1.67%` | `98.4%` |
| `llama.cpp -ctk/-ctv q4_0` (raw / +zstd) | `648.2` / `603.6 MiB` | `3.56×` / `3.82×` | *(runtime)* | — | — | — | `7.8613` | `+0.1164` | `+1.50%` | `95.3%` |
| `q4-block32-zstd` (`--preset q4`) | `543.3 MiB` | `4.24×` | `5.0 s` | `5.4 s` | `0.3264` | `0.99229` | `7.9448` | `+0.1998` | `+2.58%` | `94.9%` |
| `hevc10 q=65` (`--preset balanced`) | `652.6 MiB` | `3.53×` | `4.0 s` | `6.4 s` | `0.1465` | `0.99761` | `8.1411` | `+0.3961` | `+5.11%` | `95.5%` |
| `hevc10 q=50` (`--preset ultra`) | `397.1 MiB` | `5.80×` | `3.9 s` | `4.8 s` | `0.4048` | `0.98039` | `8.8559` | `+1.1109` | `+14.34%` | `91.0%` |
| `hevc10 q=40` | `229.7 MiB` | `10.03×` | `3.8 s` | `3.5 s` | `0.7235` | `0.93341` | `10.4406` | `+2.6957` | `+34.80%` | `84.0%` |
| `zero_kv_ctrl` (zeroed KV control) | *(zeroed)* | — | — | — | `2.7146` | — | `112.8740` | `+105.1290` | `+1357.38%` | `37.5%` |

Summary of the numbers (`qwen3:4b`):
- For single-slot ~4× offline archiving, `q4-block32-zstd` (`--preset q4`, `4.24×`, `+2.58%` `ΔPPL`) beats `hevc10 q=65` (`3.53×`, `+5.11%` `ΔPPL`) on dense perplexity, and doesn't need `ffmpeg`.
- At 0% GPU, `hevc10 q=75` (`2.80×`) gets 4.4× lower RMSE than `q4-block32-zstd`, lower `ΔPPL` (`+1.67%`), and `98.4%` top-1 agreement (ahead of both `llama.cpp q4_0` at `95.3%` and `q4-block32-zstd` at `94.9%`).
- Keeping tokens `0..3` bit-exact `F16` and scaling per 512-token tile keeps `hevc10` smooth down to `q=50` (`5.80×`, `91.0%` top-1) and `q=40` (`10.03×`, `84.0%` top-1), where 4-bit block quantization bottoms out around `4.2×`.

### Second model family: `Llama-3.1-8B-Instruct` WikiText-2 `ΔPPL` (16k prefix, NVIDIA L4 NVENC)

Same `16,384`-token prefix + `512`-token teacher-forced WikiText-2 evaluation (`2,048.3 MiB` raw `F16`, `cache_n = 16,383`). Raw data: [`wikitext2_ppl_llama31_8b_nvenc.json`](benchmarks/results/wikitext2_ppl_llama31_8b_nvenc.json) · [`wikitext2_ppl_llama31_8b_native.json`](benchmarks/results/wikitext2_ppl_llama31_8b_native.json).

| Codec / KV Mode | Size | Ratio | Encode | Decode | KV RMSE | Cosine | PPL | ΔPPL | % ΔPPL | Top-1 Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`llama.cpp -ctk/-ctv f16`) | `2,048.3 MiB` | `1.00×` | `0.0 s` | `0.0 s` | `0.0000` | `1.00000` | `4.9727` | `+0.0000` | `+0.00%` | `100.0%` |
| `llama.cpp -ctk/-ctv q8_0` (raw / +zstd) | `1,088.3` / `1,039.5 MiB` | `1.88×` / `1.97×` | *(runtime)* | — | — | — | `4.9759` | `+0.0033` | `+0.07%` | `98.4%` |
| `q8-zstd` (`--preset near-lossless`) | `902.7 MiB` | `2.27×` | `21.5 s` | `37.6 s` | `0.0103` | `0.99996` | `4.9767` | `+0.0040` | `+0.08%` | `98.8%` |
| `hevc10 q=85` (L4 NVENC) | `664.6 MiB` | `3.08×` | `14.7 s` | `29.2 s` | `0.0569` | `0.99907` | `5.0042` | `+0.0316` | `+0.63%` | `98.4%` |
| `hevc10 q=75` (L4 NVENC) | `541.2 MiB` | `3.79×` | `18.6 s` | `33.3 s` | `0.1003` | `0.99704` | `5.0473` | `+0.0746` | `+1.50%` | `95.9%` |
| `llama.cpp -ctk/-ctv q4_0` (raw / +zstd) | `576.3` / `542.7 MiB` | `3.55×` / `3.77×` | *(runtime)* | — | — | — | `4.9965` | `+0.0238` | `+0.48%` | `94.7%` |
| `q4-block32-zstd` (`--preset q4`) | `497.0 MiB` | `4.12×` | `24.1 s` | `32.9 s` | `0.2057` | `0.99305` | `4.9820` | `+0.0093` | `+0.19%` | `96.7%` |
| `hevc10 q=65` (L4 NVENC) | `401.0 MiB` | `5.11×` | `15.1 s` | `34.8 s` | `0.1904` | `0.98882` | `5.1670` | `+0.1943` | `+3.91%` | `90.4%` |
| `hevc10 q=50` (L4 NVENC) | `229.8 MiB` | `8.92×` | `15.2 s` | `24.4 s` | `0.3865` | `0.94624` | `5.6957` | `+0.7231` | `+14.54%` | `85.5%` |
| `hevc10 q=40` (L4 NVENC) | `101.4 MiB` | `20.19×` | `17.3 s` | `40.0 s` | `0.6251` | `0.85499` | `6.8600` | `+1.8874` | `+37.95%` | `81.2%` |
| `zero_kv_ctrl` (zeroed KV control) | *(zeroed)* | — | — | — | `1.6095` | — | `1882.04` | `+1877.07` | `+37748%` | `10.7%` |

On Llama-3.1-8B, `hevc10` encodes **1.6× faster than CPU `q4-block32-zstd`** on L4 NVENC (`14.7–15.1 s` vs `24.1 s`), hits **`98.4%` top-1 agreement at `3.08×`** (`q=85`) and **`95.9%` at `3.79×`** (`q=75`, beating native `q4_0`'s `94.7%`), and scales smoothly to `5.11×` (`q=65`) and `8.92×` (`q=50`). Offline `q4-block32-zstd` also beats native `llama.cpp -ctk/-ctv q4_0` on both disk size (`4.12×` vs `3.55×`) and `ΔPPL` (`+0.19%` vs `+0.48%`).

### 32k-token 10-needle verbatim recall (`Llama-3.1-8B` & `qwen3:4b`, NVIDIA L4 NVENC)

10 random verbatim needles (UUIDs, API keys, dollar amounts) placed at 5%–95% depth in a ~33k-token document, evaluated via `benchmarks/bench_needles.py` after erasing slot 0 and restoring from disk (`min_cache_n = 33,103` for Llama-3.1-8B, `33,932` for `qwen3:4b`). Raw data: [`needles_32k_llama31_8b_native.json`](benchmarks/results/needles_32k_llama31_8b_native.json) · [`needles_32k_llama31_8b_nvenc.json`](benchmarks/results/needles_32k_llama31_8b_nvenc.json) · [`needles_32k_qwen3_4b_native.json`](benchmarks/results/needles_32k_qwen3_4b_native.json) · [`needles_32k_qwen3_4b_nvenc.json`](benchmarks/results/needles_32k_qwen3_4b_nvenc.json).

| Codec | Llama-3.1-8B (`4,140 MiB`) | Llama Enc/Dec | `qwen3:4b` (`4,775 MiB`) | Qwen Enc/Dec |
| :--- | :---: | :---: | :---: | :---: |
| `raw F16` | `10/10` (`1.00×`) | — | `10/10` (`1.00×`) | — |
| Native `q8_0` (+zstd) | `10/10` (`1.88×` / `1.97×`) | *(runtime)* | `10/10` (`1.88×` / `1.96×`) | *(runtime)* |
| Offline `q8-zstd` | `10/10` (`2.28×`) | `53.7 s / 249.9 s` | `10/10` (`2.32×`) | `70.6 s / 152.9 s` |
| Native `q4_0` (+zstd) | `10/10` (`3.55×` / `3.78×`) | *(runtime)* | `9/10` (`3.56×` / `3.81×`) | *(runtime)* |
| Offline `q4-block32-zstd` | `10/10` (`4.11×`) | `64.2 s / 127.2 s` | `9/10` (`4.24×`, `0.901` sim) | `73.0 s / 126.1 s` |
| **`hevc10 q=85` (L4 NVENC)** | **`10/10`** (`3.08×`, `1,342 MiB`) | `39.5 s / 99.3 s` | **`10/10`** (`3.07×`, `1,558 MiB`) | `47.6 s / 114.0 s` |
| **`hevc10 q=75` (L4 NVENC)** | **`10/10`** (`3.79×`, `1,093 MiB`) | `40.8 s / 87.9 s` | **`9/10`** (`3.76×`, `0.994` sim) | `46.1 s / 110.1 s` |
| **`hevc10 q=65` (L4 NVENC)** | **`10/10`** (`5.11×`, `810 MiB`) | **`38.0 s / 85.0 s`** | `8/10` (`5.06×`, `944 MiB`) | **`44.9 s / 72.5 s`** |
| `hevc10 q=50` (L4 NVENC) | `2/10` (`8.94×`, `463 MiB`) | `38.1 s / 72.3 s` | `0/10` (`8.78×`, `544 MiB`) | `45.5 s / 77.0 s` |
| `zero_kv_ctrl` | `0/10` | — | `0/10` | — |

On **Llama-3.1-8B at 32k**, `hevc10 q=65` on L4 NVENC beats `q4-block32-zstd` on **every axis simultaneously**: **20% smaller** (`5.11×` vs `4.11×`), **`10/10` verbatim** (`1.000` char similarity), **1.7× faster encode** (`38.0 s` vs `64.2 s`), and **1.5× faster decode** (`85.0 s` vs `127.2 s`).

### 100-fact exact-retrieval stress test (`qwen3:4b`, NVIDIA L4 NVENC)

In a harder 100-item exact value retrieval test on `qwen3:4b` ([`exact100_qwen3_4b_nvenc.json`](benchmarks/results/exact100_qwen3_4b_nvenc.json)), `hevc10` dramatically outperforms 4-bit block quantization:

| Codec | Dense Ratio | Exact Value Correct | Exact Match vs. Raw |
| :--- | ---: | :---: | :---: |
| `raw` | `1.00×` | `75 / 100` | `100 / 100` |
| `q8-zstd` | `2.32×` | `75 / 100` | `90 / 100` |
| **`hevc10 q=85` (L4 NVENC)** | **`3.07×`** | **`74 / 100`** | `64 / 100` |
| **`hevc10 q=75` (L4 NVENC)** | **`3.76×`** | **`60 / 100`** | `50 / 100` |
| **`hevc10 q=65` (L4 NVENC)** | **`5.06×`** | **`51 / 100`** | `23 / 100` |
| `q4-block32-zstd` (4-bit) | `4.24×` | **`27 / 100`** | `0 / 100` |

Even at **`5.06×`** (20% smaller than `q4-block32-zstd`), `hevc10 q=65` retains nearly **2×** the exact retrieval accuracy of 4-bit quantization (`51/100` vs `27/100`), and `hevc10 q=85` (`3.07×`) virtually matches raw `F16` (`74/100` vs `75/100`).

## Quickstart (macOS / Apple Silicon)

Requires Python 3.11+ and `ffmpeg` + `zstd`:

```sh
brew install ffmpeg zstd llama.cpp
pip install -e .
```

Save a slot from `llama-server`, compress it, and restore it later:

```sh
mkdir -p ./slots
llama-server -m /path/to/model.gguf --port 8080 --slot-save-path ./slots -ngl 999 -fa on

# Save slot 0 after a conversation
curl -s http://127.0.0.1:8080/slots/0?action=save -d '{"filename":"chat.bin"}'

# Compress on Apple's Media Engine (--save-video is optional)
slot-codec compress ./slots/chat.bin -o ./slots/chat.ctxvid --preset high --save-video ./kv_memory.mp4
open ./kv_memory.mp4

# Inspect raw .bin or compressed .ctxvid
slot-codec inspect ./slots/chat.ctxvid

# Decompress and restore (works across llama-server restarts)
slot-codec decompress ./slots/chat.ctxvid -o ./slots/chat.bin
curl -s http://127.0.0.1:8080/slots/0?action=restore -d '{"filename":"chat.bin"}'

# Auto-archive cold slots in the background
slot-codec watch ./slots --preset high --min-age 60
```

### Ollama models

Ollama doesn't expose `llama-server`'s `--slot-save-path` or `/slots/{id}?action=save|restore` API yet, so `slot-codec` can't talk directly to `ollama serve`. You can still reuse any model you already pulled with Ollama without re-downloading it: look up the `sha256-...` model layer in `~/.ollama/models/manifests/registry.ollama.ai/library/<model>/<tag>` and pass `~/.ollama/models/blobs/sha256-...` directly to `llama-server -m`. That's how the `qwen3:4b` benchmarks above were run.

### Using with [Coldpage](https://github.com/SoFriendly/coldpage)

Install `slot-codec` in the same environment as [Coldpage](https://github.com/SoFriendly/coldpage) and pass `--slot-cache-codec` to compress cold archived slots automatically while keeping the hot NVMe tier raw:

```sh
coldpage proxy --preset hybrid --upstream http://127.0.0.1:8080 \
  --slot-cache ./slots --slot-cache-archive /path/to/archive --slot-cache-codec high
```

### Presets

| Preset | Codec | Dense KV Ratio | WikiText-2 ΔPPL (`qwen3:4b`) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `high` | `hevc10 q=75` | `~2.8–3.3×` | `+1.67%` (`98.4%` top-1) | 0% GPU on Media Engine, `RMSE 0.074` |
| `q4` | `q4-block32-zstd` | `~4.24×` | `+2.58%` (`94.9%` top-1) | Offline GGML `Q4_0` + `zstd`, pure CPU, no `ffmpeg` |
| `balanced` *(default)* | `hevc10 q=65` | `~3.5–4.3×` | `+5.11%` (`95.5%` top-1) | 0% GPU; `10/11` dense, `11/11` Qwen4, `19/36` LongBench-v2 |
| `ultra` | `hevc10 q=50` | `~5.8–9.0×` | `+14.34%` (`91.0%` top-1) | Past 4-bit ceiling; `11/11` on Qwen4 hybrid |
| `near-lossless` | `q8-zstd` | `~2.29×` | `+0.08%` (`99.2%` top-1) | Pure CPU, auto-fallback when no HW encoder is present |
| `lossless` | `bitplane-zstd` | `~1.18×` | `+0.00%` (`100.0%` top-1) | `F16` byte-shuffle + `zstd`, bit-exact |

### Python API

```python
from pathlib import Path
from slot_codec import auto_decode_slot, encode_slot, inspect_container

raw_bin = Path("slots/chat.bin").read_bytes()
ctxvid = encode_slot("hevc10", raw_bin, hevc_quality=75, backend="auto")

print(inspect_container(ctxvid))
restored_bin = auto_decode_slot(ctxvid, backend="auto")
```

## How it works

```text
llama-server slot (.bin, v4 dense or hybrid MRoPE)
  │
  ├─► Lossless shell (zstd -3, bit-exact)
  │     • File magic, version, token IDs, cell metadata
  │     • Hybrid recurrent / Gated DeltaNet states, SCKP checkpoints, MTP draft cache
  │     • First 4 attention-sink tokens (0..3) of each F16 K/V block
  │     • Per-tile (512-token) per-channel F16 absmax scales
  │
  └─► Verified GGML_TYPE_F16 2D K/V blocks [T × C]
        • hevc10: normalize each CTU-64 tile per channel into full-range [0, 1023]
          10-bit luma (capped <=0.65 MPix for Apple Silicon Media Engine peak throughput,
          no B-frames, IDR keyframe per KV block) -> native VideoToolbox / NVENC Main10
        • q4-block32-zstd / q8-zstd: offline GGML block-32 Q4_0 or per-channel Q8 + zstd
        • CRC32 payload integrity check + LUT-accelerated decode straight into mmap .bin
```

Unknown slot layouts fall back to lossless `zstd` passthrough instead of guessing offsets. On macOS, `slot-codec` auto-compiles a native C++ `VideoToolbox` shared library (`src/slot_codec/native/libslot_vt.dylib`) that eliminates `ffmpeg` startup, Unix pipes, and 50% wasted UV chroma bytes (**1.76× faster decode** on a 340 MiB slot: `616 ms` vs `1,083 ms`) while producing standard Annex-B HEVC bitstreams interoperable with `ffmpeg`/`nvenc`/`libx265`. On Linux/CUDA, it streams `p010le` frames over pipes to `hevc_nvenc` / `libx265`, and CLI outputs are written atomically via `.tmp` + `os.replace()`.

## Additional benchmarks (Apple M4 Pro)

### 1. 30k-token dense recall (`qwen3:4b`, `4.18 GiB`, 100% `F16` KV)

All 11 questions of `long_conversation` evaluated directly against `llama-server` after erasing GPU slot 0 and restoring the decoded `.bin`. Full data: [`qwen3_4b_dense_30k.json`](benchmarks/results/qwen3_4b_dense_30k.json). *(Run with global-scale `hevc10` prior to the per-tile sink-protection update above.)*

| Codec | Whole-File Size | Ratio | Encode | Decode | KV RMSE | Cosine | Score | Exact/11 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `raw` | `4,182.5 MiB` | `1.00×` | `0.0 s` | `0.0 s` | `0.0000` | `1.0000` | `10/11` | `11/11` |
| `zstd` | `3,831.8 MiB` | `1.09×` | `14.6 s` | `14.0 s` | `0.0000` | `1.0000` | `10/11` | `11/11` |
| `q8-zstd` | `1,828.7 MiB` | `2.29×` | `12.8 s` | `13.7 s` | `0.0170` | `1.0000` | `10/11` | `9/11` |
| `hevc10 q=85` | `1,656.5 MiB` | `2.52×` | `8.6 s` | `21.0 s` | `0.0395` | `0.9998` | `10/11` | `8/11` |
| `hevc10 q=75` | `1,283.9 MiB` | `3.26×` | `8.5 s` | `17.9 s` | `0.0894` | `0.9989` | `10/11` | `8/11` |
| `hevc10 q=65` | `980.8 MiB` | `4.26×` | `8.4 s` | `15.5 s` | `0.1769` | `0.9956` | `10/11` | `8/11` |
| `hevc10 q=50` | `521.8 MiB` | `8.02×` | `8.2 s` | `14.2 s` | `0.4874` | `0.9652` | `3/11` | `1/11` |

### 2. Hybrid attention + Gated DeltaNet (`Qwen4-35B-A3B`, `1.35 GiB`, 30k tokens)

Byte breakdown of Qwen4's `1,420,167,404`-byte `llama.cpp` v4 slot:
- `586.3 MiB` (`43.3%`): `F16` attention K/V (10 layers × K+V, `30,020 × 512`)
- `68.1 MiB` (`5.0%`): Gated DeltaNet recurrent state (30 layers, lossless)
- `146.6 MiB` (`10.8%`): sparse attention indexer K (10 layers, lossless)
- `477.2 MiB` (`35.2%`): `7×` historical `SCKP` recurrent checkpoints (lossless)
- `74.7 MiB` (`5.5%`): `SDFT` speculative MTP draft cache (lossless)

Data: [`qwen4_30k.json`](benchmarks/results/qwen4_30k.json) · [`verify_qwen4_30k.json`](benchmarks/results/verify_qwen4_30k.json) · [`cliff_qwen4_30k.json`](benchmarks/results/cliff_qwen4_30k.json). `Cont ΔPPL` is measured on an ~100-token summary continuation (sub-0.005 shifts are noise).

| Codec | KV Size | KV Ratio | Total Size | KV RMSE | Cosine | Score | Exact/11 | Cont ΔPPL |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `raw` | `586.3 MiB` | `1.00×` | `1,354.4 MiB` | `0.0000` | `1.0000` | `11/11` | `11/11` | `+0.0000` |
| `q8-zstd` | `257.8 MiB` | `2.27×` | `898.4 MiB` | `0.0126` | `0.9999` | `11/11` | `11/11` | `−0.0024` |
| `hevc10 q=65` | `133.6 MiB` | `4.39×` | `774.2 MiB` | `0.1270` | `0.9898` | `11/11` | `11/11` | `−0.0013` |
| `hevc10 q=50` | `65.2 MiB` | `8.99×` | `705.8 MiB` | `0.3429` | `0.9316` | `11/11` | `3/11` | `+0.0201` |
| `hevc10 q=40` | `25.6 MiB` | `22.88×` | — | — | — | `2/11` | — | *(cliff)* |
| `zero_kv_ctrl` | *(zeroed)* | — | — | — | — | `0/11` | — | *(control)* |

Zeroing only the 20 `F16` KV blocks while leaving all 30 DeltaNet layers intact dropped Qwen4 to `0/11`. In [`prefix_pframe.json`](benchmarks/results/prefix_pframe.json), interleaving a second 30k conversation sharing a 28k prefix + 2k new tail added `13.76 MiB` (`42.6×` vs `586 MiB` raw).

### 3. `zai-org/LongBench-v2` with [Coldpage](https://github.com/SoFriendly/coldpage) (`N=36`, `Qwen4-35B-A3B`)

36 stratified questions (`6 × 6` domains, balanced across `short`/`medium`/`long` and `easy`/`hard`, 4-way multiple choice, random = `25.0%`). Full log: [`longbench_v2_36.json`](benchmarks/results/longbench_v2_36.json).

| Arm | Overall (N=36) | `long` (n=10) | `medium` (n=14) | `short` (n=12) | Mean Prompt Tok | Total KV Disk | Cold / Wake Time |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `baseline_trunc` (24k trunc) | `14/36` (`38.9%`) | `3/10` (`30.0%`) | `5/14` (`35.7%`) | `6/12` (`50.0%`) | `22,222` | — | `53.2 s` |
| `coldpage_raw` (12k paged) | `19/36` (`52.8%`) | `8/10` (`80.0%`) | `8/14` (`57.1%`) | `3/12` (`25.0%`) | `11,437` | `7.85 GiB` | `29.9 s` cold |
| `coldpage + slot-codec (hevc10 q=65)` | `19/36` (`52.8%`) | `6/10` (`60.0%`) | `9/14` (`64.3%`) | `4/12` (`33.3%`) | `11,437` | `1.92 GiB` (`4.09×`) | `6.38 s` wake (`8.33×`) |

`slot-codec` held `19/36` (`28/36` exact choice parity), shrank KV storage `4.09×`, and woke cold sessions `8.33×` faster than cold prefill. On `short` (<32k) documents that already fit in 24k, forcing 12k paging hurt (`25–33%` vs `50%`); in practice only page conversations that exceed your context budget.

## Related work & limitations

Related KV compression papers and systems:
- **KVCodec / KVFetcher** ([arXiv:2602.09725](https://arxiv.org/abs/2602.09725), SIGCOMM 2026) — GPU NVENC/NVDEC video-codec offloading for remote KV reuse.
- **KVTC** ([arXiv:2511.01815](https://arxiv.org/abs/2511.01815), ICLR) — calibrated PCA transform coding + DEFLATE (20×–40×).
- **CacheGen** (SIGCOMM 2024) / **LMCache** — adaptive streaming KV compression.

Limitations:
- **Single-slot `hevc10` vs native `q4_0`:** on a single isolated dense `qwen3:4b` slot, `llama.cpp`'s online `-ctk/-ctv q4_0` (`3.56–3.82×`, `+1.50%` `ΔPPL`) and offline `q4-block32-zstd` (`4.24×`, `+2.58%` `ΔPPL`) beat `hevc10 q=65` (`3.53×`, `+5.11%` `ΔPPL`) on WikiText-2 `ΔPPL`.
- **`F16` KV blocks only:** slots saved from a `llama-server` running `-ctk q8_0` or `-ctk q4_0` currently pass through losslessly via `zstd`.
- **Platform testing:** tested on both Apple Silicon M4 Pro (native `VideoToolbox` + `ffmpeg`) and Linux/CUDA NVIDIA L4 (`hevc_nvenc -rc constqp -qp`, with automatic CPU decode fallback if `libnvcuvid` is absent).
- **Hybrid slot overhead:** on Qwen4-35B-A3B, 56.7% of the `.bin` is lossless non-KV state (`477 MiB` of 7 `SCKP` checkpoints), capping whole-file compression at `~1.75×` even when KV itself compresses `4.39×`.
- **`llama.cpp` format drift:** `slot_format.py` supports v2/v3 and v4 (b12977+ standard and MRoPE) and falls back to lossless passthrough on unknown versions.

## Development

```sh
python -m unittest discover -s tests -v
slot-codec-bench --synthetic
python benchmarks/bench_ppl.py --server http://127.0.0.1:8080 --slot-dir ./slots --out results.json
```

Design spec: [docs/KV_VIDEO_CODEC_SPEC.md](docs/KV_VIDEO_CODEC_SPEC.md).

## License

Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
