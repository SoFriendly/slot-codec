# SlotVideoMemory: Hardware-Accelerated Agent Memory

## The Problem

AI agents have the memory of a goldfish. Every few hours, they get handed a summary of their own notes instead of actual memory. The summary says "we built a caching system" — but it doesn't say "you decided an hour ago NOT to use that caching thing, because it breaks invalidation." So an hour later the agent cheerfully proposes the exact thing you already rejected.

Most agents today:
- Stuff everything into context and start ignoring the middle (context rot)
- Give agents a filing cabinet that fills with junk they can't tell is outdated
- Track actions but never check if they actually worked

The fix everyone's hand-rolling is a DECISIONS.md file: a notebook of "we decided X, we rejected Y, and here's why — and by the way, this was true as of March, don't know if it's still true."

## The Solution

**SlotVideoMemory encodes agent state trajectories as HEVC video streams, leveraging the Media Engine for hardware-accelerated memory decode.**

Instead of storing snapshots in RAM or text files, we:
1. Encode the full state trajectory (world state, agent decisions, environment changes) as a video stream
2. Compress with hardware HEVC encoding (10-bit, lossy)
3. Decode at 16,000 fps when the agent needs to recall historical state
4. Query any turn in <1μs after one-time decode

The Media Engine becomes the memory accelerator — not by streaming weights, but by rapidly decoding state history into RAM where the agent can query it in real-time.

## Performance

Tested on a 10,000-turn RPG trajectory (256x256 world):

**Compression:**
- Raw snapshots: 655 MB
- HEVC video codec: 0.97 MB (673x compression)
- Delta + zstd-19 baseline: 0.10 MB (6554x compression)

**Decode speed:**
- Full stream (10,000 turns): 0.60s
- Per-turn recall: <1μs (array lookup after decode)
- Decode rate: 16,704 fps (Media Engine)

**RAM cost:**
- 10,000 turns decoded: 1.31 GB
- Scales linearly with trajectory length

**Random access:**
- Keyframe spacing: 100 turns
- Estimated GOP recall: 2-6ms (if implemented)
- Current approach: full-stream decode then lookup

## Honest Tradeoffs

### What we win:
- **Hardware acceleration**: 16k fps decode on Media Engine (no CPU contention)
- **Predictable latency**: Hardware decoder is deterministic
- **Instant recalls**: <1μs per query after one-time decode
- **Continuous state**: Can encode rich environment state (terrain, NPC positions, etc.) not just discrete events

### What we lose:
- **Storage efficiency**: Video codec is 10x worse than delta+zstd-19 (0.97 MB vs 0.10 MB)
- **Exactness**: Lossy codec introduces 4.6% quantization error (discrete state survives via lookup tables, continuous state has small errors)
- **RAM cost**: 1.31 GB for 10K turns (zstd stays compressed until needed)

### The real value proposition:
Not "better compression" — that's zstd with deltas. Instead: **"hardware-accelerated memory decode that offloads the Media Engine, giving you 16k fps recall with predictable latency."**

For an agent that needs to query historical state *during inference*, the video codec provides:
- One-time 0.6s startup cost, then free recalls
- No CPU contention (hardware decoder)
- Deterministic latency (vs variable zstd decompression time)

For an agent that stores memory but rarely queries it, delta+zstd is better.

## Use Cases

### Good fit:
- **Real-time agent inference**: Agent needs to query "what was the world state 500 turns ago?" *during* decision-making
- **Continuous state tracking**: Rich environment state (terrain maps, NPC positions, resource levels) that changes every turn
- **Hardware-constrained deployment**: Limited CPU, but Media Engine available (Mac, iPhone, iPad)

### Bad fit:
- **Event-sourced logs**: Discrete events ("user clicked X", "API call succeeded") — use a database
- **Cold storage**: Memory written once, rarely queried — use delta+zstd
- **Exact reconstruction required**: Lossy codec won't work — use lossless compression

## Architecture

```
Agent State Trajectory (uint8, 256x256 per turn)
    ↓
[Hardware HEVC Encoder]
    ↓
HEVC Stream (0.97 MB, lossy, 673x compression)
    ↓
[Hardware HEVC Decoder @ 16k fps]
    ↓
Decoded Array (uint16, 1.31 GB in RAM)
    ↓
Agent queries turn 7,342 → instant lookup (<1μs)
```

## Implementation

**Encoder:**
- VideoToolbox (Apple Media Engine)
- 10-bit HEVC, quality=90
- Keyframe every 100 turns
- Encode rate: 1,300 fps

**Decoder:**
- VideoToolbox (Apple Media Engine)
- Decode rate: 16,700 fps
- Full-stream decode: 0.6s for 10K turns
- GOP extraction: ~2-6ms (not yet implemented)

**State representation:**
- 256x256 grid per turn
- Values 0-5 (empty, terrain, player, NPC, item, wall)
- Quantized to 10-bit for encoding
- Lossy reconstruction (4.6% error rate)

## Comparison to Alternatives

| Approach | Compression | Decode Speed | Exactness | RAM Cost |
|----------|-------------|--------------|-----------|----------|
| Naive snapshots | 1x | instant | exact | 655 MB |
| Delta + zstd-19 | 6554x | ~100 MB/s (CPU) | exact | 0.10 MB |
| **SlotVideoMemory** | **673x** | **16k fps (hardware)** | **lossy (4.6%)** | **1.31 GB** |

**When to use SlotVideoMemory:**
- You need hardware-accelerated decode
- You have continuous state (not just discrete events)
- You can tolerate 4.6% quantization error
- You have 1.3 GB RAM per 10K turns

**When to use Delta + zstd:**
- You need exact reconstruction
- You want maximum compression
- You don't need sub-millisecond recalls
- You want to minimize RAM footprint

## Future Work

1. **GOP extraction**: Implement random-access decode (2-6ms vs 0.6s full decode)
2. **Lossless mode**: Test VideoToolbox lossless HEVC (larger files, exact reconstruction)
3. **Hybrid approach**: Store deltas with zstd, decode to video frames for fast recall
4. **Multi-agent sharing**: Multiple agents querying the same encoded trajectory
5. **Compression tuning**: Optimize quality/keyframe tradeoff for different state types

## Getting Started

```python
from slot_codec.vt_native import vt_encode_y10, vt_decode_y10
import numpy as np

# Encode trajectory
trajectory = np.random.randint(0, 6, (10000, 256, 256), dtype=np.uint8)
frames = trajectory_to_frames(trajectory)  # convert to uint16
hevc_stream = vt_encode_y10(frames, quality=90, keyframe_flags=keyframes)

# Decode and query
decoded = vt_decode_y10(hevc_stream, expected_frames=10000, width=256, height=256)
state_at_turn_7342 = frames_to_state(decoded[7342])  # <1μs lookup
```

## The Bigger Picture

We already built most of the machine that could do this automatically: our store remembers things, versions them, and we proved the "check it actually worked" part works. We just haven't pointed it at the thing people are literally writing down by hand on Reddit.

**SlotVideoMemory is the memory layer for agents that need to recall their own history in real-time.**

The Media Engine becomes the memory accelerator. The agent becomes the assistant with actual memory instead of goldfish memory.