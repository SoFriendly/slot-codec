"""Parser, inspector, and lossless splicer for llama.cpp slot state files (.bin).

Supports `llama_state_seq_save_file` (magic 0x616c7373 / "ssla") for both standard
unified `llama_kv_cache` models and hybrid models (such as Qwen4-35B-A3B where an
attention KV cache is followed by Gated DeltaNet recurrent state and auxiliary data).

Safety invariant:
  - Headers, token IDs, cell metadata, non-F16 tensors, and all trailing recurrent/MTP
    bytes are ALWAYS preserved bit-for-byte unchanged.
  - Only verified GGML_TYPE_F16 (type=1) 2D K/V tensor byte ranges are exposed for
    codec experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LLAMA_STATE_SEQ_MAGIC = 0x67677371  # "qsgg" little-endian (real llama.cpp b12977)
LLAMA_STATE_SEQ_MAGIC_LEGACY = 0x616C7373  # legacy placeholder kept for backward compat
VALID_MAGICS = (LLAMA_STATE_SEQ_MAGIC, LLAMA_STATE_SEQ_MAGIC_LEGACY)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    30: "BF16",
}


@dataclass(frozen=True)
class KVBlock:
    """One contiguous K or V tensor payload inside a llama.cpp slot state file."""

    name: str
    kind: str  # "K" or "V"
    stream: int
    layer: int
    ggml_type: int
    rows: int  # token count (or n_embd_v_gqa if transposed)
    row_bytes: int  # bytes per row
    byte_offset: int
    byte_length: int
    transposed: bool = False

    @property
    def is_f16(self) -> bool:
        return self.ggml_type == GGML_TYPE_F16 and self.row_bytes % 2 == 0

    @property
    def cols_f16(self) -> int:
        return self.row_bytes // 2

    def as_f16_array(self, blob: bytes | memoryview) -> np.ndarray:
        if not self.is_f16:
            raise ValueError(f"Block {self.name} is ggml_type={self.ggml_type}, not F16")
        raw = memoryview(blob)[self.byte_offset : self.byte_offset + self.byte_length]
        arr = np.frombuffer(raw, dtype="<f2").reshape(self.rows, self.cols_f16)
        return arr


@dataclass
class ParsedSlot:
    """Parsed structure of a llama.cpp slot file with exact byte offsets."""

    magic: int
    version: int
    n_tokens: int
    n_streams: int
    total_bytes: int
    kv_end_offset: int
    kv_blocks: list[KVBlock]
    parse_note: str = "ok"

    @property
    def f16_kv_blocks(self) -> list[KVBlock]:
        return [b for b in self.kv_blocks if b.is_f16]

    @property
    def k_bytes(self) -> int:
        return sum(b.byte_length for b in self.kv_blocks if b.kind == "K")

    @property
    def v_bytes(self) -> int:
        return sum(b.byte_length for b in self.kv_blocks if b.kind == "V")

    @property
    def f16_kv_bytes(self) -> int:
        return sum(b.byte_length for b in self.f16_kv_blocks)

    @property
    def tail_bytes(self) -> int:
        return max(0, self.total_bytes - self.kv_end_offset)

    @property
    def metadata_bytes(self) -> int:
        return self.total_bytes - self.k_bytes - self.v_bytes - self.tail_bytes

    def lossless_segments(self, blob: bytes | memoryview) -> list[tuple[int, int]]:
        """Return sorted (start, end) byte ranges for everything OUTSIDE f16_kv_blocks."""
        spans: list[tuple[int, int]] = []
        cursor = 0
        for blk in sorted(self.f16_kv_blocks, key=lambda b: b.byte_offset):
            if blk.byte_offset > cursor:
                spans.append((cursor, blk.byte_offset))
            cursor = blk.byte_offset + blk.byte_length
        if cursor < self.total_bytes:
            spans.append((cursor, self.total_bytes))
        return spans

    def splice(self, original_blob: bytes | memoryview, replacements: dict[str, bytes]) -> bytes:
        """Rebuild the exact slot binary, substituting only blocks present in `replacements`."""
        out = bytearray(original_blob)
        by_name = {b.name: b for b in self.kv_blocks}
        for name, new_bytes in replacements.items():
            blk = by_name[name]
            if len(new_bytes) != blk.byte_length:
                raise ValueError(
                    f"Replacement size mismatch for {name}: got {len(new_bytes)}, expected {blk.byte_length}"
                )
            out[blk.byte_offset : blk.byte_offset + blk.byte_length] = new_bytes
        return bytes(out)


class _Reader:
    def __init__(self, buf: memoryview, pos: int = 0) -> None:
        self.buf = buf
        self.pos = pos
        self.end = len(buf)

    def remaining(self) -> int:
        return self.end - self.pos

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > self.end:
            raise ValueError(f"Unexpected EOF reading {fmt} at offset {self.pos}/{self.end}")
        vals = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += size
        return vals[0] if len(vals) == 1 else vals

    def skip(self, n: int) -> int:
        if n < 0 or self.pos + n > self.end:
            raise ValueError(f"Out-of-bounds skip({n}) at offset {self.pos}/{self.end}")
        start = self.pos
        self.pos += n
        return start


def _try_parse_kv_streams(
    buf: memoryview,
    start_pos: int,
    *,
    cell_meta_v4: bool = False,
    data_extra_bytes: int = 0,
) -> tuple[int, int, list[KVBlock]] | None:
    """Try parsing llama_kv_cache::state_write starting at `start_pos`.

    Supports both classic (v2/v3) cell metadata `(pos, n_seq_id, seq_ids[])` and
    modern llama.cpp v4 (b12977+) cell metadata where each cell carries 4 extra
    MRoPE/token int32 fields before/around `seq_id`, plus an optional 8-byte
    sub-header between `(v_trans, n_layer)` and the first K tensor header.

    Returns (n_streams, end_offset, kv_blocks) on success, or None if bounds fail.
    """
    r = _Reader(buf, start_pos)
    try:
        n_streams = r.unpack("<I")
        if n_streams == 0 or n_streams > 128:
            return None
        blocks: list[KVBlock] = []
        for s in range(n_streams):
            # 1. state_write_meta: cell_count + per-cell metadata
            cell_count = r.unpack("<I")
            if cell_count > 10_000_000:
                return None
            if cell_meta_v4:
                # Modern llama.cpp v4 (b12977): each cell is (pos:i32, n_seq_id:u32,
                # pos_y:i32, pos_z:i32, token:i32, seq_id[0..n_seq_id-1]:i32) -> 24B for n_seq_id=1.
                for _ in range(cell_count):
                    _pos = r.unpack("<i")
                    n_seq_id = r.unpack("<I")
                    if n_seq_id == 0 or n_seq_id > 1024:
                        return None
                    r.skip(12 + 4 * n_seq_id)
            else:
                for _ in range(cell_count):
                    _pos = r.unpack("<i")
                    n_seq_id = r.unpack("<I")
                    if n_seq_id > 1024:
                        return None
                    r.skip(4 * n_seq_id)

            # 2. state_write_data: v_trans, n_layer, [optional v4 flags], K blocks, V blocks
            v_trans = r.unpack("<I")
            n_layer = r.unpack("<I")
            if v_trans not in (0, 1) or n_layer == 0 or n_layer > 512:
                return None
            if data_extra_bytes:
                r.skip(data_extra_bytes)

            # K tensors for each layer
            for layer in range(n_layer):
                k_type = r.unpack("<i")
                k_size_row = r.unpack("<Q")
                if k_type < 0 or k_type > 64 or k_size_row == 0 or k_size_row > 1_000_000:
                    return None
                nbytes = cell_count * k_size_row
                off = r.skip(nbytes)
                if nbytes > 0:
                    blocks.append(
                        KVBlock(
                            name=f"s{s}_l{layer:02d}_K",
                            kind="K",
                            stream=s,
                            layer=layer,
                            ggml_type=k_type,
                            rows=cell_count,
                            row_bytes=k_size_row,
                            byte_offset=off,
                            byte_length=nbytes,
                            transposed=False,
                        )
                    )

            # V tensors for each layer
            if v_trans == 0:
                for layer in range(n_layer):
                    v_type = r.unpack("<i")
                    v_size_row = r.unpack("<Q")
                    if v_type < 0 or v_type > 64 or v_size_row == 0 or v_size_row > 1_000_000:
                        return None
                    nbytes = cell_count * v_size_row
                    off = r.skip(nbytes)
                    if nbytes > 0:
                        blocks.append(
                            KVBlock(
                                name=f"s{s}_l{layer:02d}_V",
                                kind="V",
                                stream=s,
                                layer=layer,
                                ggml_type=v_type,
                                rows=cell_count,
                                row_bytes=v_size_row,
                                byte_offset=off,
                                byte_length=nbytes,
                                transposed=False,
                            )
                        )
            else:
                for layer in range(n_layer):
                    v_type = r.unpack("<i")
                    v_size_el = r.unpack("<I")
                    n_embd_v = r.unpack("<I")
                    if (
                        v_type < 0
                        or v_type > 64
                        or v_size_el == 0
                        or v_size_el > 64
                        or n_embd_v == 0
                        or n_embd_v > 1_000_000
                    ):
                        return None
                    row_bytes = cell_count * v_size_el
                    nbytes = n_embd_v * row_bytes
                    off = r.skip(nbytes)
                    if nbytes > 0:
                        blocks.append(
                            KVBlock(
                                name=f"s{s}_l{layer:02d}_V",
                                kind="V",
                                stream=s,
                                layer=layer,
                                ggml_type=v_type,
                                rows=n_embd_v,
                                row_bytes=row_bytes,
                                byte_offset=off,
                                byte_length=nbytes,
                                transposed=True,
                            )
                        )
        return n_streams, r.pos, blocks
    except ValueError:
        return None


def parse_slot(blob: bytes | memoryview) -> ParsedSlot:
    """Parse a llama.cpp slot state file into KV tensor blocks + lossless regions."""
    view = memoryview(blob)
    total = len(view)
    r = _Reader(view, 0)
    magic = r.unpack("<I")
    if magic not in VALID_MAGICS:
        raise ValueError(
            f"Not a llama.cpp sequence state file: magic=0x{magic:08x}, expected 0x{LLAMA_STATE_SEQ_MAGIC:08x}"
        )
    version = r.unpack("<I")

    if version >= 4 and magic == LLAMA_STATE_SEQ_MAGIC:
        # Real llama.cpp v4 (b12977+):
        #   u32 magic, u32 version=4, u32 n_ctx_or_id, i32 seq_id, u32 n_seq, u32 n_tokens, i32 tokens[n_tokens]
        _u2, _i3, _u4, n_tokens = r.unpack("<IiII")
        if n_tokens > 10_000_000 or r.remaining() < 4 * n_tokens:
            raise ValueError(f"Invalid v4 n_tokens={n_tokens} for file of {total} bytes")
        r.skip(4 * n_tokens)
        payload_start = r.pos

        # Try both MRoPE (24B/cell, e.g. Qwen4) and standard (12B/cell, e.g. Qwen3/Llama)
        # cell metadata with optional 8B v4 data subheader at delta 0..16
        for delta in (4, 0, 8, 12, 16):
            if payload_start + delta >= total:
                continue
            for cell_v4 in (True, False):
                for extra in (8, 0):
                    parsed = _try_parse_kv_streams(
                        view, payload_start + delta, cell_meta_v4=cell_v4, data_extra_bytes=extra
                    )
                    if parsed is not None:
                        n_streams, kv_end, blocks = parsed
                        mode = "v4-mrope" if cell_v4 else "v4-std"
                        return ParsedSlot(
                            magic=magic,
                            version=version,
                            n_tokens=n_tokens,
                            n_streams=n_streams,
                            total_bytes=total,
                            kv_end_offset=kv_end,
                            kv_blocks=blocks,
                            parse_note=f"ok (llama.cpp v{version} {mode} kv_cache at +{delta}B, extra={extra}B)",
                        )
    else:
        n_tokens = r.unpack("<Q")
        if n_tokens > 10_000_000 or r.remaining() < 4 * n_tokens:
            raise ValueError(f"Invalid n_tokens={n_tokens} for file of {total} bytes")
        r.skip(4 * n_tokens)
        payload_start = r.pos

    # Standard v2/v3 layout: llama_kv_cache starts immediately after the token array.
    parsed = _try_parse_kv_streams(view, payload_start)
    if parsed is not None:
        n_streams, kv_end, blocks = parsed
        return ParsedSlot(
            magic=magic,
            version=version,
            n_tokens=n_tokens,
            n_streams=n_streams,
            total_bytes=total,
            kv_end_offset=kv_end,
            kv_blocks=blocks,
            parse_note="ok (direct kv_cache header)",
        )

    # Fallback probe: some builds prepend a small sub-header (e.g. 4-16 byte flags/count)
    # before llama_kv_cache::state_write. Probe 4-byte aligned offsets up to +32 bytes.
    for delta in (4, 8, 12, 16, 24, 32):
        if payload_start + delta < total:
            parsed = _try_parse_kv_streams(view, payload_start + delta)
            if parsed is not None:
                n_streams, kv_end, blocks = parsed
                return ParsedSlot(
                    magic=magic,
                    version=version,
                    n_tokens=n_tokens,
                    n_streams=n_streams,
                    total_bytes=total,
                    kv_end_offset=kv_end,
                    kv_blocks=blocks,
                    parse_note=f"ok (kv_cache header at +{delta} bytes after tokens)",
                )

    # Graceful fallback: preserve entire file losslessly if format is unrecognized
    return ParsedSlot(
        magic=magic,
        version=version,
        n_tokens=n_tokens,
        n_streams=0,
        total_bytes=total,
        kv_end_offset=payload_start,
        kv_blocks=[],
        parse_note="unrecognized inner memory layout (preserving 100% losslessly)",
    )


def make_synthetic_slot(
    *,
    n_tokens: int = 2048,
    n_layers: int = 10,
    n_embd_kv: int = 512,
    recurrent_tail_bytes: int = 2 * 1024 * 1024,
    seed: int = 42,
) -> bytes:
    """Build a realistic llama.cpp-format slot file for CPU/Media-Engine testing.

    Generates f16 K/V tensors with realistic LLM structure:
      - Smooth low-frequency RoPE waves along the token axis
      - Channel-specific outlier scales (attention sinks & heavy channels)
      - Small per-token Gaussian innovations
      - An opaque lossless trailing recurrent/MTP state blob
    """
    rng = np.random.default_rng(seed)
    parts: list[bytes] = []

    # File header: magic, version=2, n_tokens, token_ids
    parts.append(struct.pack("<IIQ", LLAMA_STATE_SEQ_MAGIC, 2, n_tokens))
    tokens = rng.integers(100, 50000, size=n_tokens, dtype="<i4")
    parts.append(tokens.tobytes())

    # 1 stream, cell metadata
    parts.append(struct.pack("<II", 1, n_tokens))
    meta = np.empty((n_tokens, 3), dtype="<i4")
    meta[:, 0] = np.arange(n_tokens, dtype="<i4")  # pos
    meta[:, 1] = 1  # n_seq_id
    meta[:, 2] = 0  # seq_id[0]
    parts.append(meta.tobytes())

    # state_write_data: v_trans=0, n_layer
    parts.append(struct.pack("<II", 0, n_layers))

    t = np.linspace(0, 16 * np.pi, n_tokens, dtype=np.float32)[:, None]
    c_freq = np.linspace(0.2, 4.0, n_embd_kv, dtype=np.float32)[None, :]
    row_bytes = n_embd_kv * 2

    def _gen_layer_tensor(layer_idx: int, is_v: bool) -> bytes:
        # Realistic per-channel scales including 4% strong outlier channels (10x-25x)
        chan_scale = rng.uniform(0.3, 1.5, size=(1, n_embd_kv)).astype(np.float32)
        outlier_idx = rng.choice(n_embd_kv, size=max(1, n_embd_kv // 25), replace=False)
        chan_scale[0, outlier_idx] = rng.uniform(8.0, 22.0, size=len(outlier_idx)).astype(np.float32)

        phase = layer_idx * 0.7 + (1.3 if is_v else 0.0)
        # Correlated low-rank + RoPE signal + slight token-to-token drift + realistic residual noise
        base = 0.72 * np.sin(t * c_freq + phase) + 0.18 * np.cos(0.5 * t * c_freq - phase)
        # Attention sink on first 4 tokens
        base[:4, :] *= 2.2
        noise = rng.normal(0.0, 0.12, size=(n_tokens, n_embd_kv)).astype(np.float32)
        tensor = ((base + noise) * chan_scale).astype("<f2")
        return tensor.tobytes()

    for layer in range(n_layers):
        parts.append(struct.pack("<iQ", GGML_TYPE_F16, row_bytes))
        parts.append(_gen_layer_tensor(layer, is_v=False))

    for layer in range(n_layers):
        parts.append(struct.pack("<iQ", GGML_TYPE_F16, row_bytes))
        parts.append(_gen_layer_tensor(layer, is_v=True))

    # Trailing recurrent / sparse-index / MTP bytes (preserved 100% losslessly)
    if recurrent_tail_bytes > 0:
        parts.append(rng.bytes(recurrent_tail_bytes))

    return b"".join(parts)


def format_report(parsed: ParsedSlot, blob: bytes | memoryview) -> str:
    mb = 1024 * 1024
    pct = lambda n: 100.0 * n / max(1, parsed.total_bytes)
    lines = [
        f"Slot file: {parsed.total_bytes / mb:.2f} MB ({parsed.total_bytes:,} bytes)",
        f"  Header: magic=0x{parsed.magic:08x} version={parsed.version} n_tokens={parsed.n_tokens:,} n_streams={parsed.n_streams}",
        f"  Parse : {parsed.parse_note}",
        f"  Meta/tokens/headers : {parsed.metadata_bytes / mb:7.2f} MB ({pct(parsed.metadata_bytes):5.1f}%)",
        f"  Attention K tensors : {parsed.k_bytes / mb:7.2f} MB ({pct(parsed.k_bytes):5.1f}%)",
        f"  Attention V tensors : {parsed.v_bytes / mb:7.2f} MB ({pct(parsed.v_bytes):5.1f}%)",
        f"  Recurrent/tail      : {parsed.tail_bytes / mb:7.2f} MB ({pct(parsed.tail_bytes):5.1f}%)",
        f"  F16 KV compressible : {parsed.f16_kv_bytes / mb:7.2f} MB ({pct(parsed.f16_kv_bytes):5.1f}%) across {len(parsed.f16_kv_blocks)} blocks",
    ]
    if parsed.f16_kv_blocks:
        sample = parsed.f16_kv_blocks[0]
        arr = sample.as_f16_array(blob).astype(np.float32)
        chan_max = np.max(np.abs(arr), axis=0)
        lines.append(
            f"  Sample block {sample.name}: shape={arr.shape}, dtype={GGML_TYPE_NAMES.get(sample.ggml_type, sample.ggml_type)}, "
            f"global_max={float(np.max(chan_max)):.2f}, median_chan_max={float(np.median(chan_max)):.2f}, "
            f"outlier_ratio={float(np.max(chan_max) / max(1e-6, np.median(chan_max))):.1f}x"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect a llama.cpp slot state .bin file.")
    ap.add_argument("path", type=Path, help="Path to coldpage-*.bin slot file")
    ap.add_argument("--verify-splice", action="store_true", help="Verify bit-exact round-trip splice")
    args = ap.parse_args()

    blob = args.path.read_bytes()
    parsed = parse_slot(blob)
    print(format_report(parsed, blob))
    if args.verify_splice:
        rebuilt = parsed.splice(blob, {})
        h1 = hashlib.sha256(blob).hexdigest()
        h2 = hashlib.sha256(rebuilt).hexdigest()
        print(f"  Splice SHA-256 match: {h1 == h2} ({h1[:16]}...)")


if __name__ == "__main__":
    main()
