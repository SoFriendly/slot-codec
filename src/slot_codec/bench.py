"""Phase 1 + Phase 2 benchmark harness for hardware video-codec KV slot compression.

Usage:
  # Dry-run on realistic synthetic f16 KV slot file (uses real M4 Pro Media Engine, 0% GPU):
  python benchmarks/slot_codec/bench.py --synthetic

  # Benchmark on a real llama-server slot .bin file:
  python benchmarks/slot_codec/bench.py --file /tmp/slot-dir/coldpage-xxx.bin --out benchmarks/results/slot_codec.json

  # Also export the HEVC KV-cache stream as a QuickTime-playable .mp4:
  python benchmarks/slot_codec/bench.py --file /tmp/slot-dir/coldpage-xxx.bin --save-video /tmp/kv_memory.mp4

  # End-to-end restore fidelity check against a running llama-server (--slot-save-path DIR):
  python benchmarks/slot_codec/bench.py --file /tmp/slot-dir/coldpage-xxx.bin \
      --verify-server http://127.0.0.1:8092 --slot-dir /tmp/slot-dir
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import struct
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from slot_codec.codecs import (
    CONTAINER_MAGIC,
    decode_slot,
    encode_slot,
    hevc_videotoolbox_available,
    zstd_available,
)
from slot_codec.slot_format import (
    ParsedSlot,
    format_report,
    make_synthetic_slot,
    parse_slot,
)


def measure_kv_fidelity(
    orig_blob: bytes, rebuilt_blob: bytes, parsed: ParsedSlot
) -> dict[str, float | bool]:
    """Compare lossless shell bit-exactness and f16 KV tensor reconstruction fidelity."""
    # 1. Verify EVERY non-KV byte (headers, tokens, metadata, recurrent/DeltaNet tail) is bit-exact
    orig_view = memoryview(orig_blob)
    rebuilt_view = memoryview(rebuilt_blob)
    shell_exact = len(orig_blob) == len(rebuilt_blob)
    if shell_exact:
        for s, e in parsed.lossless_segments(orig_blob):
            if orig_view[s:e] != rebuilt_view[s:e]:
                shell_exact = False
                break

    if not parsed.f16_kv_blocks:
        return {
            "shell_exact": shell_exact,
            "bit_exact": orig_blob == rebuilt_blob,
            "rmse": 0.0,
            "max_abs_err": 0.0,
            "mean_cosine": 1.0,
        }

    sq_err_sum = 0.0
    n_elem = 0
    max_abs = 0.0
    cosines: list[float] = []

    for blk in parsed.f16_kv_blocks:
        a = blk.as_f16_array(orig_blob).astype(np.float64)
        b = blk.as_f16_array(rebuilt_blob).astype(np.float64)
        diff = a - b
        sq_err_sum += float(np.sum(diff * diff))
        n_elem += diff.size
        blk_max = float(np.max(np.abs(diff)))
        if blk_max > max_abs:
            max_abs = blk_max
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        cosines.append(float(np.sum(a * b) / denom) if denom > 0 else 1.0)

    return {
        "shell_exact": shell_exact,
        "bit_exact": orig_blob == rebuilt_blob,
        "rmse": round(float(np.sqrt(sq_err_sum / max(1, n_elem))), 6),
        "max_abs_err": round(max_abs, 5),
        "mean_cosine": round(float(np.mean(cosines)), 6),
    }


def verify_llama_restore(server_url: str, slot_dir: Path, rebuilt_blob: bytes, tag: str) -> dict:
    """Write reconstructed slot binary into slot_dir and verify llama-server restores it with HTTP 200."""
    parsed = urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    fname = f"coldpage-codec-check-{tag}.bin"
    target = slot_dir / fname
    target.write_bytes(rebuilt_blob)
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=300)
    try:
        conn.request(
            "POST",
            "/slots/0?action=restore",
            json.dumps({"filename": fname}),
            {"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read()
        restore_ms = (time.perf_counter() - t0) * 1000.0
        payload = json.loads(raw) if resp.status == 200 else {"error": raw[:200].decode("utf-8", "ignore")}
        return {"status": resp.status, "llama_restore_ms": round(restore_ms, 1), "reply": payload}
    finally:
        conn.close()
        target.unlink(missing_ok=True)


def run_benchmark(
    blob: bytes,
    *,
    hevc_qualities: list[int],
    save_video: Path | None = None,
    verify_server: str | None = None,
    slot_dir: Path | None = None,
) -> dict:
    parsed = parse_slot(blob)
    print(format_report(parsed, blob), flush=True)
    orig_sha = hashlib.sha256(blob).hexdigest()

    # Phase 1 gate: bit-exact splice check
    spliced = parsed.splice(blob, {})
    assert hashlib.sha256(spliced).hexdigest() == orig_sha, "Splice round-trip failed SHA-256 check!"
    print(f"  Phase 1 splice SHA-256 verified: {orig_sha[:16]}...\n", flush=True)

    runs: list[tuple[str, str, int | None]] = [("raw", "raw", None)]
    if zstd_available():
        runs.extend(
            [
                ("zstd", "zstd", None),
                ("bitplane-zstd", "bitplane-zstd", None),
                ("q8-zstd", "q8-zstd", None),
                ("lut4-zstd", "lut4-zstd", None),
                ("lut4-modos", "lut4-modos", None),
                ("lut4-errdiff", "lut4-errdiff", None),
                ("progressive", "progressive", None),
            ]
        )
    if hevc_videotoolbox_available():
        for q in hevc_qualities:
            runs.append((f"hevc10_q{q}", "hevc10", q))

    mb = 1024 * 1024
    print(
        f"{'Codec':15s} | {'Total MB':>8s} | {'Tot×':>6s} | {'KV MB':>7s} | {'KV×':>6s} | "
        f"{'Enc ms':>8s} | {'Dec ms':>8s} | {'Shell':>5s} | {'RMSE':>8s} | {'Cosine':>8s}",
        flush=True,
    )
    print("-" * 106, flush=True)

    results = []
    for label, codec, q in runs:
        vid_out = save_video if (save_video is not None and codec == "hevc10" and q == hevc_qualities[-1]) else None
        t0 = time.perf_counter()
        encoded = encode_slot(codec, blob, parsed=parsed, hevc_quality=q or 85, save_video_path=vid_out)
        enc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        rebuilt = decode_slot(codec, encoded)
        dec_ms = (time.perf_counter() - t1) * 1000.0

        fid = measure_kv_fidelity(blob, rebuilt, parsed)
        ratio = len(blob) / max(1, len(encoded))

        # Extract KV-only compressed size (payload_b) for structured codecs
        kv_comp_bytes: int | None = None
        if encoded.startswith(CONTAINER_MAGIC):
            _, _len_a, len_b = struct.unpack_from("<IQQ", encoded, len(CONTAINER_MAGIC))
            if len_b > 0:
                kv_comp_bytes = len_b
        elif codec == "raw":
            kv_comp_bytes = parsed.f16_kv_bytes

        kv_ratio = (
            parsed.f16_kv_bytes / max(1, kv_comp_bytes)
            if (kv_comp_bytes is not None and parsed.f16_kv_bytes > 0)
            else None
        )

        entry = {
            "label": label,
            "codec": codec,
            "quality": q,
            "raw_bytes": len(blob),
            "compressed_bytes": len(encoded),
            "ratio": round(ratio, 3),
            "kv_raw_bytes": parsed.f16_kv_bytes,
            "kv_compressed_bytes": kv_comp_bytes,
            "kv_ratio": round(kv_ratio, 3) if kv_ratio is not None else None,
            "encode_ms": round(enc_ms, 1),
            "decode_ms": round(dec_ms, 1),
            **fid,
        }
        if verify_server and slot_dir:
            entry["llama_restore"] = verify_llama_restore(verify_server, slot_dir, rebuilt, label)

        results.append(entry)
        kv_mb_s = f"{kv_comp_bytes/mb:7.2f}" if kv_comp_bytes is not None else "    n/a"
        kv_x_s = f"{kv_ratio:5.2f}x" if kv_ratio is not None else "   n/a"
        print(
            f"{label:15s} | {len(encoded)/mb:8.2f} | {ratio:5.2f}x | {kv_mb_s} | {kv_x_s} | "
            f"{enc_ms:8.1f} | {dec_ms:8.1f} | {'EXACT' if fid['shell_exact'] else 'FAIL ':>5s} | "
            f"{fid['rmse']:8.5f} | {fid['mean_cosine']:8.6f}",
            flush=True,
        )

    return {
        "total_bytes": parsed.total_bytes,
        "n_tokens": parsed.n_tokens,
        "f16_kv_bytes": parsed.f16_kv_bytes,
        "tail_bytes": parsed.tail_bytes,
        "metadata_bytes": parsed.metadata_bytes,
        "parse_note": parsed.parse_note,
        "results": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", type=Path, help="Real llama-server slot .bin file")
    src.add_argument("--synthetic", action="store_true", help="Generate a realistic synthetic slot file")
    ap.add_argument("--synthetic-tokens", type=int, default=4096, help="Token count for --synthetic (default: 4096)")
    ap.add_argument("--synthetic-layers", type=int, default=10, help="Attention KV layers for --synthetic (default: 10)")
    ap.add_argument("--synthetic-embd", type=int, default=512, help="KV embedding width for --synthetic (default: 512)")
    ap.add_argument("--qualities", type=int, nargs="+", default=[65, 75, 85, 92], help="hevc10 -q:v sweep")
    ap.add_argument("--save-video", type=Path, help="Optional .mp4 path to save playable HEVC KV-cache video")
    ap.add_argument("--verify-server", help="Optional llama-server URL to verify HTTP 200 slot restore")
    ap.add_argument("--slot-dir", type=Path, help="llama-server --slot-save-path directory (for --verify-server)")
    ap.add_argument("--out", type=Path, help="Optional JSON report path")
    args = ap.parse_args()

    if args.synthetic:
        blob = make_synthetic_slot(
            n_tokens=args.synthetic_tokens,
            n_layers=args.synthetic_layers,
            n_embd_kv=args.synthetic_embd,
        )
    else:
        blob = args.file.read_bytes()

    report = run_benchmark(
        blob,
        hevc_qualities=args.qualities,
        save_video=args.save_video,
        verify_server=args.verify_server,
        slot_dir=args.slot_dir,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
