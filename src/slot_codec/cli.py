"""User-facing CLI for slot-codec: compress, decompress, inspect, watch, and backends."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .codecs import (
    CONTAINER_MAGIC,
    PRESETS,
    auto_decode_slot,
    available_backends,
    detect_hevc_backend,
    encode_slot,
    inspect_container,
)
from .slot_format import format_report, parse_slot


def _resolve_codec_and_quality(
    preset: str, quality_override: int | None, backend: str
) -> tuple[str, int, str]:
    codec, default_q, _ = PRESETS[preset]
    q = quality_override if quality_override is not None else (default_q or 65)
    resolved_backend = detect_hevc_backend(backend)
    # If user picked a hardware video preset with backend=auto on a CPU-only machine,
    # fall back cleanly to q8-zstd instead of slow software x265 (unless --backend cpu was explicit).
    if codec == "hevc10" and backend == "auto" and resolved_backend == "cpu":
        print(
            "note: no hardware VideoToolbox/NVENC encoder detected; falling back to 'q8-zstd' "
            "(pass --backend cpu to force software libx265).",
            file=sys.stderr,
        )
        return "q8-zstd", q, "cpu"
    return codec, q, resolved_backend


def _atomic_write(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def cmd_compress(args: argparse.Namespace) -> int:
    src: Path = args.input
    if not src.exists():
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 2
    dst: Path = args.output if args.output is not None else src.with_suffix(".ctxvid")

    codec, quality, backend = _resolve_codec_and_quality(args.preset, args.quality, args.backend)
    blob = src.read_bytes()
    parsed = parse_slot(blob)

    t0 = time.perf_counter()
    encoded = encode_slot(
        codec,
        blob,
        parsed=parsed,
        hevc_quality=quality,
        backend=backend,
        save_video_path=args.save_video,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _atomic_write(dst, encoded)

    if args.delete_source and dst.resolve() != src.resolve():
        src.unlink()

    mb = 1024 * 1024
    ratio = len(blob) / max(1, len(encoded))
    q_label = f" q={quality} backend={backend}" if codec == "hevc10" else ""
    print(
        f"compressed {src.name} -> {dst.name} | {len(blob)/mb:.2f} MiB -> {len(encoded)/mb:.2f} MiB "
        f"({ratio:.2f}x) | codec={codec}{q_label} | {elapsed_ms:.0f} ms"
    )
    return 0


def cmd_decompress(args: argparse.Namespace) -> int:
    src: Path = args.input
    if not src.exists():
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 2
    if args.output is not None:
        dst = args.output
    elif src.suffix == ".ctxvid":
        dst = src.with_suffix(".bin")
    else:
        dst = src.with_name(f"{src.name}.bin")

    encoded = src.read_bytes()
    t0 = time.perf_counter()
    rebuilt = auto_decode_slot(encoded, backend=args.backend)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _atomic_write(dst, rebuilt)

    mb = 1024 * 1024
    print(
        f"decompressed {src.name} -> {dst.name} | {len(encoded)/mb:.2f} MiB -> {len(rebuilt)/mb:.2f} MiB "
        f"| {elapsed_ms:.0f} ms"
    )
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    src: Path = args.input
    if not src.exists():
        print(f"error: file not found: {src}", file=sys.stderr)
        return 2
    blob = src.read_bytes()
    if blob.startswith(CONTAINER_MAGIC):
        info = inspect_container(blob)
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            mb = 1024 * 1024
            print(f"Container : {src} ({len(blob)/mb:.2f} MiB)")
            print(f"  Codec   : {info['codec']} (quality={info['quality']}, backend={info['backend']})")
            if info["total_raw_bytes"]:
                print(
                    f"  Raw size: {info['total_raw_bytes']/mb:.2f} MiB -> {info['compressed_bytes']/mb:.2f} MiB "
                    f"({info['ratio']:.2f}x)"
                )
            print(
                f"  Payload : shell={info['shell_compressed_bytes']/mb:.2f} MiB, "
                f"kv={info['kv_compressed_bytes']/mb:.2f} MiB"
            )
            if info["frame_size"]:
                w, h = info["frame_size"]
                print(f"  Video   : {w}x{h} p010le, {info['total_frames']} frames across {info['n_blocks']} KV blocks")
        return 0

    parsed = parse_slot(blob)
    if args.json:
        print(
            json.dumps(
                {
                    "total_bytes": parsed.total_bytes,
                    "magic": hex(parsed.magic),
                    "version": parsed.version,
                    "n_tokens": parsed.n_tokens,
                    "n_streams": parsed.n_streams,
                    "parse_note": parsed.parse_note,
                    "f16_kv_bytes": parsed.f16_kv_bytes,
                    "k_bytes": parsed.k_bytes,
                    "v_bytes": parsed.v_bytes,
                    "tail_bytes": parsed.tail_bytes,
                    "metadata_bytes": parsed.metadata_bytes,
                    "n_f16_blocks": len(parsed.f16_kv_blocks),
                },
                indent=2,
            )
        )
    else:
        print(format_report(parsed, blob))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    slot_dir: Path = args.dir
    if not slot_dir.is_dir():
        print(f"error: directory not found: {slot_dir}", file=sys.stderr)
        return 2
    codec, quality, backend = _resolve_codec_and_quality(args.preset, args.quality, args.backend)
    print(
        f"watching {slot_dir} (codec={codec}, q={quality}, backend={backend}, "
        f"min_age={args.min_age}s, delete_source={args.delete_source})",
        flush=True,
    )

    while True:
        now = time.time()
        for path in sorted(slot_dir.glob("*.bin")):
            if path.name.startswith("."):
                continue
            dst = path.with_suffix(".ctxvid")
            if dst.exists():
                continue
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            if now - st.st_mtime < args.min_age:
                continue
            try:
                blob = path.read_bytes()
                parsed = parse_slot(blob)
                t0 = time.perf_counter()
                encoded = encode_slot(codec, blob, parsed=parsed, hevc_quality=quality, backend=backend)
                _atomic_write(dst, encoded)
                if args.delete_source:
                    path.unlink(missing_ok=True)
                mb = 1024 * 1024
                ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"[archived] {path.name} -> {dst.name} | {len(blob)/mb:.1f} -> {len(encoded)/mb:.1f} MiB "
                    f"({len(blob)/max(1, len(encoded)):.2f}x) in {ms:.0f} ms",
                    flush=True,
                )
            except Exception as exc:
                print(f"[skip] {path.name}: {exc}", file=sys.stderr, flush=True)

        if args.once:
            break
        time.sleep(args.interval)
    return 0


def cmd_backends(args: argparse.Namespace) -> int:
    avail = available_backends()
    resolved = detect_hevc_backend("auto")
    if args.json:
        print(json.dumps({"available": avail, "resolved_hevc_backend": resolved, "presets": PRESETS}, indent=2))
        return 0
    print(f"Detected HEVC backend : {resolved}")
    for name, ok in avail.items():
        print(f"  {name:14s}: {'available' if ok else 'not found'}")
    print("\nPresets:")
    for pname, (codec, q, desc) in PRESETS.items():
        tag = f"{codec} q={q}" if q is not None else codec
        print(f"  {pname:14s} ({tag:13s}) — {desc}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="slot-codec",
        description="Hardware 10-bit monochrome HEVC & LUT compression for llama.cpp KV slot state files.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_comp = sub.add_parser("compress", help="Compress a llama.cpp slot .bin file into .ctxvid")
    p_comp.add_argument("input", type=Path, help="Input llama-server slot .bin file")
    p_comp.add_argument("-o", "--output", type=Path, help="Output .ctxvid path (default: <input>.ctxvid)")
    p_comp.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="balanced",
        help="Compression preset (default: balanced = hevc10 q=65)",
    )
    p_comp.add_argument("--quality", type=int, help="Override HEVC quality (0-100, default per preset)")
    p_comp.add_argument(
        "--backend",
        choices=["auto", "videotoolbox", "nvenc", "cpu"],
        default="auto",
        help="Hardware encoder backend (default: auto)",
    )
    p_comp.add_argument("--save-video", type=Path, help="Also save playable 10-bit HEVC .mp4")
    p_comp.add_argument("--delete-source", action="store_true", help="Remove source .bin after atomic write")
    p_comp.set_defaults(func=cmd_compress)

    p_dec = sub.add_parser("decompress", help="Decompress a .ctxvid file back into a llama-server .bin")
    p_dec.add_argument("input", type=Path, help="Input .ctxvid file")
    p_dec.add_argument("-o", "--output", type=Path, help="Output .bin path (default: <input>.bin)")
    p_dec.add_argument(
        "--backend",
        choices=["auto", "videotoolbox", "nvenc", "cpu"],
        default="auto",
        help="Hardware decoder backend (default: auto)",
    )
    p_dec.set_defaults(func=cmd_decompress)

    p_insp = sub.add_parser("inspect", help="Inspect a raw llama.cpp .bin slot or .ctxvid container")
    p_insp.add_argument("input", type=Path, help="Path to .bin or .ctxvid file")
    p_insp.add_argument("--json", action="store_true", help="Emit JSON output")
    p_insp.set_defaults(func=cmd_inspect)

    p_watch = sub.add_parser("watch", help="Watch a llama-server --slot-save-path directory and archive cold slots")
    p_watch.add_argument("dir", type=Path, help="Slot directory to watch")
    p_watch.add_argument("--preset", choices=list(PRESETS.keys()), default="balanced")
    p_watch.add_argument("--quality", type=int, help="Override HEVC quality")
    p_watch.add_argument("--backend", choices=["auto", "videotoolbox", "nvenc", "cpu"], default="auto")
    p_watch.add_argument("--min-age", type=float, default=60.0, help="Only compress .bin files older than N seconds")
    p_watch.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds")
    p_watch.add_argument("--delete-source", action="store_true", help="Delete original .bin after archiving")
    p_watch.add_argument("--once", action="store_true", help="Run one pass and exit")
    p_watch.set_defaults(func=cmd_watch)

    p_back = sub.add_parser("backends", help="Show detected hardware media engines and presets")
    p_back.add_argument("--json", action="store_true", help="Emit JSON output")
    p_back.set_defaults(func=cmd_backends)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
