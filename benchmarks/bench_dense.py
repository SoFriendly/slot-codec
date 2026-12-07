"""Combined compression + live LLM accuracy benchmark on a pure dense-attention slot file (e.g. qwen3:4b)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from slot_codec.bench import measure_kv_fidelity
from slot_codec.codecs import decode_slot, encode_slot
from slot_codec.slot_format import format_report, parse_slot
from verify_llm import _chat, _erase_slot, _restore_slot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8093")
    ap.add_argument("--coldpage-root", type=Path, default=Path("../coldpage"))
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.coldpage_root / "benchmarks/long_conversation"))
    import run as lc_bench  # type: ignore

    conv = lc_bench.build_conversation()
    questions = lc_bench.QUESTIONS
    grade = lc_bench.grade_answer

    u = urlparse(args.server)
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    slot_dir = args.file.parent

    orig = args.file.read_bytes()
    parsed = parse_slot(orig)
    print(format_report(parsed, orig), flush=True)
    mb = 1024 * 1024

    codecs = [
        ("raw", "raw", None),
        ("zstd", "zstd", None),
        ("q8-zstd", "q8-zstd", None),
        ("lut4-zstd", "lut4-zstd", None),
        ("hevc10_q50", "hevc10", 50),
        ("hevc10_q65", "hevc10", 65),
        ("hevc10_q75", "hevc10", 75),
        ("hevc10_q85", "hevc10", 85),
    ]

    print(
        f"\n{'Codec':12s} | {'Tot MiB':>8s} | {'Tot×':>6s} | {'Enc s':>6s} | {'Dec s':>6s} | "
        f"{'RMSE':>8s} | {'Cosine':>8s} | {'Score':>5s} | {'Exact':>5s}",
        flush=True,
    )
    print("-" * 88, flush=True)

    results: list[dict] = []
    raw_replies: dict[str, str] = {}

    for label, codec, q in codecs:
        t0 = time.perf_counter()
        enc = encode_slot(codec, orig, parsed=parsed, hevc_quality=q or 85)
        enc_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        rebuilt = decode_slot(codec, enc)
        dec_s = time.perf_counter() - t1

        fid = measure_kv_fidelity(orig, rebuilt, parsed)
        ratio = len(orig) / max(1, len(enc))

        if codec == "zstd":
            passed = results[0]["passed"]
            exact = len(questions)
            failed = results[0]["failed"]
        else:
            fn = f"dense_{label}.bin"
            tp = slot_dir / fn
            tp.write_bytes(rebuilt)
            try:
                _erase_slot(host, port)
                st, _rest_ms, _ = _restore_slot(host, port, fn)
                assert st == 200, f"restore failed: {st}"
                passed, exact, failed = 0, 0, []
                for qitem in questions:
                    r = _chat(host, port, conv + [{"role": "user", "content": qitem["question"]}], max_tokens=args.max_tokens)
                    rep_txt = r["reply"]
                    if grade(rep_txt, qitem):
                        passed += 1
                    else:
                        failed.append(qitem["id"])
                    if label == "raw":
                        raw_replies[qitem["id"]] = rep_txt
                        exact += 1
                    elif raw_replies.get(qitem["id"]) == rep_txt:
                        exact += 1
            finally:
                tp.unlink(missing_ok=True)

        print(
            f"{label:12s} | {len(enc)/mb:8.2f} | {ratio:5.2f}x | {enc_s:6.2f} | {dec_s:6.2f} | "
            f"{fid['rmse']:8.5f} | {fid['mean_cosine']:8.6f} | {passed:2d}/11 | {exact:2d}/11",
            flush=True,
        )
        results.append(
            {
                "label": label,
                "codec": codec,
                "quality": q,
                "raw_bytes": len(orig),
                "compressed_bytes": len(enc),
                "ratio": round(ratio, 3),
                "encode_s": round(enc_s, 2),
                "decode_s": round(dec_s, 2),
                **fid,
                "passed": passed,
                "exact_matches": exact,
                "failed": failed,
            }
        )

    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved dense benchmark to {args.out}", flush=True)


if __name__ == "__main__":
    main()
