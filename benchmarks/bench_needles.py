"""High-entropy verbatim multi-needle recall benchmark (UUIDs, API keys, exact amounts) at 32k+.

Drops 10 zero-prior needles (4 random UUIDv4s, 3 random API keys, 3 exact dollar amounts
with transaction IDs) evenly from 5% to 95% depth inside a ~32k-token WikiText-2 haystack,
prefills into llama-server, saves slot 0, compresses/decompresses each codec arm, erases
GPU slot 0, restores the decoded .bin, and checks strict character-for-character verbatim
recall (0 tolerance for even a 1-character typo).

Usage (once llama-server is running with --slot-save-path ./slots -c 36864):
    python benchmarks/bench_needles.py \
        --server http://127.0.0.1:11441 \
        --slot-dir ./slots \
        --haystack-tokens 32000 \
        --out benchmarks/results/needles_32k.json
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import mmap
import random
import shutil
import time
from pathlib import Path
from urllib.parse import urlparse

from bench_ppl import _erase_slot, _fetch_wikitext2_text, _http_json, _restore_slot, _save_slot, _tokenize
from slot_codec.bench import measure_kv_fidelity
from slot_codec.codecs import decode_slot_to_file, encode_slot, inspect_container, last_decode_backend, probe_nvidia_hevc
from slot_codec.slot_format import parse_slot


def _build_needles(seed: int = 20261207) -> list[dict]:
    """Generate 10 deterministic high-entropy needles with zero semantic prior."""
    rng = random.Random(seed)
    hex_chars = "0123456789abcdef"
    key_chars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"

    def rand_uuid() -> str:
        parts = [8, 4, 4, 4, 12]
        return "-".join("".join(rng.choice(hex_chars) for _ in range(n)) for n in parts)

    def rand_key(prefix: str) -> str:
        return f"{prefix}_{''.join(rng.choice(key_chars) for _ in range(28))}"

    needles = [
        {
            "id": "uuid_beacon_01",
            "kind": "uuid",
            "label": "deployment token for Beacon-7",
            "value": rand_uuid(),
        },
        {
            "id": "apikey_cobalt_02",
            "kind": "api_key",
            "label": "staging API key for Cobalt-Relay",
            "value": rand_key("sk_test"),
        },
        {
            "id": "amount_ledger_03",
            "kind": "amount",
            "label": "exact settlement total on invoice INV-88419",
            "value": "$14,782.63",
        },
        {
            "id": "uuid_kestrel_04",
            "kind": "uuid",
            "label": "hardware serial UUID for Kestrel-Node-9",
            "value": rand_uuid(),
        },
        {
            "id": "apikey_quartz_05",
            "kind": "api_key",
            "label": "webhook signing secret for Quartz-Ingest",
            "value": rand_key("whsec"),
        },
        {
            "id": "amount_audit_06",
            "kind": "amount",
            "label": "exact wire transfer amount for batch TX-40927",
            "value": "$93,418.27",
        },
        {
            "id": "uuid_veridian_07",
            "kind": "uuid",
            "label": "encryption key UUID for Veridian-Vault",
            "value": rand_uuid(),
        },
        {
            "id": "apikey_obsidian_08",
            "kind": "api_key",
            "label": "read-only service token for Obsidian-Index",
            "value": rand_key("tok_ro"),
        },
        {
            "id": "amount_escrow_09",
            "kind": "amount",
            "label": "exact escrow balance for contract ESC-77204",
            "value": "$261,905.49",
        },
        {
            "id": "uuid_halcyon_10",
            "kind": "uuid",
            "label": "recovery UUID for Halcyon-Cluster",
            "value": rand_uuid(),
        },
    ]
    for i, item in enumerate(needles):
        item["depth_pct"] = round(5.0 + i * 10.0, 1)  # 5%, 15%, ..., 95%
        item["fact"] = f"\n\n[RECORD #{i + 1:02d}] The {item['label']} is exactly: {item['value']}\n\n"
        item["question"] = (
            f"What is the {item['label']}? "
            f"Reply with ONLY the exact value verbatim, with no extra words, quotes, or markdown."
        )
    return needles


def _build_haystack_text(corpus: str, needles: list[dict], target_chars: int) -> str:
    """Interleave the 10 needles evenly from 5% to 95% depth inside repeated WikiText-2 prose."""
    chunks: list[str] = []
    while sum(len(c) for c in chunks) < target_chars:
        chunks.append(corpus)
    base = "\n".join(chunks)[:target_chars]

    # Insert from back to front so earlier offsets don't shift
    out = base
    for item in reversed(needles):
        pos = int(len(out) * (item["depth_pct"] / 100.0))
        nl = out.find("\n", pos)
        if nl != -1 and nl - pos < 400:
            pos = nl
        out = out[:pos] + item["fact"] + out[pos:]
    return out


def _ask_chat(host: str, port: int, messages: list[dict], max_tokens: int = 96) -> dict:
    st, data = _http_json(
        host,
        port,
        "POST",
        "/v1/chat/completions",
        {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    if st != 200:
        raise RuntimeError(f"chat HTTP {st}: {data}")
    reply = (data["choices"][0]["message"].get("content") or "").strip()
    timings = data.get("timings") or {}
    return {
        "reply": reply,
        "cache_n": int(timings.get("cache_n", 0)),
        "prompt_n": int(timings.get("prompt_n", 0)),
    }


def _grade_verbatim(expected: str, reply: str) -> tuple[bool, float]:
    """Strict character-for-character substring check + best-window SequenceMatcher char similarity."""
    exact = expected in reply
    cleaned = reply.strip().strip("`\"' ")
    if exact:
        return True, 1.0
    sim = difflib.SequenceMatcher(None, expected, cleaned).ratio()
    return False, round(sim, 4)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verbatim 10-needle UUID/API-key/amount recall benchmark at 32k+.")
    ap.add_argument("--server", default="http://127.0.0.1:11441", help="Running llama-server URL")
    ap.add_argument("--slot-dir", type=Path, required=True, help="llama-server --slot-save-path directory")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/slot-codec-ppl-cache"))
    ap.add_argument("--haystack-tokens", type=int, default=32000, help="Approximate haystack length in tokens")
    ap.add_argument(
        "--codecs",
        nargs="+",
        default=[
            "raw",
            "q8-zstd",
            "q4-block32-zstd",
            "hevc10:85",
            "hevc10:75",
            "hevc10:65",
            "hevc10:50",
            "zero_kv_ctrl",
        ],
    )
    ap.add_argument("--backend", default="auto", choices=["auto", "videotoolbox", "nvenc", "cpu"])
    ap.add_argument("--out", type=Path, required=True, help="Output JSON results path")
    ap.add_argument(
        "--allow-cpu-hevc",
        action="store_true",
        help="With --backend nvenc, run even if a real NVENC encode probe fails (results are then not NVENC results)",
    )
    args = ap.parse_args()

    hw_probe = probe_nvidia_hevc() if args.backend in ("nvenc", "auto") else None
    if args.backend == "nvenc" and not (hw_probe or {}).get("nvenc_encode_ok") and not args.allow_cpu_hevc:
        raise SystemExit(f"--backend nvenc requested but a real hevc_nvenc encode failed: {hw_probe}")
    if hw_probe is not None:
        print(f"NVENC encode ok={hw_probe['nvenc_encode_ok']} | NVDEC decode ok={hw_probe['nvdec_decode_ok']}", flush=True)

    parsed_url = urlparse(args.server)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 80

    corpus = _fetch_wikitext2_text(args.cache_dir / "wikitext2_test.txt")
    needles = _build_needles()

    # Estimate chars/token on WikiText-2 and build a haystack close to target token count
    sample_toks = _tokenize(host, port, corpus[:20000])
    chars_per_tok = 20000.0 / max(1, len(sample_toks))
    target_chars = int(args.haystack_tokens * chars_per_tok)
    haystack = _build_haystack_text(corpus, needles, target_chars)

    base_messages = [
        {
            "role": "system",
            "content": "You are a precise archive lookup assistant. Always copy identifiers, UUIDs, API keys, and dollar amounts character-for-character verbatim.",
        },
        {
            "role": "user",
            "content": f"Read and memorize the following archive document carefully. I will ask you for exact values from [RECORD] entries.\n\n{haystack}",
        },
        {
            "role": "assistant",
            "content": "Understood. I have read the entire archive and am ready to return exact values verbatim.",
        },
    ]

    # 1. Prefill haystack once and save raw .bin slot
    _erase_slot(host, port)
    t0 = time.perf_counter()
    warmup = _ask_chat(
        host,
        port,
        base_messages + [{"role": "user", "content": "Reply with the single word READY."}],
        max_tokens=8,
    )
    prefill_s = time.perf_counter() - t0
    # Re-prefill strictly base_messages (via a save right after warmup; prefix = base_messages)
    raw_name = "needles_raw.bin"
    _save_slot(host, port, raw_name)
    raw_path = args.slot_dir / raw_name
    raw_size = raw_path.stat().st_size
    orig_fh = raw_path.open("rb")
    orig_mm = mmap.mmap(orig_fh.fileno(), 0, access=mmap.ACCESS_READ)
    parsed = parse_slot(orig_mm)
    mb = 1024 * 1024
    print(
        f"Prefilled {parsed.n_tokens:,} tokens in {prefill_s:.1f}s (reply={warmup['reply']!r}) | "
        f"slot={raw_size/mb:.1f} MiB | f16_kv={parsed.f16_kv_bytes/mb:.1f} MiB",
        flush=True,
    )

    results: list[dict] = []
    raw_replies: dict[str, str] = {}

    try:
        for spec in args.codecs:
            arm_name = raw_name if spec == "raw" else f"needles_arm_{spec.replace(':', '_')}.bin"
            arm_path = args.slot_dir / arm_name
            hevc_encode_backend = hevc_decode_backend = None
            if spec == "raw":
                comp_bytes = raw_size
                enc_s = dec_s = 0.0
                fidelity = {"rmse": 0.0, "max_abs_err": 0.0, "mean_cosine": 1.0}
            elif spec == "zero_kv_ctrl":
                shutil.copyfile(raw_path, arm_path)
                with arm_path.open("r+b") as zfh:
                    with mmap.mmap(zfh.fileno(), 0, access=mmap.ACCESS_WRITE) as zmm:
                        for blk in parsed.f16_kv_blocks:
                            zmm[blk.byte_offset : blk.byte_offset + blk.byte_length] = bytes(blk.byte_length)
                        zmm.flush()
                comp_bytes = 0
                enc_s = dec_s = 0.0
                with arm_path.open("rb") as afh, mmap.mmap(afh.fileno(), 0, access=mmap.ACCESS_READ) as amm:
                    fidelity = measure_kv_fidelity(orig_mm, amm, parsed)
            else:
                if ":" in spec:
                    codec, q_str = spec.split(":", 1)
                    q = int(q_str)
                else:
                    codec, q = spec, 65
                t_enc = time.perf_counter()
                encoded = encode_slot(codec, orig_mm, parsed=parsed, hevc_quality=q, backend=args.backend)
                enc_s = time.perf_counter() - t_enc
                comp_bytes = len(encoded)
                if codec == "hevc10":
                    hevc_encode_backend = inspect_container(encoded).get("backend")
                t_dec = time.perf_counter()
                decode_slot_to_file(codec, encoded, arm_path, backend=args.backend)
                dec_s = time.perf_counter() - t_dec
                if codec == "hevc10":
                    hevc_decode_backend = last_decode_backend()
                    if hevc_decode_backend == "nvenc" and hw_probe is not None and not hw_probe["nvdec_decode_ok"]:
                        # ffmpeg -hwaccel cuda quietly decodes on CPU when NVDEC can't load.
                        hevc_decode_backend = "cpu (ffmpeg software fallback; NVDEC probe failed)"
                del encoded
                gc.collect()
                with arm_path.open("rb") as afh, mmap.mmap(afh.fileno(), 0, access=mmap.ACCESS_READ) as amm:
                    fidelity = measure_kv_fidelity(orig_mm, amm, parsed)

            per_needle: list[dict] = []
            min_cache_n = 10**9
            try:
                _erase_slot(host, port)
                restore_ms, _ = _restore_slot(host, port, arm_name)
                for item in needles:
                    ans = _ask_chat(host, port, base_messages + [{"role": "user", "content": item["question"]}])
                    min_cache_n = min(min_cache_n, ans["cache_n"])
                    if ans["cache_n"] < parsed.n_tokens - 256:
                        # The haystack must come from the restored KV, not a fresh text prefill,
                        # or the codec isn't being tested at all.
                        raise RuntimeError(
                            f"{spec}: slot restore not reused (cache_n={ans['cache_n']}, "
                            f"slot tokens={parsed.n_tokens}); answer would come from re-prefilled text"
                        )
                    exact_ok, char_sim = _grade_verbatim(item["value"], ans["reply"])
                    if spec == "raw":
                        raw_replies[item["id"]] = ans["reply"]
                    per_needle.append(
                        {
                            "id": item["id"],
                            "kind": item["kind"],
                            "depth_pct": item["depth_pct"],
                            "expected": item["value"],
                            "reply": ans["reply"],
                            "exact_verbatim": exact_ok,
                            "char_similarity": char_sim,
                            "matches_raw": ans["reply"] == raw_replies.get(item["id"]),
                            "cache_n": ans["cache_n"],
                        }
                    )
            finally:
                if spec != "raw":
                    arm_path.unlink(missing_ok=True)
                gc.collect()

            exact_count = sum(1 for r in per_needle if r["exact_verbatim"])
            raw_match_count = sum(1 for r in per_needle if r["matches_raw"])
            mean_sim = sum(r["char_similarity"] for r in per_needle) / len(per_needle)
            row = {
                "label": spec,
                "raw_mib": round(raw_size / mb, 2),
                "compressed_mib": round(comp_bytes / mb, 2) if comp_bytes else None,
                "ratio": round(raw_size / comp_bytes, 3) if comp_bytes else None,
                "encode_s": round(enc_s, 2),
                "decode_s": round(dec_s, 2),
                "hevc_encode_backend": hevc_encode_backend,
                "hevc_decode_backend": hevc_decode_backend,
                "restore_ms": round(restore_ms, 1),
                "rmse": round(fidelity["rmse"], 5),
                "cosine": round(fidelity["mean_cosine"], 6),
                "verbatim_exact": exact_count,
                "total": len(needles),
                "matches_raw_exact": raw_match_count,
                "mean_char_similarity": round(mean_sim, 4),
                "min_cache_n": min_cache_n,
                "needles": per_needle,
            }
            results.append(row)
            print(
                f"{spec:16s} | ratio={str(row['ratio']):>6s}x | verbatim={exact_count:2d}/{len(needles)} "
                f"| match_raw={raw_match_count:2d}/{len(needles)} | char_sim={mean_sim:.4f} "
                f"| min_cache_n={min_cache_n}",
                flush=True,
            )
    finally:
        orig_mm.close()
        orig_fh.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "haystack_tokens_actual": parsed.n_tokens,
                "raw_slot_bytes": raw_size,
                "f16_kv_bytes": parsed.f16_kv_bytes,
                "backend_requested": args.backend,
                "hw_probe": hw_probe,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
