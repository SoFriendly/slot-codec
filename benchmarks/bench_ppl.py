"""Teacher-forced held-out perplexity (PPL / ΔPPL) benchmark for slot-codec.

Evaluates exact token-level cross-entropy (NLL) and perplexity (exp(mean NLL))
on a held-out WikiText-2 (or custom text) continuation conditioned strictly on
a restored llama-server KV cache slot (.bin -> .ctxvid -> .bin -> GPU restore).

For every codec arm, GPU slot 0 is explicitly erased before restoring the
decoded .bin, and `cache_n` is asserted to confirm llama-server reused the
restored KV cache instead of recomputing the prefix.

Usage (once llama-server is running with --slot-save-path ./slots):
    python benchmarks/bench_ppl.py \
        --server http://127.0.0.1:8093 \
        --slot-dir ./slots \
        --prefix-tokens 16384 \
        --eval-tokens 512 \
        --out benchmarks/results/wikitext2_ppl.json
"""

from __future__ import annotations

import argparse
import gc
import http.client
import json
import math
import mmap
import shutil
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from slot_codec.bench import measure_kv_fidelity
from slot_codec.codecs import decode_slot_to_file, encode_slot
from slot_codec.slot_format import parse_slot

WIKITEXT2_TEST_URLS = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
    "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
)


def _http_json(host: str, port: int, method: str, path: str, body: dict | None = None, timeout: int = 1800) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        try:
            parsed = json.loads(data) if data else {}
        except Exception:
            parsed = {"raw": data.decode("utf-8", errors="replace")}
        return resp.status, parsed
    finally:
        conn.close()


def _tokenize(host: str, port: int, text: str) -> list[int]:
    st, data = _http_json(host, port, "POST", "/tokenize", {"content": text, "add_special": True})
    if st != 200 or "tokens" not in data:
        raise RuntimeError(f"/tokenize failed HTTP {st}: {data}")
    return [int(t) for t in data["tokens"]]


def _fetch_wikitext2_text(cache_path: Path) -> str:
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Use plain text WikiText-2 test split first (no pyarrow dependency needed)
    url = WIKITEXT2_TEST_URLS[1]
    req = urllib.request.Request(url, headers={"User-Agent": "slot-codec-bench/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        text = resp.read().decode("utf-8")
    if len(text) < 50_000:
        raise RuntimeError(f"Downloaded corpus unexpectedly short ({len(text)} chars) from {url}")
    cache_path.write_text(text, encoding="utf-8")
    return text


def _save_slot(host: str, port: int, filename: str) -> dict:
    st, data = _http_json(host, port, "POST", "/slots/0?action=save", {"filename": filename})
    if st != 200:
        raise RuntimeError(f"slot save failed HTTP {st}: {data}")
    return data


def _erase_slot(host: str, port: int) -> None:
    st, data = _http_json(host, port, "POST", "/slots/0?action=erase")
    if st != 200:
        raise RuntimeError(f"slot erase failed HTTP {st}: {data}")


def _restore_slot(host: str, port: int, filename: str) -> tuple[float, dict]:
    t0 = time.perf_counter()
    st, data = _http_json(host, port, "POST", "/slots/0?action=restore", {"filename": filename})
    ms = (time.perf_counter() - t0) * 1000.0
    if st != 200:
        raise RuntimeError(f"slot restore failed HTTP {st}: {data}")
    return ms, data


def _eval_teacher_forced_nll(
    host: str,
    port: int,
    prefix_tokens: list[int],
    eval_tokens: list[int],
) -> dict:
    """Compute exact teacher-forced NLL / PPL over eval_tokens given restored prefix KV.

    Uses native /completion with post_sampling_probs=False and logit_bias=[[target_tok, +100]]
    so llama-server returns the exact pre-bias softmax logprob of target_tok (and the true
    unbiased argmax token in top_logprobs[0]) while reusing the restored KV cache.
    """
    lps: list[float] = []
    top1_ids: list[int] = []
    min_cache_n = 10**9
    ctx = list(prefix_tokens)
    conn = http.client.HTTPConnection(host, port, timeout=300)
    try:
        for target_tok in eval_tokens:
            body = json.dumps(
                {
                    "prompt": ctx,
                    "n_predict": 1,
                    "temperature": 0.0,
                    "n_probs": 1,
                    "post_sampling_probs": False,
                    "ignore_eos": True,
                    "logit_bias": [[int(target_tok), 100.0]],
                    "cache_prompt": True,
                }
            ).encode("utf-8")
            conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"/completion failed HTTP {resp.status}: {raw[:300]!r}")
            data = json.loads(raw)
            timings = data.get("timings") or {}
            min_cache_n = min(min_cache_n, int(timings.get("cache_n", 0)))
            probs = data.get("completion_probabilities") or []
            if not probs:
                raise RuntimeError(f"Server returned no completion_probabilities: {data}")
            entry = probs[0]
            if int(entry.get("id", -1)) != int(target_tok):
                raise RuntimeError(f"Forced token mismatch: expected {target_tok}, got {entry}")
            lps.append(float(entry["logprob"]))
            top_lps = entry.get("top_logprobs") or []
            top1_ids.append(int(top_lps[0]["id"]) if top_lps else -1)
            ctx.append(target_tok)
    finally:
        conn.close()

    mean_nll = -sum(lps) / len(lps)
    return {
        "mode": "teacher_forced_step",
        "n_eval": len(lps),
        "cache_n": min_cache_n,
        "prompt_n": len(eval_tokens),
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(mean_nll), 5),
        "top1_ids": top1_ids,
    }


def _zero_kv_blob(orig_blob: bytes) -> bytes:
    parsed = parse_slot(orig_blob)
    zero_blocks = {blk.name: bytes(blk.byte_length) for blk in parsed.f16_kv_blocks}
    return parsed.splice(orig_blob, zero_blocks)


def main() -> None:
    ap = argparse.ArgumentParser(description="Teacher-forced WikiText-2 ΔPPL benchmark for slot-codec.")
    ap.add_argument("--server", default="http://127.0.0.1:8093", help="Running llama-server base URL")
    ap.add_argument("--slot-dir", type=Path, required=True, help="llama-server --slot-save-path directory")
    ap.add_argument("--text-file", type=Path, help="Optional local text file (defaults to WikiText-2 test split)")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/slot-codec-ppl-cache"))
    ap.add_argument("--prefix-tokens", type=int, default=16384, help="Prefix tokens to prefill and compress")
    ap.add_argument("--eval-tokens", type=int, default=512, help="Held-out continuation tokens for PPL")
    ap.add_argument(
        "--codecs",
        nargs="+",
        default=[
            "raw",
            "zstd",
            "q8-zstd",
            "lut4-zstd",
            "hevc10:85",
            "hevc10:75",
            "hevc10:65",
            "hevc10:50",
            "hevc10:40",
            "zero_kv_ctrl",
        ],
    )
    ap.add_argument("--backend", default="auto", choices=["auto", "videotoolbox", "nvenc", "cpu"])
    ap.add_argument("--out", type=Path, required=True, help="Output JSON results path")
    args = ap.parse_args()

    parsed_url = urlparse(args.server)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 80

    if args.text_file is not None:
        corpus = args.text_file.read_text(encoding="utf-8")
        corpus_name = args.text_file.name
    else:
        corpus = _fetch_wikitext2_text(args.cache_dir / "wikitext2_test.txt")
        corpus_name = "wikitext-2-test"

    tokens = _tokenize(host, port, corpus)
    need = args.prefix_tokens + args.eval_tokens
    if len(tokens) < need:
        raise RuntimeError(f"Corpus only has {len(tokens)} tokens, need {need}")
    prefix_tokens = tokens[: args.prefix_tokens]
    eval_tokens = tokens[args.prefix_tokens : need]
    print(f"Corpus: {corpus_name} | prefix={len(prefix_tokens):,} tok | eval={len(eval_tokens):,} tok", flush=True)

    # 1. Prefill prefix and save raw slot
    _erase_slot(host, port)
    t0 = time.perf_counter()
    st, data = _http_json(
        host,
        port,
        "POST",
        "/completion",
        {"prompt": prefix_tokens, "n_predict": 1, "temperature": 0.0, "cache_prompt": True},
    )
    if st != 200:
        raise RuntimeError(f"Prefill failed HTTP {st}: {data}")
    prefill_s = time.perf_counter() - t0
    raw_name = "ppl_raw_prefix.bin"
    _save_slot(host, port, raw_name)
    orig_path = args.slot_dir / raw_name
    raw_size = orig_path.stat().st_size
    orig_fh = orig_path.open("rb")
    orig_mm = mmap.mmap(orig_fh.fileno(), 0, access=mmap.ACCESS_READ)
    parsed = parse_slot(orig_mm)
    mb = 1024 * 1024
    print(
        f"Prefilled in {prefill_s:.1f}s | slot={raw_size/mb:.1f} MiB "
        f"| f16_kv={parsed.f16_kv_bytes/mb:.1f} MiB ({100*parsed.f16_kv_bytes/raw_size:.1f}%)",
        flush=True,
    )

    results: list[dict] = []
    base_ppl: float | None = None
    base_nll: float | None = None
    base_top1: list[int] | None = None

    try:
        for spec in args.codecs:
            test_name = raw_name if spec == "raw" else f"ppl_arm_{spec.replace(':', '_')}.bin"
            test_path = args.slot_dir / test_name
            if spec == "raw":
                comp_bytes = raw_size
                enc_s = dec_s = 0.0
                fidelity = {"rmse": 0.0, "max_abs_err": 0.0, "mean_cosine": 1.0}
            elif spec == "zero_kv_ctrl":
                shutil.copyfile(orig_path, test_path)
                with test_path.open("r+b") as zfh, mmap.mmap(zfh.fileno(), 0, access=mmap.ACCESS_WRITE) as zmm:
                    for blk in parsed.f16_kv_blocks:
                        zmm[blk.byte_offset : blk.byte_offset + blk.byte_length] = bytes(blk.byte_length)
                    zmm.flush()
                comp_bytes = 0
                enc_s = dec_s = 0.0
                with test_path.open("rb") as afh, mmap.mmap(afh.fileno(), 0, access=mmap.ACCESS_READ) as amm:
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
                t_dec = time.perf_counter()
                decode_slot_to_file(codec, encoded, test_path, backend=args.backend)
                dec_s = time.perf_counter() - t_dec
                del encoded
                gc.collect()
                with test_path.open("rb") as afh, mmap.mmap(afh.fileno(), 0, access=mmap.ACCESS_READ) as amm:
                    fidelity = measure_kv_fidelity(orig_mm, amm, parsed)

            try:
                _erase_slot(host, port)
                restore_ms, _ = _restore_slot(host, port, test_name)
                ppl_res = _eval_teacher_forced_nll(host, port, prefix_tokens, eval_tokens)
                if ppl_res["cache_n"] < len(prefix_tokens) - 8:
                    raise RuntimeError(
                        f"Slot cache miss on {spec}: cache_n={ppl_res['cache_n']} < {len(prefix_tokens)}"
                    )
            finally:
                if spec != "raw":
                    test_path.unlink(missing_ok=True)
                gc.collect()

            if base_ppl is None:
                base_ppl = ppl_res["ppl"]
                base_nll = ppl_res["mean_nll"]
                base_top1 = ppl_res["top1_ids"]

            top1_agree = (
                sum(1 for a, b in zip(base_top1, ppl_res["top1_ids"]) if a == b) / max(1, len(base_top1))
                if base_top1 is not None
                else 1.0
            )

            row = {
                "label": spec,
                "raw_mib": round(raw_size / mb, 2),
                "compressed_mib": round(comp_bytes / mb, 2) if comp_bytes else None,
                "ratio": round(raw_size / comp_bytes, 3) if comp_bytes else None,
                "encode_s": round(enc_s, 2),
                "decode_s": round(dec_s, 2),
                "restore_ms": round(restore_ms, 1),
                "rmse": round(fidelity["rmse"], 5),
                "cosine": round(fidelity["mean_cosine"], 6),
                "nll": ppl_res["mean_nll"],
                "delta_nll": round(ppl_res["mean_nll"] - base_nll, 6),
                "ppl": ppl_res["ppl"],
                "delta_ppl": round(ppl_res["ppl"] - base_ppl, 5),
                "pct_delta_ppl": round(100.0 * (ppl_res["ppl"] - base_ppl) / base_ppl, 3),
                "top1_agree": round(top1_agree, 4),
                "eval_mode": ppl_res["mode"],
                "cache_n": ppl_res["cache_n"],
            }
            results.append(row)
            print(
                f"{spec:14s} | ratio={str(row['ratio']):>6s}x | rmse={row['rmse']:.4f} | cos={row['cosine']:.5f} "
                f"| PPL={row['ppl']:.4f} (ΔPPL={row['delta_ppl']:+.4f}, {row['pct_delta_ppl']:+.2f}%) "
                f"| top1={100*top1_agree:.1f}% | cache_n={row['cache_n']}",
                flush=True,
            )
    finally:
        orig_mm.close()
        orig_fh.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "corpus": corpus_name,
                "prefix_tokens": len(prefix_tokens),
                "eval_tokens": len(eval_tokens),
                "raw_slot_bytes": raw_size,
                "f16_kv_bytes": parsed.f16_kv_bytes,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
