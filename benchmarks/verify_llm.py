"""End-to-end LLM accuracy & logprob drift verifier for slot-codec.

For each codec under test:
  1. Compresses a real llama-server slot .bin file and decodes it back to disk.
  2. Erases slot 0 on the live llama-server (preventing any stale RAM KV reuse).
  3. Restores the decoded .bin into slot 0 via POST /slots/0?action=restore.
  4. Evaluates all 11 questions from the 30k-token long_conversation benchmark
     (verifying cache_n prefix reuse + exact grading) and measures exact
     reply match + continuation logprob drift vs the uncompressed `raw` baseline.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from slot_codec.codecs import decode_slot, encode_slot
from slot_codec.slot_format import parse_slot


def _http_json(host: str, port: int, method: str, path: str, body: dict | None = None, timeout: float = 300) -> tuple[int, dict]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        payload = json.dumps(body) if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, payload, headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = {"raw": raw[:300].decode("utf-8", "ignore")}
        return resp.status, data
    finally:
        conn.close()


def _erase_slot(host: str, port: int) -> None:
    st, _ = _http_json(host, port, "POST", "/slots/0?action=erase", {})
    if st != 200:
        # Fallback: overwrite slot 0 with a tiny unrelated prompt so RAM KV cannot linger
        _http_json(
            host,
            port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Reset slot cache now. Reply OK."}],
                "max_tokens": 4,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )


def _restore_slot(host: str, port: int, filename: str) -> tuple[int, float, dict]:
    t0 = time.perf_counter()
    st, data = _http_json(host, port, "POST", "/slots/0?action=restore", {"filename": filename})
    ms = (time.perf_counter() - t0) * 1000.0
    return st, ms, data


def _chat(host: str, port: int, messages: list[dict], max_tokens: int = 128, logprobs: bool = False) -> dict:
    body: dict = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 1
    t0 = time.perf_counter()
    st, data = _http_json(host, port, "POST", "/v1/chat/completions", body)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if st != 200:
        raise RuntimeError(f"chat HTTP {st}: {data}")
    choice = data["choices"][0]
    reply = (choice["message"].get("content") or "").strip()
    timings = data.get("timings") or {}
    lp_items = (choice.get("logprobs") or {}).get("content") or []
    mean_nll = None
    if lp_items:
        vals = [float(x["logprob"]) for x in lp_items if x.get("logprob") is not None]
        if vals:
            mean_nll = -sum(vals) / len(vals)
    return {
        "reply": reply,
        "wall_ms": round(wall_ms, 1),
        "cache_n": timings.get("cache_n", 0),
        "prompt_n": timings.get("prompt_n", 0),
        "predicted_n": timings.get("predicted_n", 0),
        "mean_nll": round(mean_nll, 5) if mean_nll is not None else None,
        "ppl": round(math.exp(mean_nll), 4) if mean_nll is not None else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify real llama-server accuracy after slot-codec round-trip.")
    ap.add_argument("--file", type=Path, required=True, help="Original llama-server .bin slot file")
    ap.add_argument("--server", default="http://127.0.0.1:8092", help="Running llama-server URL")
    ap.add_argument("--slot-dir", type=Path, required=True, help="llama-server --slot-save-path directory")
    ap.add_argument(
        "--coldpage-root",
        type=Path,
        default=Path("../coldpage"),
        help="Path to coldpage repo containing benchmarks/long_conversation/run.py",
    )
    ap.add_argument(
        "--codecs",
        nargs="+",
        default=[
            "raw",
            "q8-zstd",
            "lut4-zstd",
            "lut4-modos",
            "lut4-errdiff",
            "hevc10:50",
            "hevc10:65",
            "hevc10:75",
            "hevc10:85",
            "hevc10:92",
        ],
        help="List of codecs (use hevc10:Q for HEVC quality Q)",
    )
    ap.add_argument("--max-tokens", type=int, default=120, help="Max generation tokens per question")
    ap.add_argument("--out", type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    sys.path.insert(0, str(args.coldpage_root / "benchmarks/long_conversation"))
    import run as lc_bench  # type: ignore

    conv = lc_bench.build_conversation()
    questions = lc_bench.QUESTIONS
    grade_answer = lc_bench.grade_answer

    parsed_url = urlparse(args.server)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 80

    orig_blob = args.file.read_bytes()
    parsed = parse_slot(orig_blob)
    print(f"Loaded {args.file} ({len(orig_blob)/1024/1024:.2f} MiB, {parsed.n_tokens:,} tokens)", flush=True)

    # Continuation prompt for deterministic PPL measurement (uses full 30k prefix)
    ppl_prompt = (
        "Write a concise 4-sentence executive summary covering Project Solstice's database history, "
        "hardware budget revision, shuttle pickup time, and acoustic lab findings."
    )

    all_results: list[dict] = []
    raw_replies: dict[str, str] = {}
    raw_ppl: float | None = None

    print(
        f"\n{'Codec':14s} | {'Restore':>7s} | {'cache_n':>7s} | {'Score':>5s} | {'Exact/11':>8s} | {'Cont PPL':>8s} | {'dPPL':>7s} | Notes",
        flush=True,
    )
    print("-" * 98, flush=True)

    for spec in args.codecs:
        if ":" in spec:
            codec, q_str = spec.split(":", 1)
            q = int(q_str)
            label = f"{codec}_q{q}"
        else:
            codec = spec
            q = 85
            label = spec

        encoded = encode_slot(codec, orig_blob, parsed=parsed, hevc_quality=q)
        rebuilt = decode_slot(codec, encoded)

        tmp_name = f"verify_{label}.bin"
        tmp_path = args.slot_dir / tmp_name
        tmp_path.write_bytes(rebuilt)
        try:
            _erase_slot(host, port)
            st, restore_ms, restore_data = _restore_slot(host, port, tmp_name)
            if st != 200:
                print(f"{label:14s} | FAIL({st}) |       - |   0/11 |        - |        - |       - | {restore_data}", flush=True)
                all_results.append({"label": label, "restore_status": st, "restore_data": restore_data})
                continue

            q_records = []
            passed = 0
            exact_matches = 0
            min_cache = 10**9
            failed_ids = []

            for q_item in questions:
                msgs = conv + [{"role": "user", "content": q_item["question"]}]
                res = _chat(host, port, msgs, max_tokens=args.max_tokens, logprobs=False)
                ok = grade_answer(res["reply"], q_item)
                if ok:
                    passed += 1
                else:
                    failed_ids.append(q_item["id"])
                min_cache = min(min_cache, res["cache_n"])
                if label == "raw":
                    raw_replies[q_item["id"]] = res["reply"]
                    exact_matches += 1
                elif raw_replies.get(q_item["id"]) == res["reply"]:
                    exact_matches += 1
                q_records.append(
                    {
                        "id": q_item["id"],
                        "ok": ok,
                        "cache_n": res["cache_n"],
                        "prompt_n": res["prompt_n"],
                        "reply": res["reply"],
                    }
                )

            # Continuation PPL check (after restoring fresh slot so no drift from Q11!)
            _erase_slot(host, port)
            _restore_slot(host, port, tmp_name)
            ppl_res = _chat(host, port, conv + [{"role": "user", "content": ppl_prompt}], max_tokens=max(128, args.max_tokens), logprobs=True)
            ppl_val = ppl_res["ppl"]
            if label == "raw":
                raw_ppl = ppl_val
            dppl = (ppl_val - raw_ppl) if (ppl_val is not None and raw_ppl is not None) else None

            note = "PERFECT" if passed == len(questions) else f"FAILED: {','.join(failed_ids)}"
            dppl_s = f"{dppl:+7.4f}" if dppl is not None else "    n/a"
            ppl_s = f"{ppl_val:8.4f}" if ppl_val is not None else "     n/a"
            print(
                f"{label:14s} | {restore_ms:5.0f}ms | {min_cache:7d} | {passed:2d}/11 | {exact_matches:5d}/11 | {ppl_s} | {dppl_s} | {note}",
                flush=True,
            )
            all_results.append(
                {
                    "label": label,
                    "codec": codec,
                    "quality": q if codec == "hevc10" else None,
                    "compressed_bytes": len(encoded),
                    "restore_status": st,
                    "restore_ms": round(restore_ms, 1),
                    "restore_reply": restore_data,
                    "min_cache_n": min_cache,
                    "passed": passed,
                    "total": len(questions),
                    "exact_reply_matches": exact_matches,
                    "continuation_ppl": ppl_val,
                    "delta_ppl": round(dppl, 5) if dppl is not None else None,
                    "continuation_reply": ppl_res["reply"],
                    "failed_ids": failed_ids,
                    "questions": q_records,
                }
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"file": str(args.file), "results": all_results}, indent=2) + "\n")
        print(f"\nSaved verification report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
