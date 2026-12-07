"""Public Hugging Face Benchmark: zai-org/LongBench-v2 (ICLR/ACL 2025)
End-to-End Evaluation of Coldpage + slot-codec (hevc10 q=65) on Qwen4-35B-A3B.

Evaluates 3 arms on the exact same stratified LongBench-v2 questions across all 6 domains
(Single-Doc QA, Multi-Doc QA, Code Repo Understanding, Long-dialogue History,
Long Structured Data, Long In-context Learning) and all 3 lengths (short/medium/long):

  1. baseline_trunc : Vanilla local llama-server using official head+tail truncation
                      (24,000-token budget; standard workaround when docs exceed 32k ctx).
  2. coldpage_raw   : Coldpage ColdPageStore + BM25/entity auto page-in over the ENTIRE
                      document (even 400k-2M token docs!) within a strict 12,000-token budget.
                      Saves the warm llama-server KV slot right after prefilling the context.
  3. coldpage_hevc10: Takes Arm 2's warm KV slot, compresses it with `slot-codec` default
                      `balanced` preset (`hevc10` q=65 on Apple Media Engine, 0% GPU),
                      ERASES GPU slot 0 and DELETES the raw .bin, decompresses from `.ctxvid`,
                      restores into llama-server, and answers the LongBench-v2 question!
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import re
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import os

COLDPAGE_SRC = os.environ.get("COLDPAGE_SRC", str(Path(__file__).resolve().parents[2] / "coldpage" / "src"))
if Path(COLDPAGE_SRC).exists():
    sys.path.insert(0, COLDPAGE_SRC)
from coldpage.session import estimate_tokens  # noqa: E402
from coldpage.vm import ColdPageStore, Page, extract_entities, tokenize_bm25  # noqa: E402

from slot_codec.codecs import (  # noqa: E402
    CONTAINER_MAGIC,
    auto_decode_slot,
    encode_slot,
)
from slot_codec.slot_format import parse_slot  # noqa: E402

SYSTEM_PROMPT = (
    "You are an expert analyst answering hard multiple-choice reading comprehension questions "
    "based strictly on the provided document excerpts. "
    "Reason briefly (2-4 sentences) and finish with the exact line: ANSWER: X "
    "(where X is A, B, C, or D)."
)


def _http_json(port: int, method: str, path: str, body: dict | None = None, timeout: float = 600) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = json.dumps(body) if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, payload, headers)
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw) if raw else {}
        return resp.status, data
    finally:
        conn.close()


def _wait_ready(port: int, timeout: float = 120.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            st, d = _http_json(port, "GET", "/health", timeout=3)
            if st == 200 and d.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server on port {port} not ready")


def _erase_slot(port: int) -> None:
    st, _ = _http_json(port, "POST", "/slots/0?action=erase", {})
    if st != 200:
        _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Reset. Reply OK."}],
                "max_tokens": 4,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )


def _save_slot(port: int, filename: str) -> tuple[float, dict]:
    t0 = time.perf_counter()
    st, data = _http_json(port, "POST", "/slots/0?action=save", {"filename": filename})
    ms = (time.perf_counter() - t0) * 1000.0
    if st != 200:
        raise RuntimeError(f"slot save failed ({st}): {data}")
    return ms, data


def _restore_slot(port: int, filename: str) -> tuple[float, dict]:
    t0 = time.perf_counter()
    st, data = _http_json(port, "POST", "/slots/0?action=restore", {"filename": filename})
    ms = (time.perf_counter() - t0) * 1000.0
    if st != 200:
        raise RuntimeError(f"slot restore failed ({st}): {data}")
    return ms, data


def _chat(port: int, messages: list[dict], max_tokens: int = 220, cache_prompt: bool = True) -> dict:
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": cache_prompt,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    st, data = _http_json(port, "POST", "/v1/chat/completions", body)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if st != 200:
        raise RuntimeError(f"chat HTTP {st}: {data}")
    reply = (data["choices"][0]["message"].get("content") or "").strip()
    tim = data.get("timings") or {}
    return {
        "reply": reply,
        "wall_ms": round(wall_ms, 1),
        "cache_n": tim.get("cache_n", 0),
        "prompt_n": tim.get("prompt_n", 0),
        "prompt_ms": round(tim.get("prompt_ms") or 0.0, 1),
        "predicted_n": tim.get("predicted_n", 0),
    }


def extract_choice(reply: str) -> str | None:
    """Extract A/B/C/D from model reply cleanly."""
    # 1. Explicit ANSWER: X pattern (prefer last occurrence)
    matches = re.findall(r"(?:ANSWER|Answer|answer)\s*[:\-]\s*\(?([A-D])\)?\b", reply)
    if matches:
        return matches[-1].upper()
    # 2. Bold or standalone final letter
    matches = re.findall(r"\*\*([A-D])\*\*", reply)
    if matches:
        return matches[-1].upper()
    matches = re.findall(r"(?:correct answer is|choice|option)\s+\(?([A-D])\)?\b", reply, re.I)
    if matches:
        return matches[-1].upper()
    # 3. Last standalone A/B/C/D on the final line
    last_line = reply.strip().splitlines()[-1] if reply.strip() else ""
    m = re.search(r"\b([A-D])\b", last_line)
    if m:
        return m.group(1).upper()
    return None


def format_question_prompt(item: dict) -> str:
    return (
        f"Question: {item['question']}\n\n"
        f"(A) {item['choice_A']}\n"
        f"(B) {item['choice_B']}\n"
        f"(C) {item['choice_C']}\n"
        f"(D) {item['choice_D']}\n\n"
        "Respond briefly with your reasoning and end with `ANSWER: X` (A, B, C, or D)."
    )


def _tokenize_count(port: int, text: str) -> int:
    st, data = _http_json(port, "POST", "/tokenize", {"content": text}, timeout=60)
    if st == 200 and isinstance(data.get("tokens"), list):
        return len(data["tokens"])
    return max(1, len(text) // 3)


def head_tail_truncate_exact(port: int, text: str, max_tokens: int = 24000) -> str:
    """Exact tokenizer-safe head+tail truncation (never overflows llama-server context window)."""
    # Coarse upper bound first (4.5 chars/tok) so we don't tokenize 16 MB strings unnecessarily
    coarse_chars = int(max_tokens * 4.5)
    if len(text) > coarse_chars:
        half = coarse_chars // 2
        cand = text[:half] + "\n\n[... middle truncated due to context window limit ...]\n\n" + text[-half:]
    else:
        cand = text

    for _ in range(5):
        n_tok = _tokenize_count(port, cand)
        if n_tok <= max_tokens:
            return cand
        # Shrink proportionally with a 4% safety margin
        ratio = (max_tokens * 0.96) / n_tok
        keep_chars = max(1000, int((len(cand) - 64) * ratio))
        half = keep_chars // 2
        cand = text[:half] + "\n\n[... middle truncated due to context window limit ...]\n\n" + text[-half:]
    return cand


def _fit_coldpage_exact(port: int, cp_doc: str, max_tokens: int = 16000) -> str:
    """Ensure Coldpage paged context stays strictly within token safety ceiling even on dense JSON/tables."""
    for _ in range(4):
        n_tok = _tokenize_count(port, cp_doc)
        if n_tok <= max_tokens:
            return cp_doc
        ratio = (max_tokens * 0.95) / n_tok
        cp_doc = cp_doc[: max(2000, int(len(cp_doc) * ratio))]
    return cp_doc


def build_coldpage_context(item: dict, *, budget_tokens: int = 12000, chunk_chars: int = 2000) -> tuple[str, dict]:
    """Ingest full LongBench-v2 document into ColdPageStore and page in top BM25/entity excerpts."""
    text = item["context"]
    # Fast path: if entire document already fits cleanly in budget, keep verbatim
    if estimate_tokens(text) <= budget_tokens:
        return text, {"total_pages": 1, "paged_in": 1, "full_fit": True}

    # Split full document into overlapping ~500-token semantic pages (preserving line boundaries)
    store = ColdPageStore()
    step = int(chunk_chars * 0.85)
    pos = 0
    pid = 1
    n_len = len(text)
    while pos < n_len:
        end = min(n_len, pos + chunk_chars)
        if end < n_len:
            nl = text.rfind("\n", pos + chunk_chars // 2, end)
            if nl > pos:
                end = nl
        chunk = text[pos:end].strip()
        if chunk:
            toks = tokenize_bm25(chunk)
            ents = extract_entities(chunk)
            store.add(
                Page(
                    page_id=f"P{pid:04d}",
                    turn_index=pid,
                    role="user",
                    content=chunk,
                    compact_view=chunk,
                    entities=ents,
                    terms=toks,
                    tokens=max(1, estimate_tokens(chunk)),
                )
            )
            pid += 1
        if end >= n_len:
            break
        pos = max(pos + 1, end - (chunk_chars - step))

    # Reserve ~1,500 tokens for Zone-1 document opening anchor + ~500 tokens for closing anchor
    anchor_head = text[:5000]
    anchor_tail = text[-1800:]
    remaining_budget = max(2000, budget_tokens - estimate_tokens(anchor_head) - estimate_tokens(anchor_tail) - 400)

    # Query ColdPageStore with the question + all 4 answer choices
    query_text = " ".join([item["question"], item["choice_A"], item["choice_B"], item["choice_C"], item["choice_D"]])
    hits = store.retrieve(
        query_text,
        exclude_turns=set(),
        max_pages=max(1, remaining_budget // 350),
        max_tokens=remaining_budget,
        min_score=0.1,
    )
    top_pages_ordered = sorted([p for p, _score in hits], key=lambda p: p.turn_index)

    sections = [
        f"[Zone 1 — Document Opening Anchor]\n{anchor_head}",
        f"[Zone 3 — Coldpage Auto Page-In ({len(top_pages_ordered)}/{len(store.pages)} pages recalled from full {estimate_tokens(text):,}-token document)]",
    ]
    for p in top_pages_ordered:
        sections.append(f"--- [{p.page_id}/{len(store.pages)}] ---\n{p.content}")
    sections.append(f"[Document Closing Anchor]\n{anchor_tail}")

    out_text = "\n\n".join(sections)
    # Hard safety ceiling (~3 chars/tok) so ultra-dense JSON/code never overflows 36k context window
    max_cp_chars = int(budget_tokens * 3.8)
    if len(out_text) > max_cp_chars:
        out_text = out_text[:max_cp_chars]
    return out_text, {
        "total_pages": len(store.pages),
        "paged_in": len(top_pages_ordered),
        "full_fit": False,
        "orig_est_tokens": estimate_tokens(text),
    }


def select_stratified_sample(data: list[dict], n_per_domain: int = 8, seed: int = 42) -> list[dict]:
    """Deterministically select a balanced sample across all 6 LongBench-v2 domains, lengths & difficulties."""
    rng = random.Random(seed)
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for item in data:
        by_domain[item["domain"]].append(item)

    selected: list[dict] = []
    for dom in sorted(by_domain.keys()):
        items = list(by_domain[dom])
        # Group by (length, difficulty) so every bucket is represented fairly
        buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for it in items:
            buckets[(it["length"], it["difficulty"])].append(it)
        for k in buckets:
            rng.shuffle(buckets[k])
        picked: list[dict] = []
        bucket_keys = sorted(buckets.keys())
        idx = 0
        while len(picked) < min(n_per_domain, len(items)):
            k = bucket_keys[idx % len(bucket_keys)]
            if buckets[k]:
                picked.append(buckets[k].pop())
            idx += 1
            if idx > 500:
                break
        selected.extend(picked)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="LongBench-v2 combined Coldpage + slot-codec (hevc10 q=65) benchmark.")
    ap.add_argument("--data", type=Path, default=Path("/tmp/hf_bench/longbench_v2.json"))
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--slot-dir", type=Path, default=Path("/tmp/lbv2-slots"))
    ap.add_argument("--n-per-domain", type=int, default=8, help="Questions per domain (8 x 6 = 48 total)")
    ap.add_argument("--limit", type=int, default=0, help="Optional hard cap on total questions (for smoke tests)")
    ap.add_argument("--baseline-budget", type=int, default=24000, help="Head+tail truncation budget for baseline")
    ap.add_argument("--coldpage-budget", type=int, default=12000, help="Coldpage paged context budget")
    ap.add_argument("--hevc-quality", type=int, default=65, help="slot-codec HEVC10 quality (default: 65)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out checkpoint file")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/longbench_v2_36.json"))
    args = ap.parse_args()

    _wait_ready(args.port)
    raw_data = json.loads(args.data.read_text())
    sample = select_stratified_sample(raw_data, n_per_domain=args.n_per_domain, seed=42)
    if args.limit > 0:
        sample = sample[: args.limit]

    records: list[dict] = []
    done_ids: set[str] = set()
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text())
        records = list(prev.get("records") or [])
        done_ids = {r["id"] for r in records}
        print(f"Resuming from {args.out}: {len(records)} questions already completed.", flush=True)

    print(
        f"LongBench-v2 Combined Benchmark: N={len(sample)} questions | "
        f"baseline={args.baseline_budget:,} tok trunc | coldpage={args.coldpage_budget:,} tok + hevc10 q={args.hevc_quality}",
        flush=True,
    )
    print(
        f"{'#':>2s} | {'Domain':20s} | {'Len':6s} | {'Diff':4s} | {'Gold':4s} | "
        f"{'Base':4s} | {'CP':4s} | {'HEVC':4s} | {'KVx':>5s} | {'Enc':>5s} | {'Dec':>5s} | {'BaseT':>5s} | {'HEVCT':>5s}",
        flush=True,
    )
    print("-" * 106, flush=True)

    mb = 1024 * 1024

    for idx, item in enumerate(sample, 1):
        if item["_id"] in done_ids:
            continue
        gold = item["answer"].strip().upper()
        q_prompt = format_question_prompt(item)

        # ---- ARM 1: baseline_trunc (exact 24k-token head+tail truncation, cold prefill) ----
        _erase_slot(args.port)
        trunc_doc = head_tail_truncate_exact(args.port, item["context"], max_tokens=args.baseline_budget)
        base_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Document:\n{trunc_doc}"},
            {"role": "assistant", "content": "I have read the document. Please ask your question."},
            {"role": "user", "content": q_prompt},
        ]
        res_base = _chat(args.port, base_msgs, max_tokens=220, cache_prompt=False)
        pred_base = extract_choice(res_base["reply"])
        ok_base = (pred_base == gold)

        # ---- ARM 2: coldpage_raw (12k ColdPageStore auto page-in) ----
        # Step 2a: Prefill the Coldpage context document turn ONLY & save warm KV slot!
        _erase_slot(args.port)
        cp_doc, cp_meta = build_coldpage_context(item, budget_tokens=args.coldpage_budget)
        cp_doc = _fit_coldpage_exact(args.port, cp_doc, max_tokens=args.coldpage_budget + 2000)
        cp_prefix = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Document excerpts:\n{cp_doc}\n\nAcknowledge with OK."},
        ]
        t_cp0 = time.perf_counter()
        res_prefill = _chat(args.port, cp_prefix, max_tokens=4, cache_prompt=True)
        cp_prefix_with_ack = cp_prefix + [{"role": "assistant", "content": res_prefill["reply"] or "OK"}]

        slot_fname = f"lbv2_{idx:03d}.bin"
        slot_path = args.slot_dir / slot_fname
        save_ms, _ = _save_slot(args.port, slot_fname)

        # Step 2b: Answer question on uncompressed warm Coldpage slot
        res_cp = _chat(args.port, cp_prefix_with_ack + [{"role": "user", "content": q_prompt}], max_tokens=220, cache_prompt=True)
        cp_total_s = (time.perf_counter() - t_cp0)
        pred_cp = extract_choice(res_cp["reply"])
        ok_cp = (pred_cp == gold)

        # ---- ARM 3: coldpage_hevc10 (compress slot -> erase GPU + delete raw .bin -> decode -> restore -> answer!) ----
        raw_slot = slot_path.read_bytes()
        parsed_slot = parse_slot(raw_slot)
        t_enc = time.perf_counter()
        encoded = encode_slot("hevc10", raw_slot, parsed=parsed_slot, hevc_quality=args.hevc_quality)
        enc_ms = (time.perf_counter() - t_enc) * 1000.0
        _, _, kv_comp_bytes = struct.unpack_from("<IQQ", encoded, len(CONTAINER_MAGIC))
        kv_ratio = parsed_slot.f16_kv_bytes / max(1, kv_comp_bytes)

        # Simulate true cold restart / eviction: delete raw .bin AND erase GPU slot 0!
        slot_path.unlink(missing_ok=True)
        _erase_slot(args.port)

        # Cold wake from .ctxvid (streaming decode + restore + answer!)
        t_wake = time.perf_counter()
        rebuilt = auto_decode_slot(encoded)
        dec_ms = (time.perf_counter() - t_wake) * 1000.0
        rest_fname = f"lbv2_{idx:03d}_hevc.bin"
        rest_path = args.slot_dir / rest_fname
        rest_path.write_bytes(rebuilt)
        try:
            rest_ms, _ = _restore_slot(args.port, rest_fname)
            res_hevc = _chat(
                args.port,
                cp_prefix_with_ack + [{"role": "user", "content": q_prompt}],
                max_tokens=220,
                cache_prompt=True,
            )
            wake_total_s = time.perf_counter() - t_wake
        finally:
            rest_path.unlink(missing_ok=True)

        pred_hevc = extract_choice(res_hevc["reply"])
        ok_hevc = (pred_hevc == gold)

        dom_short = item["domain"][:20]
        print(
            f"{idx:2d} | {dom_short:20s} | {item['length']:6s} | {item['difficulty']:4s} | {gold:4s} | "
            f"{(pred_base or '-') + ('✓' if ok_base else '✗'):>4s} | "
            f"{(pred_cp or '-') + ('✓' if ok_cp else '✗'):>4s} | "
            f"{(pred_hevc or '-') + ('✓' if ok_hevc else '✗'):>4s} | "
            f"{kv_ratio:4.2f}x | {enc_ms/1000:4.1f}s | {dec_ms/1000:4.1f}s | "
            f"{res_base['wall_ms']/1000:4.1f}s | {wake_total_s:4.1f}s",
            flush=True,
        )

        rec = {
            "idx": idx,
            "id": item["_id"],
            "domain": item["domain"],
            "sub_domain": item.get("sub_domain"),
            "length": item["length"],
            "difficulty": item["difficulty"],
            "doc_chars": len(item["context"]),
            "gold": gold,
            "baseline_trunc": {
                "pred": pred_base,
                "ok": ok_base,
                "prompt_n": res_base["prompt_n"],
                "wall_s": round(res_base["wall_ms"] / 1000.0, 2),
            },
            "coldpage_raw": {
                "pred": pred_cp,
                "ok": ok_cp,
                "prefill_prompt_n": res_prefill["prompt_n"],
                "q_cache_n": res_cp["cache_n"],
                "total_s": round(cp_total_s, 2),
                "save_ms": round(save_ms, 1),
                **cp_meta,
            },
            "coldpage_hevc10": {
                "pred": pred_hevc,
                "ok": ok_hevc,
                "matches_cp_raw": (pred_hevc == pred_cp),
                "q_cache_n": res_hevc["cache_n"],
                "raw_slot_mib": round(len(raw_slot) / mb, 2),
                "ctxvid_mib": round(len(encoded) / mb, 2),
                "raw_kv_mib": round(parsed_slot.f16_kv_bytes / mb, 2),
                "hevc_kv_mib": round(kv_comp_bytes / mb, 2),
                "kv_ratio": round(kv_ratio, 2),
                "encode_ms": round(enc_ms, 1),
                "decode_ms": round(dec_ms, 1),
                "restore_ms": round(rest_ms, 1),
                "wake_and_answer_s": round(wake_total_s, 2),
            },
        }
        records.append(rec)

        # Save incremental checkpoint after every single question
        _write_summary(args.out, records, args)

    print("\n" + "=" * 106, flush=True)
    summary = _write_summary(args.out, records, args)
    print(json.dumps(summary["summary"], indent=2), flush=True)
    print(f"Saved full LongBench-v2 report to {args.out}", flush=True)


def _write_summary(out_path: Path, records: list[dict], args: argparse.Namespace) -> dict:
    n = max(1, len(records))
    acc_base = sum(r["baseline_trunc"]["ok"] for r in records)
    acc_cp = sum(r["coldpage_raw"]["ok"] for r in records)
    acc_hevc = sum(r["coldpage_hevc10"]["ok"] for r in records)
    parity = sum(r["coldpage_hevc10"]["matches_cp_raw"] for r in records)

    def _slice_stats(key: str) -> dict:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            groups[r[key]].append(r)
        out = {}
        for k, grp in sorted(groups.items()):
            m = len(grp)
            out[k] = {
                "n": m,
                "baseline_trunc": f"{sum(x['baseline_trunc']['ok'] for x in grp)}/{m} ({100*sum(x['baseline_trunc']['ok'] for x in grp)/m:.1f}%)",
                "coldpage_raw": f"{sum(x['coldpage_raw']['ok'] for x in grp)}/{m} ({100*sum(x['coldpage_raw']['ok'] for x in grp)/m:.1f}%)",
                "coldpage_hevc10": f"{sum(x['coldpage_hevc10']['ok'] for x in grp)}/{m} ({100*sum(x['coldpage_hevc10']['ok'] for x in grp)/m:.1f}%)",
            }
        return out

    tot_raw_kv = sum(r["coldpage_hevc10"]["raw_kv_mib"] for r in records)
    tot_hevc_kv = sum(r["coldpage_hevc10"]["hevc_kv_mib"] for r in records)
    mean_base_s = sum(r["baseline_trunc"]["wall_s"] for r in records) / n
    mean_cp_s = sum(r["coldpage_raw"]["total_s"] for r in records) / n
    mean_wake_s = sum(r["coldpage_hevc10"]["wake_and_answer_s"] for r in records) / n
    mean_base_tok = sum(r["baseline_trunc"]["prompt_n"] for r in records) / n
    mean_cp_tok = sum(r["coldpage_raw"]["prefill_prompt_n"] for r in records) / n

    payload = {
        "benchmark": "zai-org/LongBench-v2",
        "model": "Qwen4-35B-A3B-UD-Q4_K_XL (llama-server MTP-2, Apple M4 Pro)",
        "config": {
            "n_questions": len(records),
            "baseline_budget_tokens": args.baseline_budget,
            "coldpage_budget_tokens": args.coldpage_budget,
            "slot_codec": f"hevc10 q={args.hevc_quality} (Apple Media Engine, 0% GPU)",
        },
        "summary": {
            "accuracy": {
                "baseline_trunc": f"{acc_base}/{len(records)} ({100*acc_base/n:.1f}%)",
                "coldpage_raw": f"{acc_cp}/{len(records)} ({100*acc_cp/n:.1f}%)",
                "coldpage_hevc10": f"{acc_hevc}/{len(records)} ({100*acc_hevc/n:.1f}%)",
                "hevc10_vs_raw_exact_choice_parity": f"{parity}/{len(records)} ({100*parity/n:.1f}%)",
            },
            "by_length": _slice_stats("length"),
            "by_difficulty": _slice_stats("difficulty"),
            "by_domain": _slice_stats("domain"),
            "efficiency": {
                "mean_baseline_prompt_tokens": round(mean_base_tok, 0),
                "mean_coldpage_prompt_tokens": round(mean_cp_tok, 0),
                "prompt_token_reduction": f"{mean_base_tok / max(1, mean_cp_tok):.2f}x",
                "total_raw_kv_gib": round(tot_raw_kv / 1024.0, 2),
                "total_hevc10_kv_gib": round(tot_hevc_kv / 1024.0, 2),
                "aggregate_kv_compression_ratio": f"{tot_raw_kv / max(0.01, tot_hevc_kv):.2f}x",
                "mean_baseline_cold_s": round(mean_base_s, 2),
                "mean_coldpage_cold_s": round(mean_cp_s, 2),
                "mean_hevc10_wake_and_answer_s": round(mean_wake_s, 2),
                "warm_wake_speedup_vs_baseline": f"{mean_base_s / max(0.01, mean_wake_s):.2f}x",
            },
        },
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    main()
