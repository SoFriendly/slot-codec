"""Round-robin multi-conversation UUID recall with repeated (generational) re-encoding.

The single-conversation benchmarks (bench_needles.py, bench_ppl.py) encode a slot once, decode it
once, and ask questions. In real use a parked conversation is woken, gets a new turn, and is parked
again, so the KV that was decoded lossily gets saved and encoded again. This benchmark measures
that loop:

  1. Build N long conversations (WikiText-2 prose mixed with Python standard-library source as
     filler), each with K random UUIDs buried at different depths.
  2. Prefill each conversation, save its slot, and archive it (encode with the arm's codec and
     delete the raw .bin). Nothing stays hot.
  3. Go round-robin over the conversations, one question per visit: decode the archive, erase GPU
     slot 0, restore, ask for one UUID at temp=0 (the question and answer are appended to that
     conversation's history), save the slot again and re-encode it. By round r every
     conversation's haystack KV has been through r+1 encode/decode cycles.

There is no text recall here: the haystack only ever reaches the model through the restored KV.
Every turn checks llama-server's cache_n and fails the run if the haystack prefix was not reused
from the slot (i.e. if it was re-prefilled from text, which would hide codec loss).

Arms run one after another with the same protocol. Always include `raw` first: it uses the same
save/restore loop without compression, so it separates model mistakes from codec damage and its KV
drift must come out exactly 0.

Run against a llama-server started with -np 1, --cache-ram 0 (so no host-RAM prompt cache can
stand in for the restored slot), -ctk f16 -ctv f16 and --slot-save-path pointing at --slot-dir:

    python benchmarks/bench_multiconv.py \
        --server http://127.0.0.1:11441 --slot-dir /tmp/slots \
        --convs 12 --conv-tokens 16000 --needles 8 \
        --arms raw hevc10:65 --backend nvenc --track-drift \
        --out benchmarks/results/multiconv_qwen3_4b.json
"""

from __future__ import annotations

import argparse
import gc
import json
import mmap
import random
import re
import shutil
import sys
import sysconfig
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from bench_needles import _ask_chat
from bench_ppl import _erase_slot, _fetch_wikitext2_text, _restore_slot, _save_slot, _tokenize
from slot_codec.codecs import (
    decode_slot_to_file,
    encode_slot,
    inspect_container,
    last_decode_backend,
    probe_nvidia_hevc,
)
from slot_codec.slot_format import parse_slot

UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

ADJ = ["amber", "brisk", "cobalt", "dusky", "ember", "fallow", "gilded", "hollow", "ivory", "jagged",
       "kindled", "lunar", "mossy", "nimble", "onyx", "pale", "quiet", "russet", "silent", "tawny",
       "umber", "vivid", "woven", "xeric", "yonder", "zephyr"]
NOUN = ["anchor", "beacon", "cairn", "delta", "estuary", "falcon", "garnet", "harbor", "inlet", "juniper",
        "kestrel", "lantern", "meridian", "nebula", "orchard", "pylon", "quarry", "rampart", "summit",
        "thicket", "uplink", "vault", "warden", "yarrow", "zenith"]
KINDS = ["recovery UUID", "deployment UUID", "device serial UUID", "session UUID", "tenant UUID",
         "license UUID", "backup set UUID", "encryption key UUID"]


def _rand_uuid(rng: random.Random) -> str:
    h = "0123456789abcdef"
    return "-".join("".join(rng.choice(h) for _ in range(n)) for n in (8, 4, 4, 4, 12))


def _code_corpus(max_files: int = 400) -> list[str]:
    """Python standard-library source files, used as code filler (deterministic for a Python version)."""
    stdlib = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(p for p in stdlib.glob("*.py") if p.stat().st_size > 4000)[:max_files]
    out = []
    for p in files:
        try:
            out.append(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, OSError):
            continue
    return out


def _filler(rng: random.Random, prose: str, code: list[str], target_chars: int) -> str:
    parts: list[str] = []
    total = 0
    while total < target_chars:
        if code and rng.random() < 0.5:
            src = rng.choice(code)
            n = min(len(src), rng.randint(1500, 4000))
            off = rng.randint(0, max(0, len(src) - n))
            chunk = "```python\n" + src[off : off + n] + "\n```"
        else:
            n = rng.randint(2000, 5000)
            off = rng.randint(0, len(prose) - n - 1)
            chunk = prose[off : off + n]
        parts.append(chunk)
        total += len(chunk) + 2
    return "\n\n".join(parts)[:target_chars]


def _build_conversation(idx: int, seed: int, n_needles: int, target_chars: int, prose: str, code: list[str],
                        used_names: set[str]) -> dict:
    rng = random.Random(seed * 1_000_003 + idx)
    needles = []
    for k in range(n_needles):
        while True:
            name = f"{rng.choice(ADJ)}-{rng.choice(NOUN)}-{rng.randint(10, 99)}"
            if name not in used_names:
                used_names.add(name)
                break
        label = f"{KINDS[k % len(KINDS)]} for {name}"
        depth = 5.0 + (90.0 * k / max(1, n_needles - 1)) + rng.uniform(-3.0, 3.0)
        needles.append({
            "id": f"c{idx:03d}_n{k:02d}",
            "label": label,
            "value": _rand_uuid(rng),
            "depth_pct": round(min(97.0, max(2.0, depth)), 1),
        })
    text = _filler(rng, prose, code, target_chars)
    for item in sorted(needles, key=lambda x: -x["depth_pct"]):
        pos = int(len(text) * item["depth_pct"] / 100.0)
        nl = text.find("\n", pos)
        if nl != -1 and nl - pos < 400:
            pos = nl
        text = text[:pos] + f"\n\n[RECORD] The {item['label']} is exactly: {item['value']}\n\n" + text[pos:]
    order = list(range(n_needles))
    rng.shuffle(order)
    return {"idx": idx, "needles": needles, "ask_order": order, "haystack": text}


def _base_messages(conv: dict) -> list[dict]:
    return [
        {"role": "system", "content": "You are a precise archive lookup assistant. Copy identifiers and UUIDs character-for-character verbatim."},
        {"role": "user", "content": "Read the following project archive carefully. I will ask you for exact values from [RECORD] lines.\n\n" + conv["haystack"]},
        {"role": "assistant", "content": "Understood. I have read the archive and will return exact values verbatim."},
    ]


def _question(item: dict) -> str:
    return f"What is the {item['label']}? Reply with ONLY the UUID, with no extra words, quotes, or markdown."


def _grade(expected: str, reply: str) -> dict:
    exact = expected in reply
    m = UUID_RE.search(reply)
    got = m.group(0).lower() if m else None
    flips = None
    if got is not None:
        flips = sum(1 for a, b in zip(expected, got) if a != b)
    return {"exact": exact, "extracted": got, "hex_char_flips": 0 if exact else flips}


def _block_key(blk) -> tuple:
    return (blk.kind, blk.stream, blk.layer)


def _kv_prefix_drift(ref_path: Path, cur_path: Path) -> dict:
    """RMSE / max |err| of the current slot's KV against generation 0, over generation 0's token rows."""
    with ref_path.open("rb") as rf, mmap.mmap(rf.fileno(), 0, access=mmap.ACCESS_READ) as rm, \
            cur_path.open("rb") as cf, mmap.mmap(cf.fileno(), 0, access=mmap.ACCESS_READ) as cm:
        ref_p, cur_p = parse_slot(rm), parse_slot(cm)
        cur_blocks = {_block_key(b): b for b in cur_p.f16_kv_blocks if not b.transposed}
        sq = 0.0
        n = 0
        max_abs = 0.0
        bit_exact = True
        for rb in ref_p.f16_kv_blocks:
            cb = cur_blocks.get(_block_key(rb))
            if rb.transposed or cb is None or cb.cols_f16 != rb.cols_f16:
                continue
            rows = min(rb.rows, cb.rows)
            a = rb.as_f16_array(rm)[:rows]
            b = cb.as_f16_array(cm)[:rows]
            if bit_exact and not np.array_equal(a.view(np.uint16), b.view(np.uint16)):
                bit_exact = False
            d = a.astype(np.float32) - b.astype(np.float32)
            sq += float(np.sum(d.astype(np.float64) ** 2))
            n += d.size
            max_abs = max(max_abs, float(np.max(np.abs(d))) if d.size else 0.0)
            del a, b, d
        return {"rmse": (sq / n) ** 0.5 if n else None, "max_abs_err": max_abs, "bit_exact": bit_exact}


def _parse_arm(spec: str) -> tuple[str, int | None]:
    if ":" in spec:
        c, q = spec.split(":", 1)
        return c, int(q)
    return spec, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:11441")
    ap.add_argument("--slot-dir", type=Path, required=True, help="llama-server --slot-save-path directory")
    ap.add_argument("--archive-dir", type=Path, default=None, help="Where archived slots live (default: <slot-dir>/archive)")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/slot-codec-ppl-cache"))
    ap.add_argument("--convs", type=int, default=12, help="Number of conversations")
    ap.add_argument("--conv-tokens", type=int, default=16000, help="Approximate haystack tokens per conversation")
    ap.add_argument("--needles", type=int, default=8, help="UUIDs per conversation (= rounds)")
    ap.add_argument("--rounds", type=int, default=None, help="Rounds to run (default: --needles)")
    ap.add_argument("--arms", nargs="+", default=["raw", "hevc10:65"],
                    help="Codec arms, e.g. raw hevc10:65 q4-block32-zstd q8-zstd")
    ap.add_argument("--backend", default="auto", choices=["auto", "videotoolbox", "nvenc", "cpu"])
    ap.add_argument("--allow-cpu-hevc", action="store_true",
                    help="With --backend nvenc, run even if a real NVENC encode probe fails")
    ap.add_argument("--track-drift", action="store_true",
                    help="Keep each conversation's generation-0 raw slot and report KV drift per round (needs disk)")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    url = urlparse(args.server)
    host, port = url.hostname or "127.0.0.1", url.port or 80
    archive = args.archive_dir or (args.slot_dir / "archive")
    archive.mkdir(parents=True, exist_ok=True)
    rounds = min(args.rounds or args.needles, args.needles)
    if args.arms[0] != "raw":
        print("WARNING: first arm is not 'raw'; matches_raw will be unavailable for earlier arms.", file=sys.stderr)

    uses_hevc = any(_parse_arm(a)[0] == "hevc10" for a in args.arms)
    hw_probe = probe_nvidia_hevc() if uses_hevc and args.backend in ("nvenc", "auto") else None
    if hw_probe is not None:
        print(f"NVENC encode ok={hw_probe['nvenc_encode_ok']} | NVDEC decode ok={hw_probe['nvdec_decode_ok']}", flush=True)
        if args.backend == "nvenc" and not hw_probe["nvenc_encode_ok"] and not args.allow_cpu_hevc:
            raise SystemExit(f"--backend nvenc requested but a real hevc_nvenc encode failed: {hw_probe}")

    prose = _fetch_wikitext2_text(args.cache_dir / "wikitext2_test.txt")
    code = _code_corpus()
    # Calibrate chars/token on a sample of the same mixed filler.
    sample = _filler(random.Random(args.seed), prose, code, 40000)
    chars_per_tok = len(sample) / max(1, len(_tokenize(host, port, sample)))
    target_chars = int(args.conv_tokens * chars_per_tok)
    used: set[str] = set()
    convs = [_build_conversation(i, args.seed, args.needles, target_chars, prose, code, used) for i in range(args.convs)]
    print(f"{args.convs} conversations x ~{args.conv_tokens:,} tokens x {args.needles} UUIDs, {rounds} rounds, "
          f"arms={args.arms}, chars/token={chars_per_tok:.2f}", flush=True)

    output: dict = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "rounds": rounds,
        "hw_probe": hw_probe,
        "conversations": [{"idx": c["idx"], "needles": c["needles"], "ask_order": c["ask_order"]} for c in convs],
        "arms": [],
    }
    raw_replies: dict[tuple[int, int], str] = {}

    def write_out() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")

    for arm in args.arms:
        codec, q = _parse_arm(arm)
        tag = arm.replace(":", "_")
        work = {c["idx"]: args.slot_dir / f"mc_{tag}_{c['idx']:03d}.bin" for c in convs}
        store = {c["idx"]: archive / f"mc_{tag}_{c['idx']:03d}.{'bin' if codec == 'raw' else 'ctxvid'}" for c in convs}
        ref = {c["idx"]: archive / f"mc_ref_{tag}_{c['idx']:03d}.bin" for c in convs}
        history: dict[int, list[dict]] = {}
        floor: dict[int, int] = {}
        arm_out: dict = {"label": arm, "turns": [], "rounds": [], "archive_bytes_gen0": 0, "raw_bytes_gen0": 0}
        enc_backends: set[str] = set()
        dec_backends: set[str] = set()
        output["arms"].append(arm_out)

        def archive_slot(i: int) -> tuple[int, float]:
            """Encode the freshly saved working .bin into the archive and remove the raw copy."""
            t0 = time.perf_counter()
            if codec == "raw":
                shutil.move(work[i], store[i])
                return store[i].stat().st_size, time.perf_counter() - t0
            with work[i].open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                enc = encode_slot(codec, mm, parsed=parse_slot(mm), hevc_quality=q or 65, backend=args.backend)
            if codec == "hevc10":
                enc_backends.add(str(inspect_container(enc).get("backend")))
            tmp = store[i].with_suffix(".tmp")
            tmp.write_bytes(enc)
            tmp.replace(store[i])
            size = len(enc)
            del enc
            work[i].unlink()
            gc.collect()
            return size, time.perf_counter() - t0

        def unarchive_slot(i: int) -> float:
            t0 = time.perf_counter()
            if codec == "raw":
                shutil.move(store[i], work[i])
            else:
                decode_slot_to_file(codec, store[i].read_bytes(), work[i], backend=args.backend)
                if codec == "hevc10":
                    b = last_decode_backend()
                    if b == "nvenc" and hw_probe is not None and not hw_probe["nvdec_decode_ok"]:
                        b = "cpu (ffmpeg software fallback; NVDEC probe failed)"
                    dec_backends.add(str(b))
                gc.collect()
            return time.perf_counter() - t0

        # Phase 1: prefill every conversation and archive it.
        t_arm = time.perf_counter()
        for c in convs:
            i = c["idx"]
            msgs = _base_messages(c)
            _erase_slot(host, port)
            t0 = time.perf_counter()
            warm = _ask_chat(host, port, msgs + [{"role": "user", "content": "Reply with the single word READY."}], max_tokens=8)
            prefill_s = time.perf_counter() - t0
            history[i] = msgs + [{"role": "user", "content": "Reply with the single word READY."},
                                 {"role": "assistant", "content": warm["reply"]}]
            _save_slot(host, port, work[i].name)
            with work[i].open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                n_tok = parse_slot(mm).n_tokens
            # Every later turn must reuse at least the haystack + system prompt from the restored KV.
            floor[i] = n_tok - 64
            raw_size = work[i].stat().st_size
            if args.track_drift:
                shutil.copyfile(work[i], ref[i])  # pristine F16 generation 0, before any encoding
            size, enc_s = archive_slot(i)
            arm_out["raw_bytes_gen0"] += raw_size
            arm_out["archive_bytes_gen0"] += size
            print(f"[{arm}] conv {i:3d}: {n_tok:,} tokens, prefill {prefill_s:.1f}s, "
                  f"{raw_size / 2**20:.0f} MiB -> {size / 2**20:.0f} MiB ({raw_size / size:.2f}x) enc {enc_s:.1f}s", flush=True)
        arm_out["ratio_gen0"] = round(arm_out["raw_bytes_gen0"] / max(1, arm_out["archive_bytes_gen0"]), 3)

        # Phase 2: round-robin, one UUID per visit, re-archiving after every turn.
        for r in range(rounds):
            exact = flips_total = parse_fail = match_raw = 0
            drift_rmse: list[float] = []
            drift_max = 0.0
            for c in convs:
                i = c["idx"]
                item = c["needles"][c["ask_order"][r]]
                dec_s = unarchive_slot(i)
                _erase_slot(host, port)
                restore_ms, _ = _restore_slot(host, port, work[i].name)
                work[i].unlink()
                q_msg = {"role": "user", "content": _question(item)}
                t0 = time.perf_counter()
                ans = _ask_chat(host, port, history[i] + [q_msg], max_tokens=48)
                ask_s = time.perf_counter() - t0
                if ans["cache_n"] < floor[i]:
                    raise RuntimeError(
                        f"[{arm}] round {r} conv {i}: restored slot not reused (cache_n={ans['cache_n']} < {floor[i]}); "
                        "the haystack was re-prefilled from text, so this turn would not test the codec"
                    )
                history[i] += [q_msg, {"role": "assistant", "content": ans["reply"]}]
                g = _grade(item["value"], ans["reply"])
                if codec == "raw":
                    raw_replies[(i, r)] = ans["reply"]
                same_as_raw = raw_replies.get((i, r)) == ans["reply"] if raw_replies else None
                _save_slot(host, port, work[i].name)
                drift = _kv_prefix_drift(ref[i], work[i]) if args.track_drift else None
                size, enc_s = archive_slot(i)

                exact += g["exact"]
                if g["extracted"] is None and not g["exact"]:
                    parse_fail += 1
                flips_total += g["hex_char_flips"] or 0
                match_raw += bool(same_as_raw)
                if drift and drift["rmse"] is not None:
                    drift_rmse.append(drift["rmse"])
                    drift_max = max(drift_max, drift["max_abs_err"])
                arm_out["turns"].append({
                    "round": r, "generation": r + 1, "conv": i, "needle": item["id"], "depth_pct": item["depth_pct"],
                    "expected": item["value"], "reply": ans["reply"], **g, "matches_raw": same_as_raw,
                    "cache_n": ans["cache_n"], "prompt_n": ans["prompt_n"],
                    "decode_s": round(dec_s, 2), "restore_ms": round(restore_ms, 1), "ask_s": round(ask_s, 2),
                    "encode_s": round(enc_s, 2), "archive_bytes": size, "kv_drift_vs_gen0": drift,
                })
                print(f"[{arm}] r{r} conv {i:3d} depth {item['depth_pct']:4.1f}% "
                      f"{'OK ' if g['exact'] else 'BAD'} flips={g['hex_char_flips']} cache_n={ans['cache_n']} "
                      f"dec {dec_s:.1f}s enc {enc_s:.1f}s" + (f" drift_rmse={drift['rmse']:.4f}" if drift else ""),
                      flush=True)
            n = len(convs)
            arm_out["rounds"].append({
                "round": r, "generation": r + 1, "exact": exact, "total": n,
                "hex_char_flips": flips_total, "no_uuid_in_reply": parse_fail,
                "matches_raw": match_raw if raw_replies else None,
                "mean_kv_drift_rmse": round(sum(drift_rmse) / len(drift_rmse), 6) if drift_rmse else None,
                "max_kv_abs_err": drift_max if drift_rmse else None,
            })
            print(f"[{arm}] round {r} (generation {r + 1}): exact {exact}/{n}, hex flips {flips_total}, "
                  f"matches raw {match_raw if raw_replies else 'n/a'}/{n}", flush=True)
            arm_out["exact_total"] = sum(x["exact"] for x in arm_out["rounds"])
            arm_out["turns_total"] = sum(x["total"] for x in arm_out["rounds"])
            arm_out["hex_char_flips_total"] = sum(x["hex_char_flips"] for x in arm_out["rounds"])
            arm_out["elapsed_s"] = round(time.perf_counter() - t_arm, 1)
            arm_out["encode_backends"] = sorted(enc_backends)
            arm_out["decode_backends"] = sorted(dec_backends)
            write_out()
        print(f"[{arm}] done: exact {arm_out.get('exact_total')}/{arm_out.get('turns_total')}, "
              f"hex flips {arm_out.get('hex_char_flips_total')}, {arm_out.get('elapsed_s')}s", flush=True)

        for i in store:
            store[i].unlink(missing_ok=True)
            ref[i].unlink(missing_ok=True)

    write_out()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
