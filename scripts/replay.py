#!/usr/bin/env python3
"""Replay a request trace (timestamps + token lengths) against an OpenAI-compatible vLLM port.

  replay.py --trace week_<class>_*.jsonl --port P --model NAME --tokenizer DIR --corpus CORPUS.txt
            --out DIR [--speedup S] [--start-s 0] [--minutes M] [--max-total-len L] [--shared-docs 8]
            [--slo-ttft-ms 10000] [--slo-tpot-ms 100] [--seed 0] [--dry-run]

Trace rows {timestamp, input_len, output_len, cls}: request i is sent at (timestamp_i - timestamp_start) / speedup after
the replay epoch, with a prompt of input_len tokens cut from the corpus (exact token ids, decoded) and max_tokens =
output_len (ignore_eos, greedy), streamed. Class long-ctx-shared: the first 80 % of each prompt is one of --shared-docs
documents (a shared prefix, so prefix caching has something to reuse); every other class: unique text.
Requests whose input_len + output_len > --max-total-len are still SENT (the server refuses them; that is a real
outcome for a mode with a shorter max_model_len) and counted as refused.
Writes OUT/requests.jsonl (one row a request: i, t_sched, t_send, ttft_s, e2e_s, prompt_tokens, out_tokens, ok, status,
err), OUT/replay_t0.json (schema magni.replay-t0/v1), OUT/summary.json (per-window goodput under the SLO, ttft / tpot
p50 / p99, served fraction). --dry-run: no network; checks the trace, the tokenizer and the corpus cut."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import statistics
import time
from pathlib import Path


def load_trace(path: str, start_s: float, minutes: float | None, speedup: float) -> list[dict]:
    rows = [json.loads(x) for x in open(path) if x.strip()]
    rows.sort(key=lambda r: r["timestamp"])
    t0 = rows[0]["timestamp"] + start_s
    out = []
    for r in rows:
        off = (r["timestamp"] - t0) / speedup
        if off < 0:
            continue
        if minutes is not None and off >= minutes * 60:
            break
        out.append({"t": round(off, 6), "input_len": int(r["input_len"]), "output_len": max(1, int(r["output_len"])),
                    "cls": r.get("cls")})
    return out


class Prompts:
    """Token-exact prompts from a corpus: one tokenization of a corpus slice, cut by offset."""

    def __init__(self, tokenizer_dir: str, corpus: str, need_tokens: int, seed: int, shared_docs: int):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        raw = Path(corpus).read_bytes()
        if b"\0" in raw[:1_000_000]:
            raise SystemExit(f"{corpus} is not plain text: prompts cut from it would be unreadable")
        text = raw.decode(errors="replace")
        ids: list[int] = []
        step = 2_000_000
        for i in range(0, len(text), step):                   # enough tokens for the longest prompt + offsets
            ids += self.tok.encode(text[i:i + step], add_special_tokens=False)
            if len(ids) >= need_tokens:
                break
        self.ids = ids
        self.rng = random.Random(seed)
        self.docs = [self.rng.randrange(0, max(1, len(ids) - need_tokens)) for _ in range(max(1, shared_docs))]

    def make(self, n: int, i: int, shared: bool) -> str:
        n = max(1, n)
        if shared:
            k = self.docs[i % len(self.docs)]
            head = int(0.8 * n)
            tail_at = self.rng.randrange(0, max(1, len(self.ids) - n))
            toks = self.ids[k:k + head] + self.ids[tail_at:tail_at + (n - head)]
        else:
            at = self.rng.randrange(0, max(1, len(self.ids) - n))
            toks = self.ids[at:at + n]
        return self.tok.decode(toks)


async def one(session, url, model, row, prompt, epoch, out_rows, deadline=None):
    import aiohttp
    body = {"model": model, "prompt": prompt, "max_tokens": row["output_len"], "temperature": 0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}}
    t_sched = epoch + row["t"]
    await asyncio.sleep(max(0.0, t_sched - time.time()))
    t_send = time.time()
    rec = {"i": row["i"], "cls": row.get("cls"), "isl": row["input_len"], "osl": row["output_len"], "t_sched": t_sched,
           "t_send": t_send, "ttft_s": None, "e2e_s": None, "prompt_tokens": None, "out_tokens": 0, "ok": False,
           "status": None, "err": None}
    try:
        # never past the window: a request still unanswered at the deadline (window end + grace) is a failed request
        left = 1800.0 if deadline is None else max(5.0, deadline - time.time())
        async with session.post(url, json=body, timeout=aiohttp.ClientTimeout(total=left)) as r:
            rec["status"] = r.status
            if r.status != 200:
                rec["err"] = (await r.text())[:300]
            else:
                async for raw in r.content:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    ev = json.loads(data)
                    ch = ev.get("choices") or []
                    if ch and ch[0].get("text") and rec["ttft_s"] is None:
                        rec["ttft_s"] = time.time() - t_send
                    u = ev.get("usage")
                    if u:
                        rec["prompt_tokens"], rec["out_tokens"] = u.get("prompt_tokens"), u.get("completion_tokens") or 0
                rec["e2e_s"] = time.time() - t_send
                rec["ok"] = rec["out_tokens"] > 0
    except asyncio.TimeoutError:
        rec["err"] = "timeout: unanswered at the window deadline (end + grace)"
    except Exception as e:                                          # a failed request is a measured outcome
        rec["err"] = f"{type(e).__name__}: {str(e)[:200]}"
    out_rows.append(rec)


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 4) if xs else None


def summarize(rows: list[dict], slo_ttft_s: float, slo_tpot_s: float) -> dict:
    ok = [r for r in rows if r["ok"]]
    span = (max(r["t_send"] + (r["e2e_s"] or 0) for r in rows) - min(r["t_send"] for r in rows)) if rows else 0
    tpot = [((r["e2e_s"] - r["ttft_s"]) / max(1, r["out_tokens"] - 1)) if r["ttft_s"] is not None and r["out_tokens"] > 1
            else None for r in ok]
    good = [r for r, tp in zip(ok, tpot) if r["ttft_s"] is not None and r["ttft_s"] <= slo_ttft_s
            and (tp is None or tp <= slo_tpot_s)]
    return {"n": len(rows), "served": len(ok), "served_frac": round(len(ok) / len(rows), 4) if rows else None,
            "refused": sum(1 for r in rows if r["status"] not in (200, None)), "span_s": round(span, 1),
            "out_tok_s": round(sum(r["out_tokens"] for r in ok) / span, 2) if span else None,
            "goodput_tok_s": round(sum(r["out_tokens"] for r in good) / span, 2) if span else None,
            "goodput_frac": round(len(good) / len(rows), 4) if rows else None,
            "ttft_p50_s": pct([r["ttft_s"] for r in ok], 0.5), "ttft_p99_s": pct([r["ttft_s"] for r in ok], 0.99),
            "tpot_p50_s": pct(tpot, 0.5), "tpot_p99_s": pct(tpot, 0.99),
            "slo": {"ttft_s": slo_ttft_s, "tpot_s": slo_tpot_s}}


async def run(a, sched, prompts):
    import aiohttp
    url = f"http://127.0.0.1:{a.port}/v1/completions"
    out = Path(a.out)
    epoch = time.time() + 5.0
    (out / "replay_t0.json").write_text(json.dumps({"schema": "magni.replay-t0/v1", "window": a.window_id,
                                                    "t0_epoch": epoch, "schedule_sha256": a.schedule_sha256}))
    rows: list[dict] = []
    span = sched[-1]["t"] if sched else 0.0
    deadline = epoch + span + float(os.environ.get("REPLAY_GRACE_S", "300"))     # window end + grace
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as s:
        tasks = []
        for r in sched:
            shared = (r.get("cls") or "").startswith("long") or "shared" in (a.trace or "")
            tasks.append(asyncio.create_task(one(s, url, a.model, r, prompts.make(r["input_len"], r["i"], shared), epoch, rows,
                                                 deadline)))
        await asyncio.gather(*tasks)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trace", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--minutes", type=float, default=None)
    ap.add_argument("--max-total-len", type=int, default=None)
    ap.add_argument("--shared-docs", type=int, default=8)
    ap.add_argument("--slo-ttft-ms", type=float, default=10000)
    ap.add_argument("--slo-tpot-ms", type=float, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window-id", default="w")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    sched = load_trace(a.trace, a.start_s, a.minutes, a.speedup)
    for i, r in enumerate(sched):
        r["i"] = i
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(sched, separators=(",", ":")).encode()
    a.schedule_sha256 = hashlib.sha256(raw).hexdigest()
    (out / "schedule.json").write_bytes(raw)
    over = sum(1 for r in sched if a.max_total_len and r["input_len"] + r["output_len"] > a.max_total_len)
    need = max((r["input_len"] for r in sched), default=1) + 10
    prompts = Prompts(a.tokenizer, a.corpus, need * 3, a.seed, a.shared_docs)
    info = {"trace": a.trace, "trace_sha256": hashlib.sha256(Path(a.trace).read_bytes()).hexdigest(), "n": len(sched),
            "span_s": sched[-1]["t"] if sched else 0, "speedup": a.speedup, "start_s": a.start_s,
            "over_max_total_len": over, "schedule_sha256": a.schedule_sha256, "corpus_tokens": len(prompts.ids)}
    if a.dry_run:
        p = prompts.make(min(need - 10, 512), 0, False)
        info["probe_tokens"] = len(prompts.tok.encode(p, add_special_tokens=False))
        print(json.dumps(info))
        return 0
    import resource  # open-file guard: a low limit turns requests into EMFILE errors that look like refusals
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    if soft < want:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    if resource.getrlimit(resource.RLIMIT_NOFILE)[0] < 65536:
        raise SystemExit("open-file limit below 65536: raise it (ulimit -n 65536) before replaying")
    rows = asyncio.run(run(a, sched, prompts))
    rows.sort(key=lambda r: r["i"])
    with open(out / "requests.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s = summarize(rows, a.slo_ttft_ms / 1000, a.slo_tpot_ms / 1000)
    (out / "summary.json").write_text(json.dumps({**info, **s}, indent=1))
    print(json.dumps({k: s[k] for k in ("n", "served_frac", "out_tok_s", "goodput_tok_s", "ttft_p50_s", "tpot_p50_s")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
