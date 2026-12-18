#!/usr/bin/env python3
"""Rebuild traces/week_conversational_k1.jsonl from the public Azure LLM inference trace 2023 (conversation).

  python3 scripts/make_trace.py [AzureLLMInferenceTrace_conv.csv] [out.jsonl]

Without a CSV argument it downloads the file from AzurePublicDataset (CC-BY-4.0). The output has one request per line,
{timestamp (Unix seconds), input_len, output_len, cls}, sorted by timestamp. Rows with zero input or output tokens are
dropped. The script checks the input and output sha256 against the files used in README section 3."""
import csv, hashlib, json, sys, urllib.request
from datetime import datetime, timezone

URL = ("https://raw.githubusercontent.com/Azure/AzurePublicDataset/"
       "790921015d50dd6aae7f7e47f39ba0e235ad6b08/data/AzureLLMInferenceTrace_conv.csv")
CSV_SHA = "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8"
OUT_SHA = "b52e2afd981736a15d38c4789475d4934f1b9e299caf15583888ac1fe5caa37a"


def ts(s):
    s = s.strip().replace("Z", "+00:00")
    if "." in s:  # the CSV has 7-digit fractions; fromisoformat takes at most 6
        a, b = s.split(".", 1)
        frac = "".join(ch for ch in b if ch.isdigit())
        s = f"{a}.{frac[:6]}{b[len(frac):]}"
    d = datetime.fromisoformat(s)
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else "traces/week_conversational_k1.jsonl"
    raw = open(src, "rb").read() if src else urllib.request.urlopen(URL).read()
    got = hashlib.sha256(raw).hexdigest()
    if got != CSV_SHA:
        print(f"warning: CSV sha256 {got} differs from {CSV_SHA}", file=sys.stderr)
    recs = []
    for r in csv.DictReader(raw.decode().splitlines()):
        i, o = int(float(r["ContextTokens"])), int(float(r["GeneratedTokens"]))
        if i >= 1 and o >= 1:
            recs.append({"timestamp": ts(r["TIMESTAMP"]), "input_len": i, "output_len": o, "cls": "conv"})
    recs.sort(key=lambda r: r["timestamp"])
    data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in recs).encode()
    open(out, "wb").write(data)
    got = hashlib.sha256(data).hexdigest()
    print(f"{out}: {len(recs)} requests, sha256 {got} ({'matches' if got == OUT_SHA else 'DIFFERS from'} section 3)")
    return 0 if got == OUT_SHA else 1


if __name__ == "__main__":
    sys.exit(main())
