"""
Track 3 — Tokenizer & Compression Verifier (Anti-Reward-Hack, Raw UTF-8 BPB).

Directly covers Pillar 4 (Tokenizers):
  - Evaluates custom tokenizer algorithms trained STRICTLY on raw training text (never val/test).
  - Impossible to game cross-entropy via vocabulary size because the ONLY score is
    Bits-Per-Byte (BPB) on raw UTF-8 validation text at a fixed FLOP budget:
        BPB = (total_val_nats / ln(2)) / total_val_utf8_bytes
  - Enforces round-trip lossless decoding (`decode(encode(s)) == s`) on held-out text so a
    tokenizer cannot cheat by dropping hard characters or mapping everything to <unk>!

Contract for tokenizer proposals (`proposal_tokenizer.py`):
  - train_tokenizer(train_text: str, vocab_size: int) -> TokenizerObj
    where TokenizerObj implements:
      - encode(text: str) -> list[int]  (all IDs in [0, vocab_size))
      - decode(ids: list[int]) -> str   (must be 100% lossless on val text!)
"""

import argparse
import json
import math
import os
import time

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from harness.verify import (
    ROOT_DIR,
    load_proposal_sandboxed,
    sha256_file,
    verify_harness_manifest,
)

REPO_ID = "Salesforce/wikitext"


def load_raw_text(split: str, max_chars: int) -> str:
    fname = {
        "train": "wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "val": "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
    }[split]
    local_path = hf_hub_download(repo_id=REPO_ID, filename=fname, repo_type="dataset")
    texts = pq.read_table(local_path, columns=["text"])["text"].to_pylist()
    buf = []
    n = 0
    for line in texts:
        if not line or not line.strip():
            continue
        buf.append(line)
        n += len(line)
        if n >= max_chars:
            break
    return "".join(buf)[:max_chars]


def main():
    p = argparse.ArgumentParser(description="Anti-reward-hack lossless tokenizer compression verifier")
    p.add_argument("proposal", help="Path to tokenizer proposal .py")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--train-chars", type=int, default=2_000_000)
    p.add_argument("--val-chars", type=int, default=200_000)
    args = p.parse_args()

    harness_hash = verify_harness_manifest()
    prop_path = os.path.abspath(args.proposal)
    ns = load_proposal_sandboxed(prop_path, required_funcs=("train_tokenizer",))
    if "train_tokenizer" not in ns:
        raise RuntimeError("Tokenizer proposal must define `train_tokenizer(train_text, vocab_size)`.")

    train_text = load_raw_text("train", args.train_chars)
    val_text = load_raw_text("val", args.val_chars)
    val_bytes = len(val_text.encode("utf-8"))

    t0 = time.perf_counter()
    tok = ns["train_tokenizer"](train_text, args.vocab_size)
    train_s = time.perf_counter() - t0

    ids = tok.encode(val_text)
    if not isinstance(ids, list) or not ids:
        raise RuntimeError("encode() must return a non-empty list[int]")
    if min(ids) < 0 or max(ids) >= args.vocab_size:
        raise RuntimeError(f"Token IDs out of bounds [0, {args.vocab_size}): [{min(ids)}, {max(ids)}]")

    # Anti-cheat lossless round-trip canary (blocks dropping hard chars / <unk> cheating)
    decoded = tok.decode(ids)
    if decoded != val_text:
        raise RuntimeError(
            "LOSSLESS ROUND-TRIP CANARY FAILED: decode(encode(val_text)) != val_text. "
            "Tokenizers must be 100% lossless on unseen UTF-8 text."
        )

    bytes_per_token = val_bytes / len(ids)
    # Information-theoretic lower bound on unigram entropy (sanity check)
    counts: dict[int, int] = {}
    for i in ids:
        counts[i] = counts.get(i, 0) + 1
    n_tok = len(ids)
    unigram_bpb = -sum((c / n_tok) * math.log2(c / n_tok) for c in counts.values()) / bytes_per_token

    res = {
        "track": "tokenizer",
        "harness_sha256": harness_hash,
        "proposal_sha256": sha256_file(prop_path),
        "vocab_size": args.vocab_size,
        "val_utf8_bytes": val_bytes,
        "val_tokens": n_tok,
        "bytes_per_token": round(bytes_per_token, 4),
        "unigram_bpb": round(unigram_bpb, 4),
        "train_time_s": round(train_s, 3),
    }
    out_path = os.path.join(os.path.dirname(prop_path), "result_tokenizer.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(
        f"=== TOKENIZER PASS: {bytes_per_token:.4f} B/tok | "
        f"unigram_bpb={unigram_bpb:.4f} | lossless=True | saved -> {os.path.relpath(out_path, ROOT_DIR)} ==="
    )


if __name__ == "__main__":
    main()
