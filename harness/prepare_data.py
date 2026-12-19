"""
Deterministic dataset builder for the Compute Multiplier Benchmark.
Downloads WikiText-103 (raw) and creates fixed uint16 GPT-2 BPE shards:
  - data/train.bin (40,000,000 tokens)
  - data/val.bin   (~247k tokens — public validation split)
  - data/test.bin  (~280k tokens — held-out test split for final verification)
Also writes data/DATA_MANIFEST.json with SHA-256 hashes and bytes-per-token ratio
for exact BPB (bits-per-byte) reporting.
"""

import hashlib
import json
import os
import time
import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import hf_hub_download

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

REPO_ID = "Salesforce/wikitext"
SPLITS = {
    "train": (
        [
            "wikitext-103-raw-v1/train-00000-of-00002.parquet",
            "wikitext-103-raw-v1/train-00001-of-00002.parquet",
        ],
        40_000_000,
    ),
    "val": (
        ["wikitext-103-raw-v1/validation-00000-of-00001.parquet"],
        None,
    ),
    "test": (
        ["wikitext-103-raw-v1/test-00000-of-00001.parquet"],
        None,
    ),
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_split(files: list[str], out_path: str, max_tokens: int | None) -> dict:
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    chunks = []
    total_tokens = 0
    total_bytes = 0

    for fname in files:
        local_path = hf_hub_download(repo_id=REPO_ID, filename=fname, repo_type="dataset")
        table = pq.read_table(local_path, columns=["text"])
        texts = table["text"].to_pylist()

        buf = []
        for line in texts:
            if not line or not line.strip():
                continue
            buf.append(line)
            if len(buf) >= 2000:
                joined = "".join(buf)
                toks = enc.encode_ordinary(joined)
                toks.append(eot)
                arr = np.array(toks, dtype=np.uint16)
                chunks.append(arr)
                total_tokens += len(arr)
                total_bytes += len(joined.encode("utf-8"))
                buf.clear()
                if max_tokens is not None and total_tokens >= max_tokens:
                    break
        if buf and (max_tokens is None or total_tokens < max_tokens):
            joined = "".join(buf)
            toks = enc.encode_ordinary(joined)
            toks.append(eot)
            arr = np.array(toks, dtype=np.uint16)
            chunks.append(arr)
            total_tokens += len(arr)
            total_bytes += len(joined.encode("utf-8"))

        if max_tokens is not None and total_tokens >= max_tokens:
            break

    all_tokens = np.concatenate(chunks)
    if max_tokens is not None and len(all_tokens) > max_tokens:
        ratio = max_tokens / len(all_tokens)
        all_tokens = all_tokens[:max_tokens]
        total_bytes = int(total_bytes * ratio)
        total_tokens = max_tokens

    all_tokens.tofile(out_path)
    return {
        "tokens": int(total_tokens),
        "utf8_bytes": int(total_bytes),
        "bytes_per_token": round(total_bytes / max(1, total_tokens), 6),
        "sha256": sha256_file(out_path),
    }


def main():
    t0 = time.time()
    manifest = {"dataset": REPO_ID, "tokenizer": "gpt2", "splits": {}}
    for split_name, (files, max_tok) in SPLITS.items():
        out_path = os.path.join(DATA_DIR, f"{split_name}.bin")
        info = tokenize_split(files, out_path, max_tok)
        manifest["splits"][split_name] = info
        print(
            f"Prepared {split_name}.bin: {info['tokens']:,} tokens | "
            f"{info['bytes_per_token']:.4f} B/tok | sha256={info['sha256'][:12]}"
        )

    manifest_path = os.path.join(DATA_DIR, "DATA_MANIFEST.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {manifest_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
