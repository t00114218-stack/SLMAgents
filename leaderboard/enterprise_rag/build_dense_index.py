#!/usr/bin/env python3
"""
Build a full-corpus dense index (generic semantic retrieval) for EnterpriseRAG-Bench.

Each document is split into up to --chunks windows of --max-len tokens (title prepended to each window),
embedded with a BGE-style bi-encoder (CLS pooling, L2 normalised), and stored as float16 in a numpy
memmap with a parallel doc-id list. Resumable: progress is checkpointed after every block.

Usage:
  python build_dense_index.py --model ../../models/bge-small-en-v1.5 --max-len 256 --chunks 2
"""
import os
import sys
import json
import time
import sqlite3
import argparse

import numpy as np

_curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _curr_dir)
from generic_rag import normalize_doc_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(_curr_dir, "data", "enterprise_corpus.db"))
    ap.add_argument("--model", default=os.path.join(_curr_dir, "..", "..", "models", "bge-small-en-v1.5"))
    ap.add_argument("--out", default=os.path.join(_curr_dir, "data", "dense_index"))
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--chunks", type=int, default=2, help="Max windows per document")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--block", type=int, default=4096, help="Docs per checkpoint block")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModel
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16 if dev != "cpu" else torch.float32).to(dev).eval()
    dim = model.config.hidden_size

    os.makedirs(args.out, exist_ok=True)
    meta_path = os.path.join(args.out, "meta.json")
    ids_path = os.path.join(args.out, "chunk_doc_ids.txt")
    vec_path = os.path.join(args.out, "vectors.f16")

    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    total_docs = conn.execute("SELECT COUNT(*) FROM docs_meta").fetchone()[0]
    if args.limit:
        total_docs = min(total_docs, args.limit)

    done_docs, n_chunks = 0, 0
    if os.path.exists(meta_path):
        m = json.load(open(meta_path))
        assert m["model"] == os.path.basename(os.path.normpath(args.model)) and m["max_len"] == args.max_len
        done_docs, n_chunks = m["done_docs"], m["n_chunks"]
        print(f"Resuming at doc {done_docs} ({n_chunks} chunks)")
    # Make ids file consistent with the checkpoint
    if os.path.exists(ids_path):
        with open(ids_path) as f:
            lines = f.read().splitlines()[:n_chunks]
        with open(ids_path, "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
    if os.path.exists(vec_path):
        with open(vec_path, "r+b") as f:
            f.truncate(n_chunks * dim * 2)

    body_len = args.max_len - 2

    def windows(title, text):
        t_ids = tok(title, add_special_tokens=False)["input_ids"][:48]
        x_ids = tok(normalize_doc_text(text), add_special_tokens=False, truncation=True,
                    max_length=args.chunks * (body_len - len(t_ids)) + 8)["input_ids"]
        step = body_len - len(t_ids) - 1
        out = []
        for c in range(args.chunks):
            seg = x_ids[c * step:(c + 1) * step]
            if not seg and c > 0:
                break
            # skip short trailing windows (< 25% of a window) to save compute
            if c > 0 and len(seg) < step // 4:
                break
            out.append(t_ids + seg)
        return out

    t0 = time.time()
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    cur = conn.execute("SELECT rowid, doc_id, title, text FROM docs_meta ORDER BY rowid LIMIT -1 OFFSET ?", (done_docs,))
    while done_docs < total_docs:
        rows = cur.fetchmany(min(args.block, total_docs - done_docs))
        if not rows:
            break
        seqs, owners = [], []
        for _, did, title, text in rows:
            for w in windows(title or "", text or ""):
                seqs.append([cls_id] + w[:body_len] + [sep_id])
                owners.append(did)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        vecs = np.zeros((len(seqs), dim), dtype=np.float16)
        with torch.inference_mode():
            for b in range(0, len(order), args.batch):
                idx = order[b:b + args.batch]
                L = max(len(seqs[i]) for i in idx)
                ids = np.full((len(idx), L), pad_id, dtype=np.int64)
                mask = np.zeros((len(idx), L), dtype=np.int64)
                for r, i in enumerate(idx):
                    ids[r, :len(seqs[i])] = seqs[i]
                    mask[r, :len(seqs[i])] = 1
                out = model(input_ids=torch.from_numpy(ids).to(dev), attention_mask=torch.from_numpy(mask).to(dev))
                e = out.last_hidden_state[:, 0].float()
                e = torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16)
                vecs[idx] = e
        with open(vec_path, "ab") as f:
            f.write(vecs.tobytes())
        with open(ids_path, "a") as f:
            f.write("\n".join(owners) + "\n")
        done_docs += len(rows)
        n_chunks += len(seqs)
        json.dump({"model": os.path.basename(os.path.normpath(args.model)), "max_len": args.max_len, "chunks": args.chunks,
                   "dim": dim, "done_docs": done_docs, "n_chunks": n_chunks, "total_docs": total_docs}, open(meta_path, "w"))
        el = time.time() - t0
        print(f"{done_docs}/{total_docs} docs, {n_chunks} chunks, {el:.0f}s", flush=True)


if __name__ == "__main__":
    main()
