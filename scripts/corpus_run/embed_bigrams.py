#!/usr/bin/env python3
"""Precompute zone_align's merged-segment ("bigram") embeddings for a whole store.

zone_align --merge-beads embeds two adjacent segments read as one text. In a corpus
run every zone shard re-encoded the bigrams of the texts it touched: ~150k
encodings per shard, ~77M over 512 shards, ~16 min of GPU per shard. A text's
bigrams do not depend on the shard, so they are encoded here once (~3.8M) and
zone_align --merge-store reads them.

For each <store>/line_NNNNNN_segments.csv this writes line_NNNNNN_bigrams.npy:
float32 (n_rows, dim), unit norm, row i = the bigram that starts at segment row i
(text exactly as zone_align builds it); rows without a following segment are 0.

Usage: embed_bigrams.py STORE --model M [--device cuda] [--batch 128] [--chunk 40000]
Resumable: texts whose .npy exists are skipped; each file is written atomically.
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

csv.field_size_limit(10 ** 8)


def bigram_texts(path):
    """(n_rows, [(row_index, text)]) for one store text, as zone_align builds them."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    pos = {int(r["segment_id"].rsplit("_", 1)[1]): i for i, r in enumerate(rows)}
    out = []
    for p, i in pos.items():
        if p + 1 in pos:
            out.append((i, rows[i]["Segmented_Text_EWTS"].rstrip() + " "
                        + rows[pos[p + 1]]["Segmented_Text_EWTS"].lstrip()))
    return len(rows), out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("store")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=40000, help="bigrams per encode call")
    args = ap.parse_args()

    files = [f for f in sorted(glob.glob(os.path.join(args.store, "line_*_segments.csv")))
             if not os.path.exists(f.replace("_segments.csv", "_bigrams.npy"))]
    print(f"embed_bigrams: {len(files)} texts to do", file=sys.stderr, flush=True)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=args.device)
    dim = model.get_sentence_embedding_dimension()

    t0, done, n_enc = time.time(), 0, 0
    pending = []          # (path, n_rows, [(row_index, text)])

    def flush():
        nonlocal done, n_enc
        texts = [t for _, _, items in pending for _, t in items]
        V = (model.encode(texts, batch_size=args.batch, convert_to_numpy=True,
                          normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
             if texts else np.zeros((0, dim), np.float32))
        k = 0
        for path, n, items in pending:
            B = np.zeros((n, dim), np.float32)
            for i, _ in items:
                B[i] = V[k]
                k += 1
            out = path.replace("_segments.csv", "_bigrams.npy")
            with open(out + ".part", "wb") as f:
                np.save(f, B)
            os.replace(out + ".part", out)
        done += len(pending)
        n_enc += len(texts)
        pending.clear()
        rate = n_enc / max(time.time() - t0, 1e-9)
        print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(files)} texts, {n_enc:,} bigrams "
              f"({rate:.0f}/s)", file=sys.stderr, flush=True)

    size = 0
    for f in files:
        n, items = bigram_texts(f)
        pending.append((f, n, items))
        size += len(items)
        if size >= args.chunk:
            flush()
            size = 0
    if pending:
        flush()
    print(f"embed_bigrams: done, {n_enc:,} bigrams in {time.time() - t0:.0f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
