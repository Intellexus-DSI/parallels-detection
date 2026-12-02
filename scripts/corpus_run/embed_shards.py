"""Resumable, shareable per-line embedding (same files as the embedding stage's per_line mode).

  split:  embed_shards.py split   All_Segments.csv OUT_DIR    -> OUT_DIR/pending/line_NNNNNN_segments.csv
  work:   embed_shards.py work    OUT_DIR --device cpu|cuda [--threads N] [--batch 64]
  meta:   embed_shards.py meta    OUT_DIR                     -> embeddings_metadata.json

`work` takes lines in ascending line order, claims each with an O_EXCL lock, encodes
Segmented_Text_EWTS with the pipeline's model (unit-norm, max_seq 512) and writes
line_NNNNNN_embeddings.npy + line_NNNNNN_segments.csv atomically. Several workers (CPU and GPU,
one per GPU) may run at once; a killed worker leaves a stale lock that `work --steal-after SEC`
reclaims. The files are the embedding stage's per_line store (segment_id = line_(Sentence_Order+1)),
so detection reads them unchanged. Built for the 2026-11-02 query-vs-corpus run; in the repo since
2026-11-30 for corpus runs (scripts/corpus_run/run_corpus.sh).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time

MODEL = "Intellexus/Tib-Bi-Dharma-Tibetan-EWTS-v2"
csv.field_size_limit(10 ** 9)


def split(args):
    pend = os.path.join(args.out, "pending")
    os.makedirs(pend, exist_ok=True)
    with open(args.segments, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        fields = list(r.fieldnames) + ["segment_id"]
        cur, fo, w, n_lines, n_rows = None, None, None, 0, 0
        for row in r:
            ln = int(row["Source_Line_Number"])
            if ln != cur:
                if fo:
                    fo.close()
                cur = ln
                fo = open(os.path.join(pend, f"line_{ln:06d}_segments.csv"), "w", newline="", encoding="utf-8")
                w = csv.DictWriter(fo, fieldnames=fields)
                w.writeheader()
                n_lines += 1
            row["segment_id"] = f"{ln}_{int(row['Sentence_Order']) + 1}"
            w.writerow(row)
            n_rows += 1
        if fo:
            fo.close()
    print(f"split: {n_rows:,} segments into {n_lines:,} line files -> {pend}")


def work(args):
    sys.modules["triton"] = None          # torch_env triton 3.6 breaks HF model loads
    import numpy as np
    import torch
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = 512
    pend = os.path.join(args.out, "pending")
    done_n = done_seg = 0
    t0 = time.time()
    while True:
        todo = sorted(glob.glob(os.path.join(pend, "line_*_segments.csv")))
        claimed = None
        for p in todo:
            base = os.path.basename(p)[: -len("_segments.csv")]
            if os.path.exists(os.path.join(args.out, base + "_embeddings.npy")):
                continue
            lock = os.path.join(pend, base + ".lock")
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {args.device}".encode())
                os.close(fd)
                claimed = (p, base, lock)
                break
            except FileExistsError:
                if args.steal_after and time.time() - os.path.getmtime(lock) > args.steal_after:
                    os.remove(lock)
                continue
        if claimed is None:
            break
        p, base, lock = claimed
        # another worker may have finished this line between our listing and our lock
        if not os.path.exists(p) or os.path.exists(os.path.join(args.out, base + "_embeddings.npy")):
            os.remove(lock)
            continue
        with open(p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        texts = [r["Segmented_Text_EWTS"] for r in rows]
        E = model.encode(texts, batch_size=args.batch, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        tmp = os.path.join(args.out, base + "_embeddings.tmp.npy")
        np.save(tmp, E)
        os.replace(p, os.path.join(args.out, base + "_segments.csv"))
        os.replace(tmp, os.path.join(args.out, base + "_embeddings.npy"))
        os.remove(lock)
        done_n += 1
        done_seg += len(rows)
        if done_n % 20 == 0 or len(rows) > 20000:
            rate = done_seg / max(time.time() - t0, 1e-9)
            print(f"[{time.strftime('%H:%M:%S')}] {args.device}: {done_n} lines, {done_seg:,} segments, "
                  f"{rate:.0f} seg/s (last {base}, {len(rows):,})", flush=True)
    print(f"work {args.device}: finished, {done_n} lines, {done_seg:,} segments", flush=True)


def meta(args):
    import numpy as np
    files, total, dim = [], 0, None
    for p in sorted(glob.glob(os.path.join(args.out, "line_*_embeddings.npy"))):
        E = np.load(p, mmap_mode="r")
        dim = E.shape[1]
        ln = int(os.path.basename(p)[5:11])
        files.append({"source_line_number": ln, "embeddings_file": os.path.basename(p),
                      "segments_file": os.path.basename(p).replace("_embeddings.npy", "_segments.csv"),
                      "num_segments": int(E.shape[0]), "embedding_shape": list(E.shape)})
        total += E.shape[0]
    pending = glob.glob(os.path.join(args.out, "pending", "line_*_segments.csv"))
    md = {"model_name": args.model, "num_segments": total, "embedding_dimension": dim, "normalized": True,
          "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "output_mode": "per_line",
          "num_line_files": len(files), "files": files, "builder": "embed_shards.py",
          "pending_lines": len(pending)}
    json.dump(md, open(os.path.join(args.out, "embeddings_metadata.json"), "w"), indent=1)
    print(f"meta: {len(files)} lines, {total:,} segments, {len(pending)} pending")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split"); p.add_argument("segments"); p.add_argument("out")
    p = sub.add_parser("work"); p.add_argument("out"); p.add_argument("--model", default=MODEL)
    p.add_argument("--device", default="cpu"); p.add_argument("--threads", type=int, default=24)
    p.add_argument("--batch", type=int, default=64); p.add_argument("--steal-after", type=float, default=0)
    p = sub.add_parser("meta"); p.add_argument("out"); p.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    {"split": split, "work": work, "meta": meta}[args.cmd](args)


if __name__ == "__main__":
    main()
