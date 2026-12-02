#!/usr/bin/env python3
"""Corpus-scale zone/row chain: rank -> anchored zones -> in-order alignment -> row refinement.

The post-stage scripts hold their whole input in memory, which a corpus pairs
CSV (tens of millions of rows) does not fit. Every step works within one TEXT
PAIR, so the corpus is cut into shards of whole text pairs (by hash, so each
shard is a random draw and comboB/comboBT percentiles stay comparable across
shards) and each shard runs the single-pair scripts unchanged.

  partition  one pass over the pairs CSV -> <workdir>/shards/NNN/pairs.csv
             (text pairs with < --min-pair-rows matches are left out: their
             ranks are noise and they rarely form zones)
  cpu        per shard, --workers at a time, one thread each:
             fast_pair_rank.py -> anchored_zones.py -> zone_align.py
  align      (after `cpu --skip-align`) zone_align.py per shard, --gpu-jobs at a
             time: its merged beads load the encoder, one model per process
  refine     per shard, --gpu-jobs at a time on the GPU: row_refine.py, then
             row_recut.py (boundary re-cut between consecutive rows; --no-recut
             to skip; with --offsets and --corpus the re-cut char spans are kept
             and merge reports them as the row's start/end)
  merge      corpus outputs WITHOUT text (ids, scores, segment char offsets
             when --offsets is given):
               ranked_scores.csv  every ranked pair with its rank features
               zones.csv          zones; --offsets adds char spans per side
               rows.csv           semantic aligned rows; units_a/units_b keep
                                  each line's state, cosine and link, plus its
                                  char span inside its segment, no text;
                                  start_*/end_* = re-cut span when row_recut
                                  ran with offsets, else the row's segments
               rows_near_quote.csv  rows zone_align labelled in `gate`
               rows_surface.csv   rows the surface rule covers (--exclude-index)

Steps resume: a shard step whose output exists is skipped. Usage:
  corpus_zone_driver.py partition PAIRS.csv [MORE.csv ...] --workdir W [--shards 128] [--jobs 8]
  corpus_zone_driver.py fit PAIRS.csv [MORE.csv ...] -o template_df.pkl
  corpus_zone_driver.py cpu    --workdir W --embeddings STORE --corpus-stats P [--workers 22]
  corpus_zone_driver.py refine --workdir W --embeddings STORE --corpus-stats P [--gpu-jobs 3]
  corpus_zone_driver.py enrich --workdir W --config RUN_CONFIG.yaml --template-index template_df.pkl
  corpus_zone_driver.py merge  --workdir W -o OUTDIR [--offsets segment_char_offsets.csv]
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

csv.field_size_limit(10 ** 8)
HERE = Path(__file__).resolve().parent
POST = HERE.parent / "post"          # the post-chain scripts each shard runs
REPO = HERE.parents[1]
KEEP = ["segment_a_id", "segment_b_id", "similarity", "admitted_by", "file_id_a",
        "file_id_b", "parallel_a", "parallel_b", "chain_id"]
TEXT = {"text_tibetan_a", "text_tibetan_b", "parallel_a", "parallel_b", "core_a", "core_b",
        "core_tibetan_a", "core_tibetan_b", "trimmed_a", "trimmed_b", "region_a_ewts",
        "region_b_ewts", "completion_a", "completion_b", "recut_a", "recut_b"}


def shard_of(fa, fb, n):
    return int(hashlib.blake2b(f"{fa}\x00{fb}".encode(), digest_size=4).hexdigest(), 16) % n


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] corpus_zone_driver: {msg}", flush=True)


_EXCL = None     # (SeqIndex, segment_uid -> (start, end), coverage) when partition --exclude-index


def _excluded(row, ia, ib, isa, isb):
    """Row covered by a sequence-matching match (see seq_exclude.py; --coverage =
    min share of each side inside surface matches, 0 = any overlap)."""
    index, seg, coverage = _EXCL
    a, b = seg.get(row[isa]), seg.get(row[isb])
    if a is None or b is None:
        return False                    # no char offsets: cannot tell, keep
    return index.covered(row[ia], row[ib], a[0], a[1], b[0], b[1], coverage)


def _partition_files(job):
    """One worker: route every row of its input files to its text pair's shard
    (rows already found by sequence matching are dropped with --exclude-index)."""
    files, wd, n_shards, wid = job
    outs, writers, n, dropped = {}, {}, 0, 0
    for src in files:
        with open(src, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            idx = [header.index(c) if c in header else None for c in KEEP]
            ia, ib = header.index("file_id_a"), header.index("file_id_b")
            isa, isb = header.index("segment_a_id"), header.index("segment_b_id")
            for row in reader:
                if _EXCL is not None and _excluded(row, ia, ib, isa, isb):
                    dropped += 1
                    continue
                k = shard_of(row[ia], row[ib], n_shards)
                if k not in writers:
                    d = wd / f"{k:03d}"
                    d.mkdir(parents=True, exist_ok=True)
                    fo = open(d / f"part_{wid:02d}.csv.part", "w", newline="", encoding="utf-8")
                    outs[k] = fo
                    writers[k] = csv.writer(fo)
                    writers[k].writerow(KEEP)
                writers[k].writerow([row[i] if i is not None else "" for i in idx])
                n += 1
    for k, fo in outs.items():
        fo.close()
        p = wd / f"{k:03d}" / f"part_{wid:02d}.csv.part"
        p.replace(p.with_suffix(""))
    return n, dropped


def load_exclusion(index_path, offsets_path, coverage=0.0):
    sys.path.insert(0, str(POST))
    from seq_exclude import SeqIndex, load_offsets
    return SeqIndex.load(index_path), load_offsets(offsets_path), coverage


def partition(args):
    """One parallel pass over the input CSV(s) (e.g. detection's chunks):
    shards/NNN/part_WW.csv per worker. Small text pairs are dropped later, per
    shard (a text pair never spans shards, so its count there is exact)."""
    global _EXCL
    from concurrent.futures import ProcessPoolExecutor
    wd = Path(args.workdir) / "shards"
    wd.mkdir(parents=True, exist_ok=True)
    files = list(args.pairs)
    if args.exclude_index:
        if not args.offsets:
            sys.exit("partition: --exclude-index needs --offsets (segment_char_offsets.csv)")
        _EXCL = load_exclusion(args.exclude_index, args.offsets, args.coverage)   # inherited by the forked workers
        log(f"excluding rows covered by {args.exclude_index} (coverage >= {args.coverage})")
    jobs = [(files[w::args.jobs], wd, args.shards, w) for w in range(args.jobs)]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        res = list(ex.map(_partition_files, jobs))
    n, dropped = sum(r[0] for r in res), sum(r[1] for r in res)
    with open(Path(args.workdir) / "partition.json", "w") as f:
        json.dump({"pairs": n, "excluded_by_sequence_matching": dropped,
                   "exclude_index": args.exclude_index, "coverage": args.coverage, "inputs": len(files),
                   "shards": args.shards, "min_pair_rows": args.min_pair_rows}, f, indent=1)
    log(f"partition done: {n:,} pairs ({dropped:,} excluded) from {len(files)} files -> {args.shards} shards")


def prepare(d, min_rows):
    """Merge a shard's partition parts into pairs.csv, without text pairs that
    have fewer than min_rows matches. Returns the number of rows kept."""
    parts = sorted(d.glob("part_*.csv"))
    counts = Counter()
    for p in parts:
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            h = next(reader)
            ia, ib = h.index("file_id_a"), h.index("file_id_b")
            for row in reader:
                counts[(row[ia], row[ib])] += 1
    n = 0
    with open(d / "pairs.csv.part", "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(KEEP)
        for p in parts:
            with open(p, newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader)
                for row in reader:
                    if counts[(row[ia], row[ib])] >= min_rows:
                        w.writerow(row)
                        n += 1
    (d / "pairs.csv.part").replace(d / "pairs.csv")
    with open(d / "prepare.json", "w") as f:
        json.dump({"pairs": sum(counts.values()), "text_pairs": len(counts),
                   "kept_pairs": n, "kept_text_pairs":
                   sum(1 for v in counts.values() if v >= min_rows)}, f)
    for p in parts:
        p.unlink()
    return n


def shards(workdir, need=None):
    """Shard dirs (optionally only those holding file `need`)."""
    root = Path(workdir) / "shards"
    if not root.exists():
        return []
    out = []
    for p in sorted(root.iterdir()):
        if not p.is_dir():
            continue
        if need is None or (p / need).exists():
            out.append(p)
    return out


def has_rows(path):
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as fh:
        fh.readline()
        return bool(fh.readline())


def run(cmd, logfile, env):
    with open(logfile, "a") as lf:
        lf.write("$ " + " ".join(map(str, cmd)) + "\n")
        lf.flush()
        return subprocess.call([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT, env=env)


def single_thread_env():
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMBA_NUM_THREADS", "FPR_THREADS"):
        env[k] = "1"
    return env


def align_step(d, args):
    return (d / "aligned.csv", [args.python, POST / "zone_align.py", d / "zones" / "zones.csv",
                                "--embeddings", args.embeddings, "-o", d / "aligned.csv.part"]
            + args.align_args)


def align(args):
    """zone_align per shard, --gpu-jobs at a time: its merged beads encode
    segment bigrams with the encoder, one model per process, so it runs in the
    small GPU pool instead of the wide CPU pool (`cpu --skip-align` first)."""
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")

    def one(d):
        out, cmd = align_step(d, args)
        if out.exists():
            return d.name, "ok"
        if run(cmd, d / "steps.log", env) != 0:
            return d.name, "failed"
        Path(str(out) + ".part").replace(out)
        return d.name, "ok"

    todo = [d for d in shards(args.workdir, need="zones/zones.csv")]
    t0, failed = time.time(), []
    # with --merge-store in --align-args zone_align encodes nothing: --cpu-jobs at a time
    with ThreadPoolExecutor(max_workers=args.cpu_jobs or args.gpu_jobs) as ex:
        for k, (name, status) in enumerate(ex.map(one, todo), 1):
            if status != "ok":
                failed.append(name)
            if k % 8 == 0 or k == len(todo):
                log(f"align {k}/{len(todo)} shards ({time.time() - t0:.0f}s)")
    if failed:
        sys.exit(f"align: shards failed: {failed[:5]}")


def cpu(args):
    env = single_thread_env()
    py = args.python

    def one(d):
        lf = d / "steps.log"
        if not (d / "pairs.csv").exists() and not (d / "ranked.csv").exists():
            prepare(d, args.min_pair_rows)
        if not (d / "ranked.csv").exists() and not has_rows(d / "pairs.csv"):
            return d.name, "empty"
        # each step writes to <out>.part, renamed when the step succeeds: a killed
        # step never leaves a truncated output that the resume takes as done
        steps = [
            (d / "ranked.csv", [py, POST / "fast_pair_rank.py", d / "pairs.csv", "-o", d / "ranked.csv.part",
                                "--embeddings", args.embeddings, "--corpus-stats", args.corpus_stats,
                                "--workers", "1", "--zone-filter", args.zone_filter] + args.rank_args
             + (["--stock", args.stock] if args.stock else [])),
            (d / "zones" / "zones.csv", [py, POST / "anchored_zones.py", d / "ranked.csv", "-o", d / "zones.part"]
             + args.zones_args),
        ]
        if not args.skip_align:
            steps.append(align_step(d, args))
        for out, cmd in steps:
            if out.exists():
                continue
            if out.name == "zones.csv":
                shutil.rmtree(d / "zones.part", ignore_errors=True)
            if run(cmd, lf, env):
                return d.name, f"failed: {Path(cmd[1]).name} (see {lf})"
            if out.name == "zones.csv":
                shutil.rmtree(d / "zones", ignore_errors=True)
                (d / "zones.part").rename(d / "zones")
            else:
                Path(str(out) + ".part").replace(out)
        # text-bearing intermediates no later step reads
        (d / "pairs.csv").unlink(missing_ok=True)
        (d / "zones" / "zone_pairs.csv").unlink(missing_ok=True)
        return d.name, "ok"

    todo = shards(args.workdir)
    t0, failed = time.time(), []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for k, (name, status) in enumerate(ex.map(one, todo), 1):
            if status not in ("ok", "empty"):
                failed.append((name, status))
            if k % 16 == 0 or k == len(todo):
                log(f"cpu {k}/{len(todo)} shards ({time.time() - t0:.0f}s)")
    if failed:
        sys.exit(f"cpu: {len(failed)} shards failed, e.g. {failed[:3]}")


def refine(args):
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    import queue
    # re-cut slots: --recut-gpus "2:6,3:5" = 6 re-cuts on GPU 2 and 5 on GPU 3 at once;
    # without it, --gpu-jobs on the GPU the environment points at
    gpu_slots = queue.Queue()
    if args.recut_gpus:
        for spec in args.recut_gpus.split(","):
            g, n = spec.split(":")
            for _ in range(int(n)):
                gpu_slots.put(g.strip())
    else:
        for _ in range(args.gpu_jobs):
            gpu_slots.put(None)
    n_gpu_slots = gpu_slots.qsize()
    import threading
    refine_slots = threading.Semaphore(max(1, args.cpu_jobs or args.gpu_jobs))
    gpu_list = [spec.split(":")[0].strip() for spec in args.recut_gpus.split(",")] if args.recut_gpus else []

    def one(d):
        out = d / "refined.csv"
        if out.exists():
            return d.name, "ok"
        raw = d / "refined_raw.csv" if args.recut else out
        if not raw.exists():
            cmd = [args.python, POST / "row_refine.py", d / "aligned.csv", "--embeddings",
                   args.embeddings, "-o", str(raw) + ".part", "--idf-pkl", args.corpus_stats] + args.refine_args
            renv = dict(env)
            if gpu_list:                    # row_refine also encodes: spread it over the GPUs
                renv["CUDA_VISIBLE_DEVICES"] = gpu_list[int(d.name) % len(gpu_list)]
            with refine_slots:              # each loads the encoder: --cpu-jobs at a time
                rc = run(cmd, d / "steps.log", renv)
            if rc != 0:
                return d.name, "failed"
            Path(str(raw) + ".part").replace(raw)
        if args.recut:
            if not has_rows(raw):           # nothing to re-cut
                raw.replace(out)
                return d.name, "ok"
            cmd = [args.python, POST / "row_recut.py", raw, "-o", str(out) + ".part", "--model", args.model]
            if args.offsets and args.corpus:
                cmd += ["--offsets", args.offsets, "--corpus", args.corpus]
            g = gpu_slots.get()             # the re-cut encodes on a GPU: one slot each
            try:
                genv = dict(env)
                if g is not None:
                    genv["CUDA_VISIBLE_DEVICES"] = g
                rc = run(cmd + args.recut_args, d / "steps.log", genv)
            finally:
                gpu_slots.put(g)
            if rc != 0:
                return d.name, "failed"
            Path(str(out) + ".part").replace(out)
            raw.unlink()
        return d.name, "ok"

    todo = shards(args.workdir, need="aligned.csv")
    t0, failed = time.time(), []
    # row_refine is CPU only: --cpu-jobs shards at a time, the GPU re-cut capped at --gpu-jobs
    with ThreadPoolExecutor(max_workers=max(args.cpu_jobs, n_gpu_slots)) as ex:
        for k, (name, status) in enumerate(ex.map(one, todo), 1):
            if status != "ok":
                failed.append(name)
            if k % 8 == 0 or k == len(todo):
                log(f"refine {k}/{len(todo)} shards ({time.time() - t0:.0f}s)")
    if failed:
        sys.exit(f"refine: shards failed: {failed[:5]}")


def _fit_keys(src):
    """Distinct (file_id, segment text) keys on both sides of one pairs file."""
    keys = set()
    with open(src, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        h = next(reader)
        cols = [(h.index("file_id_a"), h.index("parallel_a")),
                (h.index("file_id_b"), h.index("parallel_b"))]
        for row in reader:
            for fi, ti in cols:
                keys.add((row[fi], row[ti]))
    return keys


def fit(args):
    """Template enricher's corpus statistic (4-gram document frequency over the
    distinct segment texts of ALL input pairs), streamed - the aligned rows are
    enriched later with this, so their template flags match a full-input run."""
    import pickle
    from collections import defaultdict
    from multiprocessing import Pool
    sys.path.insert(0, str(REPO / "enriching"))
    from src.enrichers.mapping_type import _ngrams, _tokenize_wylie
    # the statistic depends only on the SET of distinct (file, segment text) keys:
    # collect it per input file in parallel (one csv pass runs at ~18 MB/s, ~4 h for
    # the ~250 GB of a corpus run), then count 4-grams once over the union
    seen = set()
    with Pool(max(1, min(args.jobs, len(args.pairs)))) as pool:
        for keys in pool.imap_unordered(_fit_keys, args.pairs):
            seen |= keys
    gram_files, fid_codes = defaultdict(set), {}
    for fid, text in seen:
        code = fid_codes.setdefault(fid, len(fid_codes))
        for g in set(_ngrams(_tokenize_wylie(text.strip()))):
            gram_files[g].add(code)
    counts = {g: len(v) for g, v in gram_files.items() if len(v) > 1}
    tmp = Path(args.output + ".part")
    with open(tmp, "wb") as f:
        pickle.dump(counts, f)
    tmp.replace(args.output)
    log(f"fit: {len(seen):,} distinct segment texts in {len(fid_codes):,} texts, "
        f"{len(counts):,} cross-text 4-grams -> {args.output}")


def enrich(args):
    """Enrichers (run config's list; template with --template-index) on each
    shard's refined rows -> refined_enriched.csv."""
    import yaml
    enrichers = [dict(e) for e in yaml.safe_load(open(args.config))["enriching"]["enrichers"]]
    for e in enrichers:
        if e["name"] == "template":
            e.setdefault("params", {})["index_path"] = str(args.template_index)
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"

    def one(d):
        out = d / "refined_enriched.csv"
        if out.exists() or not has_rows(d / "refined.csv"):
            return d.name, "ok"
        cfg = d / "enrich.yaml"
        with open(cfg, "w") as f:
            yaml.dump({"input": {"path": str(d / "refined.csv"), "format": "csv"},
                       "output": {"path": str(out), "format": "csv", "max_lines_per_file": 0,
                                  "encoding": "utf-8"},
                       "enrichers": enrichers}, f, allow_unicode=True)
        rc = subprocess.call([args.python, "-m", "src.cli", "--config", str(cfg)],
                             cwd=REPO / "enriching", env=env,
                             stdout=open(d / "steps.log", "a"), stderr=subprocess.STDOUT)
        return d.name, "ok" if rc == 0 else "failed"

    todo = shards(args.workdir, need="refined.csv")
    t0, failed = time.time(), []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for k, (name, status) in enumerate(ex.map(one, todo), 1):
            if status != "ok":
                failed.append(name)
            if k % 32 == 0 or k == len(todo):
                log(f"enrich {k}/{len(todo)} shards ({time.time() - t0:.0f}s)")
    if failed:
        sys.exit(f"enrich: shards failed: {failed[:5]}")


def load_offsets(path):
    """(File_ID, position) -> (start, end) from add_char_offsets' segment lookup."""
    off = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["start"] != "":
                off[(r["file"], int(r["segment_uid"].rsplit("_", 1)[1]))] = (int(r["start"]), int(r["end"]))
    return off


def textless_units(units_json, relabel):
    """[state, origin, cos, link_id, link_offset, link_cos, start, end]; start/end
    are char positions inside the unit's own segment text (EWTS). link_id is
    renumbered by `relabel` (per zone), so ids do not depend on sharding."""
    out, pos = [], {-1: 0, 0: 0, 1: 0}
    for u in json.loads(units_json):
        text, state, origin, cos, lid, off = u[:6]
        lc = u[6] if len(u) > 6 else ""
        lid = relabel(lid) if lid != "" else ""
        s = pos[int(origin)]
        pos[int(origin)] = s + len(text)
        out.append([state, origin, cos, lid, off, lc, s, s + len(text)])
    return json.dumps(out)


_CONCAT = {}


def _int(x):
    """Integer from a CSV cell; the enriching step writes some integer columns as
    floats ("417967.0", "2.0") because pandas reads them next to empty cells."""
    return int(float(x))


def _concat_one(i):
    """One shard file of merge's concat -> a part file per output (no header).
    Runs in a forked worker: the row functions and their lookups come from _CONCAT."""
    c = _CONCAT
    p, n, drop = c["files"][i], Counter(), 0
    fos = {k: open(c["tmp"] / f"{k}.{i:05d}", "w", newline="", encoding="utf-8") for k in c["names"]}
    ws = {k: csv.DictWriter(fo, fieldnames=c["cols"], extrasaction="ignore") for k, fo in fos.items()}
    if has_rows(p):                             # header-only file of an empty shard: nothing
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rec = {k: r.get(k, "") for k in c["cols"] if k in r}
                if c["extra"]:
                    more = c["extra"](r)
                    if more is None:            # excluded
                        drop += 1
                        continue
                    rec.update(more)
                dest = c["route"](r, rec) if c["route"] else c["name"]
                ws[dest].writerow(rec)
                n[dest] += 1
    for fo in fos.values():
        fo.close()
    return n, drop


def merge(args):
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    off = load_offsets(args.offsets) if args.offsets else None
    sh = shards(args.workdir)

    excl = None
    if args.exclude_index:
        sys.path.insert(0, str(POST))
        from seq_exclude import SeqIndex
        excl = SeqIndex.load(args.exclude_index)
    dropped = Counter()

    def concat(name, src, extra=None, route=None):
        """Concatenate the shards' src files into outdir/name. Columns: the union
        of all shard headers (shards written by different code versions or
        options differ), text columns left out. A shard file is skipped only when
        it holds no data rows. extra = (new columns, fn(row) -> dict or None =
        excluded); route = (other output names, fn(row) -> output name)."""
        cands = src if isinstance(src, tuple) else (src,)
        files = [next(d / c for c in cands if (d / c).exists()) for d in sh
                 if any((d / c).exists() for c in cands)]
        base = []
        for p in files:
            with open(p, newline="", encoding="utf-8") as f:
                for c in next(csv.reader(f), []):
                    if c not in base:
                        base.append(c)
        cols = [c for c in base if c not in TEXT] + [c for c in (extra[0] if extra else []) if c not in base]
        names = [name] + (list(route[0]) if route else [])
        n = Counter()
        # shards in parallel (one csv pass runs at ~18 MB/s; the ranked files of a corpus
        # run are ~84 GB), each to its own part per output, then concatenated in shard
        # order: the same bytes as one pass over the shards in order
        tmp = outdir / (name + ".parts")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        _CONCAT.clear()
        _CONCAT.update(files=files, cols=cols, names=names, name=name, tmp=tmp,
                       extra=extra[1] if extra else None, route=route[1] if route else None)
        import multiprocessing as mp
        with mp.get_context("fork").Pool(max(1, min(args.jobs, len(files) or 1))) as pool:
            for cnt, drop in pool.imap(_concat_one, range(len(files))):
                n.update(cnt)
                dropped[name] += drop
        for k in names:
            with open(outdir / (k + ".part"), "w", newline="", encoding="utf-8") as fo:
                csv.DictWriter(fo, fieldnames=cols, extrasaction="ignore").writeheader()
            with open(outdir / (k + ".part"), "ab") as fo:
                for i in range(len(files)):
                    part = tmp / f"{k}.{i:05d}"
                    if part.exists():
                        with open(part, "rb") as fi:
                            shutil.copyfileobj(fi, fo, 1 << 24)
            os.replace(outdir / (k + ".part"), outdir / k)
        shutil.rmtree(tmp, ignore_errors=True)
        log(f"merge {name}: {n[name]:,} rows" + (f" ({dropped[name]:,} excluded)" if dropped[name] else "")
            + "".join(f"; {k}: {n[k]:,}" for k in names[1:]))

    concat("ranked_scores.csv", "ranked.csv")

    def zone_off(r):
        if off is None:
            return {}
        out = {}
        for s in "ab":
            a = off.get((r[f"file_id_{s}"], int(r[f"{s}_start"])))
            b = off.get((r[f"file_id_{s}"], int(r[f"{s}_end"])))
            out[f"char_start_{s}"] = a[0] if a else ""
            out[f"char_end_{s}"] = b[1] if b else ""
        return out
    concat("zones.csv", Path("zones") / "zones.csv",
           (["char_start_a", "char_end_a", "char_start_b", "char_end_b"], zone_off))

    links = {}

    def row_extra(r):
        zone = links.setdefault(r["zone_id"], {})
        relabel = lambda lid: zone.setdefault(lid, len(zone) + 1)
        rec = {"units_a": textless_units(r["units_a"], relabel),
               "units_b": textless_units(r["units_b"], relabel)}
        for s in "ab":
            c = json.loads(r[f"completion_{s}"]) if r.get(f"completion_{s}") else {}
            rec[f"completion_chars_{s}"] = f'{len(c.get("pre", ""))}/{len(c.get("suf", ""))}' if c else ""
            if r.get(f"recut_start_{s}", "") != "" and r.get(f"recut_end_{s}", "") != "":
                # row_recut moved the boundary: the re-cut text is what the row marks
                rec[f"start_{s}"], rec[f"end_{s}"] = _int(r[f"recut_start_{s}"]), _int(r[f"recut_end_{s}"])
            elif off is not None:
                # a merged row (zone_align extend/fill) covers span_* consecutive segments
                fid, pos = r[f"file_id_{s}"], int(r[f"segment_{s}_id"].rsplit("_", 1)[1])
                try:
                    n = max(1, _int(r.get(f"span_{s}") or 1))
                except ValueError:
                    n = 1
                o, e = off.get((fid, pos)), off.get((fid, pos + n - 1))
                rec[f"start_{s}"], rec[f"end_{s}"] = (o[0], e[1]) if o and e else ("", "")
        # zone_align re-scores every segment pair inside a zone, so a row can
        # land on a pair the partition excluded: those go to rows_surface.csv.
        # Judged on the SEGMENT spans, as the pair pipeline's surface filter does
        # (the re-cut moves only a few syllables between neighbouring rows)
        rec["_surface"] = False
        if excl is not None:
            seg = {}
            for s in "ab":
                fid, pos = r[f"file_id_{s}"], int(r[f"segment_{s}_id"].rsplit("_", 1)[1])
                try:
                    n = max(1, _int(r.get(f"span_{s}") or 1))
                except ValueError:
                    n = 1
                o, e = (off.get((fid, pos)), off.get((fid, pos + n - 1))) if off is not None else (None, None)
                seg[s] = (o[0], e[1]) if o and e else None
            if seg["a"] and seg["b"] and excl.covered(r["file_id_a"], r["file_id_b"], *seg["a"], *seg["b"],
                                                      args.coverage):
                rec["_surface"] = True
        return rec

    def row_route(r, rec):
        if rec.pop("_surface"):
            return "rows_surface.csv"
        return "rows_near_quote.csv" if r.get("gate") else "rows.csv"
    cols = ["completion_chars_a", "completion_chars_b"] + (
        ["start_a", "end_a", "start_b", "end_b"] if off is not None else [])
    # per shard: the enriched rows when that shard was enriched, else the refined ones
    concat("rows.csv", ("refined_enriched.csv", "refined.csv"), (cols, row_extra),
           (("rows_near_quote.csv", "rows_surface.csv"), row_route))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("partition")
    p.add_argument("pairs", nargs="+")
    p.add_argument("--workdir", required=True)
    p.add_argument("--shards", type=int, default=128)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--min-pair-rows", type=int, default=20)
    p.add_argument("--exclude-index", default=None,
                   help="seq_exclude.py index: drop pairs sequence matching already found")
    p.add_argument("--offsets", default=None, help="segment_char_offsets.csv (with --exclude-index)")
    p.add_argument("--coverage", type=float, default=0.5,
                   help="with --exclude-index: min share of each side inside surface matches "
                        "(production surface.coverage; 0 = any overlap, the 2026-10-09 noseq run)")
    p = sub.add_parser("fit")
    p.add_argument("pairs", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--jobs", type=int, default=16, help="input files read in parallel")
    p = sub.add_parser("enrich")
    p.add_argument("--workdir", required=True)
    p.add_argument("--config", required=True, help="pipeline config with an enriching block")
    p.add_argument("--template-index", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--python", default=sys.executable)
    for name in ("cpu", "align", "refine"):
        p = sub.add_parser(name)
        p.add_argument("--workdir", required=True)
        p.add_argument("--config", required=True,
                       help="the run's config (ROOT/config.yaml): rank, zones, align, refine and "
                            "re-cut settings and the encoder come from its post/embedding blocks")
        p.add_argument("--embeddings", required=True)
        p.add_argument("--corpus-stats", required=True)
        p.add_argument("--stock", default=None)
        p.add_argument("--python", default=sys.executable)
        p.add_argument("--workers", type=int, default=22,
                       help="cpu: shards at a time. zone_align's merged beads load the encoder "
                            "(--merge-device auto = GPU when present): one model per worker")
        p.add_argument("--gpu-jobs", type=int, default=3)
        p.add_argument("--recut-gpus", default="",
                       help='refine: re-cut slots per GPU, e.g. "2:6,3:5" (overrides --gpu-jobs)')
        p.add_argument("--cpu-jobs", type=int, default=0,
                       help="align/refine: shards at a time for the CPU work (0 = --gpu-jobs); "
                            "refine still runs at most --gpu-jobs re-cuts on the GPU at once")
        p.add_argument("--align-args", default="",
                       help="extra zone_align.py options (machine settings: --merge-store, "
                            "--merge-device), one quoted string")
        p.add_argument("--refine-args", default="",
                       help="extra row_refine.py options, one quoted string")
        p.add_argument("--skip-align", action="store_true",
                       help="cpu: stop after the zones; run `align` (GPU pool) next")
        p.add_argument("--no-recut", dest="recut", action="store_false",
                       help="refine: skip row_recut.py after row_refine.py")
        p.add_argument("--recut-args", default="",
                       help="extra row_recut.py options (--device), one quoted string")
        p.add_argument("--offsets", default=None,
                       help="refine: segment_char_offsets.csv, with --corpus gives re-cut char spans")
        p.add_argument("--corpus", default=None, help="refine: EWTS corpus dir for --offsets")
        p.add_argument("--min-pair-rows", type=int, default=20,
                       help="text pairs with fewer matches are not ranked or zoned")
    p = sub.add_parser("merge")
    p.add_argument("--workdir", required=True)
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--offsets", default=None)
    p.add_argument("--exclude-index", default=None,
                   help="drop aligned rows sequence matching already found (needs --offsets)")
    p.add_argument("--coverage", type=float, default=0.5,
                   help="with --exclude-index: min share of each side inside surface matches "
                        "(production surface.coverage; 0 = any overlap)")
    p.add_argument("--jobs", type=int, default=16, help="shard files read in parallel")
    args = ap.parse_args()
    if args.cmd in ("cpu", "align", "refine"):
        # method settings from the run's config (configs/production.yaml under corpus.yaml),
        # built by the same functions run_pipeline.py's post stage uses
        sys.path.insert(0, str(REPO))
        import run_pipeline as rp
        cfg = rp.load_config(Path(args.config))
        zones = cfg["post"]["zones"]
        args.zone_filter = f'{zones["gap"]},{zones["zone_min"]},{zones["anchor"]}'  # rank only pairs that can form a zone
        args.model = rp._model(cfg)
        args.rank_args = rp.rank_args(cfg)
        args.zones_args = rp.zones_args(cfg)
        args.align_args = rp.align_args(cfg) + args.align_args.split()
        args.refine_args = rp.refine_args(cfg) + args.refine_args.split()
        args.recut_args = rp.recut_args(cfg) + args.recut_args.split()
    {"partition": partition, "fit": fit, "cpu": cpu, "align": align, "refine": refine, "enrich": enrich,
     "merge": merge}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
