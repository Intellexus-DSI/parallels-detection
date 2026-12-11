# The eimtest server, and access

How the project ran on the shared GPU server, what goes wrong there, and which accounts a
new person needs. As of 2026-12-02.

## Access checklist

Before working on the project, a new person needs all of these. If one was not arranged before
Goody left: the server admin (root) can grant the eimtest items; the Intellexus org owners the
GitHub, Hugging Face and Drive items. Goody grants or arranges
them before leaving:

| Access | For | Notes |
|---|---|---|
| GitHub org **Intellexus-DSI**: `parallels-detection` and the private `detect_and_convert` | code; the Tibetan converter submodule | On the server, push over SSH (`git@github.com:Intellexus-DSI/parallels-detection.git`): the HTTPS remote has no credentials there, and `gh` is not installed. |
| Hugging Face org **Intellexus** | the private encoder `Tib-Bi-Dharma-Tibetan-EWTS-v2` | Not needed on eimtest, where it is cached (`hf_home`), but needed anywhere else. |
| An account on **eimtest** | running anything | – |
| **Read access to the data root** `/media/eimtest/data/goody/parallels_handover` | every input, model, label and output | Its parent is `drwx------` (owner `goody` only): another account sees nothing. The README in that folder gives the commands to open it to one group, or move the folder to the new person. Do not open it to a big group: it holds private encoder weights and scholar labels. |
| **Google Drive**: the folder "Parallels data for the platform 2026-12-02" and the scholars' sheets (Jingyi's D829 ↔ D106 gold sheet) | platform deliveries; gold | The rclone remote `gdrive` on the server is authorised with Goody's Google account; a successor sets up their own (`rclone config`, scope `drive.file`). |
| The **email threads** "Database - various" (Tib team), "UHH-RUNI Sanskrit", "First results on the grammatical and Abhidharma texts" | context of every open item | Forward them; see [PEOPLE.md](PEOPLE.md). |

## The machine

- **GPUs:** 4 × RTX 3090 (24 GB), shared with other users. Check `nvidia-smi` before every
  run and use a free card only. In late 2026, GPU 0 was usually busy and GPU 3 belonged to a
  colleague; the project ran on GPU 2, and GPU 1 when it was free.
- **Root disk** (`/`, 1.8 TB NVMe): shared and nearly full. **Write nothing there**: no
  outputs, temp files or caches. A corpus run once filled it to 0 and died. Set
  `final_output_dir: null` (or a data-disk path) in run configs, and point `sort -T`,
  `TMPDIR` (pytest's temp folders too), `PIP_CACHE_DIR` and `UV_CACHE_DIR` at the data disk.
- **Data disk** (`/media/eimtest/data`, 11 TB, also `/data`): everything goes here. **After
  a reboot it is not mounted again automatically** (no fstab entry). Jobs then die, and
  `/media/eimtest/data` silently resolves to the root disk. Write nothing until the server
  admin has mounted it again.

## Python

Two options:

1. **Your own environment** (recommended): `./install.sh` in a fresh Python 3.10 venv (see
   the top-level README). On this server, put the venv and the uv / pip caches on the data
   disk, e.g. `UV_CACHE_DIR=$PARALLELS_DATA_ROOT/caches/uv uv venv --seed -p 3.10 …`.
   A verified example is `/media/eimtest/data/goody/envs/parallels-verify`. When you start a
   pipeline script by hand (not through `run_pipeline.py` / `run_corpus.sh`), also
   `export PYTHONPATH=<repo>/pyshim`: it turns off `torch.compile`, which otherwise crashes the
   Tibetan encoder on GPU in a venv without Python headers (eimtest's system Python 3.10).
2. **The shared conda env** `/opt/anaconda3/envs/torch_env`, which production used. It
   belongs to another user and can change under you. Its torch 2.6 does not work with the
   triton 3.6 someone installed there, so every model load crashes unless triton is
   hidden. `pyshim/sitecustomize.py` does that; `run_pipeline.py` and `run_corpus.sh` put
   it on `PYTHONPATH` themselves. The base `/opt/anaconda3/bin/python` is broken for torch
   (torchvision mismatch); do not use it.

Environment for every run:

```bash
export PARALLELS_DATA_ROOT=/media/eimtest/data/goody/parallels_handover
export HF_HOME=$PARALLELS_DATA_ROOT/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NUMPY_MADVISE_HUGEPAGE=0
```

## Gotchas

- **`NUMPY_MADVISE_HUGEPAGE=0` for any job with big arrays.** Memory on this machine is
  fragmented by other users, so numpy's huge-page requests stall in kernel compaction.
  Allocating 80 MB took 42 s, and corpus detection sat over an hour in loading. With the
  variable set, the same steps took 0.04 s and 2 min. When anything CPU-side is
  unexplainably slow, check `/proc/pressure/memory`.
- **BLAS oversubscription.** N worker processes × N BLAS threads each can overload the
  machine (load 257, 17 min instead of 40 s). Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
  `OPENBLAS_NUM_THREADS` to 1–2 when you run parallel workers.
- **`pgrep -f` / `pkill -f PATTERN` match your own shell** when PATTERN is on its
  command line. Use `"[p]attern"` or wait on PIDs.
- **Stopping `run_corpus.sh`.** Start it with `setsid nohup`, then kill the process group of
  `run_corpus.sh` itself (pgid = its pid), not a wrapper's group. Otherwise a stage keeps
  running next to the restarted one. Re-running the same command resumes (`ROOT/state/*.done`).
- **openpyxl's `ws.max_row` scans every cell**: calling it per row makes workbook builders
  quadratic (hours at 100k rows). Keep your own row counter.
- **Two Qwen-8B copies do not fit on one 24 GB card.** `sanskrit/pipeline.py` / `run_jr.py` free
  the embedding model before the post stage loads it again (fixed 2026-12-02; before that,
  running all stages in one go ran out of memory). In the corpus run, cap the `row_refine`
  jobs per GPU (`REFINE_JOBS`, `RECUT_GPUS`).
- **`run_corpus.sh` needs `GPU=` (and `EMB_GPUS=`)** set to free cards; it refuses to start
  without them.
- **rclone** sometimes hits Drive's `RATE_LIMIT_EXCEEDED`: retry with `--tpslimit 2`.
- `echo "$(date) $?"` prints the status of `date`, not of your command; save `$?` first.

## Resources of a corpus run (December 2026)

All 4,556 Derge texts, one GPU (3090) plus 20–32 CPU workers. It took about 47 h wall time, of which
about 10 h went to slow paths that are now fixed.

| Stage | Time | Notes |
|---|---|---|
| input + segmentation | ~5 min | 3.76M segments |
| embedding | ~70 min | ~900 segments/s on one 3090 (CPU: ~100/s, i.e. ~12 h) |
| detection | ~4 h | 275M matches |
| boost | ~3 h | 3 CPU jobs, ~36 GB RAM each; 328M rows |
| bigram embeddings | ~2 h | for the merged rows |
| zones, alignment, refinement, re-cut | most of the rest | sharded by text pair, 512 shards |

Disk: 462 GB for the run directory, of which 37 GB is final output. RAM: keep 100+ GB
free; the per-process caches are bounded (`FPR_CACHE_SEGMENTS`, `ZA_CACHE_SEGMENTS`,
default 400k segments).
