#!/usr/bin/env python
"""Embed Sanskrit segments with Qwen3-Embedding-8B (last-token pool, L2-norm).

Input:  out/<key>_atomic_units.json  (pipeline2/pipeline3 outputs)
Output: out/emb/<key>.npy (float16 [N,4096]) + out/emb/<key>_meta.json
Content rows only (no heading/topic); min-length floor after normalization.

Usage: CUDA_VISIBLE_DEVICES=<free> python sanskrit_embed.py key1 key2 ...
"""
import json, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import SKT_HOME, default_hf_home  # noqa: E402
default_hf_home()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    raise SystemExit("set CUDA_VISIBLE_DEVICES to a completely free GPU")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SKT_HOME, "out")
EMB = os.path.join(OUT, "emb")
os.makedirs(EMB, exist_ok=True)
MODEL_ID = "Qwen/Qwen3-Embedding-8B"

SKIP_TYPES = {"h", "t", "x", "heading", "topic"}   # x: pratīka (convert_harunaga)
IAST = "a-zA-ZāīūṛṝḷḹṃḥṅñṭḍṇśṣĀĪŪṚṜḶḸṂḤṄÑṬḌṆŚṢ'’"
MIN_NORM_CHARS = 15

def norm(s):
    return re.sub(f"[^{IAST}]", "", s)

def load_segments(key):
    d = json.load(open(os.path.join(OUT, key + "_atomic_units.json")))
    segs = []
    if "codes" in d:                       # pipeline3: atoms + codes
        for i, (at, cd) in enumerate(zip(d["atoms"], d["codes"])):
            if cd in SKIP_TYPES:
                continue
            text = re.sub(r"\s*(//\s*[\d.]*\s*//|॥\s*\d+\s*॥|[/।॥|])\s*$", "",
                          at["text"]).strip()
            if len(norm(text)) < MIN_NORM_CHARS:
                continue
            segs.append(dict(idx=i, text=text, type=cd, ref=at.get("ref", ""),
                             line=at["line"]))
    else:                                  # pipeline2: atoms + units
        for k, u in enumerate(d["units"]):
            if u["type"] in SKIP_TYPES:
                continue
            ats = d["atoms"][u["start"]:u["end"] + 1]
            text = " ".join(a["text"] for a in ats)
            text = re.sub(r"\s*(//\s*\d*\s*//|\|\|\s*[\d.]*\s*\|\||[/।॥|])\s*$", "",
                          text).strip()
            if len(norm(text)) < MIN_NORM_CHARS:
                continue
            segs.append(dict(idx=k, text=text, type=u["type"],
                             ref=ats[0].get("ref") or u.get("karika") or "",
                             line=ats[0]["line"]))
    return segs

def main():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    keys = sys.argv[1:]
    print(f"[emb] loading {MODEL_ID} on CUDA_VISIBLE_DEVICES="
          f"{os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16,
                                      device_map="cuda:0").eval()
    print(f"[emb] ready in {time.time()-t0:.0f}s", flush=True)

    @torch.inference_mode()
    def embed(texts, bs=48):
        vecs = []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for k in range(0, len(order), bs):
            ids = order[k:k + bs]
            enc = tok([texts[i] for i in ids], padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(model.device)
            out = model(**enc).last_hidden_state[:, -1]        # left pad -> last tok
            out = torch.nn.functional.normalize(out, dim=-1)
            vecs.append((ids, out.float().cpu()))
        full = torch.empty(len(texts), out.shape[-1])
        for ids, v in vecs:
            full[list(ids)] = v
        return full.numpy().astype("float16")

    for key in keys:
        t0 = time.time()
        segs = load_segments(key)
        arr = embed([s["text"] for s in segs])
        np.save(os.path.join(EMB, key + ".npy"), arr)
        json.dump(segs, open(os.path.join(EMB, key + "_meta.json"), "w"),
                  ensure_ascii=False)
        print(f"[emb] {key}: {len(segs)} segments -> {arr.shape} "
              f"in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
