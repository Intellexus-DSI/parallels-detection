"""Embed a subset of a set's texts (run_v4 layout): embed_subset.py <set> <key>...
Same call as run_jr.stage_embed, restricted to the given keys, so two GPUs can share."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v4
import run_jr
run_v4.configure(sys.argv[1])
import sanskrit_embed as se
se.OUT, se.EMB, se.MIN_NORM_CHARS = run_jr.JR, run_jr.EMB, 0
import os
os.makedirs(run_jr.EMB, exist_ok=True)
sys.argv = ["sanskrit_embed.py"] + sys.argv[2:]
se.main()
