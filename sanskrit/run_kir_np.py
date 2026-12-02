#!/usr/bin/env python
"""Kiranatantra(+vrtti) x Naresvarapariksa(+prakasa) pair run.

Thin wrapper over run_kv_akvy: same stages, pair-specific config.
Both texts carry Ramakantha's commentary, so expect real self-reuse.
KirT < NPar alphabetically = TEXTS order, so surface authority stays aligned.

Outputs: out/parallels_kir_np/  (kir_np_semantic_*, kir_np_zones_*)
"""
import os
import sys

import run_kv_akvy as rk
import sanskrit_detect as sd

rk.PAIR = [("kiranatantra", "KirT"), ("naresvarapariksa", "NPar")]
rk.PAIR_KEYS = {fid: key for key, fid in rk.PAIR}
rk.TITLE = "Kiraṇatantra (with Rāmakaṇṭha's vṛtti) × Nareśvaraparīkṣā (with prakāśa)"
rk.SLUG = "kir_np"
rk.PAR2 = os.path.join(rk.OUT, "parallels_kir_np")
rk.STORE2 = os.path.join(rk.PAR2, "stores")
rk.TUN2 = os.path.join(rk.PAR2, "tuning")
# corpus stats over everything embedded so far (8 pramana + KV/AKVy + pair)
rk.ALL_TEXTS = (sd.TEXTS
                + [("abhidharmakosavyakhya", "AKVy"), ("kasikavrtti", "KV")]
                + rk.PAIR)

if __name__ == "__main__":
    rk.main()
