#!/usr/bin/env python
"""v4 segmentation (NO LLM) of Yadi Qu's 8 siddhi texts, 2026-12-01.

The siddhi files have the same layout as Harunaga's J/R files (pāda lines closed by
"|| N ||", prose split at daṇḍas), so the v4 segmenter written for those
(harunaga_texts_2026-11-10/code/convert_harunaga.py: metre-based verse recognition,
frames, quotation / pratīka / gloss roles, assembled verse fragments, Tibetan-rule
matcher units of 7-25 syllables) is applied unchanged.  Only the siddhi cleaning of
the 2026-10-29 converter is done first:
  * "% …" apparatus lines dropped, "[ … ]" editorial brackets unwrapped,
    "[p. 174]" / "ed. p. 12" page marks removed, tab-only lines = blank;
  * "… nirdeśaḥ" (Sahajasiddhi chapter heads) counts as a heading, like paricchedaḥ.

Output in ../siddhi/run/: <key>_segments.json, _atomic_units.json, _matcher_units.json.
"""
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, out  # noqa: E402
import convert_harunaga as ch  # noqa: E402
import matcher_units  # noqa: E402
from normalise import norm_for_match  # noqa: E402

ROOT = out("skt_v4_rerun_2026-12-01", "siddhi")
RAW = data("skt_texts_2026-10-29", "raw")
RUN = os.path.join(ROOT, "run")

TEXTS = {  # fid: (key, raw-file number prefix, title)   (as convert_siddhi.py)
    "AAK": ("aak_sid", "7", "Acintyādvayakramopadeśa (Kuddālapāda)"),
    "AS": ("as_sid", "4", "Advayasiddhi (Lakṣmīṅkarā)"),
    "AV": ("av_sid", "8", "Advayavivaraṇa-Prajñopāyaviniścayasiddhi (Padmavajra)"),
    "GS": ("gs_sid", "1", "Guhyasiddhi (Padmavajra)"),
    "JS": ("js_sid", "3", "Jñānasiddhi (Indrabhūti)"),
    "PUV": ("puv_sid", "2", "Prajñopāyaviniścayasiddhi (Anaṅgavajra)"),
    "SS": ("ss_sid", "6", "Sahajasiddhi (Ḍombī Heruka)"),
    "TS": ("ts_sid", "5", "Vyaktabhāvānugatattvasiddhi (Yoginī Cintā)"),
}

PAGE = re.compile(r"\[\s*(?:ed\.\s*)?p\.\s*\d+\s*\]|\b(?:ed\.\s*)?p\.\s*\d+\b")
ch.HEADING = re.compile(r"(parich?chedaḥ|paṭalaḥ|nirdeśaḥ)(\s+\S+)?\s*\|*$")

# Colophons, invocations and author lines of these files (the 2026-10-29 converter's
# patterns): "iti … śrīguhyasiddhau … nirdeśo nāma …", "… parisamāptā", "kṛtir iyam …",
# "śrīpadmavajrapādaviracitā", "śrīḍombīherukapādakṛtāyāṃ sahajasiddhau …", "oṃ X namaḥ".
SID_COLOPHON = re.compile(
    r"^(?:iti|ity)\b.*(?:siddh(?:au|āv)\b|nirdeś|parich?ched|paṭal|samāpt)"
    r"|samāpt(?:aḥ|ā|am|aṃ)\b|^kṛtir\s?iya[mṃ]|viracit(?:ā|aḥ|am)\b|kṛtāyāṃ"
    r"|^(?:oṃ\s+)?\S+\s+nam(?:aḥ|o)\s*\|*$")
_orig_colophon = ch.is_colophon


def is_colophon(t):
    return _orig_colophon(t) or (len(t.split()) <= 30 and bool(SID_COLOPHON.search(t)))


ch.is_colophon = is_colophon

# Citation introductions of the tantra quotations (Jñānasiddhi, Advayavivaraṇa):
# "punaś ca —", "daśamapaṭale —", "guhyendumaṇitilake tantrarāje 'pi kathitam",
# "śrīsamājottare deśitam".  Frames (not matched), and they mark what follows as quotation.
SID_FRAME = re.compile(r"(?:punaḥ|punaś\s?ca|punar\s\S+|punas\s?tatraiva|tatraiva|"
                       r"(?:\S+\s){0,3}\S*paṭale(?:\s\S+)?(?:\s'pi)?|"
                       r"(?:\S+\s){0,3}(?:nigaditam|kathitam|deśitam|nirdiṣṭam|prakāśitam|uktam)|"
                       r"(?:\S+\s){0,2}\S+e\s'pi(?:\s\S+)?|tasya\stattvam)")
_orig_frame = ch.is_frame


def is_frame(text):
    t = re.sub(r"[\s,;:.\-—]+$", "", text.strip().lower())
    return _orig_frame(text) or (len(t.split()) <= 4 and bool(SID_FRAME.fullmatch(t)))


ch.is_frame = is_frame
ch.CITE = re.compile(r"ukta|āha|āhuḥ|'pi$|ślok|sūtram|paṭale|nigaditam|kathitam|deśitam|"
                     r"nirdiṣṭam|prakāśitam|^puna|tatraiva")


def pre_clean(raw):
    if raw.lstrip().startswith("%"):
        return ""
    t = PAGE.sub(" ", raw)
    t = re.sub(r"\[([^\]]*)\]", r"\1", t)
    # these files introduce quotations with an em dash ("daśamapaṭale — kāyavāk…"),
    # where Harunaga's files have "---": read it the same way, so the source line
    # is cut off and the quoted pādas can scan as verse
    t = re.sub(r"\s*—\s*", " --- ", t)
    return t if t.strip() else ""


def segment(fid):
    key, num, title = TEXTS[fid]
    path = next(os.path.join(RAW, f) for f in os.listdir(RAW) if f.split(" ", 1)[0] == num)
    lines = [pre_clean(x) for x in open(path, encoding="utf-8").read().replace("\r", "").split("\n")]
    rows = ch.parse(fid, lines)
    quoted_groups = {r["group"] for r in rows if r["group"] and r["role"] == "quotation"}
    for r in rows:                     # an assembled verse is a quotation if a part is
        if r["assembled"] and r["group"] in quoted_groups:
            r["role"] = "quotation"
    last, k = "", 0                    # unnumbered verses: position after the last number
    for i, r in enumerate(rows, 1):
        r["seg_id"] = f"{fid}_{i}"
        if r["type"] == "v" and not r["assembled"]:
            if re.fullmatch(r"\d+(?:\.\d+)?", r["ref"] or ""):
                last, k = r["ref"], 0
            elif not r["ref"]:
                k += 1
                r["ref"] = (f"after v. {last}, unnumbered {k}" if last else f"unnumbered {k}")
        elif r["type"] == "v" and r["assembled"] and not r["ref"]:
            r["ref"] = f"after v. {last} (assembled)" if last else "assembled"
    return key, title, rows


def write(fid, key, title, rows, run_dir):
    json.dump(dict(rows=rows, title=title, fid=fid),
              open(os.path.join(run_dir, key + "_segments.json"), "w"), ensure_ascii=False)
    atoms = [dict(text=r["text"], ref=r["ref"], sec="", top="", line=r["line_from"], sn=None,
                  page=0, role=r["role"], norm=norm_for_match(r["text"])) for r in rows]
    codes = ["h" if r["type"] in "hnf" or (r["type"] == "v" and r["group"] and not r["assembled"])
             else "x" if r["role"] == "pratika"
             else "q" if r["role"] == "quotation"
             else {"p": "c"}.get(r["type"], r["type"]) for r in rows]
    json.dump(dict(atoms=atoms, codes=codes, title=title, fid=fid),
              open(os.path.join(run_dir, key + "_atomic_units.json"), "w"), ensure_ascii=False)
    mu = matcher_units.build(rows)
    json.dump(dict(matcher_units.to_pipeline3(mu), title=title, fid=fid),
              open(os.path.join(run_dir, key + "_matcher_units.json"), "w"), ensure_ascii=False)
    syl = sorted(u["syl"] for u in mu)
    print(f"[seg] {fid:4s} rows={len(rows):5d} types={dict(Counter(r['type'] for r in rows))} "
          f"metres={dict(Counter(r['metre'] for r in rows if r['type'] == 'v').most_common(4))} "
          f"assembled={sum(r['assembled'] for r in rows)} "
          f"roles={dict(Counter(r['role'] for r in rows if r['role']))} "
          f"units={len(mu)} codes={dict(Counter(u['code'] for u in mu))} "
          f"syl median={syl[len(syl) // 2]} max={syl[-1]}", flush=True)


def main():
    os.makedirs(RUN, exist_ok=True)
    for fid in sys.argv[1:] or list(TEXTS):
        key, title, rows = segment(fid)
        write(fid, key, title, rows, RUN)


if __name__ == "__main__":
    main()
