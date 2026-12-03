#!/usr/bin/env python
"""Where in the grammatical tradition does an Abhidharma passage's wording come from?
(Shanshan Jia's feedback of 2026-12-02 on the Grammar × Abhidharma workbook.)

The six grammatical texts, oldest first:
    A  Aṣṭādhyāyī (root text)        GRETIL TEI, one <l> per sūtra, "|| PS_5,1.119 ||"
    V  Vārttika (extracted from M)   Shanshan's Varttika.txt, "(P_5,1.119.2) ..." per line
    M  Mahābhāṣya                    our v4 units, ref = sūtra
    K  Kāśikāvṛtti                   our v4 units, ref = sūtra
    N  Nyāsa                         Shanshan's Nyasa_by_Sutra.txt, a sūtra number heads each section
    P  Padamañjarī                   Shanshan's Padamanjari_by_Sutra.txt, likewise

Every grammatical text is cut into one section per sūtra (V: one per vārttika). Every
Abhidharma text (AKBh, AKVy, TA) is searched against all sections: syllable-gram seeds
(>= SEED_CHARS chars, grams found in more than MAX_OCC sections skipped), seeds grouped
per section and diagonal, then syllable Smith-Waterman (the surface channel's scorer).

Spelling: both sides go through normalise.norm_for_match word by word, so ṅ / ñ / ṇ / n /
m before a consonant, ṃ and final m are one letter (Shanshan: "ṅ, ṃ, m are sometimes
interchangeable"); visarga sandhi, doubled consonants after r and avagraha do not count.
The Aṣṭādhyāyī e-text splits compounds with "-" and "+" (saṅkhyayā 'vyaya-āsanna-adūra):
the vowel sandhi is restored for matching (saṅkhyayāvyayāsannādūra).

Out (under the run's deliverables/work folder):
    grammar_source_hits.csv     one row per (Abhidharma span, grammatical section) hit
"""
import argparse
import csv
import html
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalise import norm_for_match  # noqa: E402
from paths import data  # noqa: E402
from sw_dedup import SYL, sw  # noqa: E402

RUN = data("skt_v4_rerun_2026-12-01")
RAW = data("shanshan_texts_2026-10-20", "raw", "by_sutra_2026-12-02")
EMB = os.path.join(RUN, "shanshan", "match", "emb")

GRAMMAR = [("A", "Aṣṭādhyāyī"), ("V", "Vārttika"), ("M", "Mahābhāṣya"),
           ("K", "Kāśikāvṛtti"), ("N", "Nyāsa"), ("P", "Padamañjarī")]
RANK = {g: k for k, (g, _) in enumerate(GRAMMAR)}
ABHI = {"AKBh": ("akbh_shj", "Abhidharmakośabhāṣya"), "AKVy": ("akvy_shj", "Sphuṭārthā"),
        "TA": ("ta_shj", "Tattvārthā ch. 1")}

SEED_CHARS, MAX_OCC, MIN_SEEDS = 10, 40, 2
MIN_SW, MIN_SYL = 14.0, 6            # a hit: SW >= 14 (~7 syllables net) over >= 6 syllables
ROOT_COVER, ROOT_LONG = 0.6, 12      # A / V hits must also cover 60% of the sūtra / vārttika,
                                     # or >= 12 of its syllables (long vārttikas quoted in part)
PRATIKA_COVER = 0.4                  # ... or its opening 40% (pratīka: "bahuvrīhau saṃkhyeye ḍaj iti")
SUTRA_RE = re.compile(r"^\d+\.\d+\.\d+$")


# ------------------------------------------------------------------ tokens
def word_keys(word):
    """Syllables of one word's matching key (tests only)."""
    return [s for s in SYL.findall(norm_for_match(word)) if s]


def syllabify(words):
    """Syllables of the joined matching key of `words` (word division and sandhi
    joining do not matter: 'ḍaj abahu' = 'ḍajabahu') -> (syllables, word index of each)."""
    keys = [norm_for_match(w) for w in words]
    owner, joined = [], ""
    for k, key in enumerate(keys):
        joined += key
        owner += [k] * len(key)
    syl, of = [], []
    for m in SYL.finditer(joined):
        if m.group(0):
            syl.append(m.group(0))
            of.append(owner[m.start()])
    return syl, of


def tokenise(text):
    """[raw word] — words keep their display form."""
    return text.split()


_VOW = "aāiīuūṛṝeo"


def resandhi(sutra):
    """Aṣṭādhyāyī e-text form -> continuous form for matching."""
    s = sutra.replace("+", "-")
    def join(m):
        l, r = m.group(1), m.group(2)
        if l in "aā" and r in "aā":
            return "ā"
        if l in "aā":
            return {"i": "e", "ī": "e", "u": "o", "ū": "o", "e": "ai", "ai": "ai",
                    "o": "au", "ṛ": "ar"}.get(r, l + r)
        if l in "iī":
            return "ī" if r in "iī" else "y" + r
        if l in "uū":
            return "ū" if r in "uū" else "v" + r
        if l == "ṛ":
            return "r" + r
        return l + r
    s = re.sub(rf"([{_VOW}])-([{_VOW}])", join, s)
    return s.replace("-", "")


# ------------------------------------------------------------------ grammatical sections
def sec(text_id, sutra, raw, match=None, lines="", extra=""):
    return dict(text=text_id, sutra=sutra, raw=raw, toks=tokenise(match or raw),
                lines=lines, extra=extra)


def load_A():
    xml = open(os.path.join(RAW, "sa_pANini-aSTAdhyAyI.xml"), encoding="utf-8").read()
    out = []
    for body in re.findall(r"<l>(.*?)</l>", xml, flags=re.S):
        m = re.search(r"\|\|\s*PS_(\d+),(\d+)\.(\d+)\s*\|\|", body)
        if not m:
            continue
        raw = html.unescape(re.sub(r"<[^>]+>", "", body[:m.start()])).strip()
        out.append(sec("A", f"{m.group(1)}.{m.group(2)}.{m.group(3)}", raw, resandhi(raw)))
    return out


def load_V():
    out = []
    for line in open(os.path.join(RAW, "Varttika.txt"), encoding="utf-8"):
        m = re.match(r"^\((P_(\d+),(\d+\.\d+)[^)]*|Pas_[^)]*)\)\s+(\S+).*?\t(.*)$", line.rstrip("\n"))
        if not m:
            continue
        sutra = f"{m.group(2)}.{m.group(3)}" if m.group(2) else "paspaśā"
        out.append(sec("V", sutra, m.group(5).strip(), extra=m.group(4)))
    return out


def load_units(text_id, key):
    meta = json.load(open(os.path.join(RUN, "shanshan", "match", "emb", key + "_meta.json")))
    out, cur = [], None
    for u in meta:
        r = u["ref"] or "intro"
        if cur is None or cur["sutra"] != r:
            cur = dict(sutra=r, parts=[], lines=[])
            out.append(cur)
        cur["parts"].append(u["text"])
        cur["lines"].append(int(u["line"]))
    return [sec(text_id, c["sutra"], " ".join(c["parts"]),
                lines=(str(min(c["lines"])) if min(c["lines"]) == max(c["lines"])
                       else f"{min(c['lines'])}-{max(c['lines'])}"))
            for c in out]


def clean_commentary(t):
    t = re.sub(r"⟦[^|⟧]*\|[^|⟧]*\|([^⟧]*)⟧", r"\1", t)       # ⟦ID|grade|reading⟧ -> reading
    t = re.sub(r"\[\[[^\]]*\]\]", " ", t)                    # [[5.4.106]] cross-refs
    t = t.replace("<<", "").replace(">>", "").replace("`", "")
    return re.sub(r"\s+", " ", t).strip()


def load_by_sutra(text_id, fname):
    out, cur = [], None
    for line in open(os.path.join(RAW, fname), encoding="utf-8"):
        line = line.strip()
        if SUTRA_RE.match(line):
            cur = dict(sutra=line, parts=[])
            out.append(cur)
        elif cur is not None and line and not line.startswith("[No separate commentary") \
                and not line.startswith("ADHYĀYA"):
            cur["parts"].append(line)
    return [sec(text_id, c["sutra"], clean_commentary(" ".join(c["parts"]))) for c in out
            if c["parts"]]


def load_grammar():
    secs = load_A() + load_V() + load_units("M", "mbh_shj") + load_units("K", "kv_shj") \
        + load_by_sutra("N", "Nyasa_by_Sutra.txt") + load_by_sutra("P", "Padamanjari_by_Sutra.txt")
    for s in secs:
        s["syl"], s["tok_of"] = syllabify(s["toks"])
    return secs


# ------------------------------------------------------------------ seeds
def grams(syl):
    """(start, gram) for the shortest syllable window of >= SEED_CHARS chars at each start."""
    for k in range(len(syl)):
        ln, j = 0, k
        while j < len(syl) and ln < SEED_CHARS:
            ln += len(syl[j])
            j += 1
        if ln >= SEED_CHARS:
            yield k, "".join(syl[k:j])


def build_index(secs):
    idx = defaultdict(list)
    for si, s in enumerate(secs):
        for k, g in grams(s["syl"]):
            idx[g].append((si, k))
    nsec = {g: len({si for si, _ in v}) for g, v in idx.items()}
    return {g: v for g, v in idx.items() if nsec[g] <= MAX_OCC}


# ------------------------------------------------------------------ search
def abhi_stream(fid):
    key, _ = ABHI[fid]
    meta = json.load(open(os.path.join(EMB, key + "_meta.json")))
    toks = [(w, ui) for ui, u in enumerate(meta) for w in u["text"].split()]
    syl, tok_of = syllabify([w for w, _ in toks])
    unit_of = [toks[t][1] for t in tok_of]
    return meta, syl, unit_of, tok_of, toks


def search(fid, secs, idx):
    meta, syl, unit_of, tok_of, toks = abhi_stream(fid)
    hits_by_sec = defaultdict(list)
    for k, g in grams(syl):
        for si, j in idx.get(g, ()):
            hits_by_sec[si].append((k, j))
    out = []
    for si, pts in hits_by_sec.items():
        pts.sort()
        # cluster seeds along the Abhidharma stream (gap <= 25 syllables)
        clusters, cur = [], [pts[0]]
        for p in pts[1:]:
            if p[0] - cur[-1][0] <= 25:
                cur.append(p)
            else:
                clusters.append(cur)
                cur = [p]
        clusters.append(cur)
        s = secs[si]
        for c in clusters:
            if len(c) < MIN_SEEDS:
                continue
            if max(p[0] for p in c) - min(p[0] for p in c) > 400:   # runaway cluster
                c = c[:200]
            a0 = max(0, min(p[0] for p in c) - 12)
            a1 = min(len(syl), max(p[0] for p in c) + 20)
            j0 = max(0, min(p[1] for p in c) - 12)
            j1 = min(len(s["syl"]), max(p[1] for p in c) + 20)
            score, (i0, i1), (k0, k1) = sw(syl[a0:a1], s["syl"][j0:j1])
            if score < MIN_SW or i1 - i0 < MIN_SYL:
                continue
            i0, i1, k0, k1 = a0 + i0, a0 + i1, j0 + k0, j0 + k1
            cover = (k1 - k0) / max(1, len(s["syl"]))
            pratika = k0 <= 1 and cover >= PRATIKA_COVER     # quoted by its opening words
            if s["text"] in ("A", "V") and cover < ROOT_COVER and k1 - k0 < ROOT_LONG \
                    and not pratika:
                continue
            t0, t1 = tok_of[i0], tok_of[i1 - 1] + 1
            g0, g1 = s["tok_of"][k0], s["tok_of"][k1 - 1] + 1
            out.append(dict(
                abhi=fid, abhi_syl0=i0, abhi_syl1=i1,
                abhi_unit0=unit_of[i0], abhi_unit1=unit_of[i1 - 1],
                abhi_wording=" ".join(w for w, _ in toks[t0:t1]),
                gram=s["text"], sec=si, sutra=s["sutra"], lines=s["lines"], extra=s["extra"],
                gram_wording=" ".join(s["toks"][g0:g1]),
                gram_context=" ".join(s["toks"][max(0, g0 - 8):g1 + 8]),
                gram_cover=round(cover, 2), score=round(score, 1)))
    # one hit per (section, overlapping Abhidharma span): keep the best
    out.sort(key=lambda h: -h["score"])
    kept, seen = [], defaultdict(list)
    for h in out:
        spans = seen[h["sec"]]
        if any(min(h["abhi_syl1"], b) - max(h["abhi_syl0"], a) > 0 for a, b in spans):
            continue
        spans.append((h["abhi_syl0"], h["abhi_syl1"]))
        kept.append(h)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RUN, "shanshan", "sources_2026-12-03"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    secs = load_grammar()
    for g, _ in GRAMMAR:
        n = [s for s in secs if s["text"] == g]
        print(f"[sections] {g}: {len(n)} sections, {sum(len(s['syl']) for s in n)} syllables",
              flush=True)
    json.dump([dict(text=s["text"], sutra=s["sutra"], raw=s["raw"], lines=s["lines"])
               for s in secs], open(os.path.join(a.out, "grammar_sections.json"), "w"),
              ensure_ascii=False)
    idx = build_index(secs)
    print(f"[index] {len(idx)} seed grams", flush=True)
    rows = []
    for fid in ABHI:
        h = search(fid, secs, idx)
        print(f"[search] {fid}: {len(h)} hits", flush=True)
        rows += h
    with open(os.path.join(a.out, "grammar_source_hits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[done] {len(rows)} hits -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
