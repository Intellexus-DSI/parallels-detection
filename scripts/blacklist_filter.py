#!/usr/bin/env python3
"""Drop pairs where either side is corpus-wide stock (normalized text in >=N
distinct files), verse-exempt. Validated 2026-09-01: N>=5 loses ZERO positives
on all six labeled sets; N=3 is forbidden (kills canonical quotations).

Verse rule matches detection's, except its near_verse extension (one-foot
line next to a verse neighbour): pairs rows carry no file-neighbour context,
so such lines are only exempted when they end //.

Usage: blacklist_filter.py pairs.csv -o out.csv --counts blacklist.pkl
       [--min-files 5]
"""
import argparse, csv, hashlib, pickle, re, sys
csv.field_size_limit(10**8)
_VS = re.compile(r"/{2,}")

def norm(t): return "".join(ch for ch in str(t) if ch.isalnum())

def key(t):
    """blake2b-12 hex of alnum-normalized EWTS — matches build_blacklist.py."""
    nt = norm(t)
    return hashlib.blake2b(nt.encode(), digest_size=12).hexdigest() if nt else ""

def is_verse(ewts):
    feet=[f.strip() for f in _VS.split(str(ewts)) if f.strip()]
    if len(feet)<2:
        # single-foot half of detection's verse rule (a bare 7/9/11-syllable
        # foot ending //); the near_verse half needs file-neighbour context
        # pairs rows do not carry, so that residual divergence remains
        s=str(ewts)
        return len(s.replace("/"," ").split()) in (7,9,11) and s.rstrip().endswith("//")
    counts=[len(f.replace("/"," ").split()) for f in feet]
    full=counts[1:-1] if len(counts)>2 else counts
    if not full: return False
    tg=max(set(full),key=full.count)
    return tg in (7,9,11) and sum(c==tg for c in full)/len(full)>=0.7

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pairs"); ap.add_argument("-o","--output",required=True)
    ap.add_argument("--min-files",type=int,default=5)
    ap.add_argument("--counts",required=True)
    a=ap.parse_args()
    fc=pickle.load(open(a.counts,"rb"))["filecount"]
    bl={t for t,c in fc.items() if c>=a.min_files}
    kept=drop=0
    with open(a.pairs,encoding="utf-8") as f, open(a.output,"w",encoding="utf-8",newline="") as g:
        r=csv.DictReader(f); w=csv.DictWriter(g,fieldnames=r.fieldnames); w.writeheader()
        for row in r:
            hit=False
            for side in ("a","b"):
                t=row.get(f"parallel_{side}","")
                if key(t) in bl and not is_verse(t): hit=True; break
            if hit: drop+=1
            else: kept+=1; w.writerow(row)
    print(f"blacklist_filter: kept {kept}, dropped {drop} (N>={a.min_files}, verse-exempt)",file=sys.stderr)

if __name__=="__main__": main()
