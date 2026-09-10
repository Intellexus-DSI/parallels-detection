#!/usr/bin/env python3
"""Record of the 2026-07-30 recovery of 22 Tengyur texts that have no
(or malformed) {D} markers in the Esukhia source and therefore sat unmarked
inside neighboring files.

Already applied to /data/goody/derge-tengyur — kept for provenance and for
re-application if the corpus is ever rebuilt from source. Pre-fix hosts are
backed up in /data/goody/tmp/pre_resplit_fix_backup/.

Recovered texts and their former hosts:
  malformed marker ({D#### with no closing brace), handled by resplit script:
    D1193 <- D1192, D1899 <- D1898, D3779 <- D3778
  i-thi cycle (Tilopa, no markers at all), handled by resplit script:
    D2306..D2312 <- D2305
  unmarked, boundary = internal "rgya gar skad du" title formula:
    D1166<-D1165  D1182<-D1181  D1196<-D1195  D1386<-D1385  D3136<-D3135
    D3570<-D3569  D3843<-D3842  D3977<-D3976  D3979<-D3978  D4044<-D4043
    D4440<-D4439
  mislabeled suffix marker {D3076a}:
    D3077 <- D3076
  Tibetan-composed text, no Sanskrit title (boundary = "bzhugs" title line):
    D3975 <- D3974
  Yogacarabhumi sections (folio-reset boundaries [1a] / [22b]):
    D4040, D4041 <- D4039 (vol 132's pre-{D4042} lead, attached backward)

Boundary patterns are in the session record; each was verified to start with
the text's title and end with its own colophon before applying.
"""
print(__doc__)
