"""Spelling normalisation for MATCHING only (display text is never changed).

The four e-texts follow different conventions, e.g. the Sākārasaṃgraha separates
words ("hetor vyāpteś ca") while the others write sandhi-joined text; "saṃbhoga" vs
"sambhoga"; "dhartti"/"varddhate" with doubled consonants after r; "sattva"/"satva".
norm_for_match() maps all of these to one key string:

  1. editorial "･x(y)" -> y (the editor's correction), other "(…)" and "[…]" dropped
  2. lower case, avagraha / punctuation / digits / spaces removed (so word division
     and sandhi joining no longer matter)
  3. nasal before a stop or sibilant -> m  (saṃbhava = sambhava, kiñcit = kiṃcit)
     and ṃ elsewhere -> m  (evaṃ = evam)
  4. consonant doubled after r -> single  (dhartti -> dharti, varddhate -> vardhate)
  5. "ttv" -> "tv"  (sattva / satva), "cch" -> "ch"
  6. visarga dropped, and the sibilant that sandhi writes for it before c / t / a
     sibilant dropped too (tataḥ sarvam = tatassarvam, doṣaḥ ca = doṣaśca,
     tataḥ tat = tatastat).  This also drops a few genuine sibilants ("asti" -> "ati"):
     harmless, because the result is only a comparison key applied to both texts alike.
All rules work on the space-free string, so they do not depend on word division.
"""
import re

_STOP = "kgcjṭḍtdpbśṣsh"


def norm_for_match(text):
    t = text.lower()
    t = re.sub(r"･\s*\S*?\(([^()]*)\)", r"\1", t)          # ･hetibhir(hetubhir) -> hetubhir
    t = re.sub(r"\([^()]*\)|\[[^\]]*\]", " ", t)
    t = re.sub(r"[^a-zāīūṛṝḷḹṃḥṅñṭḍṇśṣ]", "", t)             # also drops spaces, avagraha
    t = re.sub(rf"[ṅñṇnm](?=[{_STOP}])", "ṃ", t)
    t = t.replace("ṃ", "m")
    t = re.sub(r"r([kgcjṭḍtdpbmyvnśṣs])\1", r"r\1", t)
    t = t.replace("ttv", "tv").replace("cch", "ch")
    t = t.replace("ḥ", "")
    t = re.sub(r"ś(?=c)|s(?=t)|ṣ(?=ṭ)", "", t)
    t = re.sub(r"([śṣs])\1", r"\1", t)
    return t
