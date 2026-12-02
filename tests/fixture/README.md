# Test fixture

Three short Derge Tengyur texts in EWTS (`corpus/`, from the 2026-10-05 split corpus;
Esukhia's Derge Tengyur, public domain) and the segmentation input built from them:

    python scripts/inputs/build_input_jsonl.py tests/fixture/corpus -o tests/fixture/input.jsonl

D3177, D3319 and D3454 were picked because the production surface run found shared
passages between all three pairs. `configs/pair_study.yaml` runs on them, and
`tests/test_smoke.py` checks that D3319 ↔ D3454 gives the production pair-pipeline result
(10 semantic, 8 near-quote, 29 surface rows).
