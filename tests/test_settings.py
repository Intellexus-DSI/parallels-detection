"""configs/production.yaml is the one source of the method's settings.

Checks that the job configs and the corpus launcher take their values from it, and that
each script's own --flag defaults (used when a script is run by hand) still equal it.
When you change a value in production.yaml, change the script default too; this test
names the ones that disagree.
"""
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import run_pipeline as rp  # noqa: E402

PROD = rp.load_config(rp.PRODUCTION_CONFIG)

# (script, subcommand or None, flag, dotted key in production.yaml)
DEFAULTS = [
    ("scripts/post/zone_align.py", None, "--tau", "post.align.tau"),
    ("scripts/post/zone_align.py", None, "--min-norm-lev", "post.align.min_norm_lev"),
    ("scripts/post/zone_align.py", None, "--min-zone-strength", "post.align.min_zone_strength"),
    ("scripts/post/zone_align.py", None, "--keep-top-zones", "post.align.keep_top_zones"),
    ("scripts/post/zone_align.py", None, "--min-zone-excl", "post.align.min_zone_excl"),
    ("scripts/post/zone_align.py", None, "--lemma-run", "post.align.lemma_run"),
    ("scripts/post/zone_align.py", None, "--max-vocab-overlap", "post.align.max_vocab_overlap"),
    ("scripts/post/zone_align.py", None, "--local-dedup-window", "post.align.local_dedup_window"),
    ("scripts/post/zone_align.py", None, "--merge-pen", "post.align.merge_pen"),
    ("scripts/post/zone_align.py", None, "--merge-pen2", "post.align.merge_pen2"),
    ("scripts/post/zone_align.py", None, "--fill-floor", "post.align.fill_floor"),
    ("scripts/post/zone_align.py", None, "--gate-mode", "post.align.gate_mode"),
    ("scripts/post/zone_align.py", None, "--merge-mode", "post.align.merge_mode"),
    ("scripts/post/zone_align.py", None, "--merge-model", "embedding.model"),
    ("scripts/post/anchored_zones.py", None, "--gap", "post.zones.gap"),
    ("scripts/post/anchored_zones.py", None, "--zone-min", "post.zones.zone_min"),
    ("scripts/post/anchored_zones.py", None, "--anchor", "post.zones.anchor"),
    ("scripts/post/anchored_zones.py", None, "--slack", "post.zones.slack"),
    ("scripts/post/anchored_zones.py", None, "--tier-a", "post.zones.tier_a"),
    ("scripts/post/anchored_zones.py", None, "--tier-b", "post.zones.tier_b"),
    ("scripts/post/row_refine.py", None, "--core-cos", "post.refine.core_cos"),
    ("scripts/post/row_refine.py", None, "--fill-cos", "post.refine.fill_cos"),
    ("scripts/post/row_refine.py", None, "--anchor-weight", "post.refine.anchor_weight"),
    ("scripts/post/row_refine.py", None, "--link-cos", "post.refine.link_cos"),
    ("scripts/post/row_refine.py", None, "--link-margin", "post.refine.link_margin"),
    ("scripts/post/row_refine.py", None, "--completion-max-syl", "post.refine.completion_max_syl"),
    ("scripts/post/row_refine.py", None, "--model", "embedding.model"),
    ("scripts/post/row_recut.py", None, "--window", "post.recut.window"),
    ("scripts/post/row_recut.py", None, "--margin", "post.recut.margin"),
    ("scripts/post/row_recut.py", None, "--min-syl", "post.recut.min_syl"),
    ("scripts/post/row_recut.py", None, "--model", "embedding.model"),
    ("scripts/post/fast_pair_rank.py", None, "--band-split", "post.rank.band_split"),
    ("scripts/post/seq_exclude.py", "filter-segments", "--coverage", "surface.coverage"),
    ("scripts/corpus_run/corpus_zone_driver.py", "partition", "--coverage", "surface.coverage"),
    ("scripts/corpus_run/corpus_zone_driver.py", "merge", "--coverage", "surface.coverage"),
    ("detection/src/cli.py", None, "--threshold", "detection.threshold"),
    ("detection/src/cli.py", None, "--matches-per-file-pair", "detection.matches_per_file_pair"),
    ("detection/src/cli.py", None, "--min-norm-lev", "detection.min_norm_lev"),
    ("detection/src/cli.py", None, "--min-match-syl", "detection.min_match_syl"),
    ("detection/src/boost.py", None, "--chain-threshold", "boost.chain_threshold"),
    ("detection/src/boost.py", None, "--window-threshold", "boost.window_threshold"),
    ("detection/src/boost.py", None, "--threshold", "detection.threshold"),
    ("detection/src/boost.py", None, "--min-norm-lev", "detection.min_norm_lev"),
    ("detection/src/boost.py", None, "--min-match-syl", "detection.min_match_syl"),
]


def script_default(path, subcommand, flag):
    """The literal default= of one add_argument call, read from the source."""
    src = (REPO / path).read_text(encoding="utf-8")
    if subcommand:
        start = src.index(f'add_parser("{subcommand}"')
        nxt = src.find("add_parser(", start + 1)
        src = src[start:nxt if nxt > 0 else len(src)]
    m = re.search(r'add_argument\(\s*"' + re.escape(flag) + r'"(?:[^()]|\([^()]*\))*?default=([^,)\n]+)', src)
    assert m, f"{path}: no default for {flag}"
    return m.group(1).strip().strip("\"'")


@pytest.mark.parametrize("path,subcommand,flag,key", DEFAULTS,
                         ids=[f"{Path(p).stem}{' ' + s if s else ''} {f}" for p, s, f, _ in DEFAULTS])
def test_script_default_is_production(path, subcommand, flag, key):
    want = rp.config_value(PROD, key)
    got = script_default(path, subcommand, flag)
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        assert float(got) == float(want), f"{path} {flag} default {got}, production.yaml {key} = {want}"
    else:
        assert got == str(want), f"{path} {flag} default {got}, production.yaml {key} = {want}"


def test_job_configs_take_production_values():
    for name in ("pair_study.yaml", "corpus.yaml"):
        env = {"RUN_DIR": "/r", "CORPUS": "/c", "SEQ": "/s.csv", "CORPUS_STATS": "/cs.pkl"}
        with pytest.MonkeyPatch.context() as mp:
            for k, v in env.items():
                mp.setenv(k, v)
            cfg = rp.load_config(REPO / "configs" / name)
        for step, build in rp.STEP_ARGS.items():
            assert build(cfg) == build(PROD), f"{name} changes the {step} settings"
        assert cfg["surface"]["coverage"] == PROD["surface"]["coverage"]
        assert cfg["enriching"]["enrichers"] == PROD["enriching"]["enrichers"]
        assert not rp.check_retired(cfg)


def test_merge_config():
    base = {"a": {"x": 1, "y": 2}, "l": [1, 2], "b": {"z": 3}}
    out = rp.merge_config(base, {"a": {"y": 5}, "l": [9], "b": None})
    assert out == {"a": {"x": 1, "y": 5}, "l": [9], "b": {"z": 3}}


def test_retired_features_are_refused():
    assert rp.check_retired({"regions": {"enabled": True}})
    assert rp.check_retired({"post": {"blacklist": {"enabled": True}}})
    assert rp.check_retired({"surface": {"method": "containment"}})
    assert not rp.check_retired({"regions": {"enabled": False}})


def test_corpus_launcher_has_no_threshold_literals():
    sh = (REPO / "scripts/corpus_run/run_corpus.sh").read_text(encoding="utf-8")
    code = "\n".join(line for line in sh.splitlines() if not line.lstrip().startswith("#"))
    flags = ("threshold", "tau", "coverage", "min-norm-lev", "window", "margin", "gap", "anchor")
    hits = re.findall(r"--(?:%s)\S*\s+[0-9.]+" % "|".join(flags), code)
    assert not hits, f"run_corpus.sh sets method values itself: {hits}"
