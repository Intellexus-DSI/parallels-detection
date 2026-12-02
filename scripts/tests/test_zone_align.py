"""zone_align.align: in-order local runs, repeated extraction, tau floor."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))
from zone_align import align  # noqa: E402


def test_single_diagonal_run():
    S = np.full((5, 5), 0.3)
    for i in range(5):
        S[i, i] = 0.9
    assert sorted(align(S, tau=0.65, gap=0.02, min_score=0.05)) == [(i, i) for i in range(5)]


def test_reordered_blocks_both_found():
    # block 1: A0-2 <-> B3-5, block 2: A3-5 <-> B0-2 (B reorders A's blocks)
    S = np.full((6, 6), 0.3)
    for k in range(3):
        S[k, 3 + k] = 0.9
        S[3 + k, k] = 0.85
    got = sorted(align(S, tau=0.65, gap=0.02, min_score=0.05))
    assert got == [(0, 3), (1, 4), (2, 5), (3, 0), (4, 1), (5, 2)]


def test_tau_floor_excludes_weak_rows():
    S = np.full((3, 3), 0.3)
    S[0, 0], S[1, 1], S[2, 2] = 0.9, 0.60, 0.9     # middle row below tau 0.65
    got = align(S, tau=0.65, gap=0.02, min_score=0.05)
    assert (1, 1) not in got and (0, 0) in got and (2, 2) in got


from zone_align import nlev, select_zones  # noqa: E402


def test_nlev_matches_detector_definition():
    assert nlev("a b c d", "a b c d") == 0.0
    assert nlev("a/b c d", "a b x d") == 0.25          # '/' splits syllables
    assert nlev("", "a") == 1.0


def _z(pair, s):
    return {"file_id_a": pair[0], "file_id_b": pair[1], "strength": s}


def test_select_zones_floor_plus_top_n_per_pair():
    zones = [_z(("A", "B"), "0.60"), _z(("A", "B"), "0.10"), _z(("A", "B"), "0.05"),
             _z(("C", "D"), "0.20"), _z(("C", "D"), "0.15"), _z(("C", "D"), "0.12")]
    keep, ranked = select_zones(zones, min_strength=0.25, keep_top=2)
    assert ranked
    # A-B: 0.60 by floor, 0.10 by rank; C-D: two strongest by rank only
    assert keep == {0, 1, 3, 4}


def test_select_zones_unranked_keeps_all():
    zones = [_z(("A", "B"), ""), _z(("A", "B"), "")]
    keep, ranked = select_zones(zones, 0.25, 1)
    assert keep == {0, 1} and not ranked


from zone_align import shared_run, vocab_overlap  # noqa: E402


def test_shared_run_finds_quoted_lemma():
    run, short = shared_run("de bzhin gshegs pa'i snying po", "zhes bya ba ni de bzhin gshegs pa'i snying po ste")
    assert run == 6 and short == 6          # de bzhin gshegs pa'i snying po


def test_vocab_overlap():
    assert vocab_overlap("a b c", "a b c") == 1.0
    assert vocab_overlap("a b", "c d") == 0.0
    assert abs(vocab_overlap("a/b c", "a b d") - 0.5) < 1e-9
