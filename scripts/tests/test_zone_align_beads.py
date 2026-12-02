"""Merged-bead alignment and hole filling in zone_align.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "post"))
from zone_align import align, align_beads, extend_beads, fill_holes, merged_scores  # noqa: E402


def _diag(n, hi=0.9, lo=0.3):
    C = np.full((n, n), lo)
    np.fill_diagonal(C, hi)
    return C


def test_single_beads_match_legacy_align():
    C = _diag(5)
    legacy = sorted(align(C, 0.65, 0.02, 0.05))
    beads = align_beads(C, None, None, None, 0.65, 0.02, 0.05, 0.02, 0.05)
    assert sorted((a, b) for a, b, *_ in beads) == legacy
    assert all(na == nb == 1 and kind == "run" for _, _, na, nb, _, kind in beads)


def test_merged_bead_needs_to_beat_its_parts():
    C11 = np.array([[0.9, 0.3], [0.3, 0.9]])
    C12 = np.array([[0.95], [0.5]])      # merged B barely above the 0.9 single after the penalty? no
    M12, _, _ = merged_scores(C11, C12, None, None, 0.02, 0.05)
    assert M12[0, 0] > -1 and abs(M12[0, 0] - 0.93) < 1e-9
    assert M12[1, 0] == -1               # 0.48 < 0.9: a single pair explains it


def test_phase_shift_uses_one_to_two_bead():
    # A has 2 segments, B has 3: A0 ~ B0, A1 ~ B1+B2 (each half below tau)
    C11 = np.array([[0.90, 0.40, 0.30],
                    [0.35, 0.62, 0.60]])
    C12 = np.array([[0.45, 0.30],
                    [0.40, 0.84]])         # A1 vs B1+B2
    beads = align_beads(C11, C12, None, None, 0.65, 0.02, 0.05, 0.02, 0.05)
    assert (1, 1, 1, 2) in [(a, b, na, nb) for a, b, na, nb, _, _ in beads]
    assert (0, 0, 1, 1) in [(a, b, na, nb) for a, b, na, nb, _, _ in beads]


def test_fill_hole_between_aligned_neighbours():
    # A1 unaligned; A0 ~ B0 and A2 ~ B1; A1 reads as B0+B1 at 0.83
    C11 = np.array([[0.90, 0.30],
                    [0.70, 0.72],
                    [0.30, 0.91]])
    C12 = np.array([[0.40], [0.83], [0.40]])
    C = {(1, 1): C11, (1, 2): C12, (2, 1): None, (2, 2): None}
    beads = [(0, 0, 1, 1, 0.90, "run", None), (2, 1, 1, 1, 0.91, "run", None)]
    assert fill_holes(beads, C, 0.75, 0.02) == [(1, 0, 1, 2, 0.83, "fill", None)]
    # below the floor, or not better than a single reading, nothing is added
    assert fill_holes(beads, {**C, (1, 2): C12 * 0.9}, 0.75, 0.02) == []
    C11b = C11.copy(); C11b[1, 1] = 0.82
    assert fill_holes(beads, {**C, (1, 1): C11b}, 0.75, 0.02) == []


def test_extend_grows_into_unaligned_neighbour_only():
    # A0 ~ B0 (0.80); A1 unaligned; merged A0+A1 ~ B0 = 0.86 (> 0.80 + 0.02)
    C11 = np.array([[0.80, 0.30],
                    [0.60, 0.40],
                    [0.30, 0.90]])
    C21 = np.array([[0.86, 0.20],
                    [0.50, 0.95]])       # A1+A2 ~ B1 would score 0.95 but A2 is aligned
    C = {(1, 1): C11, (1, 2): None, (2, 1): C21, (2, 2): None}
    singles = [(0, 0, 1, 1, 0.80, "run", None), (2, 1, 1, 1, 0.90, "run", None)]
    out = extend_beads(singles, C, 0.02, 0.05)
    assert out[0] == (0, 0, 2, 1, 0.86, "ext", (0, 0, 0.80))
    assert out[1] == (2, 1, 1, 1, 0.90, "run", (2, 1, 0.90))
    # a merge that does not beat the single after the penalty is not taken
    C21b = C21.copy(); C21b[0, 0] = 0.81
    assert extend_beads(singles, {**C, (2, 1): C21b}, 0.02, 0.05)[0][5] == "run"


def test_gate_reason_names_the_gate():
    from types import SimpleNamespace
    from zone_align import gate_reason
    args = SimpleNamespace(min_norm_lev=0.55, lemma_run=5, lemma_frac=0.5, max_vocab_overlap=0.6)
    assert gate_reason("ka kha ga nga ca cha ja", "ka kha ga nga ca cha nya", args) == "verbatim"
    assert gate_reason("ka kha ga nga ca cha ja", "ta tha da na pa pha ba", args) == ""
    # a quoted lemma: shared run of 5 covering half of the shorter side
    assert gate_reason("ka kha ga nga ca cha ja nya ta tha", "ka kha ga nga ca da na pa pha ba ma tsa", args) == "lemma"
