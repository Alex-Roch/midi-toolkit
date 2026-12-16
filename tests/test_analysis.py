import numpy as np

from midikit.analysis import analyze_piece
from midikit.harmony import label_pcs
from midikit.similarity import near_duplicates
from midikit.theory import MODES, degree_to_semitones, fifths_distance, mode_parent


def w(*pcs):
    v = np.zeros(12)
    for pc in pcs:
        v[pc] = 1
    return v


def test_chord_labels():
    assert label_pcs(w(0, 4, 7), 0)[:2] == (0, "maj")
    assert label_pcs(w(9, 0, 4), 9)[:2] == (9, "min")
    assert label_pcs(w(5, 9, 0, 4), 5)[:2] == (5, "maj7")
    assert label_pcs(w(2, 5, 9, 0), 2)[:2] == (2, "min7")
    assert label_pcs(w(0, 4, 7, 6), 0)[:2] == (0, "add#11")
    assert label_pcs(w(7), 7)[:2] == (7, "note")
    # first inversion: the bass is not the root
    assert label_pcs(w(0, 4, 7), 4)[0] == 0


def test_theory_helpers():
    assert degree_to_semitones("#4") == 6 and degree_to_semitones("b7") == 10
    assert mode_parent(5, "lydian") == 0 and mode_parent(9, "aeolian") == 0 and mode_parent(2, "dorian") == 0
    assert fifths_distance(0, 7) == 1 and fifths_distance(0, 6) == 6 and fifths_distance(0, 5) == 1
    assert all(len(s) == 7 for s in MODES.values())


def test_f_lydian_is_not_called_c_major(f_lydian):
    t = f_lydian.tonal
    assert (t.center_name, t.mode) == ("F", "lydian")
    assert t.parent == 0                       # same notes as C major, different home
    assert t.out_of_collection == 0
    assert t.lydian_index > 0.6
    assert {c.label for c in f_lydian.chords} >= {"0maj", "2maj"}


def test_c_ionian(c_ionian, f_lydian):
    t = c_ionian.tonal
    assert (t.center_name, t.mode) == ("C", "ionian")
    assert t.lydian_index == 0 < f_lydian.tonal.lydian_index


def test_override_wins(c_ionian):
    a = analyze_piece(c_ionian.piece, {"center": 5, "mode": "lydian"})
    assert (a.tonal.center, a.tonal.mode, a.tonal.source, a.tonal.confidence) == (5, "lydian", "override", 1.0)


def test_layers(f_lydian):
    mel = f_lydian.layer("melody")
    assert len(mel) == 9 and min(n.pitch for n in mel) >= 67
    assert all(n.pitch < 48 for n in f_lydian.layer("bass")) and len(f_lydian.layer("bass")) == 4


def test_corpus_is_fully_analysed(corpus):
    assert len(corpus) == 242
    for a in corpus:
        assert len(a.layers) == len(a.piece.notes)
        assert a.chords and 0 <= a.tonal.confidence <= 1 and 0 <= a.tonal.lydian_index <= 1
        assert a.tonal.mode in a.tonal.mode_alternatives or a.tonal.source == "override"
    ragged = [a.id for a in corpus if a.piece.length_ticks % a.meter.bar_ticks]
    assert ragged == ["222", "9999"]           # the two clips that do not end on a barline
    assert "whole number" in corpus["222"].piece.anomalies[0]


def test_relations(corpus, relations):
    n = len(corpus)
    for m in relations.matrices.values():
        assert m.shape == (n, n) and np.allclose(m, m.T) and m.min() >= 0 and m.max() <= 1 + 1e-9
    nb = relations.neighbours("17", 5)
    assert len(nb) == 5 and "17" not in [r["id"] for r in nb]
    assert set(relations.family) == set(corpus.ids)
    pairs = {(d["a"], d["b"]) for d in near_duplicates(corpus)}
    assert ("216", "2162") in pairs


def test_lydian_needs_a_sounding_raised_fourth(corpus):
    """Composer's guidance: a piece with no fourth at all is major, not Lydian."""
    for a in corpus:
        if a.tonal.mode == "lydian" and a.tonal.source == "auto":
            assert a.tonal.profile_rel[6] > 0, a.id
    no_fourth = [a for a in corpus if set(a.tonal.mode_alternatives) >= {"ionian", "lydian"}]
    assert no_fourth and all(a.tonal.mode == "ionian" for a in no_fourth)
