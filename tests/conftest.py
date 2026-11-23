from pathlib import Path

import pytest

from midikit.analysis import analyze_piece, build_corpus
from midikit.io import Note, Piece
from midikit.similarity import compute_relations

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def corpus():
    return build_corpus(ROOT, use_cache=False)


@pytest.fixture(scope="session")
def relations(corpus):
    return compute_relations(corpus)


def make_piece(chords, melody, tpb=96, pid="t"):
    """chords: list of (root_pitch, [intervals]) one per 4/4 bar; melody: list of (beat, pitch, beats)."""
    notes = []
    for b, (root, ivs) in enumerate(chords):
        t = b * 4 * tpb
        notes.append(Note(t, root - 12, 4 * tpb, 80))
        notes += [Note(t, root + i, 4 * tpb, 70) for i in ivs]
    notes += [Note(int(s * tpb), p, int(d * tpb), 100) for s, p, d in melody]
    return Piece(pid, tpb, sorted(notes), [(0, 4, 4)], len(chords) * 4 * tpb)


@pytest.fixture()
def f_lydian():
    # F - G - Em - F, melody leaning on B natural (#4)
    p = make_piece([(53, [0, 4, 7]), (55, [0, 4, 7]), (52, [0, 3, 7]), (53, [0, 4, 7])],
                   [(0, 72, 1), (1, 71, 1), (2, 69, 2), (4, 71, 2), (6, 74, 2), (8, 71, 2), (10, 67, 2), (12, 71, 1), (13, 72, 3)])
    return analyze_piece(p)


@pytest.fixture()
def c_ionian():
    p = make_piece([(48, [0, 4, 7]), (53, [0, 4, 7]), (55, [0, 4, 7]), (48, [0, 4, 7])],
                   [(0, 76, 2), (2, 74, 2), (4, 77, 2), (6, 76, 2), (8, 74, 2), (10, 71, 2), (12, 72, 4)])
    return analyze_piece(p)
