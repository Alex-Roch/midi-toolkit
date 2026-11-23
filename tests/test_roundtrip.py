from midikit.io import Note, Piece, list_corpus, load_midi, save_midi

from conftest import ROOT


def test_every_corpus_file_round_trips(tmp_path):
    paths = list_corpus(ROOT / "corpus" / "raw")
    assert len(paths) > 200
    for p in paths:
        a = load_midi(p)
        b = load_midi(save_midi(a, tmp_path / p.name))
        assert a.notes == b.notes, p.name
        assert (a.tpb, a.end_tick, a.time_sigs) == (b.tpb, b.end_tick, b.time_sigs), p.name


def test_awkward_notes_round_trip(tmp_path):
    notes = sorted([
        Note(0, 60, 96, 100), Note(48, 60, 96, 90),        # same pitch overlapping itself
        Note(96, 64, 0, 80),                               # zero-length
        Note(96, 67, 10, 1, release_velocity=0),
        Note(192, 60, 5, 127), Note(197, 60, 5, 127),      # re-struck on the tick the last one ends
    ])
    p = Piece("x", 480, notes, [(0, 6, 8)], 1440)
    q = load_midi(save_midi(p, tmp_path / "x.mid"))
    # overlapping same-pitch notes pair first-in-first-out, as in the loader
    assert sorted((n.onset, n.pitch, n.velocity) for n in q.notes) == sorted((n.onset, n.pitch, n.velocity) for n in notes)
    assert sum(n.dur for n in q.notes) == sum(n.dur for n in notes)
    assert q.time_sigs == [(0, 6, 8)] and q.end_tick == 1440 and q.tpb == 480
    r = load_midi(save_midi(q, tmp_path / "y.mid"))
    assert r.notes == q.notes


def test_originals_are_not_modified():
    import hashlib
    paths = list_corpus(ROOT / "corpus" / "raw")[:20]
    before = [hashlib.sha1(p.read_bytes()).hexdigest() for p in paths]
    for p in paths:
        load_midi(p)
    assert before == [hashlib.sha1(p.read_bytes()).hexdigest() for p in paths]
