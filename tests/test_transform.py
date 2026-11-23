from midikit import transform as T
from midikit.analysis import analyze_piece
from midikit.theory import MODES
from midikit.validate import longest_shared_run, validate


def pitches(p):
    return [(n.onset, n.pitch, n.dur) for n in p.notes]


def test_transpose_keeps_rhythm_and_is_reversible(corpus):
    a = corpus["17"]
    up = T.transpose(a.piece, 5)
    assert [(n.onset, n.dur, n.velocity) for n in sorted(up.notes, key=lambda n: (n.onset, n.pitch))] == \
           [(n.onset, n.dur, n.velocity) for n in sorted(a.piece.notes, key=lambda n: (n.onset, n.pitch))]
    assert sorted(pitches(T.transpose(up, -5))) == sorted(pitches(a.piece))
    assert a.piece.notes[0].pitch == corpus["17"].piece.notes[0].pitch       # input untouched


def test_match_frame(corpus):
    a, b = corpus["17"], corpus["3"]
    piece, info = T.match_frame(a, b)
    assert (a.tonal.center + info["semitones"]) % 12 == b.tonal.center and -6 <= info["semitones"] <= 5
    _, info = T.match_frame(a, b, "collection")
    assert (a.tonal.parent + info["semitones"]) % 12 == b.tonal.parent
    _, info = T.match_frame(a, b, "fifth_up")
    assert (a.tonal.parent + info["semitones"]) % 12 == (b.tonal.parent + 7) % 12
    _, info = T.best_fit_transposition(a, a)
    assert info["semitones"] == 0 and info["correlation"] > 0.999


def test_recolor_lydian_to_ionian_only_moves_the_fourth(f_lydian):
    piece, info = T.recolor(f_lydian, "ionian")
    changed = [(x.pitch, y.pitch) for x, y in zip(sorted(f_lydian.piece.notes), sorted(piece.notes)) if x.pitch != y.pitch]
    assert changed and all(x % 12 == 11 and y % 12 == 10 for x, y in changed)      # B -> Bb
    assert info["notes_changed"] == len(changed) and info["collection"] == "F-dia"
    back = analyze_piece(piece, {"center": 5, "mode": "ionian"})
    assert sorted(pitches(T.recolor(back, "lydian")[0])) == sorted(pitches(f_lydian.piece))


def test_diatonic_transpose_stays_in_the_mode(f_lydian):
    scale = {(5 + s) % 12 for s in MODES["lydian"]}
    for steps in (-3, 1, 2, 9):
        assert {n.pitch % 12 for n in T.diatonic_transpose(f_lydian, steps).notes} <= scale
    assert sorted(pitches(T.diatonic_transpose(f_lydian, 7))) == sorted((o, p + 12, d) for o, p, d in pitches(f_lydian.piece))


def test_melody_operations_are_involutions(f_lydian):
    inv = T.invert_melody(f_lydian)
    assert sorted(pitches(inv)) != sorted(pitches(f_lydian.piece))
    again = analyze_piece(inv, {"center": 5, "mode": "lydian"})
    again.layers = [("melody" if (n.velocity == 100) else l) for n, l in zip(again.piece.notes, again.layers)]
    assert sorted(pitches(T.invert_melody(again, axis=72))) == sorted(pitches(f_lydian.piece))
    ret = T.retrograde_melody(f_lydian)
    assert len(ret.notes) == len(f_lydian.piece.notes)
    assert sorted(n.dur for n in ret.notes) == sorted(n.dur for n in f_lydian.piece.notes)
    assert ret.length_ticks == f_lydian.piece.length_ticks


def test_scale_time(corpus):
    a = corpus["17"]
    slow = T.scale_time(a.piece, 2)
    assert slow.length_ticks == 2 * a.piece.length_ticks
    assert sorted(pitches(T.scale_time(slow, 0.5))) == sorted(pitches(a.piece))


def test_slice_and_splice_rebuild_the_piece(corpus):
    a = corpus["3"]
    parts = [T.slice_bars(a, 1, 3), T.slice_bars(a, 4, a.bars)]
    whole = T.splice(parts)
    assert whole.length_ticks == a.piece.length_ticks
    assert sorted((n.onset, n.pitch) for n in whole.notes) == sorted((n.onset, n.pitch) for n in a.piece.notes)
    assert T.loop_to(parts[0], 5 * a.meter.bar_ticks).length_ticks == 5 * a.meter.bar_ticks


def test_layer_swap(corpus):
    a, b = corpus["17"], corpus["28"]
    piece, info = T.layer_swap(a, b)
    assert piece.length_ticks == b.piece.length_ticks
    backing = sorted((n.onset, n.pitch) for n, l in zip(b.piece.notes, b.layers) if l != "melody")
    assert all(x in sorted((n.onset, n.pitch) for n in piece.notes) for x in backing)
    res = analyze_piece(piece, {"center": b.tonal.center, "mode": b.tonal.mode})
    assert validate(res, corpus)["ok"] and res.tonal.out_of_collection <= 0.05
    assert info["frame"] == b.tonal.key_label


def test_restrum_is_seeded(corpus):
    a = corpus["5"]
    p1, i1 = T.restrum(a, corpus, seed=3)
    p2, _ = T.restrum(a, corpus, seed=3)
    p3, _ = T.restrum(a, corpus, seed=4)
    assert p1.notes == p2.notes and p1.notes != p3.notes and i1["chords_strummed"] > 0
    assert sorted(n.pitch for n in p1.notes) == sorted(n.pitch for n in a.piece.notes)
    assert all(n.dur > 0 for n in p1.notes)


def test_longest_shared_run():
    assert longest_shared_run([1, 2, 3, 4, 9], [7, 2, 3, 4, 8]) == 3
    assert longest_shared_run([], [1]) == 0
