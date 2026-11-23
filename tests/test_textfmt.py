import pytest

from midikit.harmony import TEMPLATES
from midikit.textfmt import TextFormatError, decode, degree_token, encode, parse, render, to_text_piece, token_pitch


def test_degree_tokens():
    ref = 65                                   # F above middle C
    assert degree_token(65, ref) == "1" and degree_token(71, ref) == "#4" and degree_token(77, ref) == "1'"
    assert degree_token(53, ref) == "1," and degree_token(64, ref) == "7,"
    for p in range(30, 100):
        assert token_pitch(degree_token(p, ref), ref) == p


def test_encode_parse_render_is_exact_for_every_piece(corpus):
    for a in corpus:
        text = encode(a)
        assert render(parse(text)) == text, a.id


def test_decode_preserves_melody_bass_and_chords(corpus):
    for pid in ["3", "17", "28", "106", "230", "9999"]:
        a = corpus[pid]
        tp = to_text_piece(a)
        d = decode(render(tp))
        g = a.meter.grid
        want = []
        for n in a.melody_line():                       # quantized melody, clipped at the next note
            s = round(n.onset / g)
            if want and s <= want[-1][0]:
                continue
            if want and s < want[-1][1]:
                want[-1] = (want[-1][0], s, want[-1][2])
            want.append((s, max(s + 1, round(n.end / g)), n.pitch))
        got = [(n.onset // g, n.end // g, n.pitch) for n, l in zip(d.piece.notes, d.layers) if l == "melody"]
        assert got == [(s, min(e, a.bars * tp.bar_units), p) for s, e, p in want], pid
        for s, e, rel, q, _ in d.chords:
            sounding = {n.pitch % 12 for n, l in zip(d.piece.notes, d.layers)
                        if l == "harmony" and n.onset < e and n.end > s and n.onset >= s}
            assert sounding == {(tp.center + rel + t) % 12 for t in TEMPLATES[q]}, pid
        assert d.piece.length_ticks == a.bars * a.meter.bar_ticks        # text always fills whole bars


def test_errors_name_the_problem():
    head = "# new | center=F mode=lydian | meter=4/4 | bars=1\n"
    with pytest.raises(TextFormatError, match="add up to 12"):
        parse(head + "b1 | M: 1*4 #4*8\n")
    with pytest.raises(TextFormatError, match="unknown chord"):
        parse(head + "b1 | H: 0major*16\n")
    with pytest.raises(TextFormatError, match="bad note token"):
        parse(head + "b1 | M: 8*16\n")
    with pytest.raises(TextFormatError, match="unknown mode"):
        parse("# x | center=F mode=happy | meter=4/4\nb1 | M: 1*16\n")
    with pytest.raises(TextFormatError, match="bars=2"):
        parse("# x | center=F mode=lydian | meter=4/4 | bars=2\nb1 | M: 1*16\n")


def test_ties_and_strums():
    text = ("# new | center=F mode=lydian | meter=4/4 | bars=2 | unit=1/16\n"
            "b1  | H: 0maj7^*16\n    | M: r*12 #4'*4\n    | B: 1,,*16\n"
            "b2  | H: 2maj*16\n    | M: ~*8 5'*8\n    | B: 2,,*16\n")
    d = decode(text)
    mel = [n for n, l in zip(d.piece.notes, d.layers) if l == "melody"]
    assert [(n.onset, n.dur, n.pitch) for n in mel] == [(288, 288, 83), (576, 192, 84)]
    first = sorted(n.onset for n, l in zip(d.piece.notes, d.layers) if l == "harmony" and n.onset < 96)
    assert len(first) == 4 and first[0] == 0 and first[-1] > 0          # rolled upward
    assert render(parse(text)) == text
