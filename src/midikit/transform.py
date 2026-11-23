"""Deterministic transforms: tone-matching, modal recolouring, melodic operations,
splicing and layer swapping. Every function returns a new Piece (plus an info dict
where there is something to report); nothing modifies its input."""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np

from .analysis import Analysis, Corpus
from .harmony import chord_pitches
from .io import Note, Piece
from .theory import MODES, PC_NAMES, mode_parent


# ---------------------------------------------------------------- pitch helpers
def fold(semitones: int) -> int:
    """Smallest move for a pitch-class shift: -6..+5 semitones."""
    return (semitones + 6) % 12 - 6


def scale_position(pitch: int, center: int, mode: str) -> tuple[int, int]:
    """(scale step index counted in whole octaves*7, chromatic remainder above that step)."""
    scale = MODES[mode]
    rel = pitch - center
    octave, semis = rel // 12, rel % 12
    below = max(i for i, s in enumerate(scale) if s <= semis)
    return octave * 7 + below, semis - scale[below]


def scale_pitch(index: int, center: int, mode: str, remainder: int = 0) -> int:
    scale = MODES[mode]
    return center + (index // 7) * 12 + scale[index % 7] + remainder


def _map(piece: Piece, fn, which=None, layers: list[str] | None = None) -> Piece:
    notes = []
    for i, n in enumerate(piece.notes):
        if which is None or (layers is not None and layers[i] in which):
            p = int(fn(n))
            notes.append(replace(n, pitch=min(127, max(0, p))))
        else:
            notes.append(n)
    return piece.copy(notes=sorted(notes))


# ---------------------------------------------------------------- tone matching
def transpose(piece: Piece, semitones: int) -> Piece:
    return _map(piece, lambda n: n.pitch + semitones)


def match_frame(src: Analysis, target: Analysis, relation: str = "same") -> tuple[Piece, dict]:
    """Transpose `src` into the tonal frame of `target`.

    relation: "same"      -> same tonal center
              "collection"-> same pitch collection (centers may differ, e.g. F lydian next to A aeolian)
              "fifth_up" / "fifth_down" -> collection a fifth away, for smooth succession
    The move is always the smallest one (at most a tritone) so the register is kept.
    """
    if relation == "same":
        shift = fold(target.tonal.center - src.tonal.center)
    else:
        goal = target.tonal.parent + {"collection": 0, "fifth_up": 7, "fifth_down": 5}[relation]
        shift = fold(goal - src.tonal.parent)
    info = {"semitones": shift, "relation": relation,
            "from": src.tonal.key_label, "target": target.tonal.key_label,
            "result": f"{PC_NAMES[(src.tonal.center + shift) % 12]} {src.tonal.mode}"}
    return transpose(src.piece, shift), info


def best_fit_transposition(src: Analysis, target: Analysis) -> tuple[Piece, dict]:
    """Transposition of `src` whose note content correlates best with `target`'s.
    Useful when either center is uncertain: it needs no center at all."""
    a, b = np.array(src.tonal.profile_abs), np.array(target.tonal.profile_abs)
    scores = [float(np.corrcoef(np.roll(a, t), b)[0, 1]) for t in range(12)]
    best = int(np.argmax(scores))
    shift = fold(best)
    return transpose(src.piece, shift), {"semitones": shift, "correlation": round(scores[best], 3),
                                         "all": [round(s, 3) for s in scores]}


def recolor(a: Analysis, to_mode: str) -> tuple[Piece, dict]:
    """Change mode while keeping the center: each scale degree moves to the same degree
    of the new mode (lydian -> ionian lowers every #4 to 4). Chromatic notes keep their
    distance from the degree below them."""
    if to_mode not in MODES:
        raise ValueError(f"unknown mode {to_mode!r}")
    c, frm = a.tonal.center, a.tonal.mode
    changed = 0

    def fn(n: Note) -> int:
        nonlocal changed
        idx, rem = scale_position(n.pitch, c, frm)
        p = scale_pitch(idx, c, to_mode, rem)
        changed += p != n.pitch
        return p

    out = _map(a.piece, fn)
    return out, {"center": PC_NAMES[c], "from_mode": frm, "to_mode": to_mode, "notes_changed": changed,
                 "collection": f"{PC_NAMES[mode_parent(c, to_mode)]}-dia"}


def diatonic_transpose(a: Analysis, steps: int) -> Piece:
    """Move every note by scale steps inside the piece's own mode (stays in the collection)."""
    c, m = a.tonal.center, a.tonal.mode

    def fn(n: Note) -> int:
        idx, rem = scale_position(n.pitch, c, m)
        return scale_pitch(idx + steps, c, m, rem)

    return _map(a.piece, fn)


# ---------------------------------------------------------------- melodic / rhythmic
def invert_melody(a: Analysis, axis: int | None = None) -> Piece:
    """Diatonic inversion of the melody layer around `axis` (default: its first note)."""
    mel = a.layer("melody")
    if not mel:
        return a.piece.copy()
    c, m = a.tonal.center, a.tonal.mode
    ax, _ = scale_position(axis if axis is not None else mel[0].pitch, c, m)

    def fn(n: Note) -> int:
        idx, rem = scale_position(n.pitch, c, m)
        return scale_pitch(2 * ax - idx, c, m, -rem)

    return _map(a.piece, fn, {"melody"}, a.layers)


def retrograde_melody(a: Analysis) -> Piece:
    """Reverse the melody layer in time; harmony and bass stay put."""
    idx = [i for i, l in enumerate(a.layers) if l == "melody"]
    if not idx:
        return a.piece.copy()
    mel = [a.piece.notes[i] for i in idx]
    lo, hi = min(n.onset for n in mel), max(n.end for n in mel)
    notes = [n for i, n in enumerate(a.piece.notes) if a.layers[i] != "melody"]
    notes += [replace(n, onset=lo + hi - n.end) for n in mel]
    return a.piece.copy(notes=sorted(notes))


def scale_time(piece: Piece, factor: float) -> Piece:
    """Augmentation (factor 2) or diminution (factor 0.5)."""
    notes = [replace(n, onset=int(round(n.onset * factor)), dur=max(1, int(round(n.dur * factor)))) for n in piece.notes]
    return piece.copy(notes=sorted(notes), end_tick=int(round(piece.length_ticks * factor)), other_events=[])


def reregister(a: Analysis, layer: str, octaves: int) -> Piece:
    return _map(a.piece, lambda n: n.pitch + 12 * octaves, {layer}, a.layers)


# ---------------------------------------------------------------- strums
def strum_library(corpus: Corpus) -> list[dict]:
    """Every strummed chord in the corpus as (direction, per-step delay in ticks, velocity shape)."""
    lib = []
    for a in corpus:
        for e in a.events:
            if e.strum and len(e.idx) >= 3:
                v = np.array(e.velocities, dtype=float)
                lib.append({"piece": a.id, "direction": e.strum, "size": len(e.idx),
                            "step": e.spread / (len(e.idx) - 1) * 96 / a.piece.tpb,
                            "vel_shape": (v - v.mean()).round(1).tolist()})
    return lib


def restrum(a: Analysis, corpus: Corpus | None = None, direction: str | None = None,
            step_ticks: float | None = None, seed: int = 0) -> tuple[Piece, dict]:
    """Roll every block chord the way the composer rolls them: timing is drawn from the
    corpus strum library unless `step_ticks` is given."""
    rng = random.Random(seed)
    lib = strum_library(corpus) if corpus is not None else []
    if direction:
        lib = [s for s in lib if s["direction"] == direction] or lib
    notes = list(a.piece.notes)
    done = 0
    for e in a.events:
        if len(e.idx) < 3:
            continue
        pick = rng.choice(lib) if lib else {"direction": direction or "up", "step": 3.0}
        step = (step_ticks if step_ticks is not None else pick["step"]) * a.piece.tpb / 96
        d = direction or pick["direction"]
        order = sorted(e.idx, key=lambda i: notes[i].pitch, reverse=(d == "down"))
        for k, i in enumerate(order):
            n = a.piece.notes[i]
            off = min(int(round(k * step)), max(n.dur - 1, 0), a.meter.grid - 1)
            notes[i] = replace(n, onset=e.onset + off, dur=max(1, n.end - (e.onset + off)))
        done += 1
    return a.piece.copy(notes=sorted(notes)), {"chords_strummed": done, "direction": direction or "corpus", "seed": seed}


# ---------------------------------------------------------------- splicing
def slice_bars(a: Analysis, first: int, last: int) -> Piece:
    """Bars first..last (1-based, inclusive). Notes starting inside are kept and cut at the end."""
    bar = a.meter.bar_ticks
    lo, hi = (first - 1) * bar, min(last, a.bars) * bar
    notes = [replace(n, onset=n.onset - lo, dur=min(n.dur, hi - n.onset)) for n in a.piece.notes if lo <= n.onset < hi]
    return a.piece.copy(notes=sorted(notes), end_tick=hi - lo, other_events=[],
                        time_sigs=[(0, a.meter.num, a.meter.den)])


def splice(parts: list[Piece], piece_id: str = "splice") -> Piece:
    """Join pieces end to end (each is rounded up to its own clip length)."""
    tpb = parts[0].tpb
    notes: list[Note] = []
    pos = 0
    for p in parts:
        if p.tpb != tpb:
            raise ValueError("pieces use different tick resolutions")
        notes += [replace(n, onset=n.onset + pos) for n in p.notes]
        pos += p.length_ticks
    return Piece(piece_id, tpb, sorted(notes), list(parts[0].time_sigs[:1]), pos)


def loop_to(piece: Piece, length_ticks: int) -> Piece:
    """Repeat or trim a clip to an exact length."""
    span = piece.length_ticks
    notes: list[Note] = []
    pos = 0
    while pos < length_ticks and span > 0:
        notes += [replace(n, onset=n.onset + pos, dur=min(n.dur, length_ticks - n.onset - pos))
                  for n in piece.notes if n.onset + pos < length_ticks]
        pos += span
    return piece.copy(notes=sorted(notes), end_tick=length_ticks, other_events=[])


# ---------------------------------------------------------------- layer swap
def chord_at(a: Analysis, tick: int):
    for ch in a.chords:
        if ch.start <= tick < ch.end:
            return ch
    return None


def layer_swap(melody_from: Analysis, harmony_from: Analysis, fix_clashes: bool = True) -> tuple[Piece, dict]:
    """Melody of one piece over the harmony and bass of another.

    The melody is transposed to the harmony's center, recoloured to its mode, looped or
    trimmed to its length, then checked on strong beats: a melody note a semitone above a
    chord tone (the harshest clash) is moved to the nearest chord tone.
    """
    A, B = melody_from, harmony_from
    if A.meter.label != B.meter.label:
        raise ValueError(f"meters differ ({A.meter.label} vs {B.meter.label}); layer swap needs the same meter")
    if A.piece.tpb != B.piece.tpb:
        raise ValueError("pieces use different tick resolutions")
    shift = fold(B.tonal.center - A.tonal.center)
    c = B.tonal.center
    mel = []
    for n in A.layer("melody"):
        idx, rem = scale_position(n.pitch + shift, c, A.tonal.mode)
        mel.append(replace(n, pitch=scale_pitch(idx, c, B.tonal.mode, rem)))
    if not mel:
        raise ValueError(f"piece {A.id} has no melody layer")
    mel_clip = loop_to(Piece("m", A.piece.tpb, mel, end_tick=A.bars * A.meter.bar_ticks), B.bars * B.meter.bar_ticks)
    fixes = []
    out_mel = []
    beat = B.meter.beat_ticks
    for n in mel_clip.notes:
        ch = chord_at(B, n.onset)
        if fix_clashes and ch is not None and n.onset % beat == 0 and n.dur >= beat // 2:
            tones = set(chord_pitches(ch.root, ch.quality)) | set(ch.pcs)
            pc = n.pitch % 12
            if pc not in tones and (pc - 1) % 12 in tones:
                cands = [n.pitch + d for d in (-1, 1, -2, 2, -3, 3) if (n.pitch + d) % 12 in tones]
                if cands:
                    fixes.append({"tick": n.onset, "from": n.pitch, "to": cands[0]})
                    n = replace(n, pitch=cands[0])
        out_mel.append(n)
    backing = [n for n, l in zip(B.piece.notes, B.layers) if l != "melody"]
    piece = Piece(f"{A.id}-over-{B.id}", B.piece.tpb, sorted(backing + out_mel),
                  [(0, B.meter.num, B.meter.den)], B.bars * B.meter.bar_ticks)
    info = {"melody_from": A.id, "harmony_from": B.id, "melody_shift": shift,
            "melody_mode": f"{A.tonal.mode} -> {B.tonal.mode}", "frame": B.tonal.key_label,
            "clash_fixes": len(fixes), "fixes": fixes[:20]}
    return piece, info
