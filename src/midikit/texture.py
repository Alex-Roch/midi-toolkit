"""Texture: onset grouping into chord events, strum detection, layer separation."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .io import Note, Piece
from .meter import Meter, snap

LAYERS = ("melody", "harmony", "bass")


@dataclass
class Event:
    """Notes struck (nearly) together: a single note, a block chord or a strum."""
    onset: int                      # earliest onset, ticks
    q_onset: int                    # onset snapped to the 1/16 grid
    idx: list[int]                  # indices into piece.notes, ordered by onset then pitch
    spread: int = 0                 # ticks between first and last onset
    strum: str = ""                 # "up", "down" or ""
    offsets: list[int] = field(default_factory=list)      # per-note onset offset, low pitch -> high
    velocities: list[int] = field(default_factory=list)   # per-note velocity, low pitch -> high


def group_onsets(piece: Piece, meter: Meter) -> list[Event]:
    """Chain notes whose onsets are within 1/12 beat of each other.

    The window is in ticks (fractions of a beat), never milliseconds: the corpus
    has no tempo. A group never spans a sixteenth note or more.
    """
    gap = max(1, piece.tpb // 12)
    max_spread = meter.grid - 1
    order = sorted(range(len(piece.notes)), key=lambda i: (piece.notes[i].onset, piece.notes[i].pitch))
    groups: list[list[int]] = []
    for i in order:
        n = piece.notes[i]
        if groups:
            first = piece.notes[groups[-1][0]].onset
            last = piece.notes[groups[-1][-1]].onset
            if n.onset - last <= gap and n.onset - first <= max_spread:
                groups[-1].append(i)
                continue
        groups.append([i])
    events = []
    for g in groups:
        ns = [piece.notes[i] for i in g]
        onset = ns[0].onset
        by_pitch = sorted(ns, key=lambda n: n.pitch)
        offsets = [n.onset - onset for n in by_pitch]
        spread = max(offsets)
        strum = ""
        if len(ns) >= 3 and spread > 0:
            diffs = np.diff(offsets)
            if (diffs >= 0).all() and (diffs > 0).sum() >= len(ns) // 2:
                strum = "up"
            elif (diffs <= 0).all() and (diffs < 0).sum() >= len(ns) // 2:
                strum = "down"
        events.append(Event(onset, snap(onset, meter.grid), g, spread, strum,
                            offsets, [n.velocity for n in by_pitch]))
    return events


def separate_layers(piece: Piece, events: list[Event], melody_floor: int | None = None) -> list[str]:
    """Label every note 'melody', 'harmony' or 'bass'.

    melody: the highest sounding note at the moment it is struck (skyline), unless it
            sits far below the running melody line (a chord top exposed while the
            melody rests).
    bass:   the lowest sounding note at the moment it is struck, within the low register.
    The rest is harmony. `melody_floor` (from overrides.yaml) pins the split point.
    """
    notes = piece.notes
    if not notes:
        return []
    pitches = np.array([n.pitch for n in notes])
    low = np.percentile(pitches, 10)
    bass_ceiling = min(59, low + 12)
    layers = ["harmony"] * len(notes)
    sounding_cache: dict[int, list[int]] = {}
    by_onset = sorted(range(len(notes)), key=lambda i: notes[i].onset)

    def sounding(ev: Event) -> list[int]:
        t0, t1 = ev.onset, ev.onset + ev.spread
        if ev.onset not in sounding_cache:
            sounding_cache[ev.onset] = [i for i in by_onset if notes[i].onset <= t1 and notes[i].end > t0]
        return sounding_cache[ev.onset]

    candidates: list[int] = []
    for ev in events:
        snd = sounding(ev)
        hi = max(notes[i].pitch for i in snd)
        lo = min(notes[i].pitch for i in snd)
        top = max(ev.idx, key=lambda i: notes[i].pitch)
        bottom = min(ev.idx, key=lambda i: notes[i].pitch)
        if notes[bottom].pitch == lo and notes[bottom].pitch <= bass_ceiling and (len(snd) > 1 or notes[bottom].pitch < 48):
            layers[bottom] = "bass"
        if top != bottom or layers[bottom] != "bass":
            if notes[top].pitch == hi and (melody_floor is None or notes[top].pitch >= melody_floor):
                candidates.append(top)
    if melody_floor is None and candidates:
        # continuity: drop candidates more than an octave below the local melody line
        cp = np.array([notes[i].pitch for i in candidates], dtype=float)
        for k, i in enumerate(candidates):
            window = cp[max(0, k - 4): k + 5]
            if notes[i].pitch < np.median(window) - 12 or notes[i].pitch <= bass_ceiling:
                continue
            layers[i] = "melody"
    else:
        for i in candidates:
            layers[i] = "melody"
    return layers


def texture_stats(piece: Piece, events: list[Event], layers: list[str], meter: Meter) -> dict:
    """Share of chord events that are strummed/blocked, and how melodic the top line is."""
    chords = [e for e in events if len(e.idx) >= 3]
    strums = [e for e in chords if e.strum]
    mel = [i for i, l in enumerate(layers) if l == "melody"]
    ev_of = {i: e for e in events for i in e.idx}
    solo_mel = [i for i in mel if len(ev_of[i].idx) <= 2]
    n_ev = max(len(events), 1)
    singles = [e for e in events if len(e.idx) == 1]
    if not chords and len(singles) == len(events):
        tag = "single-line"
    elif len(strums) >= 0.4 * max(len(chords), 1) and chords:
        tag = "strum"
    elif len(singles) >= 0.75 * n_ev:
        tag = "arpeggio" if not solo_mel or len(solo_mel) < 0.3 * len(singles) else "melody+chords"
    elif solo_mel and len(solo_mel) >= 0.25 * n_ev:
        tag = "melody+chords"
    else:
        tag = "block"
    return {
        "n_events": len(events),
        "chord_events": len(chords),
        "strum_share": round(len(strums) / max(len(chords), 1), 3),
        "strum_up": sum(e.strum == "up" for e in strums),
        "strum_down": sum(e.strum == "down" for e in strums),
        "mean_strum_spread": round(float(np.mean([e.spread for e in strums])) if strums else 0.0, 2),
        "melody_notes": len(mel),
        "melody_independence": round(len(solo_mel) / max(len(mel), 1), 3),
        "texture": tag,
    }


def layer_notes(piece: Piece, layers: list[str], layer: str) -> list[Note]:
    return [n for n, l in zip(piece.notes, layers) if l == layer]


def monophonic_line(notes: list[Note], keep: str = "high") -> list[Note]:
    """Reduce a layer to one note per onset (highest or lowest), clipped so notes don't overlap."""
    by_onset: dict[int, Note] = {}
    sign = 1 if keep == "high" else -1
    for n in notes:
        if n.onset not in by_onset or sign * n.pitch > sign * by_onset[n.onset].pitch:
            by_onset[n.onset] = n
    line = [by_onset[t] for t in sorted(by_onset)]
    out = []
    for a, b in zip(line, line[1:] + [None]):
        dur = a.dur if b is None else min(a.dur, b.onset - a.onset)
        out.append(Note(a.onset, a.pitch, dur, a.velocity, a.channel, a.track, a.release_velocity))
    return out
