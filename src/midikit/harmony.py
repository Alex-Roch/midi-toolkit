"""Chord segmentation and labelling.

Chords are labelled with an absolute root pitch class; `rel_root` (semitones above
the tonal center) is filled in once the center is known. Labels look like `0maj7`,
`2maj`, `9min7`: unambiguous across modes, unlike Roman numerals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import Piece
from .meter import Meter
from .texture import Event
from .theory import PC_NAMES

# Quality names never start with a digit, so `06` can only be a root, never "0 + 6th chord".
TEMPLATES: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "pow": (0, 7),
    "maj7": (0, 4, 7, 11), "dom7": (0, 4, 7, 10), "min7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10),
    "maj6": (0, 4, 7, 9), "min6": (0, 3, 7, 9),
    "add9": (0, 2, 4, 7), "madd9": (0, 2, 3, 7), "maj9": (0, 2, 4, 7, 11), "min9": (0, 2, 3, 7, 10),
    "dom9": (0, 2, 4, 7, 10), "sus47": (0, 5, 7, 10), "min11": (0, 3, 5, 7, 10),
    "add#11": (0, 4, 6, 7), "maj7#11": (0, 4, 6, 7, 11), "maj69": (0, 2, 4, 7, 9),
}
FAMILY = {
    "maj": "maj", "maj7": "maj", "maj6": "maj", "add9": "maj", "maj9": "maj", "add#11": "maj",
    "maj7#11": "maj", "maj69": "maj", "min": "min", "min7": "min", "min6": "min", "madd9": "min",
    "min9": "min", "min11": "min", "dim": "dim", "m7b5": "dim", "aug": "aug", "sus2": "sus",
    "sus4": "sus", "sus47": "sus", "pow": "pow", "dom7": "dom", "dom9": "dom", "note": "note",
}
ROMAN = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]


@dataclass
class Chord:
    start: int
    end: int
    root: int                 # absolute pitch class
    quality: str
    bass: int                 # absolute pitch class of the lowest sounding note
    pcs: tuple[int, ...]      # pitch classes present (absolute)
    fit: float                # 0..1 template fit
    rel_root: int = 0         # semitones above the tonal center

    @property
    def family(self) -> str:
        return FAMILY.get(self.quality, "other")

    @property
    def label(self) -> str:
        return f"{self.rel_root}{self.quality}"

    @property
    def base_label(self) -> str:
        return f"{self.rel_root}{self.family}"

    @property
    def abs_label(self) -> str:
        slash = f"/{PC_NAMES[self.bass]}" if self.bass != self.root else ""
        return f"{PC_NAMES[self.root]}{self.quality}{slash}"

    @property
    def roman(self) -> str:
        r = ROMAN[self.rel_root]
        if self.family in ("min", "dim"):
            r = r.lower()
        return r + ("" if self.quality in ("maj", "min") else self.quality.removeprefix("min").removeprefix("maj") or self.quality)


def label_pcs(weights: np.ndarray, bass_pc: int | None) -> tuple[int, str, float]:
    """Best (root, quality, fit) for a 12-vector of pitch-class weights."""
    total = weights.sum()
    if total <= 0:
        return 0, "note", 0.0
    w = weights / total
    present = [pc for pc in range(12) if w[pc] > 0.04]
    if len(present) == 1:
        return present[0], "note", 1.0
    best = (-9.0, 0, "maj")
    for root in present:
        for q, tpl in TEMPLATES.items():
            tones = [(root + t) % 12 for t in tpl]
            inside = sum(w[t] for t in tones)
            missing = sum(1 for k, t in enumerate(tones) if w[t] <= 0.04 and k > 0)
            score = inside - 0.7 * (1 - inside) - 0.13 * missing - 0.012 * len(tpl)
            if bass_pc is not None and root == bass_pc:
                score += 0.18
            if score > best[0]:
                best = (score, root, q)
    score, root, q = best
    return root, q, float(max(0.0, min(1.0, (score + 0.7) / 1.7)))


def segment_chords(piece: Piece, events: list[Event], layers: list[str], meter: Meter) -> list[Chord]:
    """Split the piece where the bass moves or a chord is struck, then label each span."""
    notes = piece.notes
    if not notes:
        return []
    end = piece.length_ticks
    cuts = {0}
    for ev in events:
        if len(ev.idx) >= 3 or any(layers[i] == "bass" for i in ev.idx):
            cuts.add(min(ev.q_onset, end))
    cuts = sorted(c for c in cuts if c < end)
    min_len = meter.beat_ticks // 2
    kept = [cuts[0]]
    for c in cuts[1:]:
        if c - kept[-1] >= min_len:
            kept.append(c)
    spans = list(zip(kept, kept[1:] + [end]))
    chords: list[Chord] = []
    for a, b in spans:
        w = np.zeros(12)
        lowest = None
        for n, layer in zip(notes, layers):
            ov = min(n.end, b) - max(n.onset, a)
            # a strum can start a hair before the cut: count notes struck just before it
            if ov <= 0:
                continue
            w[n.pitch % 12] += ov * {"bass": 1.5, "harmony": 1.0, "melody": 0.5}[layer]
            if ov >= min(min_len, (b - a) // 2) and (lowest is None or n.pitch < lowest):
                lowest = n.pitch
        if w.sum() == 0:
            continue
        bass_pc = None if lowest is None else lowest % 12
        root, q, fit = label_pcs(w, bass_pc)
        pcs = tuple(pc for pc in range(12) if w[pc] / w.sum() > 0.04)
        ch = Chord(a, b, root, q, root if bass_pc is None else bass_pc, pcs, round(fit, 3))
        if chords and chords[-1].root == root and chords[-1].quality == q and chords[-1].end == a:
            chords[-1].end = b
            chords[-1].pcs = tuple(sorted(set(chords[-1].pcs) | set(pcs)))
        else:
            chords.append(ch)
    return chords


def chord_pitches(root_pc: int, quality: str) -> list[int]:
    """Pitch classes of a labelled chord."""
    if quality == "note":
        return [root_pc % 12]
    return [(root_pc + t) % 12 for t in TEMPLATES[quality]]
