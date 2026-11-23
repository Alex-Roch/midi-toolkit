"""Per-piece features and the derived, key-independent views used for similarity."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .analysis import Analysis
from .theory import PC_NAMES


def max_polyphony(a: Analysis) -> int:
    ev = sorted([(n.onset, 1) for n in a.piece.notes] + [(n.end, -1) for n in a.piece.notes])
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def melody_intervals(a: Analysis) -> list[int]:
    line = a.melody_line()
    return [int(np.clip(b.pitch - x.pitch, -12, 12)) for x, b in zip(line, line[1:])]


def chord_sequence(a: Analysis, simple: bool = True) -> list[str]:
    return [c.base_label if simple else c.label for c in a.chords if c.quality != "note"]


def onset_histogram(a: Analysis, bins: int = 16) -> np.ndarray:
    """Where in the bar things are struck (16 bins regardless of meter)."""
    h = np.zeros(bins)
    bar = a.meter.bar_ticks
    for e in a.events:
        h[min(bins - 1, int((e.q_onset % bar) / bar * bins))] += 1
    return h / h.sum() if h.sum() else h


def piece_features(a: Analysis) -> dict:
    t = a.tonal
    notes = a.piece.notes
    pitches = [n.pitch for n in notes]
    mel = a.melody_line()
    iv = melody_intervals(a)
    steps = sum(1 for i in iv if 0 < abs(i) <= 2)
    moves = sum(1 for i in iv if i != 0)
    beat = a.meter.beat_ticks
    off_beat = sum(1 for e in a.events if e.q_onset % beat != 0)
    seq = chord_sequence(a)
    vocab = Counter()
    for c in a.chords:
        if c.quality != "note":
            vocab[c.base_label] += c.end - c.start
    total = sum(vocab.values()) or 1
    vels = [n.velocity for n in notes]
    return {
        "id": a.id,
        "bars": a.bars,
        "meter": a.meter.label,
        "center": PC_NAMES[t.center],
        "mode": t.mode,
        "mode_alternatives": "/".join(t.mode_alternatives),
        "collection": f"{PC_NAMES[t.parent]}-dia",
        "confidence": t.confidence,
        "alt": f"{PC_NAMES[t.alt_center]} {t.alt_mode}",
        "lydian_index": t.lydian_index,
        "out_of_collection": t.out_of_collection,
        "pitch_classes": t.n_pcs,
        "label_source": t.source,
        "notes": len(notes),
        "max_polyphony": max_polyphony(a),
        "low": min(pitches), "high": max(pitches),
        "melody_low": min((n.pitch for n in mel), default=0),
        "melody_high": max((n.pitch for n in mel), default=0),
        "melody_mean": round(float(np.mean([n.pitch for n in mel])), 1) if mel else 0.0,
        "step_ratio": round(steps / moves, 3) if moves else 0.0,
        "density": round(len(a.events) / (a.piece.length_ticks / a.piece.tpb), 3),
        "offbeat_share": round(off_beat / max(len(a.events), 1), 3),
        "chords_per_bar": round(len(seq) / a.bars, 2),
        "top_chords": " ".join(k for k, _ in vocab.most_common(5)),
        "opening": " ".join(seq[:6]),
        "tonic_share": round(sum(v for k, v in vocab.items() if k.startswith("0") and not k.startswith("0s")) / total, 3),
        "texture": a.texture["texture"],
        "strum_share": a.texture["strum_share"],
        "melody_independence": a.texture["melody_independence"],
        "entry": a.quant["entry"],
        "on_grid": a.quant["on_grid"],
        "velocity_mean": round(float(np.mean(vels)), 1),
        "velocity_sd": round(float(np.std(vels)), 1),
        "anomalies": "; ".join(a.piece.anomalies),
    }
