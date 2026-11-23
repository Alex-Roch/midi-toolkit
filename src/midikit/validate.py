"""Checks run on every generated or recombined output before it is written."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .analysis import Analysis, Corpus
from .features import chord_sequence, melody_intervals


def corpus_ranges(corpus: Corpus) -> dict:
    lows = [min(n.pitch for n in a.piece.notes) for a in corpus]
    highs = [max(n.pitch for n in a.piece.notes) for a in corpus]
    ooc = [a.tonal.out_of_collection for a in corpus]
    dens = [len(a.events) / max(a.bars, 1) for a in corpus]
    return {"low": min(lows), "high": max(highs), "ooc_max": float(np.percentile(ooc, 98)),
            "density_max": float(max(dens))}


def longest_shared_run(a: list, b: list) -> int:
    """Length of the longest contiguous run two sequences have in common."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def novelty(a: Analysis, corpus: Corpus, exclude: tuple[str, ...] = ()) -> dict:
    """Closest corpus piece by shared melody (interval + rhythm) and by shared chord run."""
    def mel_tokens(x: Analysis) -> list[tuple[int, int]]:
        line = x.melody_line()
        g = x.meter.grid
        return [(q.pitch - p.pitch, round((q.onset - p.onset) / g)) for p, q in zip(line, line[1:])]

    mine_m, mine_h = mel_tokens(a), chord_sequence(a)
    best_m = (0, None)
    best_h = (0, None)
    for other in corpus:
        if other.id in exclude:
            continue
        m = longest_shared_run(mine_m, mel_tokens(other))
        if m > best_m[0]:
            best_m = (m, other.id)
        h = longest_shared_run(mine_h, chord_sequence(other))
        if h > best_h[0]:
            best_h = (h, other.id)
    return {"melody_run": best_m[0], "melody_nearest": best_m[1], "melody_moves": len(mine_m),
            "harmony_run": best_h[0], "harmony_nearest": best_h[1], "harmony_chords": len(mine_h)}


def validate(a: Analysis, corpus: Corpus | None = None, check_novelty: bool = False,
             exclude: tuple[str, ...] = (), max_melody_run: int = 7) -> dict:
    """Returns {"ok", "errors", "warnings", "metrics"}. Errors mean: do not ship."""
    errors, warnings = [], []
    piece = a.piece
    if not piece.notes:
        return {"ok": False, "errors": ["no notes"], "warnings": [], "metrics": {}}
    bar = a.meter.bar_ticks
    if piece.length_ticks % bar:
        errors.append(f"clip length {piece.length_ticks} ticks is not a whole number of {a.meter.label} bars")
    if any(n.dur <= 0 for n in piece.notes):
        errors.append("zero-length notes")
    if any(not 0 <= n.pitch <= 127 or not 1 <= n.velocity <= 127 for n in piece.notes):
        errors.append("pitch or velocity out of MIDI range")
    if any(n.end > piece.length_ticks for n in piece.notes):
        errors.append("notes run past the end of the clip")
    seen = set()
    for n in piece.notes:
        if (n.onset, n.pitch) in seen:
            warnings.append("duplicate notes (same pitch struck twice at once)")
            break
        seen.add((n.onset, n.pitch))
    metrics = {"bars": a.bars, "notes": len(piece.notes), "key": a.tonal.key_label,
               "out_of_collection": a.tonal.out_of_collection, "lydian_index": a.tonal.lydian_index,
               "low": min(n.pitch for n in piece.notes), "high": max(n.pitch for n in piece.notes)}
    if corpus is not None:
        r = corpus_ranges(corpus)
        if metrics["low"] < r["low"] - 2 or metrics["high"] > r["high"] + 2:
            warnings.append(f"register {metrics['low']}..{metrics['high']} is outside the corpus range {r['low']}..{r['high']}")
        if a.tonal.out_of_collection > max(r["ooc_max"], 0.05):
            warnings.append(f"{a.tonal.out_of_collection:.0%} of the notes fall outside the collection (corpus pieces rarely exceed {max(r['ooc_max'], 0.05):.0%})")
        if check_novelty:
            nv = novelty(a, corpus, exclude)
            metrics["novelty"] = nv
            if nv["melody_run"] > max_melody_run:
                errors.append(f"melody repeats {nv['melody_run']} consecutive moves of piece {nv['melody_nearest']} (limit {max_melody_run})")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "metrics": metrics}
