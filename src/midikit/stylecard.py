"""The corpus style card: house tendencies as plain text, computed from the analysis.
It is the briefing an LLM (or a person) reads before writing in this style."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .analysis import Corpus
from .features import chord_sequence, melody_intervals, piece_features
from .theory import DEGREE_NAMES, PC_NAMES


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _top(counter: Counter, n: int, total: float | None = None) -> str:
    total = total or sum(counter.values()) or 1
    return ", ".join(f"{k} ({_pct(v / total)})" for k, v in counter.most_common(n))


def corpus_stats(corpus: Corpus) -> dict:
    feats = [piece_features(a) for a in corpus]
    n = len(feats)
    modes = Counter(f["mode"] for f in feats)
    chords, opens, bigrams, quals = Counter(), Counter(), Counter(), Counter()
    by_mode_chords: dict[str, Counter] = {}
    for a in corpus:
        seq = chord_sequence(a)
        dedup = [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]
        for c in a.chords:
            if c.quality != "note":
                beats = (c.end - c.start) / a.piece.tpb
                chords[c.base_label] += beats
                quals[c.quality] += beats
                by_mode_chords.setdefault(a.tonal.mode, Counter())[c.base_label] += beats
        if dedup:
            opens[dedup[0]] += 1
        for x, y in zip(dedup, dedup[1:]):
            bigrams[f"{x} > {y}"] += 1
    profile = np.mean([a.tonal.profile_rel for a in corpus], axis=0)
    iv = Counter()
    for a in corpus:
        iv.update(abs(i) for i in melody_intervals(a))
    lyd = [f["lydian_index"] for f in feats]
    return {
        "n": n, "feats": feats, "modes": modes, "chords": chords, "openers": opens, "bigrams": bigrams,
        "qualities": quals, "by_mode_chords": by_mode_chords, "profile": profile, "intervals": iv, "lydian": lyd,
        "centers": Counter(f["center"] for f in feats), "meters": Counter(f["meter"] for f in feats),
        "textures": Counter(f["texture"] for f in feats), "entry": Counter(f["entry"] for f in feats),
        "bars": Counter(f["bars"] for f in feats),
        "ambiguous_mode": sum("/" in f["mode_alternatives"] for f in feats),
        "low_conf": sum(f["confidence"] < 0.25 for f in feats),
        "diatonic": sum(f["out_of_collection"] == 0 for f in feats),
    }


def style_card(corpus: Corpus) -> str:
    s = corpus_stats(corpus)
    n, f = s["n"], s["feats"]
    med = lambda k: float(np.median([x[k] for x in f]))
    degs = sorted(range(12), key=lambda i: -s["profile"][i])
    iv_total = sum(s["intervals"].values()) or 1
    steps = sum(v for k, v in s["intervals"].items() if 1 <= k <= 2) / iv_total
    reps = s["intervals"].get(0, 0) / iv_total
    leaps = sum(v for k, v in s["intervals"].items() if k >= 5) / iv_total
    prof = s["profile"]
    strongest = ", ".join(f"{DEGREE_NAMES[i]} {_pct(prof[i])}" for i in degs[:7])
    lines = [
        f"# Style card ({n} pieces)",
        "",
        "All chord roots are semitones above the tonal center (0 = home, 7 = a fifth up).",
        "",
        "## Form and meter",
        f"- Short loops: {_top(s['bars'], 4, n)} bars. Meters: {_top(s['meters'], 3, n)}.",
        f"- Entry: {_top(s['entry'], 4, n)}.",
        "",
        "## Tonality",
        f"- Modes (by detected center): {_top(s['modes'], 5, n)}.",
        f"- {_pct(s['diatonic'] / n)} of pieces never leave their seven-note collection; "
        f"{_pct(s['ambiguous_mode'] / n)} use six or fewer notes, leaving the mode open.",
        f"- Lydian index: median {np.median(s['lydian']):.2f}; {sum(x >= 0.5 for x in s['lydian'])} pieces at 0.5 or above, "
        f"{sum(x == 0 for x in s['lydian'])} at zero.",
        f"- Strongest degrees (by sounding time): {strongest}.",
        f"- Most used centers: {_top(s['centers'], 6, n)}.",
        "",
        "## Harmony",
        f"- Chords by time: {_top(s['chords'], 10)}.",
        f"- Colours: {_top(s['qualities'], 10)}.",
        f"- Opening chord: {_top(s['openers'], 5, n)}.",
        f"- Commonest moves: {', '.join(k for k, _ in s['bigrams'].most_common(10))}.",
        f"- Harmonic rhythm: median {med('chords_per_bar'):.1f} chord regions per bar.",
    ]
    for mode, c in sorted(s["by_mode_chords"].items(), key=lambda kv: -s["modes"][kv[0]])[:3]:
        lines.append(f"- In {mode} pieces: {_top(c, 6)}.")
    lines += [
        "",
        "## Melody",
        f"- Range: median MIDI {med('melody_low'):.0f} to {med('melody_high'):.0f}, centred near {med('melody_mean'):.0f}.",
        f"- Motion: {_pct(reps)} repeated notes, {_pct(steps)} steps, {_pct(leaps)} leaps of a fourth or more.",
        "",
        "## Texture",
        f"- {_top(s['textures'], 5, n)}.",
        f"- Up to {med('max_polyphony'):.0f} notes at once (median); overall range MIDI {min(x['low'] for x in f)} to {max(x['high'] for x in f)}.",
        f"- {med('density'):.1f} attacks per beat (median); {_pct(med('offbeat_share'))} of attacks fall off the beat.",
        f"- Velocity: median {med('velocity_mean'):.0f}, typical spread {med('velocity_sd'):.0f}.",
    ]
    return "\n".join(lines) + "\n"


__all__ = ["style_card", "corpus_stats", "PC_NAMES"]
