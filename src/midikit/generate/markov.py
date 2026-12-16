"""Hierarchical Markov generator, trained on the corpus (or a chosen part of it).

1. Harmony: a Markov chain over center-relative chords (`0maj`, `7maj`, `9min`...),
   laid out with harmonic rhythms taken from real bars.
2. Melody: bar rhythms taken from real melodies and repeated in an A-B-A-C plan; each
   pitch is drawn given the previous pitch and the chord underneath.
3. Texture: the accompaniment pattern (timing, spacing, strums, velocities) of a donor
   piece, re-pitched onto the new chords.

Everything is driven by one seed.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from ..analysis import Analysis, Corpus
from ..harmony import TEMPLATES
from ..io import Note, Piece
from ..theory import MAJOR_FAMILY, MODES, parse_pc
from ..transform import fold

MELODY_CEILING = 93          # highest note anywhere in the corpus (A5 in Live's naming)
FORMS = {1: "A", 2: "AB", 3: "ABA", 4: "ABAC", 6: "ABABCD", 8: "ABACABDE"}


@dataclass
class Plan:
    """A generated piece before it becomes notes."""
    center: int
    mode: str
    num: int
    den: int
    bars: int
    chords: list[tuple[int, int, int, str]] = field(default_factory=list)   # start_unit, end_unit, rel_root, quality
    melody: list[tuple[int, int, int]] = field(default_factory=list)        # start_unit, end_unit, semitones above reference
    sources: dict = field(default_factory=dict)


def select_training(corpus: Corpus, mode: str | None = None, like: str | None = None, meter: str = "4/4",
                    family: int | None = None, relations=None, k: int = 30, min_lydian: float | None = None) -> list[Analysis]:
    pool = [a for a in corpus if a.meter.label == meter and a.chords]
    if mode:
        exact = [a for a in pool if a.tonal.mode == mode]
        kin = [a for a in pool if (a.tonal.mode in MAJOR_FAMILY) == (mode in MAJOR_FAMILY)]
        pool = exact if len(exact) >= 5 else kin       # rare modes borrow from their major/minor relatives
    if min_lydian is not None:
        pool = [a for a in pool if a.tonal.lydian_index >= min_lydian]
    if relations is not None and family is not None:
        pool = [a for a in pool if relations.family.get(a.id) == family]
    if relations is not None and like is not None:
        near = [str(like)] + [r["id"] for r in relations.neighbours(like, k)]
        keep = [a for a in pool if a.id in near]
        pool = keep if len(keep) >= 5 else pool
    if len(pool) < 3:
        raise ValueError(f"only {len(pool)} pieces match these filters; loosen them")
    return pool


class MarkovModel:
    def __init__(self, pieces: list[Analysis], order: int = 2):
        self.pieces = pieces
        self.order = order
        self.unit = 4                                   # sixteenths per beat
        self.bar_units = pieces[0].meter.num * 16 // pieces[0].meter.den
        self.chord_next: dict[tuple, Counter] = defaultdict(Counter)
        self.chord_start: Counter = Counter()
        self.quality: dict[str, Counter] = defaultdict(Counter)
        self.harm_rhythm: list[tuple[str, tuple[int, ...]]] = []
        self.mel_rhythm: list[tuple[str, tuple[tuple[int, int], ...]]] = []
        self.pitch_next: dict[tuple, Counter] = defaultdict(Counter)
        self.pitch_start: Counter = Counter()
        for a in pieces:
            self._learn(a)

    def _learn(self, a: Analysis) -> None:
        g, bu = a.meter.grid, self.bar_units
        seq = [c for c in a.chords if c.quality != "note"]
        labels = [c.base_label for c in seq]
        dedup = [x for i, x in enumerate(labels) if i == 0 or x != labels[i - 1]]
        for c in seq:
            self.quality[c.base_label][c.quality] += 1
        if dedup:
            self.chord_start[dedup[0]] += 1
            loop = dedup + dedup[: self.order]              # clips loop back to their start
            for n in range(1, self.order + 1):
                for i in range(len(loop) - n):
                    self.chord_next[tuple(loop[i:i + n])][loop[i + n]] += 1
        for b in range(a.bars):
            lo, hi = b * bu, (b + 1) * bu
            cuts = sorted({max(lo, round(c.start / g)) for c in seq if round(c.start / g) < hi and round(c.end / g) > lo})
            if cuts:
                cuts[0] = lo
                durs = tuple(y - x for x, y in zip(cuts, cuts[1:] + [hi]))
                if all(d > 0 for d in durs):
                    self.harm_rhythm.append((a.id, durs))
        ref = 60 + a.tonal.center
        line = a.melody_line()
        for b in range(a.bars):
            lo, hi = b * bu, (b + 1) * bu
            cells = tuple((round(n.onset / g) - lo, max(1, min(round(n.dur / g), hi - round(n.onset / g))))
                          for n in line if lo <= round(n.onset / g) < hi)
            if cells:
                self.mel_rhythm.append((a.id, cells))
        prev = None
        for n in line:
            ch = next((c for c in seq if c.start <= n.onset < c.end), None)
            lab = ch.base_label if ch else "-"
            rel = n.pitch - ref
            if prev is None:
                self.pitch_start[rel] += 1
            else:
                self.pitch_next[("pc", prev, lab)][rel] += 1
                self.pitch_next[("p", prev)][rel] += 1
            self.pitch_next[("c", lab)][rel] += 1
            self.pitch_next[("any",)][rel] += 1
            prev = rel

    # ------------------------------------------------------------- sampling
    @staticmethod
    def _draw(rng: random.Random, counter: Counter, allow=None):
        items = [(k, v) for k, v in sorted(counter.items(), key=lambda kv: repr(kv[0])) if allow is None or allow(k)]
        if not items:
            return None
        return rng.choices([k for k, _ in items], [v for _, v in items])[0]

    def chords(self, rng: random.Random, n: int, scale: set[int], prime: list[str] | None = None) -> list[str]:
        """n chords; with `prime`, the chain carries on from those chords instead of starting fresh."""
        ok = lambda lab: _rel(lab) in scale
        lead = len(prime) if prime else 0
        out = list(prime) if prime else [self._draw(rng, self.chord_start, ok) or "0maj"]
        n += lead
        while len(out) < n:
            nxt = None
            for o in range(min(self.order, len(out)), 0, -1):
                ctx = tuple(out[-o:])
                if ctx in self.chord_next:
                    nxt = self._draw(rng, self.chord_next[ctx], lambda lab: ok(lab) and lab != out[-1])
                    if nxt:
                        break
            out.append(nxt or self._draw(rng, self.chord_start, ok) or "0maj")
        return out[lead:]

    def quality_for(self, rng: random.Random, label: str, scale: set[int]) -> str:
        """A quality the composer uses on this chord whose notes all lie in the mode."""
        rel = _rel(label)
        fits = lambda q: all((rel + t) % 12 in scale for t in TEMPLATES[q])
        q = self._draw(rng, self.quality[label], fits)
        return q or next((t for t in ("maj", "min", "dim", "sus2", "pow") if fits(t)), "pow")

    def pitch(self, rng: random.Random, prev: int | None, chord: str, lo: int, hi: int, scale: set[int]) -> int:
        stuck = self._repeat >= 2
        ok = lambda p: lo <= p <= hi and p % 12 in scale and not (stuck and p == prev)
        if prev is None:
            return self._draw(rng, self.pitch_start, ok) or self._draw(rng, self.pitch_next[("any",)], ok) or 0
        for key in (("pc", prev, chord), ("p", prev), ("c", chord), ("any",)):
            if key in self.pitch_next:
                # the fully conditioned table is sparse: fall through part of the time to avoid copying
                if key[0] == "pc" and (len(self.pitch_next[key]) < 2 and rng.random() < 0.5):
                    continue
                p = self._draw(rng, self.pitch_next[key], ok)
                if p is not None:
                    return p
        return prev

    def _next_pitch(self, rng, prev, chord, lo, hi, scale) -> int:
        p = self.pitch(rng, prev, chord, lo, hi, scale)
        self._repeat = self._repeat + 1 if p == prev else 0
        return p

    def plan(self, seed: int, bars: int = 8, center: int = 5, mode: str | None = None,
             prime_chords: list[str] | None = None, prime_pitch: int | None = None) -> Plan:
        rng = random.Random(seed)
        a0 = self.pieces[0]
        mode = mode or Counter(a.tonal.mode for a in self.pieces).most_common(1)[0][0]
        plan = Plan(center % 12, mode, a0.meter.num, a0.meter.den, bars)
        bu = self.bar_units
        # harmony: rhythm bar by bar (second half repeats the first, as loops do), then chords
        half = max(1, bars // 2) if bars >= 4 else bars
        rhythms = [rng.choice(self.harm_rhythm)[1] for _ in range(half)]
        rhythms = (rhythms * (bars // half + 1))[:bars]
        n_chords = sum(len(r) for r in rhythms[:half])
        scale = set(MODES[mode])
        self._repeat = 0
        labels = self.chords(rng, n_chords, scale, prime_chords)
        labels = (labels * (bars // half + 1))
        k = 0
        for b, durs in enumerate(rhythms):
            pos = b * bu
            for d in durs:
                lab = labels[k]
                k += 1
                rel = _rel(lab)
                q = self.quality_for(rng, lab, scale)
                if plan.chords and plan.chords[-1][2:] == (rel, q) and plan.chords[-1][1] == pos:
                    plan.chords[-1] = (plan.chords[-1][0], pos + d, rel, q)
                else:
                    plan.chords.append((pos, pos + d, rel, q))
                pos += d
        # melody: rhythm cells per form letter, pitches by Markov given the chord below
        form = FORMS.get(bars) or (FORMS[8] * (bars // 8 + 1))[:bars]
        cells = {letter: rng.choice(self.mel_rhythm)[1] for letter in sorted(set(form))}
        rels = sorted(self.pitch_next[("any",)].elements())
        lo, hi = rels[len(rels) // 50], rels[-1 - len(rels) // 50]
        prev = prime_pitch
        for b, letter in enumerate(form):
            for onset, dur in cells[letter]:
                s = b * bu + onset
                lab = next((f"{r}{_family(q)}" for cs, ce, r, q in plan.chords if cs <= s < ce), "-")
                p = self._next_pitch(rng, prev, lab, lo, hi, scale)
                if plan.melody and plan.melody[-1][1] > s:
                    plan.melody[-1] = (plan.melody[-1][0], s, plan.melody[-1][2])
                plan.melody.append((s, min(s + dur, bars * bu), p))
                prev = p
        plan.sources = {"trained_on": len(self.pieces), "form": form}
        return plan


def _rel(label: str) -> int:
    return int(label[:2]) if label[:2].isdigit() else int(label[0])


def _family(q: str) -> str:
    from ..harmony import FAMILY
    return FAMILY.get(q, "maj")


def realize(plan: Plan, donor: Analysis | None = None, tpb: int = 96, melody_velocity: int = 96) -> tuple[Piece, list[str]]:
    """Plan -> notes. With a donor, its accompaniment pattern is re-pitched onto the
    plan's chords; without one, chords are held in close position over a root bass."""
    grid = tpb // 4
    bu = plan.num * 16 // plan.den
    total = plan.bars * bu * grid
    ref = 60 + plan.center
    out: list[tuple[Note, str]] = []

    def chord_for(tick: int):
        u = tick // grid
        for s, e, r, q in plan.chords:
            if s <= u < e:
                return r, q
        return plan.chords[-1][2:] if plan.chords else (0, "maj")

    if donor is not None and any(l != "melody" for l in donor.layers):
        shift = fold(plan.center - donor.tonal.center)
        scale = donor.piece.tpb / tpb
        span = donor.bars * donor.meter.bar_ticks / scale
        backing = [(n, l) for n, l in zip(donor.piece.notes, donor.layers) if l != "melody"]
        pos = 0.0
        while pos < total:
            used: set[tuple[int, int]] = set()
            for n, layer in backing:
                onset = int(round(n.onset / scale + pos))
                if onset >= total:
                    continue
                r, q = chord_for(onset)
                root_pc = (plan.center + r) % 12
                tones = [root_pc] if layer == "bass" else [(root_pc + t) % 12 for t in TEMPLATES.get(q, (0, 4, 7))]
                target = n.pitch + shift
                pitch = min((target + d for d in range(-6, 7) if (target + d) % 12 in tones), key=lambda p: (abs(p - target), p))
                if (onset, pitch) in used:
                    continue
                used.add((onset, pitch))
                dur = max(1, min(int(round(n.dur / scale)), total - onset))
                out.append((Note(onset, pitch, dur, n.velocity), layer))
            pos += span
    else:
        for s, e, r, q in plan.chords:
            root_pc = (plan.center + r) % 12
            out.append((Note(s * grid, 36 + (root_pc - 36) % 12, (e - s) * grid, 84), "bass"))
            for t in TEMPLATES.get(q, (0, 4, 7)):
                out.append((Note(s * grid, 53 + ((root_pc + t) % 12 - 53) % 12, (e - s) * grid, 72), "harmony"))
    top_backing = max((n.pitch for n, _ in out), default=0)
    lift = 0
    mel_low = min((ref + p for _, _, p in plan.melody), default=127)
    mel_high = max((ref + p for _, _, p in plan.melody), default=0)
    # keep the tune above the accompaniment, but never above the corpus's own ceiling
    while mel_low + lift < top_backing - 12 and mel_high + lift + 12 <= MELODY_CEILING:
        lift += 12
    for s, e, p in plan.melody:
        if e > s:
            out.append((Note(s * grid, min(108, ref + p + lift), (e - s) * grid, melody_velocity), "melody"))
    # one note per (time, pitch): Live drops doubled notes; the melody wins
    seen: dict[tuple[int, int], tuple[Note, str]] = {}
    for n, layer in out:
        k = (n.onset, n.pitch)
        if k not in seen or layer == "melody":
            seen[k] = (n, layer)
    out = sorted(seen.values(), key=lambda x: x[0])
    piece = Piece("generated", tpb, [n for n, _ in out], [(0, plan.num, plan.den)], total)
    return piece, [l for _, l in out]


def continuation(corpus: Corpus, piece_id: str, seed: int = 0, bars: int = 8, order: int = 2,
                 relations=None, max_tries: int = 12) -> tuple[Piece, dict]:
    """New bars that carry on from a corpus piece: same center, mode and accompaniment
    pattern, chords chained from its last chords, melody picked up from its last note.
    Returns the continuation alone; the caller decides whether to join it to the source."""
    from ..analysis import analyze_piece
    from ..validate import validate

    src = corpus[piece_id]
    meter = src.meter.label
    pool = select_training(corpus, src.tonal.mode, src.id, meter, None, relations)
    model = MarkovModel(pool, order)
    scale = set(MODES[src.tonal.mode])
    seq = [c.base_label for c in src.chords if c.quality != "note" and _rel(c.base_label) in scale]
    prime = [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]][-order:]
    line = src.melody_line()
    prime_pitch = line[-1].pitch - (60 + src.tonal.center) if line else None
    last = None
    for attempt in range(max_tries):
        sub = seed * 1000 + attempt
        plan = model.plan(sub, bars, src.tonal.center, src.tonal.mode, prime or None, prime_pitch)
        piece, _ = realize(plan, src, src.piece.tpb)
        a = analyze_piece(piece, {"meter": meter, "center": src.tonal.center, "mode": src.tonal.mode}, corpus.house)
        report = validate(a, corpus, check_novelty=True)
        info = {"seed": seed, "attempt": attempt, "continues": src.id, "trained_on": [x.id for x in pool],
                "texture_donor": src.id, "center": src.tonal.center, "mode": src.tonal.mode, "bars": bars,
                "order": order, "primed_with": prime, "chords": [f"{r}{q}" for _, _, r, q in plan.chords],
                "form": plan.sources["form"], "validation": report}
        last = (replace(piece, piece_id=f"{src.id}-continued-s{seed}"), info)
        if report["ok"]:
            return last
    return last


def generate(corpus: Corpus, seed: int = 0, bars: int = 8, mode: str | None = None, center: str | int | None = None,
             like: str | None = None, family: int | None = None, donor: str | None = None, meter: str = "4/4",
             order: int = 2, relations=None, min_lydian: float | None = None, max_tries: int = 12) -> tuple[Piece, dict]:
    """Generate one clip that passes validation and the novelty check.
    Tries successive sub-seeds until one passes; the one used is reported."""
    from ..analysis import analyze_piece
    from ..validate import validate

    if mode is None and like is not None:
        mode = corpus[like].tonal.mode
    if mode is None:
        mode = Counter(a.tonal.mode for a in select_training(corpus, None, None, meter, family, relations,
                                                             min_lydian=min_lydian)).most_common(1)[0][0]
    pool = select_training(corpus, mode, like, meter, family, relations, min_lydian=min_lydian)
    model = MarkovModel(pool, order)
    if center is None:
        center_pc = Counter(a.tonal.center for a in pool).most_common(1)[0][0] if like is None else corpus[like].tonal.center
    else:
        center_pc = parse_pc(center) if isinstance(center, str) else int(center)
    last = None
    for attempt in range(max_tries):
        sub = seed * 1000 + attempt
        rng = random.Random(sub)
        plan = model.plan(sub, bars, center_pc, mode)
        donors = [a for a in pool if a.texture["texture"] != "single-line" and a.bars >= 2]
        d = corpus[donor] if donor else rng.choice(donors or pool)
        piece, _ = realize(plan, d, d.piece.tpb)
        a = analyze_piece(piece, {"meter": meter, "center": center_pc, "mode": plan.mode}, corpus.house)
        report = validate(a, corpus, check_novelty=True)
        info = {"seed": seed, "attempt": attempt, "trained_on": [x.id for x in pool], "texture_donor": d.id,
                "center": center_pc, "mode": plan.mode, "bars": bars, "order": order,
                "chords": [f"{r}{q}" for _, _, r, q in plan.chords], "form": plan.sources["form"],
                "validation": report}
        last = (replace(piece, piece_id=f"markov-s{seed}"), info)
        if report["ok"]:
            return last
    return last
