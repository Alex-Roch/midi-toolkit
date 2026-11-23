"""Compact, center-relative text view of a piece, for LLMs (and for reading).

    # 17 | center=E mode=ionian | meter=4/4 | bars=4 | unit=1/16
    b1 | H: 0sus4*4 5maj*4 9min11*8
       | M: 5'*2 r*2 3'*4 2'*8
       | B: 1,*8 6,,*8

* Every pitch is a scale degree counted from the tonal center, spelled against the
  major scale: Lydian's raised fourth is always `#4`, a minor third is `b3`.
* `'` raises and `,` lowers by an octave. Unmarked degrees lie in the octave that
  starts on the center at or above middle C (MIDI 60..71).
* `*n` is a length in sixteenth notes. `r` is a rest. `~*n` at the start of a bar
  continues the note or chord held over the barline.
* H is the harmony as chord regions: root in semitones above the center plus a
  quality (`0maj7`, `2maj`, `9min7`). `^` / `v` after the quality marks strummed
  chords (up / down). M is the melody line, B the bass line.

This view is LOSSY: one note at a time per line, sixteenth-note grid, no velocities,
no chord voicings. `encode -> parse -> render` is exact; `decode` produces a playable
Piece with plain voicings.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .analysis import Analysis
from .harmony import TEMPLATES
from .io import Note, Piece
from .meter import Meter
from .texture import monophonic_line
from .theory import DEGREE_NAMES, MODES, PC_NAMES, degree_to_semitones, parse_pc

LINES = ("H", "M", "B")
_NOTE_RE = re.compile(r"^([b#]*[1-7])([',]*)\*(\d+)$")
_CHORD_RE = re.compile(r"^(1[01]|\d)([a-z][a-z0-9#]*?)([\^v]?)\*(\d+)$")
_REST_RE = re.compile(r"^([r~])\*(\d+)$")


class TextFormatError(ValueError):
    pass


@dataclass
class TextPiece:
    piece_id: str
    center: int
    mode: str
    num: int
    den: int
    bars: list[dict[str, list[str]]] = field(default_factory=list)   # per bar: line -> tokens

    @property
    def bar_units(self) -> int:
        return self.num * 16 // self.den

    @property
    def reference(self) -> int:
        """MIDI pitch of the unmarked `1`."""
        return 60 + self.center % 12


def degree_token(pitch: int, reference: int) -> str:
    semis = pitch - reference
    octave = semis // 12
    return DEGREE_NAMES[semis % 12] + ("'" * octave if octave > 0 else "," * -octave)


def token_pitch(token: str, reference: int) -> int:
    m = re.match(r"^([b#]*[1-7])([',]*)$", token)
    if not m:
        raise TextFormatError(f"bad degree {token!r}")
    octave = m.group(2).count("'") - m.group(2).count(",")
    return reference + degree_to_semitones(m.group(1)) + 12 * octave


def _line_tokens(spans: list[tuple[int, int, str]], n_bars: int, bar_units: int) -> list[list[str]]:
    """spans: (start_unit, end_unit, symbol), non-overlapping, sorted."""
    bars: list[list[str]] = [[] for _ in range(n_bars)]
    for b in range(n_bars):
        lo, hi = b * bar_units, (b + 1) * bar_units
        cursor = lo
        for s, e, sym in spans:
            if e <= lo or s >= hi:
                continue
            start, stop = max(s, lo), min(e, hi)
            if start > cursor:
                bars[b].append(f"r*{start - cursor}")
            bars[b].append(f"{'~' if s < lo else sym}*{stop - start}")
            cursor = stop
        if cursor < hi and bars[b]:
            bars[b].append(f"r*{hi - cursor}")
    return bars


def _note_spans(line: list[Note], grid: int, reference: int, total_units: int) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for n in line:
        s = round(n.onset / grid)
        e = max(s + 1, round(n.end / grid))
        if s >= total_units:
            continue
        if spans and s < spans[-1][1]:
            if s <= spans[-1][0]:
                continue
            spans[-1] = (spans[-1][0], s, spans[-1][2])
        spans.append((s, min(e, total_units), degree_token(n.pitch, reference)))
    return spans


def to_text_piece(a: Analysis) -> TextPiece:
    tp = TextPiece(a.id, a.tonal.center, a.tonal.mode, a.meter.num, a.meter.den)
    grid, bu = a.meter.grid, tp.bar_units
    total = a.bars * bu
    strummed = {}
    for ch in a.chords:
        evs = [e for e in a.events if ch.start <= e.q_onset < ch.end and len(e.idx) >= 3]
        ups = sum(e.strum == "up" for e in evs)
        downs = sum(e.strum == "down" for e in evs)
        strummed[ch.start] = "" if not evs or ups + downs < len(evs) / 2 else ("^" if ups >= downs else "v")
    h_spans = []
    for ch in a.chords:
        s, e = round(ch.start / grid), min(round(ch.end / grid), total)
        if e > s and ch.quality != "note":
            h_spans.append((s, e, f"{ch.rel_root}{ch.quality}{strummed[ch.start]}"))
    m_spans = _note_spans(a.melody_line(), grid, tp.reference, total)
    b_spans = _note_spans(monophonic_line(a.layer("bass"), keep="low"), grid, tp.reference, total)
    per_line = {"H": _line_tokens(h_spans, a.bars, bu), "M": _line_tokens(m_spans, a.bars, bu),
                "B": _line_tokens(b_spans, a.bars, bu)}
    tp.bars = [{ln: per_line[ln][b] for ln in LINES} for b in range(a.bars)]
    return tp


def render(tp: TextPiece) -> str:
    out = [f"# {tp.piece_id} | center={PC_NAMES[tp.center]} mode={tp.mode} | meter={tp.num}/{tp.den} "
           f"| bars={len(tp.bars)} | unit=1/16"]
    for i, bar in enumerate(tp.bars, 1):
        first = True
        for ln in LINES:
            if bar.get(ln):
                head = f"b{i}".ljust(4) if first else "    "
                out.append(f"{head}| {ln}: {' '.join(bar[ln])}")
                first = False
        if first:
            out.append(f"{f'b{i}'.ljust(4)}| M: r*{tp.bar_units}")
    return "\n".join(out) + "\n"


def encode(a: Analysis) -> str:
    return render(to_text_piece(a))


def parse(text: str) -> TextPiece:
    """Parse and validate. Raises TextFormatError naming the bar and token at fault."""
    lines = [l.rstrip() for l in text.strip().splitlines() if l.strip() and not l.strip().startswith("```")]
    if not lines or not lines[0].startswith("#"):
        raise TextFormatError("first line must be a header: # id | center=F mode=lydian | meter=4/4 | bars=8")
    head = lines[0]
    fields = dict(re.findall(r"(\w+)=([^\s|]+)", head))
    try:
        center = parse_pc(fields["center"])
        mode = fields["mode"].lower()
        num, den = (int(x) for x in fields.get("meter", "4/4").split("/"))
    except (KeyError, ValueError) as e:
        raise TextFormatError(f"bad header ({e}): {head}") from None
    if mode not in MODES:
        raise TextFormatError(f"unknown mode {mode!r}; use one of {', '.join(MODES)}")
    pid = head.lstrip("# ").split("|")[0].strip() or "untitled"
    tp = TextPiece(pid, center, mode, num, den)
    errors = []
    cur: dict[str, list[str]] | None = None
    for raw in lines[1:]:
        m = re.match(r"^(b(\d+))?\s*\|\s*([HMB]):\s*(.*)$", raw.strip())
        if not m:
            errors.append(f"cannot read line: {raw!r}")
            continue
        if m.group(1):
            if int(m.group(2)) != len(tp.bars) + 1:
                errors.append(f"expected bar b{len(tp.bars) + 1}, found b{m.group(2)}")
            cur = {ln: [] for ln in LINES}
            tp.bars.append(cur)
        if cur is None:
            errors.append(f"line before the first bar: {raw!r}")
            continue
        ln, toks = m.group(3), m.group(4).split()
        cur[ln] = toks
        total = 0
        for k, tok in enumerate(toks):
            r = _REST_RE.match(tok)
            if r:
                if r.group(1) == "~" and k != 0:
                    errors.append(f"b{len(tp.bars)} {ln}: '~' may only start a bar")
                total += int(r.group(2))
                continue
            if ln == "H":
                c = _CHORD_RE.match(tok)
                if not c:
                    errors.append(f"b{len(tp.bars)} H: bad chord token {tok!r} (want e.g. 0maj7*8)")
                    continue
                if int(c.group(1)) > 11 or c.group(2) not in TEMPLATES:
                    errors.append(f"b{len(tp.bars)} H: unknown chord {tok!r}; qualities: {', '.join(TEMPLATES)}")
                total += int(c.group(4))
            else:
                n = _NOTE_RE.match(tok)
                if not n:
                    errors.append(f"b{len(tp.bars)} {ln}: bad note token {tok!r} (want e.g. #4'*2)")
                    continue
                total += int(n.group(3))
        if toks and total != tp.bar_units:
            errors.append(f"b{len(tp.bars)} {ln}: lengths add up to {total} sixteenths, bar needs {tp.bar_units}")
    if not tp.bars:
        errors.append("no bars found")
    declared = fields.get("bars")
    if declared and declared.isdigit() and int(declared) != len(tp.bars):
        errors.append(f"header says bars={declared} but {len(tp.bars)} bars are written")
    if errors:
        raise TextFormatError("; ".join(errors))
    return tp


@dataclass
class Decoded:
    piece: Piece
    layers: list[str]
    chords: list[tuple[int, int, int, str, str]]    # start_tick, end_tick, rel_root, quality, strum


def _spans_from_tokens(tp: TextPiece, ln: str) -> list[list]:
    """[start_unit, end_unit, symbol] with ties merged."""
    spans: list[list] = []
    for b, bar in enumerate(tp.bars):
        pos = b * tp.bar_units
        for tok in bar.get(ln, []):
            sym, length = tok.rsplit("*", 1)
            length = int(length)
            if sym == "~":
                if spans and spans[-1][1] == pos:
                    spans[-1][1] = pos + length
            elif sym != "r":
                spans.append([pos, pos + length, sym])
            pos += length
    return spans


def decode(text: str | TextPiece, tpb: int = 96, velocities: tuple[int, int, int] = (96, 72, 84)) -> Decoded:
    """Text -> playable Piece: melody and bass as written, harmony as held chords
    voiced around middle C (strummed where marked)."""
    tp = parse(text) if isinstance(text, str) else tp_check(text)
    meter = Meter(tp.num, tp.den, tpb)
    grid = meter.grid
    ref = tp.reference
    notes: list[tuple[Note, str]] = []
    for s, e, sym in _spans_from_tokens(tp, "M"):
        notes.append((Note(s * grid, token_pitch(sym, ref), (e - s) * grid, velocities[0]), "melody"))
    for s, e, sym in _spans_from_tokens(tp, "B"):
        notes.append((Note(s * grid, token_pitch(sym, ref), (e - s) * grid, velocities[2]), "bass"))
    chords = []
    for s, e, sym in _spans_from_tokens(tp, "H"):
        m = _CHORD_RE.match(sym + "*1")
        rel, q, strum = int(m.group(1)), m.group(2), m.group(3)
        chords.append((s * grid, e * grid, rel, q, strum))
        pcs = [(tp.center + rel + t) % 12 for t in TEMPLATES[q]]
        pitches = sorted(53 + (pc - 53) % 12 for pc in pcs)        # close position, F2..E3 (Live naming)
        order = pitches if strum != "v" else pitches[::-1]
        for k, p in enumerate(order):
            off = k * max(1, tpb // 32) if strum else 0
            notes.append((Note(s * grid + off, p, (e - s) * grid - off, velocities[1]), "harmony"))
    notes.sort(key=lambda x: x[0])
    piece = Piece(piece_id=tp.piece_id, tpb=tpb, notes=[n for n, _ in notes],
                  time_sigs=[(0, tp.num, tp.den)], end_tick=len(tp.bars) * meter.bar_ticks)
    return Decoded(piece, [l for _, l in notes], chords)


def tp_check(tp: TextPiece) -> TextPiece:
    return parse(render(tp))


def approx_tokens(text: str) -> int:
    """Rough LLM token estimate (about 2.6 characters per token for this format)."""
    return int(len(text) / 2.6)


FORMAT_GUIDE = __doc__.split("This view is LOSSY")[0].strip() + (
    "\n\nRules: every written line of a bar must add up to the bar length in sixteenths "
    "(16 for 4/4, 12 for 6/8, 24 for 6/4). Chord qualities: " + ", ".join(TEMPLATES) + ".")
