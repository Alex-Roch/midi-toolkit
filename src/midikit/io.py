"""Lossless MIDI load/save.

The canonical representation is a list of `Note` (all times in ticks) plus the
non-note events needed to write the file back. Loading a file and saving it
again reproduces every note exactly (see tests/test_roundtrip.py).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import mido


@dataclass(frozen=True, order=True)
class Note:
    onset: int
    pitch: int
    dur: int
    velocity: int
    channel: int = 0
    track: int = 0
    release_velocity: int = 64

    @property
    def end(self) -> int:
        return self.onset + self.dur


@dataclass
class Piece:
    piece_id: str
    tpb: int                                   # ticks per quarter-note beat
    notes: list[Note]
    time_sigs: list[tuple[int, int, int]] = field(default_factory=lambda: [(0, 4, 4)])
    end_tick: int = 0                          # clip length (end_of_track)
    name: str = ""
    midi_type: int = 0
    n_tracks: int = 1
    other_events: list[tuple[int, int, dict]] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    source: str = ""
    sha1: str = ""

    def copy(self, **changes) -> "Piece":
        base = replace(self, notes=list(self.notes), time_sigs=list(self.time_sigs),
                       other_events=list(self.other_events), anomalies=list(self.anomalies))
        return replace(base, **changes)

    @property
    def length_ticks(self) -> int:
        last = max((n.end for n in self.notes), default=0)
        return max(self.end_tick, last)


def piece_sort_key(piece_id: str):
    return (0, int(piece_id), "") if piece_id.isdigit() else (1, 0, piece_id)


def load_midi(path: str | Path, piece_id: str | None = None) -> Piece:
    path = Path(path)
    raw = path.read_bytes()
    mid = mido.MidiFile(str(path))
    notes: list[Note] = []
    time_sigs: list[tuple[int, int, int]] = []
    other: list[tuple[int, int, dict]] = []
    anomalies: list[str] = []
    name = ""
    end_tick = 0
    for ti, track in enumerate(mid.tracks):
        tick = 0
        open_notes: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                open_notes.setdefault((msg.channel, msg.note), []).append((tick, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                stack = open_notes.get((msg.channel, msg.note))
                if stack:
                    start, vel = stack.pop(0)
                    rel = msg.velocity if msg.type == "note_off" else 0
                    notes.append(Note(start, msg.note, tick - start, vel, msg.channel, ti, rel))
                else:
                    anomalies.append(f"note-off without note-on (pitch {msg.note}, tick {tick})")
            elif msg.type == "end_of_track":
                pass
            else:
                if msg.type == "time_signature":
                    ts = (tick, msg.numerator, msg.denominator)
                    if ts not in time_sigs:
                        time_sigs.append(ts)
                elif msg.type == "track_name" and not name:
                    name = msg.name.strip("\x00 ")
                d = msg.dict()
                d.pop("time", None)
                other.append((tick, ti, d))
        for (ch, pitch), stack in open_notes.items():
            for start, vel in stack:
                anomalies.append(f"hanging note closed at end of track (pitch {pitch}, tick {start})")
                notes.append(Note(start, pitch, max(tick - start, 0), vel, ch, ti, 64))
        end_tick = max(end_tick, tick)
    if any(n.dur == 0 for n in notes):
        anomalies.append("zero-length notes present")
    notes.sort()
    return Piece(
        piece_id=piece_id or path.stem, tpb=mid.ticks_per_beat, notes=notes,
        time_sigs=sorted(time_sigs) or [(0, 4, 4)], end_tick=end_tick, name=name,
        midi_type=mid.type, n_tracks=len(mid.tracks), other_events=other,
        anomalies=anomalies, source=str(path), sha1=hashlib.sha1(raw).hexdigest(),
    )


def save_midi(piece: Piece, path: str | Path, tempo_bpm: float | None = None) -> Path:
    """Write a Piece as a Standard MIDI File.

    No tempo event is written unless `tempo_bpm` is given: the corpus has none,
    and Live plays imported clips at the Set's tempo.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_tracks = max([piece.n_tracks] + [n.track + 1 for n in piece.notes])
    mid = mido.MidiFile(type=piece.midi_type if n_tracks == 1 else 1, ticks_per_beat=piece.tpb)
    per_track: list[list[tuple[int, int, int, mido.Message | mido.MetaMessage]]] = [[] for _ in range(n_tracks)]
    seq = 0
    others = list(piece.other_events)
    if not others:
        for tick, num, den in piece.time_sigs:
            others.append((tick, 0, {"type": "time_signature", "numerator": num, "denominator": den}))
        if piece.name:
            others.insert(0, (0, 0, {"type": "track_name", "name": piece.name}))
    if tempo_bpm:
        others.insert(0, (0, 0, {"type": "set_tempo", "tempo": mido.bpm2tempo(tempo_bpm)}))
    for tick, ti, d in others:
        d = dict(d)
        kind = d.pop("type")
        cls = mido.MetaMessage if kind in mido.midifiles.meta._META_SPEC_BY_TYPE else mido.Message
        per_track[min(ti, n_tracks - 1)].append((tick, 0, seq, cls(kind, **d)))
        seq += 1
    for n in sorted(piece.notes):
        on = mido.Message("note_on", note=n.pitch, velocity=n.velocity, channel=n.channel)
        off = mido.Message("note_off", note=n.pitch, velocity=n.release_velocity, channel=n.channel)
        per_track[n.track].append((n.onset, 2, seq, on))
        # note-offs sort before note-ons at the same tick, except for zero-length notes
        per_track[n.track].append((n.end, 1 if n.dur > 0 else 3, seq + 1, off))
        seq += 2
    end = piece.length_ticks
    for events in per_track:
        track = mido.MidiTrack()
        last = 0
        for tick, _, _, msg in sorted(events, key=lambda e: e[:3]):
            track.append(msg.copy(time=tick - last))
            last = tick
        track.append(mido.MetaMessage("end_of_track", time=max(end - last, 0)))
        mid.tracks.append(track)
    mid.save(str(path))
    return path


def list_corpus(raw_dir: str | Path) -> list[Path]:
    paths = [p for p in Path(raw_dir).iterdir() if p.suffix.lower() in (".mid", ".midi")]
    return sorted(paths, key=lambda p: piece_sort_key(p.stem))
