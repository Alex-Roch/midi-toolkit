"""The analysis pipeline: one `Analysis` per piece, one `Corpus` for all of them."""
from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import __version__
from .harmony import Chord, segment_chords
from .io import Note, Piece, list_corpus, load_midi, piece_sort_key
from .meter import Meter, n_bars, piece_meter, quantization
from .texture import Event, group_onsets, layer_notes, monophonic_line, separate_layers, texture_stats
from .theory import parse_pc
from .tonal import Tonal, analyze_tonal, house_profile


@dataclass
class Analysis:
    piece: Piece
    meter: Meter
    bars: int
    quant: dict
    events: list[Event]
    layers: list[str]
    chords: list[Chord]
    texture: dict
    tonal: Tonal

    @property
    def id(self) -> str:
        return self.piece.piece_id

    def layer(self, name: str) -> list[Note]:
        return layer_notes(self.piece, self.layers, name)

    def melody_line(self) -> list[Note]:
        return monophonic_line(self.layer("melody"))


@dataclass
class Corpus:
    root: Path
    pieces: dict[str, Analysis] = field(default_factory=dict)
    house: dict = field(default_factory=dict)
    bootstrap_log: list[dict] = field(default_factory=list)

    def __getitem__(self, piece_id: str) -> Analysis:
        key = str(piece_id).removesuffix(".mid")
        if key not in self.pieces:
            raise KeyError(f"no piece {piece_id!r} in corpus")
        return self.pieces[key]

    @property
    def ids(self) -> list[str]:
        return sorted(self.pieces, key=piece_sort_key)

    def __iter__(self):
        return (self.pieces[i] for i in self.ids)

    def __len__(self) -> int:
        return len(self.pieces)


def load_overrides(path: Path) -> dict:
    """overrides.yaml: composer corrections, keyed by piece id. They always win."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = {}
    for pid, entry in (data.get("pieces") or {}).items():
        entry = dict(entry or {})
        if isinstance(entry.get("center"), str):
            entry["center"] = parse_pc(entry["center"])
        if entry.get("mode"):
            entry["mode"] = str(entry["mode"]).lower()
        out[str(pid)] = entry
    return out


def analyze_piece(piece: Piece, override: dict | None = None, house: dict | None = None) -> Analysis:
    override = override or {}
    meter = piece_meter(piece, override.get("meter"))
    events = group_onsets(piece, meter)
    layers = separate_layers(piece, events, override.get("melody_floor"))
    chords = segment_chords(piece, events, layers, meter)
    tonal = analyze_tonal(piece, layers, chords, house, override)
    return Analysis(piece, meter, n_bars(piece, meter), quantization(piece, meter), events, layers,
                    chords, texture_stats(piece, events, layers, meter), tonal)


def reanalyze(a: Analysis, piece: Piece, house: dict | None = None, keep_frame: bool = False) -> Analysis:
    """Analyse a transformed/generated piece. With keep_frame, the tonal frame of the
    source analysis is carried over instead of being re-detected."""
    ov = {"meter": a.meter.label}
    return analyze_piece(piece, ov, house)


def build_corpus(root: str | Path = ".", use_cache: bool = True, max_rounds: int = 5) -> Corpus:
    """Load and analyse every file in corpus/raw, bootstrapping the house profile.

    Round 0 analyses each piece on its own evidence. Later rounds add the composer's
    own center-relative pitch profile as extra evidence and repeat until labels settle.
    """
    root = Path(root)
    raw = root / "corpus" / "raw"
    if not raw.is_dir():
        raise FileNotFoundError(f"no corpus folder at {raw} (run from the project folder, or pass --root)")
    paths = list_corpus(raw)
    ov_path = root / "corpus" / "overrides.yaml"
    h = hashlib.sha1(__version__.encode())
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    if ov_path.exists():
        h.update(ov_path.read_bytes())
    for src in sorted(Path(__file__).parent.glob("*.py")):
        h.update(src.read_bytes())
    cache = root / "data" / "cache" / f"corpus-{h.hexdigest()[:16]}.pkl"
    if use_cache and cache.exists():
        try:
            corpus = pickle.loads(cache.read_bytes())
            corpus.root = root
            return corpus
        except Exception:
            pass
    overrides = load_overrides(ov_path)
    loaded = [load_midi(p) for p in paths]
    loaded = [p for p in loaded if p.notes]
    corpus = Corpus(root)
    house: dict = {}
    prev: dict[str, tuple[int, str]] = {}
    for rnd in range(max_rounds + 1):
        corpus.pieces = {p.piece_id: analyze_piece(p, overrides.get(p.piece_id), house) for p in loaded}
        labels = {i: (a.tonal.center, a.tonal.mode) for i, a in corpus.pieces.items()}
        changed = sorted((i for i in labels if prev and labels[i] != prev[i]), key=piece_sort_key)
        corpus.bootstrap_log.append({"round": rnd, "changed": changed, "trusted": house.get("n_trusted", 0)})
        if rnd > 0 and not changed:
            break
        prev = labels
        house = house_profile([a.tonal for a in corpus.pieces.values()])
        if not house:
            break
    corpus.house = house
    cache.parent.mkdir(parents=True, exist_ok=True)
    for old in cache.parent.glob("corpus-*.pkl"):
        old.unlink()
    cache.write_bytes(pickle.dumps(corpus))
    return corpus
