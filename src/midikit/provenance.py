"""Every output .mid gets a sidecar .json saying exactly how it was made."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .analysis import Analysis, Corpus, analyze_piece
from .io import Piece, save_midi
from .validate import validate


def export(piece: Piece, out_dir: str | Path, name: str, operation: str, sources: list[str],
           params: dict | None = None, seed: int | None = None, corpus: Corpus | None = None,
           check_novelty: bool = False, tempo_bpm: float | None = None, info: dict | None = None,
           frame: tuple[int, str] | None = None) -> dict:
    """Analyse, validate and write `name`.mid plus `name`.json. Returns the sidecar.
    `frame` = (center pitch class, mode) the piece was built in; without it the frame is detected."""
    out_dir = Path(out_dir)
    house = corpus.house if corpus is not None else None
    ov: dict = {"meter": f"{piece.time_sigs[0][1]}/{piece.time_sigs[0][2]}"}
    if frame is not None:
        ov.update(center=frame[0] % 12, mode=frame[1])
    a: Analysis = analyze_piece(piece, ov, house)
    report = validate(a, corpus, check_novelty, exclude=())
    path = save_midi(piece, out_dir / f"{name}.mid", tempo_bpm)
    sidecar = {
        "file": path.name,
        "tool": "midikit", "version": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "operation": operation, "sources": [str(s) for s in sources],
        "params": params or {}, "seed": seed, "info": info or {},
        "frame": "intended" if frame is not None else "detected",
        "analysis": report["metrics"], "valid": report["ok"],
        "errors": report["errors"], "warnings": report["warnings"],
    }
    (out_dir / f"{name}.json").write_text(json.dumps(sidecar, indent=2, default=str), encoding="utf-8")
    sidecar["path"] = str(path)
    return sidecar
