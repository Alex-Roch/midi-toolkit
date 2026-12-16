"""One service layer behind both the CLI and the MCP server. Every method returns
plain JSON-friendly data; every method that makes MIDI writes a sidecar next to it."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from . import transform as T
from .analysis import Analysis, Corpus, analyze_piece, build_corpus, read_overrides_raw, save_overrides
from .features import piece_features
from .io import load_midi
from .provenance import export
from .similarity import Relations, compute_relations, near_duplicates, plan_sequence
from .stylecard import corpus_stats, style_card
from .textfmt import approx_tokens, encode
from .theory import MODES, PC_NAMES
from .validate import validate


class Toolkit:
    def __init__(self, root: str | Path = ".", use_cache: bool = True, output_dir: str | Path | None = None):
        self.root = Path(root)
        self.use_cache = use_cache
        self._out = Path(output_dir) if output_dir else None
        self._corpus: Corpus | None = None
        self._rel: Relations | None = None
        self._lock = threading.RLock()      # the app analyses on a worker thread

    # ------------------------------------------------------------ state
    @property
    def corpus(self) -> Corpus:
        with self._lock:
            if self._corpus is None:
                self._corpus = build_corpus(self.root, self.use_cache)
            return self._corpus

    @property
    def relations(self) -> Relations:
        with self._lock:
            if self._rel is None:
                self._rel = compute_relations(self.corpus)
            return self._rel

    @property
    def out(self) -> Path:
        return self._out or self.root / "output"

    def _name(self, a: Analysis | None, *parts) -> str:
        return "_".join(str(p).replace(" ", "") for p in parts if p not in (None, ""))

    def _result(self, sidecar: dict) -> dict:
        keep = ("path", "operation", "sources", "valid", "errors", "warnings", "analysis", "info", "seed")
        return {k: sidecar[k] for k in keep if k in sidecar}

    # ------------------------------------------------------------ understand
    def build(self) -> dict:
        """Analyse everything and write the catalog, text views and HTML report."""
        import pandas as pd

        from .report import write_report

        c, rel = self.corpus, self.relations
        data = self.root / "data"
        (data / "text").mkdir(parents=True, exist_ok=True)
        tokens = 0
        for a in c:
            text = encode(a)
            tokens += approx_tokens(text)
            (data / "text" / f"{a.id}.txt").write_text(text, encoding="utf-8")
        paths = write_report(c, rel, data / "reports")
        feats = [dict(piece_features(a), family=rel.family.get(a.id, 0)) for a in c]
        notes = [{"piece_id": a.id, "track": n.track, "channel": n.channel, "pitch": n.pitch, "onset_tick": n.onset,
                  "dur_tick": n.dur, "velocity": n.velocity, "release_velocity": n.release_velocity, "layer": l,
                  "q_onset_tick": round(n.onset / a.meter.grid) * a.meter.grid, "ticks_per_beat": a.piece.tpb}
                 for a in c for n, l in zip(a.piece.notes, a.layers)]
        chords = [{"piece_id": a.id, "start_tick": ch.start, "end_tick": ch.end, "label": ch.label,
                   "absolute": ch.abs_label, "rel_root": ch.rel_root, "quality": ch.quality, "fit": ch.fit}
                  for a in c for ch in a.chords]
        events = [{"piece_id": a.id, "onset_tick": e.onset, "q_onset_tick": e.q_onset, "size": len(e.idx),
                   "spread_ticks": e.spread, "strum": e.strum} for a in c for e in a.events]
        near = [dict(piece_id=i, rank=k + 1, **r) for i in rel.ids for k, r in enumerate(rel.neighbours(i, 8))]
        db = data / "catalog.sqlite"
        if db.exists():
            db.unlink()
        with sqlite3.connect(db) as con:
            for name, rows in (("pieces", feats), ("notes", notes), ("chords", chords), ("events", events), ("neighbours", near)):
                pd.DataFrame(rows).to_sql(name, con, index=False)
        return {"pieces": len(c), "catalog": str(db), "report": str(paths["html"]), "review_sheet": str(paths["review"]),
                "audit": str(paths["audit"]), "style_card": str(paths["style"]), "text_dir": str(data / "text"),
                "text_tokens_total": tokens, "families": len(set(rel.family.values())),
                "bootstrap": c.bootstrap_log}

    def overview(self) -> dict:
        s = corpus_stats(self.corpus)
        low = sorted((f for f in s["feats"] if f["confidence"] < 0.25), key=lambda f: f["confidence"])
        return {"pieces": s["n"], "modes": dict(s["modes"]), "meters": dict(s["meters"]), "textures": dict(s["textures"]),
                "entry": dict(s["entry"]), "bars": dict(sorted(s["bars"].items())),
                "strictly_diatonic": s["diatonic"], "mode_left_open": s["ambiguous_mode"],
                "low_confidence": [f["id"] for f in low],
                "lydian_index_0.5_plus": sum(x >= 0.5 for x in s["lydian"]),
                "anomalies": {f["id"]: f["anomalies"] for f in s["feats"] if f["anomalies"]},
                "near_duplicates": near_duplicates(self.corpus)}

    def info(self, piece_id: str) -> dict:
        a = self.corpus[piece_id]
        f = piece_features(a)
        f["family"] = self.relations.family.get(a.id, 0)
        f["evidence"] = a.tonal.evidence
        f["lydian_parts"] = a.tonal.lydian_parts
        f["chords"] = " | ".join(f"{c.label}({c.abs_label})" for c in a.chords[:24])
        return f

    def text(self, piece_id: str) -> str:
        return encode(self.corpus[piece_id])

    def neighbours(self, piece_id: str, k: int = 8, aspect: str | None = None) -> list[dict]:
        rows = self.relations.neighbours(piece_id, k, aspect)
        for r in rows:
            r["tonality"] = self.corpus[r["id"]].tonal.key_label
        return rows

    def find(self, mode: str | None = None, center: str | None = None, min_lydian: float | None = None,
             texture: str | None = None, family: int | None = None, max_confidence: float | None = None) -> list[dict]:
        out = []
        for a in self.corpus:
            t = a.tonal
            if mode and t.mode != mode.lower():
                continue
            if center and PC_NAMES[t.center].lower() != PC_NAMES[T_parse(center)].lower():
                continue
            if min_lydian is not None and t.lydian_index < min_lydian:
                continue
            if texture and a.texture["texture"] != texture:
                continue
            if family is not None and self.relations.family.get(a.id) != family:
                continue
            if max_confidence is not None and t.confidence > max_confidence:
                continue
            out.append({"id": a.id, "key": t.key_label, "confidence": t.confidence, "lydian_index": t.lydian_index,
                        "texture": a.texture["texture"], "bars": a.bars, "family": self.relations.family.get(a.id, 0)})
        return out

    def style_card(self) -> str:
        return style_card(self.corpus)

    def sequence(self, ids: list[str], start: str | None = None) -> list[dict]:
        return plan_sequence(self.corpus, ids, start)

    # ------------------------------------------------------------ tone-match / transform
    def match(self, src: str, target: str, relation: str = "same") -> dict:
        a, b = self.corpus[src], self.corpus[target]
        if relation == "bestfit":
            piece, info = T.best_fit_transposition(a, b)
        else:
            piece, info = T.match_frame(a, b, relation)
        name = self._name(a, a.id, "to", b.id, relation)
        return self._result(export(piece, self.out / "matched", name, f"match:{relation}", [a.id, b.id],
                                   {"relation": relation}, corpus=self.corpus, info=info,
                                   frame=((a.tonal.center + info["semitones"]) % 12, a.tonal.mode)))

    def transpose(self, piece_id: str, semitones: int) -> dict:
        a = self.corpus[piece_id]
        return self._result(export(T.transpose(a.piece, semitones), self.out / "transformed",
                                   self._name(a, a.id, f"tr{semitones:+d}"), "transpose", [a.id],
                                   {"semitones": semitones}, corpus=self.corpus,
                                   frame=((a.tonal.center + semitones) % 12, a.tonal.mode)))

    def recolor(self, piece_id: str, mode: str) -> dict:
        a = self.corpus[piece_id]
        piece, info = T.recolor(a, mode.lower())
        return self._result(export(piece, self.out / "transformed", self._name(a, a.id, mode.lower()), "recolor",
                                   [a.id], {"mode": mode.lower()}, corpus=self.corpus, info=info,
                                   frame=(a.tonal.center, mode.lower())))

    def vary(self, piece_id: str, op: str, steps: int = 1, octaves: int = 1, layer: str = "melody", seed: int = 0) -> dict:
        a = self.corpus[piece_id]
        info: dict = {}
        if op == "invert":
            piece = T.invert_melody(a)
        elif op == "retrograde":
            piece = T.retrograde_melody(a)
        elif op == "augment":
            piece = T.scale_time(a.piece, 2)
        elif op == "diminish":
            piece = T.scale_time(a.piece, 0.5)
            if piece.length_ticks % a.meter.bar_ticks:
                piece = T.loop_to(piece, -(-piece.length_ticks // a.meter.bar_ticks) * a.meter.bar_ticks)
        elif op == "diatonic":
            piece = T.diatonic_transpose(a, steps)
        elif op == "register":
            piece = T.reregister(a, layer, octaves)
        elif op == "restrum":
            piece, info = T.restrum(a, self.corpus, seed=seed)
        else:
            raise ValueError("op must be one of: invert, retrograde, augment, diminish, diatonic, register, restrum")
        params = {"op": op, "steps": steps, "octaves": octaves, "layer": layer}
        tag = {"diatonic": f"diatonic{steps:+d}", "register": f"{layer}{octaves:+d}oct", "restrum": f"restrum-s{seed}"}.get(op, op)
        return self._result(export(piece, self.out / "transformed", self._name(a, a.id, tag), f"vary:{op}", [a.id],
                                   params, seed=seed if op == "restrum" else None, corpus=self.corpus, info=info,
                                   frame=(a.tonal.center, a.tonal.mode) if op != "diatonic" else None))

    def splice(self, parts: list[str], tone_match: bool = True) -> dict:
        """parts like ["17:1-2", "3:5-8", "40"]: piece id, optional bar range."""
        pieces, srcs, info = [], [], []
        first: Analysis | None = None
        for spec in parts:
            pid, _, rng = spec.partition(":")
            a = self.corpus[pid]
            lo, hi = (1, a.bars) if not rng else (int(rng.split("-")[0]), int(rng.split("-")[-1]))
            if first is None:
                first = a
            elif a.meter.label != first.meter.label:
                raise ValueError(f"piece {a.id} is in {a.meter.label}, the first part is in {first.meter.label}")
            seg = T.slice_bars(a, lo, hi)
            shift = T.fold(first.tonal.center - a.tonal.center) if tone_match else 0
            pieces.append(T.transpose(seg, shift))
            srcs.append(a.id)
            info.append({"piece": a.id, "bars": f"{lo}-{hi}", "transposed": shift})
        out = T.splice(pieces)
        name = "splice_" + "_".join(s.replace(":", "b") for s in parts)
        return self._result(export(out, self.out / "recombined", name, "splice", srcs,
                                   {"parts": parts, "tone_match": tone_match}, corpus=self.corpus, info={"parts": info},
                                   frame=(first.tonal.center, first.tonal.mode) if tone_match else None))

    def swap(self, melody: str, harmony: str) -> dict:
        a, b = self.corpus[melody], self.corpus[harmony]
        piece, info = T.layer_swap(a, b)
        return self._result(export(piece, self.out / "recombined", f"melody{a.id}_over_{b.id}", "layer_swap",
                                   [a.id, b.id], {}, corpus=self.corpus, info=info,
                                   frame=(b.tonal.center, b.tonal.mode)))

    # ------------------------------------------------------------ generate
    def continue_piece(self, piece_id: str, n: int = 1, seed: int = 0, bars: int = 8, order: int = 2,
                       join: bool = True) -> list[dict]:
        """New bars that carry on from a piece. With join, the file is the original followed
        by the continuation; otherwise the continuation alone."""
        from .generate.markov import continuation

        src = self.corpus[piece_id]
        results = []
        for k in range(n):
            s = seed + k
            cont, info = continuation(self.corpus, src.id, s, bars, order, self.relations)
            piece = T.splice([T.slice_bars(src, 1, src.bars), cont]) if join else cont
            name = self._name(None, src.id, "continued" if join else "continuation", f"{bars}bars", f"s{s}")
            side = export(piece, self.out / "continued", name, "generate:continuation", [src.id],
                          {"bars": bars, "order": order, "join": join, "attempt": info["attempt"]}, seed=s,
                          corpus=self.corpus, frame=(info["center"], info["mode"]),
                          info={"continuation_check": info["validation"], "chords": info["chords"],
                                "primed_with": info["primed_with"], "form": info["form"],
                                "trained_on": info["trained_on"]})
            if not info["validation"]["ok"]:
                side["valid"], side["errors"] = False, side["errors"] + info["validation"]["errors"]
            results.append(self._result(side))
        return results

    def generate(self, n: int = 1, seed: int = 0, bars: int = 8, mode: str | None = None, center: str | None = None,
                 like: str | None = None, family: int | None = None, donor: str | None = None, meter: str = "4/4",
                 order: int = 2, min_lydian: float | None = None) -> list[dict]:
        from .generate.markov import generate

        results = []
        for k in range(n):
            s = seed + k
            piece, info = generate(self.corpus, s, bars, mode, center, like, family, donor, meter, order,
                                   self.relations, min_lydian)
            key = f"{PC_NAMES[info['center']]}{info['mode']}"
            name = self._name(None, "markov", key, f"{bars}bars", f"like{like}" if like else "", f"s{s}")
            params = {"bars": bars, "mode": mode, "center": center, "like": like, "family": family, "meter": meter,
                      "order": order, "min_lydian": min_lydian, "attempt": info["attempt"]}
            side = export(piece, self.out / "generated", name, "generate:markov",
                          [info["texture_donor"]], params, seed=s, corpus=self.corpus, check_novelty=True,
                          frame=(info["center"], info["mode"]),
                          info={k2: info[k2] for k2 in ("chords", "form", "texture_donor", "trained_on")})
            results.append(self._result(side))
        return results

    def compose(self, like: str | None = None, mode: str | None = None, center: str | None = None, bars: int = 8,
                lydian: float | None = None, notes: str = "", rounds: int = 3, donor: str | None = None,
                name: str | None = None, log=print) -> dict:
        """Claude writes a piece in the text format; the toolkit validates and it revises."""
        from .generate import llm

        piece, info = llm.generate(self.corpus, self.relations, like, mode, center, bars, lydian=lydian,
                                   notes=notes, rounds=rounds, donor=donor, log=log)
        if piece is None:
            return {"valid": False, "errors": (info["rounds"][-1]["errors"] if info["rounds"] else ["no reply"]), "info": info}
        b = info["brief"]
        fname = name or self._name(None, "claude", f"{b['center']}{b['mode']}", f"{bars}bars", f"like{like}" if like else "")
        fname = _unique(self.out / "generated", fname)
        side = export(piece, self.out / "generated", fname, "generate:claude", info["examples"], b,
                      corpus=self.corpus, check_novelty=True, frame=(T_parse(b["center"]), b["mode"]),
                      info={"model": info["model"], "rounds": info["rounds"], "texture_donor": donor})
        return self._result(side)

    def decode_text(self, text: str, name: str = "from_text", donor: str | None = None) -> dict:
        """Turn a piece written in the text format into MIDI (after parsing and validation).
        This is how an LLM session writes music without an API key in the toolkit."""
        from .generate.llm import check_text

        from .textfmt import parse

        piece, report = check_text(text, self.corpus, donor)
        if piece is None or not report["ok"]:
            return {"valid": False, "errors": report["errors"], "warnings": report["warnings"]}
        fname = _unique(self.out / "generated", name)
        side = export(piece, self.out / "generated", fname, "decode_text", [donor] if donor else [],
                      {"texture_donor": donor}, corpus=self.corpus, check_novelty=True, info={"text": text},
                      frame=(parse(text).center, parse(text).mode))
        return self._result(side)

    # ------------------------------------------------------------ files and labels
    def piece_path(self, piece_id: str) -> Path:
        """The original file of a corpus piece (read-only: copy it, never write to it)."""
        return self.root / "corpus" / "raw" / Path(self.corpus[piece_id].piece.source).name

    def analyze_file(self, path: str | Path) -> Analysis:
        """Analyse any MIDI file the way corpus pieces are analysed. A toolkit output is
        read in the key it was built in when its sidecar says so."""
        path = Path(path)
        piece = load_midi(path)
        ov: dict = {}
        side = path.with_suffix(".json")
        if side.exists():
            try:
                meta = json.loads(side.read_text(encoding="utf-8"))
                center, _, mode = str(meta.get("analysis", {}).get("key", "")).partition(" ")
                if meta.get("frame") == "intended" and mode in MODES:
                    ov = {"center": T_parse(center), "mode": mode}
            except (ValueError, OSError):
                pass
        return analyze_piece(piece, ov, self.corpus.house)

    def list_outputs(self) -> list[dict]:
        """Every MIDI file under output/, newest first, with what its sidecar says about it."""
        rows = []
        for mid in self.out.rglob("*.mid") if self.out.is_dir() else ():
            meta: dict = {}
            side = mid.with_suffix(".json")
            if side.exists():
                try:
                    meta = json.loads(side.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    meta = {}
            a = meta.get("analysis", {})
            mtime = mid.stat().st_mtime
            rows.append({
                "path": str(mid), "file": mid.name, "folder": mid.parent.name,
                "operation": meta.get("operation", ""), "sources": meta.get("sources", []),
                "key": a.get("key", ""), "bars": a.get("bars"), "notes": a.get("notes"),
                "valid": meta.get("valid"), "errors": meta.get("errors", []), "warnings": meta.get("warnings", []),
                "seed": meta.get("seed"), "mtime": mtime,
                "created": datetime.fromtimestamp(mtime, timezone.utc).astimezone().isoformat(timespec="seconds"),
            })
        rows.sort(key=lambda r: (-r["mtime"], r["file"]))
        return rows

    def delete_output(self, path: str | Path) -> dict:
        """Delete one generated file and its sidecar. Refuses anything outside output/."""
        p = Path(path).resolve()
        if p.suffix.lower() != ".mid" or not p.is_relative_to(self.out.resolve()):
            raise ValueError(f"{path} is not a MIDI file inside {self.out}")
        removed = []
        for f in (p, p.with_suffix(".json")):
            if f.is_file():
                f.unlink()
                removed.append(str(f))
        return {"removed": removed}

    def set_label(self, piece_id: str, center: str | None = None, mode: str | None = None) -> dict:
        """Record the composer's own label for a piece in corpus/overrides.yaml and re-analyse.
        Passing neither center nor mode removes the correction."""
        pid = self.corpus[piece_id].id
        path = self.root / "corpus" / "overrides.yaml"
        entries = read_overrides_raw(path)
        entry = entries.get(pid, {})
        if center is None and mode is None:
            entry.pop("center", None)
            entry.pop("mode", None)
        if center is not None:
            entry["center"] = PC_NAMES[T_parse(center)]
        if mode is not None:
            if mode.lower() not in MODES:
                raise ValueError(f"unknown mode {mode!r}; use one of {', '.join(MODES)}")
            entry["mode"] = mode.lower()
        entries[pid] = entry
        save_overrides(path, entries)
        self.reload()
        t = self.corpus[pid].tonal
        return {"id": pid, "key": t.key_label, "label_source": t.source, "confidence": t.confidence,
                "overrides": str(path)}

    def reload(self) -> None:
        """Forget the analysis so the next use re-reads the corpus and overrides."""
        with self._lock:
            self._corpus = None
            self._rel = None

    def validate_file(self, path: str, novelty: bool = True) -> dict:
        piece = load_midi(path)
        a = analyze_piece(piece, None, self.corpus.house)
        return validate(a, self.corpus, check_novelty=novelty)


def T_parse(name: str) -> int:
    from .theory import parse_pc
    return parse_pc(name)


def _unique(folder: Path, name: str) -> str:
    if not (folder / f"{name}.mid").exists():
        return name
    k = 2
    while (folder / f"{name}-{k}.mid").exists():
        k += 1
    return f"{name}-{k}"
