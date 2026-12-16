"""Tonal analysis: pitch collection, tonal center, mode and Lydian index.

Collection and center are estimated separately. A major/minor key-finder would
call F Lydian "C major" because the notes are the same; here the collection says
*which notes* and the center says *where home is*. Mode is the center's position
in the collection.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .harmony import Chord
from .io import Note, Piece
from .theory import MAJOR, MAJOR_FAMILY, MODES, PC_NAMES, mode_parent

MODE_ORDER = ["ionian", "aeolian", "lydian", "dorian", "mixolydian", "phrygian", "locrian"]
EVIDENCE_WEIGHTS = {
    "first_bass": 2.5, "bass_duration": 2.5, "chord_root_duration": 2.0, "first_chord_root": 1.0,
    "last_bass": 0.4, "pitch_duration": 1.0, "melody_rest_tones": 0.6, "house_profile": 2.0,
}


@dataclass
class Tonal:
    center: int
    mode: str
    confidence: float                       # 0..1 margin between the top two centers
    alt_center: int
    alt_mode: str
    parent: int                             # tonic pc of the parent major collection
    mode_alternatives: list[str]            # modes that fit equally well (missing degrees)
    collections: list[int]                  # every diatonic collection with the best coverage
    out_of_collection: float                # duration share outside the parent collection
    n_pcs: int
    lydian_index: float
    lydian_parts: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    profile_abs: list[float] = field(default_factory=list)
    profile_rel: list[float] = field(default_factory=list)
    source: str = "auto"                    # "auto" or "override"

    @property
    def center_name(self) -> str:
        return PC_NAMES[self.center]

    @property
    def key_label(self) -> str:
        return f"{PC_NAMES[self.center]} {self.mode}"

    @property
    def family(self) -> str:
        return "major" if self.mode in MAJOR_FAMILY else "minor"


def pc_profile(notes: list[Note]) -> np.ndarray:
    """Duration-weighted pitch-class profile (sums to 1)."""
    h = np.zeros(12)
    for n in notes:
        h[n.pitch % 12] += max(n.dur, 1)
    return h / h.sum() if h.sum() else h


def collection_candidates(profile: np.ndarray, tol: float = 1e-6) -> tuple[list[int], float]:
    """Parent-major tonics whose diatonic set covers the most duration, and that coverage."""
    cov = np.array([sum(profile[(r + x) % 12] for x in MAJOR) for r in range(12)])
    best = cov.max()
    return [r for r in range(12) if cov[r] >= best - tol], float(best)


def mode_candidates(profile: np.ndarray, center: int, tol: float = 1e-6) -> list[str]:
    """Modes on `center` that cover the piece's notes best. Several tie when a
    distinguishing degree (often the 4th or 7th) never appears."""
    cov = {m: sum(profile[(center + x) % 12] for x in MODES[m]) for m in MODE_ORDER}
    best = max(cov.values())
    return [m for m in MODE_ORDER if cov[m] >= best - tol]


def _norm(v: np.ndarray) -> np.ndarray:
    s = v.sum()
    return v / s if s > 0 else v


def center_evidence(piece: Piece, layers: list[str], chords: list[Chord],
                    house: dict | None = None) -> dict[str, np.ndarray]:
    """One 12-vector per kind of evidence; each sums to 1 (or is all zero)."""
    notes = piece.notes
    ev: dict[str, np.ndarray] = {}
    prof = pc_profile(notes)
    ev["pitch_duration"] = prof
    bass = [n for n, l in zip(notes, layers) if l == "bass"]
    if not bass:   # no bass layer: use the lowest note sounding in each chord span
        bass = []
        for ch in chords:
            snd = [n for n in notes if n.onset < ch.end and n.end > ch.start]
            if snd:
                lo = min(snd, key=lambda n: n.pitch)
                bass.append(Note(ch.start, lo.pitch, ch.end - ch.start, lo.velocity))
    ev["bass_duration"] = pc_profile(bass) if bass else np.zeros(12)
    v = np.zeros(12)
    if notes:
        t0 = min(n.onset for n in notes)
        first = [n for n in notes if n.onset - t0 < piece.tpb // 2]
        v[min(first, key=lambda n: n.pitch).pitch % 12] = 1
    ev["first_bass"] = v
    v = np.zeros(12)
    if bass:
        v[max(bass, key=lambda n: (n.onset, -n.pitch)).pitch % 12] = 1
    ev["last_bass"] = v
    v = np.zeros(12)
    for ch in chords:
        v[ch.root] += ch.end - ch.start
    ev["chord_root_duration"] = _norm(v)
    v = np.zeros(12)
    if chords:
        v[chords[0].root] = 1
    ev["first_chord_root"] = v
    # long melody notes tend to rest on 1, 3 or 5 of the center
    mel = sorted((n for n, l in zip(notes, layers) if l == "melody"), key=lambda n: -n.dur)
    v = np.zeros(12)
    for n in mel[: max(1, len(mel) // 4)]:
        for off, wt in ((0, 1.0), (7, 0.6), (4, 0.3), (3, 0.3)):
            v[(n.pitch - off) % 12] += wt * n.dur
    ev["melody_rest_tones"] = _norm(v)
    if house and house.get("profile") is not None:
        hp = np.asarray(house["profile"])
        v = np.array([max(0.0, float(np.corrcoef(np.roll(prof, -c), hp)[0, 1])) for c in range(12)])
        ev["house_profile"] = _norm(v)
    return ev


def lydian_index(profile_rel: np.ndarray, chords: list[Chord], center: int, notes: list[Note]) -> tuple[float, dict]:
    """0..1: how Lydian the piece is around its center.

    Components: #4 against natural 4, the major II chord, #4 sounding over the
    tonic chord, and the absence of the IV chord. Zero when the center's third is minor.
    """
    maj3, min3 = profile_rel[4], profile_rel[3]
    s4, n4 = profile_rel[6], profile_rel[5]
    total = sum(c.end - c.start for c in chords) or 1
    ii_maj = sum(c.end - c.start for c in chords if (c.root - center) % 12 == 2 and c.family in ("maj", "dom")) / total
    iv = sum(c.end - c.start for c in chords if (c.root - center) % 12 == 5 and c.family == "maj") / total
    tonic_time = sharp_over_tonic = 0
    sharp_pc = (center + 6) % 12
    for c in chords:
        if c.root == center and c.family == "maj":
            tonic_time += c.end - c.start
            if any(n.pitch % 12 == sharp_pc and n.onset < c.end and n.end > c.start for n in notes):
                sharp_over_tonic += c.end - c.start
    parts = {
        "sharp4_share": round(float(s4 / (s4 + n4)) if s4 + n4 > 0 else 0.0, 3),
        "sharp4_weight": round(float(s4), 3),
        "natural4_weight": round(float(n4), 3),
        "II_major_share": round(float(ii_maj), 3),
        "sharp4_over_tonic": round(sharp_over_tonic / tonic_time if tonic_time else 0.0, 3),
        "IV_major_share": round(float(iv), 3),
        "major_third": bool(maj3 > min3),
    }
    if maj3 <= min3:
        return 0.0, parts
    presence = min(1.0, s4 / 0.04)     # a passing #4 counts less than a sustained one
    idx = (0.50 * parts["sharp4_share"] * presence
           + 0.25 * min(1.0, ii_maj / 0.2)
           + 0.15 * parts["sharp4_over_tonic"]
           + 0.10 * (1.0 - min(1.0, iv / 0.2)) * (1.0 if s4 > 0 else 0.0))
    return round(float(idx), 3), parts


def analyze_tonal(piece: Piece, layers: list[str], chords: list[Chord],
                  house: dict | None = None, override: dict | None = None) -> Tonal:
    notes = piece.notes
    prof = pc_profile(notes)
    colls, coverage = collection_candidates(prof)
    ev = center_evidence(piece, layers, chords, house)
    score = np.zeros(12)
    for k, v in ev.items():
        score += EVIDENCE_WEIGHTS[k] * v
    present = prof > 0
    score = np.where(present, score, 0.0)
    for c in range(12):
        if present[c]:
            # a center whose own triad is diminished (locrian) is very unlikely
            if not present[(c + 7) % 12] and present[(c + 6) % 12]:
                score[c] *= 0.5
    order = np.argsort(-score)
    center, alt = int(order[0]), int(order[1])
    conf = float((score[center] - score[alt]) / score[center]) if score[center] > 0 else 0.0
    source = "auto"
    if override and override.get("center") is not None:
        center, conf, source = int(override["center"]), 1.0, "override"
        if alt == center:
            alt = int(order[0]) if int(order[0]) != center else int(order[1])

    def pick_mode(c: int) -> tuple[str, list[str]]:
        # When a deciding note never appears, take the plainest reading: ionian before
        # lydian or mixolydian, aeolian before dorian or phrygian (composer's guidance:
        # pieces without a fourth are major, not Lydian). Lydian needs a sounding #4.
        cands = mode_candidates(prof, c)
        return cands[0], cands

    mode, cands = pick_mode(center)
    if override and override.get("mode"):
        mode, source = override["mode"], "override"
        cands = [mode]
    alt_mode, _ = pick_mode(alt)
    parent = mode_parent(center, mode)
    ooc = 1.0 - sum(prof[(parent + x) % 12] for x in MAJOR)
    rel = np.roll(prof, -center)
    for ch in chords:
        ch.rel_root = (ch.root - center) % 12
    lyd, parts = lydian_index(rel, chords, center, notes)
    top = {k: PC_NAMES[int(np.argmax(v))] for k, v in ev.items() if v.sum() > 0}
    return Tonal(
        center=center, mode=mode, confidence=round(conf, 3), alt_center=alt, alt_mode=alt_mode,
        parent=parent, mode_alternatives=cands, collections=colls,
        out_of_collection=round(float(max(ooc, 0.0)), 4), n_pcs=int(present.sum()),
        lydian_index=lyd, lydian_parts=parts, evidence=top,
        profile_abs=[round(float(x), 4) for x in prof], profile_rel=[round(float(x), 4) for x in rel],
        source=source,
    )


def house_profile(tonals: list[Tonal], min_conf: float = 0.35) -> dict:
    """The composer's own center-relative pitch profile and mode habits, learned from
    confirmed (override) pieces and from confidently analysed ones."""
    trusted = [t for t in tonals if t.source == "override" or t.confidence >= min_conf]
    if len(trusted) < 5:
        return {}
    profile = np.mean([t.profile_rel for t in trusted], axis=0)
    counts: dict[str, float] = {}
    for t in trusted:
        if len(t.mode_alternatives) == 1:
            counts[t.mode] = counts.get(t.mode, 0) + 1
    total = sum(counts.values()) or 1
    return {"profile": profile.tolist(), "mode_prior": {m: c / total for m, c in counts.items()},
            "n_trusted": len(trusted)}
