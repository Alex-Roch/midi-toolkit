"""Relationships between pieces: separate similarity matrices, families, neighbours,
near-duplicates, shared motifs and tonal sequencing."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .analysis import Analysis, Corpus
from .features import chord_sequence, melody_intervals, onset_histogram
from .theory import fifths_distance, shared_pcs

ASPECTS = ("tonal", "harmonic", "melodic", "rhythm", "key")
# families are key-independent: "similar at heart" should not depend on transposition
DEFAULT_WEIGHTS = {"tonal": 0.25, "harmonic": 0.35, "melodic": 0.25, "rhythm": 0.15, "key": 0.0}


@dataclass
class Relations:
    ids: list[str]
    matrices: dict[str, np.ndarray]
    combined: np.ndarray
    weights: dict[str, float]
    family: dict[str, int] = field(default_factory=dict)
    coords: dict[str, tuple[float, float]] = field(default_factory=dict)
    silhouette: float = 0.0

    def index(self, piece_id: str) -> int:
        return self.ids.index(str(piece_id))

    def neighbours(self, piece_id: str, k: int = 8, aspect: str | None = None) -> list[dict]:
        i = self.index(piece_id)
        m = self.combined if aspect is None else self.matrices[aspect]
        order = [j for j in np.argsort(-m[i]) if j != i][:k]
        out = []
        for j in order:
            row = {"id": self.ids[j], "score": round(float(m[i, j]), 3)}
            row.update({a: round(float(self.matrices[a][i, j]), 3) for a in ASPECTS})
            best = max((a for a in ASPECTS if a != "key"), key=lambda a: self.matrices[a][i, j])
            row["closest_in"] = best
            out.append(row)
        return out


def _cosine_matrix(rows: list[np.ndarray], center: bool = False) -> np.ndarray:
    """Cosine similarity in 0..1. With center=True the corpus mean is removed first, so
    the score reflects how pieces differ from the house norm, not what they all share."""
    x = np.array(rows, dtype=float)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0] = 1
    x = x / norm
    sim = x @ x.T
    return np.clip((sim + 1) / 2 if center else sim, 0, 1)


def _bag_matrix(bags: list[Counter]) -> np.ndarray:
    vocab = sorted({k for b in bags for k in b}, key=repr)
    if not vocab:
        return np.eye(len(bags))
    col = {k: i for i, k in enumerate(vocab)}
    x = np.zeros((len(bags), len(vocab)))
    for r, b in enumerate(bags):
        for k, v in b.items():
            x[r, col[k]] = v
    return _cosine_matrix(list(np.sqrt(x)))


def _ngrams(seq: list, n: int) -> list[tuple]:
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def _rank(m: np.ndarray) -> np.ndarray:
    """Replace each similarity by its percentile among all pairs, so aspects with very
    different spreads can be averaged fairly. 0.9 = closer than 90% of pairs."""
    n = len(m)
    iu = np.triu_indices(n, 1)
    vals = np.sort(m[iu])
    r = np.searchsorted(vals, m, side="right") / max(len(vals), 1)
    np.fill_diagonal(r, 1.0)
    return r


def _pcoa(dist: np.ndarray, dims: int) -> np.ndarray:
    """Classical multidimensional scaling (deterministic)."""
    n = len(dist)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (dist ** 2) @ j
    vals, vecs = np.linalg.eigh(b)
    order = np.argsort(-vals)[:dims]
    return vecs[:, order] * np.sqrt(np.clip(vals[order], 0, None))


def parent_relative_chords(a: Analysis) -> list[str]:
    """Chord roots counted from the parent major scale rather than from the center, so a
    loop keeps the same labels whichever of its chords is heard as home."""
    return [f"{(c.root - a.tonal.parent) % 12}{c.family}" for c in a.chords if c.quality != "note"]


def compute_relations(corpus: Corpus, weights: dict[str, float] | None = None, n_families: int | None = None) -> Relations:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score

    items = list(corpus)
    ids = [a.id for a in items]
    w = dict(DEFAULT_WEIGHTS)
    w.update(weights or {})
    mats: dict[str, np.ndarray] = {}
    # tonal colour: pitch weights counted from the center, plus the Lydian index
    mats["tonal"] = _cosine_matrix([np.append(np.sqrt(a.tonal.profile_rel), a.tonal.lydian_index) for a in items], center=True)
    # harmonic vocabulary: which chords of the collection, and in what order
    uni, bi = [], []
    for a in items:
        seq = parent_relative_chords(a)
        bag = Counter()
        for c in a.chords:
            if c.quality != "note":
                bag[f"{(c.root - a.tonal.parent) % 12}{c.family}"] += (c.end - c.start) / a.piece.tpb
        uni.append(bag)
        dedup = [x for k, x in enumerate(seq) if k == 0 or x != seq[k - 1]]
        bi.append(Counter(_ngrams(dedup + dedup[:1], 2)))       # clips loop: last chord leads to first
    mats["harmonic"] = 0.6 * _bag_matrix(uni) + 0.4 * _bag_matrix(bi)
    # melody: interval vocabulary and short interval patterns (key-independent)
    iv_h, iv_b = [], []
    for a in items:
        iv = melody_intervals(a)
        iv_h.append(Counter(iv))
        iv_b.append(Counter(_ngrams(iv, 2)) + Counter(_ngrams(iv, 3)))
    mats["melodic"] = 0.5 * _bag_matrix(iv_h) + 0.5 * _bag_matrix(iv_b)
    mats["rhythm"] = _cosine_matrix([
        np.concatenate([np.sqrt(onset_histogram(a)),
                        [min(a.texture["strum_share"], 1), min(len(a.events) / (a.bars * 16), 1),
                         a.texture["melody_independence"]]]) for a in items], center=True)
    n = len(items)
    key = np.zeros((n, n))
    for i, a in enumerate(items):
        for j, b in enumerate(items):
            d = fifths_distance(a.tonal.parent, b.tonal.parent)
            key[i, j] = (1 - d / 6) * 0.7 + (0.3 if a.tonal.center == b.tonal.center else 0.0)
    mats["key"] = key
    total = sum(w.values()) or 1
    combined = sum(w[a] * _rank(mats[a]) for a in ASPECTS if w[a]) / total
    np.fill_diagonal(combined, 1.0)
    rel = Relations(ids, mats, combined, w)
    if n >= 12:
        dist = np.clip(1 - combined, 0, None)
        np.fill_diagonal(dist, 0)
        emb = _pcoa(dist, min(8, n - 1))
        best = (-2.0, None)
        for k in ([n_families] if n_families else range(4, 11)):
            labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(emb)
            s = silhouette_score(emb, labels)
            if s > best[0]:
                best = (s, labels)
        # number families from largest (1) to smallest
        rank = {lab: r + 1 for r, (lab, _) in enumerate(Counter(best[1]).most_common())}
        rel.family = {pid: rank[lab] for pid, lab in zip(ids, best[1])}
        rel.silhouette = round(float(best[0]), 3)
        rel.coords = {pid: (round(float(x), 4), round(float(y), 4)) for pid, (x, y) in zip(ids, emb[:, :2])}
    return rel


def near_duplicates(corpus: Corpus, threshold: float = 0.6) -> list[dict]:
    """Pairs sharing most of their (time, pitch) cells under some transposition."""
    items = list(corpus)
    cells = []
    for a in items:
        g = a.meter.grid
        cells.append({(round(n.onset / g), n.pitch) for n in a.piece.notes})
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = cells[i], cells[j]
            if min(len(a), len(b)) / max(len(a), len(b)) < threshold:
                continue
            best, best_t = 0.0, 0
            for t in range(-12, 13):
                shifted = {(o, p + t) for o, p in b}
                inter = len(a & shifted)
                jac = inter / (len(a) + len(b) - inter)
                if jac > best:
                    best, best_t = jac, t
            if best >= threshold:
                out.append({"a": items[i].id, "b": items[j].id, "overlap": round(best, 3), "transpose_b_by": best_t})
    return sorted(out, key=lambda r: -r["overlap"])


def shared_motifs(corpus: Corpus, n: int = 5, min_pieces: int = 4, top: int = 25) -> list[dict]:
    """Melodic interval patterns (key-independent) that recur across pieces."""
    where: dict[tuple, set[str]] = defaultdict(set)
    for a in corpus:
        for g in set(_ngrams(melody_intervals(a), n)):
            if sum(1 for x in g if x != 0) >= n - 1 and len(set(g)) > 1:
                where[g].add(a.id)
    rows = [{"intervals": " ".join(f"{x:+d}" for x in g), "pieces": len(ids), "ids": sorted(ids, key=lambda s: (len(s), s))}
            for g, ids in where.items() if len(ids) >= min_pieces]
    return sorted(rows, key=lambda r: -r["pieces"])[:top]


def tonal_distance(a: Analysis, b: Analysis) -> float:
    """Distance for sequencing: collections a fifth apart are close; a shared center is closer."""
    d = fifths_distance(a.tonal.parent, b.tonal.parent)
    return d + (0.0 if a.tonal.center == b.tonal.center else 0.5)


def plan_sequence(corpus: Corpus, ids: list[str], start: str | None = None) -> list[dict]:
    """Order pieces so neighbours are tonally close (greedy nearest neighbour)."""
    remaining = [str(i) for i in ids]
    cur = str(start) if start else remaining[0]
    remaining.remove(cur)
    order = [{"id": cur, "key": corpus[cur].tonal.key_label, "step": 0.0, "shared_notes": 7}]
    while remaining:
        nxt = min(remaining, key=lambda i: tonal_distance(corpus[cur], corpus[i]))
        order.append({"id": nxt, "key": corpus[nxt].tonal.key_label,
                      "step": tonal_distance(corpus[cur], corpus[nxt]),
                      "shared_notes": shared_pcs(corpus[cur].tonal.parent, corpus[nxt].tonal.parent)})
        remaining.remove(nxt)
        cur = nxt
    return order
