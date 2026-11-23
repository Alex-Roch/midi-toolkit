"""Self-contained HTML report: overview, map of the corpus, per-piece piano roll and
analysis, review sheet with an overrides builder. Works offline (no external files)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .analysis import Corpus
from .features import piece_features
from .similarity import Relations, near_duplicates, shared_motifs
from .stylecard import style_card
from .textfmt import approx_tokens, encode
from .theory import PC_NAMES

LAYER_CODE = {"melody": 0, "harmony": 1, "bass": 2}


def report_data(corpus: Corpus, rel: Relations) -> dict:
    pieces = []
    for a in corpus:
        f = piece_features(a)
        t = a.tonal
        text = encode(a)
        pieces.append({
            "id": a.id, "bars": a.bars, "meter": a.meter.label, "tpb": a.piece.tpb, "len": a.piece.length_ticks,
            "bar": a.meter.bar_ticks, "center": PC_NAMES[t.center], "mode": t.mode, "alts": t.mode_alternatives,
            "conf": t.confidence, "alt": f["alt"], "coll": f["collection"], "lyd": t.lydian_index,
            "lp": t.lydian_parts, "ev": t.evidence, "ooc": t.out_of_collection, "npc": t.n_pcs, "src": t.source,
            "tex": f["texture"], "strum": f["strum_share"], "entry": f["entry"], "poly": f["max_polyphony"],
            "fam": rel.family.get(a.id, 0), "xy": rel.coords.get(a.id, (0, 0)),
            "prof": t.profile_rel, "tok": approx_tokens(text), "text": text,
            "chords": [[c.start, c.end, c.label, c.abs_label] for c in a.chords],
            "notes": [[n.onset, n.dur, n.pitch, n.velocity, LAYER_CODE[l]] for n, l in zip(a.piece.notes, a.layers)],
            "nb": [[r["id"], r["score"], r["closest_in"]] for r in rel.neighbours(a.id, 6)],
            "anom": a.piece.anomalies,
        })
    return {"pieces": pieces, "dups": near_duplicates(corpus), "motifs": shared_motifs(corpus),
            "style": style_card(corpus), "silhouette": rel.silhouette,
            "bootstrap": corpus.bootstrap_log, "weights": rel.weights}


def write_report(corpus: Corpus, rel: Relations, out_dir: str | Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = report_data(corpus, rel)
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    fragment = TEMPLATE.replace("__DATA__", payload)
    full = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"></head><body>\n"
            + fragment + "\n</body></html>\n")
    paths = {"html": out_dir / "report.html", "fragment": out_dir / "report.fragment.html",
             "review": out_dir / "review.csv", "audit": out_dir / "audit.csv", "style": out_dir / "style_card.md"}
    paths["html"].write_text(full, encoding="utf-8")
    paths["fragment"].write_text(fragment, encoding="utf-8")
    paths["style"].write_text(data["style"], encoding="utf-8")
    feats = [piece_features(a) for a in corpus]
    for f in feats:
        f["family"] = rel.family.get(f["id"], 0)
    with paths["audit"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(feats[0]))
        w.writeheader()
        w.writerows(feats)
    cols = ["id", "center", "mode", "confidence", "alt", "mode_alternatives", "collection", "lydian_index",
            "out_of_collection", "texture", "bars", "label_source"]
    with paths["review"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(feats, key=lambda f: f["confidence"]))
    return paths


TEMPLATE = r"""<title>MIDI Corpus Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
/* layout: one reading column; a sticky piece inspector sits beside the map on wide screens */
:root{
  --bg:#f6f5f2; --surface:#ffffff; --sunk:#eceae4; --fg:#1d1c1a; --muted:#66625b; --line:#d9d5cc;
  --accent:#9a5b00; --accent-soft:#f3e3c4;
  --lydian:#c27c00; --ionian:#0f7f78; --aeolian:#5b54c9; --dorian:#b0437a; --mixolydian:#3d7ab8; --other:#7b776f;
  --melody:#c2410c; --harmony:#6f7f93; --bass:#1f4f8f;
  --good:#1b7f4b; --warn:#a86400; --bad:#b3261e;
  --sans:"Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
  --mono:"Cascadia Mono",Consolas,"SF Mono",Menlo,monospace;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#17171a; --surface:#202024; --sunk:#131316; --fg:#eceae6; --muted:#a09c94; --line:#34343a;
  --accent:#f0b24a; --accent-soft:#3a2c12;
  --lydian:#f0b24a; --ionian:#4fc7bd; --aeolian:#9f99ff; --dorian:#ee82b4; --mixolydian:#7db7ee; --other:#a09c94;
  --melody:#ff9466; --harmony:#8494a8; --bass:#6ea8f0;
  --good:#5fcf94; --warn:#f0b24a; --bad:#ff8a80; color-scheme:dark } }
:root[data-theme="dark"]{
  --bg:#17171a; --surface:#202024; --sunk:#131316; --fg:#eceae6; --muted:#a09c94; --line:#34343a;
  --accent:#f0b24a; --accent-soft:#3a2c12;
  --lydian:#f0b24a; --ionian:#4fc7bd; --aeolian:#9f99ff; --dorian:#ee82b4; --mixolydian:#7db7ee; --other:#a09c94;
  --melody:#ff9466; --harmony:#8494a8; --bass:#6ea8f0;
  --good:#5fcf94; --warn:#f0b24a; --bad:#ff8a80; color-scheme:dark }
*{box-sizing:border-box}
body{background:var(--bg);color:var(--fg);font:15px/1.5 var(--sans);margin:0;
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:24px 64px}
.wrap{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:28px}
h1{font-size:26px;line-height:1.2;margin:0;font-weight:650;letter-spacing:-.01em;text-wrap:balance}
h2{font-size:18px;margin:0 0 4px;font-weight:650;text-wrap:balance}
h3{font-size:12px;margin:0 0 6px;font-weight:650;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
p{margin:0;max-width:70ch} .muted{color:var(--muted)} .mono{font-family:var(--mono);font-size:13px}
.num{font-variant-numeric:tabular-nums}
section{display:flex;flex-direction:column;gap:12px}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:6px;overflow:hidden}
.fact{background:var(--surface);padding:12px 14px}
.fact b{display:block;font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
.fact span{color:var(--muted);font-size:13px}
.bars{display:flex;flex-direction:column;gap:6px}
.barrow{display:grid;grid-template-columns:110px 1fr 44px;gap:10px;align-items:center;font-size:13px}
.barrow i{display:block;height:12px;border-radius:2px;min-width:2px}
.track{background:var(--sunk);border-radius:2px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:24px}
.cols>*{min-width:0}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:24px;align-items:start}
@media (max-width:860px){.split{grid-template-columns:minmax(0,1fr)}}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:14px;display:flex;flex-direction:column;gap:12px;min-width:0}
svg{display:block;width:100%;height:auto}
.map circle{cursor:pointer;stroke:var(--surface);stroke-width:1}
.map circle.sel{stroke:var(--fg);stroke-width:2.5}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;color:var(--muted)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:5px;overflow:hidden}
.seg button{border:0;background:var(--surface);color:var(--fg);padding:5px 10px;font:inherit;font-size:13px;cursor:pointer}
.seg button[aria-pressed="true"]{background:var(--accent-soft);color:var(--fg);font-weight:600}
button.act,select,input[type=search]{font:inherit;font-size:13px;color:var(--fg);background:var(--surface);border:1px solid var(--line);border-radius:5px;padding:5px 10px}
button.act{cursor:pointer} button.act:hover{border-color:var(--accent)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.row{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center}
.key{font-size:20px;font-weight:650}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;border:1px solid var(--line);color:var(--muted)}
.pill.low{color:var(--bad);border-color:var(--bad)} .pill.mid{color:var(--warn);border-color:var(--warn)} .pill.high{color:var(--good);border-color:var(--good)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 14px;font-size:13px}
.kv dt{color:var(--muted)} .kv dd{margin:0;min-width:0;overflow-wrap:anywhere}
.scroll{overflow-x:auto}
pre{margin:0;background:var(--sunk);border-radius:5px;padding:10px;font:12px/1.45 var(--mono);overflow:auto;max-height:260px;white-space:pre}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:5px 9px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{position:sticky;top:0;background:var(--surface);cursor:pointer;font-weight:600;color:var(--muted);user-select:none}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tbody tr{cursor:pointer} tbody tr:hover{background:var(--sunk)} tbody tr.sel{background:var(--accent-soft)}
.tablebox{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:6px;background:var(--surface)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.links a{color:var(--accent);cursor:pointer;text-decoration:underline;margin-right:10px}
textarea{width:100%;min-height:110px;font:12px/1.45 var(--mono);background:var(--sunk);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:10px}
details summary{cursor:pointer;font-weight:600}
</style>
<div class="wrap">
<header style="display:flex;flex-direction:column;gap:8px">
  <h1>MIDI Corpus Report</h1>
  <p class="muted" id="lede"></p>
</header>

<section>
  <div class="facts" id="facts"></div>
</section>

<section>
  <div class="cols">
    <div><h3>Mode, by detected center</h3><div class="bars" id="modes"></div></div>
    <div><h3>Lydian index</h3><div class="bars" id="lyd"></div></div>
    <div><h3>Texture</h3><div class="bars" id="tex"></div></div>
  </div>
</section>

<section>
  <h2>Map and piece inspector</h2>
  <p class="muted">Each dot is a piece; closer dots are more alike in tonal colour, chords, melody and rhythm, regardless of key. Select a dot, or a row in the review sheet, to inspect and hear it.</p>
  <div class="split">
    <div class="panel">
      <div class="row"><span class="muted">Colour by</span>
        <div class="seg" id="colorby"><button data-v="mode" aria-pressed="true">Mode</button><button data-v="fam" aria-pressed="false">Family</button><button data-v="conf" aria-pressed="false">Confidence</button></div></div>
      <div class="map"><svg id="map" viewBox="0 0 520 420" role="img" aria-label="Similarity map of the corpus"></svg></div>
      <div class="legend" id="legend"></div>
    </div>
    <div class="panel" id="insp"></div>
  </div>
</section>

<section>
  <h2>Review sheet</h2>
  <p class="muted">Lowest confidence first. Where the tool is wrong, choose the right center and mode in the inspector; corrections collect below as text for <span class="mono">corpus/overrides.yaml</span>.</p>
  <div class="row"><input type="search" id="q" placeholder="Filter: id, key, mode, texture" aria-label="Filter pieces" style="min-width:240px">
    <span class="muted num" id="count"></span></div>
  <div class="tablebox"><table id="tbl"><thead></thead><tbody></tbody></table></div>
  <div><h3>Corrections for overrides.yaml</h3>
    <textarea id="yaml" readonly aria-label="Overrides YAML"></textarea>
    <div class="row" style="margin-top:8px"><button class="act" id="copy">Copy</button><button class="act" id="clear">Clear corrections</button><span class="muted" id="copied"></span></div></div>
</section>

<section>
  <h2>Families</h2>
  <p class="muted" id="famnote"></p>
  <div class="tablebox" style="max-height:none"><table id="fams"><thead><tr><th>Family</th><th class="n">Pieces</th><th>Modes</th><th>Textures</th><th class="n">Median Lydian</th><th>Members</th></tr></thead><tbody></tbody></table></div>
</section>

<section>
  <div class="cols">
    <div><h2>Near-duplicates</h2><p class="muted">Pairs sharing most of their notes, at any transposition.</p><div id="dups" style="margin-top:8px"></div></div>
    <div><h2>Shared melodic patterns</h2><p class="muted">Interval sequences (in semitones) that recur across pieces.</p><div id="motifs" style="margin-top:8px"></div></div>
  </div>
</section>

<section>
  <details><summary>Style card</summary><pre id="style" style="max-height:none;white-space:pre-wrap;margin-top:8px"></pre></details>
</section>
</div>
<script>
const D = __DATA__;
const P = D.pieces, byId = Object.fromEntries(P.map(p => [p.id, p]));
const $ = s => document.querySelector(s);
const el = (t, a = {}, h = "") => { const e = document.createElement(t); for (const k in a) e.setAttribute(k, a[k]); e.innerHTML = h; return e; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const MODES = ["lydian","ionian","aeolian","dorian","mixolydian","phrygian","locrian"];
const modeVar = m => ["lydian","ionian","aeolian","dorian","mixolydian"].includes(m) ? `var(--${m})` : "var(--other)";
const FAMC = ["#c27c00","#0f7f78","#5b54c9","#b0437a","#3d7ab8","#6a8f1f","#b3541e","#7b776f","#8a4fb5","#2f8f5b"];
const NAMES = ["C","Db","D","Eb","E","F","F#","G","Ab","A","Bb","B"];
const confClass = c => c < 0.2 ? "low" : c < 0.4 ? "mid" : "high";
const pct = x => Math.round(x * 100) + "%";
let sel = null, colorBy = "mode", sortKey = "conf", sortDir = 1, fixes = {};
try { fixes = JSON.parse(localStorage.getItem("midikit-fixes") || "{}"); } catch (e) {}

// ---------- overview
const count = (f) => P.reduce((m, p) => (m[f(p)] = (m[f(p)] || 0) + 1, m), {});
function bars(host, counts, color, order) {
  const keys = order || Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
  const max = Math.max(...keys.map(k => counts[k] || 0), 1);
  host.innerHTML = keys.map(k => `<div class="barrow"><span>${esc(k)}</span><div class="track"><i style="width:${(counts[k]||0)/max*100}%;background:${color(k)}"></i></div><span class="num muted" style="text-align:right">${counts[k]||0}</span></div>`).join("");
}
const lowConf = P.filter(p => p.conf < 0.2).length, amb = P.filter(p => p.alts.length > 1).length;
const med = a => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
$("#lede").textContent = `${P.length} pieces analysed. Tonal labels are estimates until you confirm them: ${lowConf} have low confidence and ${amb} use too few notes to fix the mode.`;
$("#facts").innerHTML = [
  [P.length, "pieces"], [med(P.map(p => p.bars)), "bars, median length"],
  [P.filter(p => p.mode === "lydian").length, "centred on a Lydian degree"],
  [P.filter(p => p.lyd >= 0.5).length, "with Lydian index 0.5 or more"],
  [P.filter(p => p.ooc === 0).length, "strictly diatonic"], [med(P.map(p => p.poly)), "notes at once, median peak"],
].map(([b, s]) => `<div class="fact"><b>${b}</b><span>${s}</span></div>`).join("");
bars($("#modes"), count(p => p.mode), modeVar);
const lb = ["0", "0.01–0.24", "0.25–0.49", "0.5–0.74", "0.75–1"];
bars($("#lyd"), count(p => p.lyd === 0 ? lb[0] : p.lyd < .25 ? lb[1] : p.lyd < .5 ? lb[2] : p.lyd < .75 ? lb[3] : lb[4]), () => "var(--lydian)", lb);
bars($("#tex"), count(p => p.tex), () => "var(--harmony)");

// ---------- map
const xs = P.map(p => p.xy[0]), ys = P.map(p => p.xy[1]);
const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
const mx = x => 16 + (x - x0) / ((x1 - x0) || 1) * 488, my = y => 16 + (y - y0) / ((y1 - y0) || 1) * 388;
const colorOf = p => colorBy === "mode" ? modeVar(p.mode) : colorBy === "fam" ? FAMC[(p.fam - 1) % FAMC.length] : `var(--${p.conf < .2 ? "bad" : p.conf < .4 ? "warn" : "good"})`;
function drawMap() {
  $("#map").innerHTML = P.map(p => `<circle cx="${mx(p.xy[0]).toFixed(1)}" cy="${my(p.xy[1]).toFixed(1)}" r="${p.id === sel ? 8 : 5.5}" fill="${colorOf(p)}" class="${p.id === sel ? "sel" : ""}" data-id="${p.id}" tabindex="0"><title>${p.id}: ${p.center} ${p.mode}</title></circle>`).join("");
  const items = colorBy === "mode" ? Object.keys(count(p => p.mode)).map(m => [modeVar(m), m])
    : colorBy === "fam" ? [...new Set(P.map(p => p.fam))].sort((a, b) => a - b).map(f => [FAMC[(f - 1) % FAMC.length], "family " + f])
    : [["var(--bad)", "low (< 0.2)"], ["var(--warn)", "medium"], ["var(--good)", "high (≥ 0.4)"]];
  $("#legend").innerHTML = items.map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join("");
}
$("#map").addEventListener("click", e => { const id = e.target.dataset && e.target.dataset.id; if (id) select(id); });
$("#map").addEventListener("keydown", e => { if (e.key === "Enter" && e.target.dataset.id) select(e.target.dataset.id); });
$("#colorby").addEventListener("click", e => { const v = e.target.dataset.v; if (!v) return; colorBy = v;
  document.querySelectorAll("#colorby button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === v)); drawMap(); });

// ---------- inspector
function roll(p) {
  const lo = Math.min(...p.notes.map(n => n[2])) - 1, hi = Math.max(...p.notes.map(n => n[2])) + 1;
  const W = 640, H = Math.max(120, (hi - lo + 1) * 5), sx = W / p.len, sy = H / (hi - lo + 1);
  let s = `<rect x="0" y="0" width="${W}" height="${H + 18}" fill="var(--sunk)"/>`;
  for (let t = 0, b = 1; t < p.len; t += p.bar, b++) s += `<line x1="${t * sx}" x2="${t * sx}" y1="0" y2="${H}" stroke="var(--line)"/><text x="${t * sx + 3}" y="${H + 13}" font-size="10" fill="var(--muted)">${b}</text>`;
  const cols = ["var(--melody)", "var(--harmony)", "var(--bass)"];
  for (const [o, d, pi, v, l] of p.notes) s += `<rect x="${(o * sx).toFixed(1)}" y="${((hi - pi) * sy).toFixed(1)}" width="${Math.max(d * sx - .6, 1.2).toFixed(1)}" height="${Math.max(sy - .8, 1.5).toFixed(1)}" fill="${cols[l]}" opacity="${(.45 + v / 230).toFixed(2)}"/>`;
  return `<svg viewBox="0 0 ${W} ${H + 18}" role="img" aria-label="Piano roll of piece ${p.id}">${s}</svg>`;
}
function inspect() {
  const p = byId[sel]; if (!p) return;
  const fx = fixes[p.id] || {};
  const lp = p.lp, evid = Object.entries(p.ev).map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`).join(" · ");
  const chords = p.chords.map(c => `<span class="pill mono" title="${esc(c[3])}">${esc(c[2])}</span>`).join(" ");
  $("#insp").innerHTML = `
    <div class="row" style="justify-content:space-between">
      <div class="row"><span class="key">Piece ${p.id}</span><span class="key" style="color:${modeVar(p.mode)}">${p.center} ${p.mode}</span>
        <span class="pill ${confClass(p.conf)}">confidence ${p.conf.toFixed(2)}</span>${p.src === "override" ? '<span class="pill high">confirmed</span>' : ""}</div>
      <div class="row"><button class="act" id="play">Play</button></div></div>
    <div class="scroll">${roll(p)}</div>
    <div class="legend"><span><i style="background:var(--melody)"></i>melody</span><span><i style="background:var(--harmony)"></i>harmony</span><span><i style="background:var(--bass)"></i>bass</span></div>
    <dl class="kv">
      <dt>Second guess</dt><dd>${p.alt}</dd>
      <dt>Modes that fit</dt><dd>${p.alts.join(", ")}${p.alts.length > 1 ? " (a deciding note never appears)" : ""}</dd>
      <dt>Collection</dt><dd>${p.coll}, ${p.npc} pitch classes${p.ooc ? ", " + pct(p.ooc) + " outside" : ""}</dd>
      <dt>Lydian index</dt><dd class="num">${p.lyd.toFixed(2)} <span class="muted">(#4 share ${pct(lp.sharp4_share)}, II major ${pct(lp.II_major_share)}, #4 over tonic ${pct(lp.sharp4_over_tonic)}, IV major ${pct(lp.IV_major_share)})</span></dd>
      <dt>Evidence</dt><dd>${esc(evid)}</dd>
      <dt>Shape</dt><dd>${p.bars} bars of ${p.meter}, ${p.tex}, ${p.entry}, family ${p.fam}</dd>
      ${p.anom.length ? `<dt>Anomalies</dt><dd>${esc(p.anom.join("; "))}</dd>` : ""}
    </dl>
    <div><h3>Chords (root in semitones above the center)</h3><div class="row" style="gap:4px">${chords}</div></div>
    <div><h3>Most similar</h3><div class="links">${p.nb.map(n => `<a data-id="${n[0]}" tabindex="0">${n[0]}</a><span class="muted num" style="margin-right:12px;font-size:12px">${byId[n[0]].center} ${byId[n[0]].mode}, ${n[1].toFixed(2)}, ${n[2]}</span>`).join("")}</div></div>
    <div><h3>Correct this label</h3><div class="row">
      <select id="fxc" aria-label="Correct center"><option value="">center…</option>${NAMES.map(n => `<option ${fx.center === n ? "selected" : ""}>${n}</option>`).join("")}</select>
      <select id="fxm" aria-label="Correct mode"><option value="">mode…</option>${MODES.map(m => `<option ${fx.mode === m ? "selected" : ""}>${m}</option>`).join("")}</select>
      <button class="act" id="fxok">Label is right</button></div></div>
    <details><summary>Text view <span class="muted" style="font-weight:400">(about ${p.tok} tokens)</span></summary><pre style="margin-top:8px">${esc(p.text)}</pre></details>`;
  $("#play").onclick = () => play(p);
  const save = () => { const c = $("#fxc").value, m = $("#fxm").value; if (c || m) { fixes[p.id] = {}; if (c) fixes[p.id].center = c; if (m) fixes[p.id].mode = m; } else delete fixes[p.id]; yaml(); };
  $("#fxc").onchange = save; $("#fxm").onchange = save;
  $("#fxok").onclick = () => { fixes[p.id] = { center: p.center, mode: p.mode }; yaml(); inspect(); };
  $("#insp").querySelectorAll(".links a").forEach(a => { a.onclick = () => select(a.dataset.id); a.onkeydown = e => { if (e.key === "Enter") select(a.dataset.id); }; });
}
function yaml() {
  const ids = Object.keys(fixes).sort((a, b) => a - b);
  $("#yaml").value = ids.length ? "pieces:\n" + ids.map(i => `  "${i}": {${Object.entries(fixes[i]).map(([k, v]) => `${k}: ${v}`).join(", ")}}`).join("\n") + "\n" : "";
  try { localStorage.setItem("midikit-fixes", JSON.stringify(fixes)); } catch (e) {}
}
$("#copy").onclick = () => { const t = $("#yaml"); const done = () => { $("#copied").textContent = "Copied"; setTimeout(() => $("#copied").textContent = "", 1500); };
  (navigator.clipboard ? navigator.clipboard.writeText(t.value) : Promise.reject()).then(done).catch(() => { t.select(); $("#copied").textContent = "Selected: press Ctrl+C"; }); };
$("#clear").onclick = () => { fixes = {}; yaml(); inspect(); };

// ---------- audio preview (simple synth, 100 BPM)
let ctx = null, live = [];
function play(p) {
  if (live.length) { live.forEach(o => { try { o.stop(); } catch (e) {} }); live = []; $("#play").textContent = "Play"; return; }
  ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
  ctx.resume(); const spt = 60 / 100 / p.tpb, t0 = ctx.currentTime + 0.08;
  const out = ctx.createGain(); out.gain.value = 0.5; out.connect(ctx.destination);
  for (const [o, d, pi, v] of p.notes) {
    const osc = ctx.createOscillator(), g = ctx.createGain(), a = t0 + o * spt, len = Math.max(d * spt, 0.08);
    osc.type = "triangle"; osc.frequency.value = 440 * Math.pow(2, (pi - 69) / 12);
    g.gain.setValueAtTime(0, a); g.gain.linearRampToValueAtTime(v / 127 * 0.16, a + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0008, a + len + 0.25);
    osc.connect(g); g.connect(out); osc.start(a); osc.stop(a + len + 0.3); live.push(osc);
  }
  $("#play").textContent = "Stop";
  const last = live[live.length - 1]; last.onended = () => { if (live.includes(last)) { live = []; const b = $("#play"); if (b) b.textContent = "Play"; } };
}

// ---------- review table
const COLS = [["id", "Piece", 1, p => +p.id], ["key", "Key", 0, p => p.center + " " + p.mode], ["conf", "Confidence", 1, p => p.conf], ["alt", "Second guess", 0, p => p.alt],
  ["fit", "Modes that fit", 0, p => p.alts.join("/")], ["lyd", "Lydian", 1, p => p.lyd], ["tex", "Texture", 0, p => p.tex], ["bars", "Bars", 1, p => p.bars], ["fam", "Family", 1, p => p.fam]];
$("#tbl thead").innerHTML = "<tr>" + COLS.map(c => `<th class="${c[2] ? "n" : ""}" data-k="${c[0]}">${c[1]}</th>`).join("") + "</tr>";
function table() {
  const q = $("#q").value.trim().toLowerCase(), col = COLS.find(c => c[0] === sortKey);
  const rows = P.filter(p => !q || [p.id, p.center + " " + p.mode, p.tex, p.alt, "family " + p.fam].join(" ").toLowerCase().includes(q))
    .sort((a, b) => { const x = col[3](a), y = col[3](b); return (x < y ? -1 : x > y ? 1 : 0) * sortDir; });
  $("#count").textContent = rows.length + " of " + P.length;
  $("#tbl tbody").innerHTML = rows.map(p => `<tr data-id="${p.id}" class="${p.id === sel ? "sel" : ""}"><td class="n">${p.id}</td><td><span class="dot" style="background:${modeVar(p.mode)}"></span>${p.center} ${p.mode}</td><td class="n"><span class="pill ${confClass(p.conf)}">${p.conf.toFixed(2)}</span></td><td>${p.alt}</td><td>${p.alts.join(" / ")}</td><td class="n">${p.lyd.toFixed(2)}</td><td>${p.tex}</td><td class="n">${p.bars}</td><td class="n">${p.fam}</td></tr>`).join("");
}
$("#tbl thead").addEventListener("click", e => { const k = e.target.dataset.k; if (!k) return; sortDir = k === sortKey ? -sortDir : 1; sortKey = k; table(); });
$("#tbl tbody").addEventListener("click", e => { const tr = e.target.closest("tr"); if (tr) select(tr.dataset.id, true); });
$("#q").addEventListener("input", table);

// ---------- families, duplicates, motifs
const fams = {}; P.forEach(p => (fams[p.fam] = fams[p.fam] || []).push(p));
const top3 = (arr, f) => Object.entries(arr.reduce((m, p) => (m[f(p)] = (m[f(p)] || 0) + 1, m), {})).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k} ${v}`).join(", ");
$("#famnote").textContent = `Grouped on tonal colour, chords, melody and rhythm (not key). Separation score ${D.silhouette} on a 0 to 1 scale: ${D.silhouette < 0.25 ? "the families overlap a great deal, so read them as neighbourhoods in one continuous style" : "the families are reasonably distinct"}.`;
$("#fams tbody").innerHTML = Object.keys(fams).sort((a, b) => a - b).map(f => { const m = fams[f];
  return `<tr style="cursor:default"><td><span class="dot" style="background:${FAMC[(f - 1) % FAMC.length]}"></span>${f}</td><td class="n">${m.length}</td><td>${top3(m, p => p.mode)}</td><td>${top3(m, p => p.tex)}</td><td class="n">${med(m.map(p => p.lyd)).toFixed(2)}</td><td style="white-space:normal" class="links">${m.map(p => `<a data-id="${p.id}">${p.id}</a>`).join("")}</td></tr>`; }).join("");
$("#fams").addEventListener("click", e => { if (e.target.dataset.id) select(e.target.dataset.id); });
$("#dups").innerHTML = D.dups.length ? D.dups.map(d => `<div class="links"><a data-id="${d.a}">${d.a}</a><a data-id="${d.b}">${d.b}</a><span class="muted num">${pct(d.overlap)} shared${d.transpose_b_by ? `, ${d.transpose_b_by > 0 ? "+" : ""}${d.transpose_b_by} semitones` : ""}</span></div>`).join("") : '<span class="muted">None found.</span>';
$("#dups").addEventListener("click", e => { if (e.target.dataset.id) select(e.target.dataset.id); });
$("#motifs").innerHTML = D.motifs.length ? D.motifs.slice(0, 12).map(m => `<div><span class="mono">${m.intervals}</span> <span class="muted">in ${m.pieces} pieces:</span> <span class="links">${m.ids.map(i => `<a data-id="${i}">${i}</a>`).join("")}</span></div>`).join("") : '<span class="muted">None found.</span>';
$("#motifs").addEventListener("click", e => { if (e.target.dataset.id) select(e.target.dataset.id); });
$("#style").textContent = D.style;

function select(id, quiet) { if (!byId[id]) return; sel = id; drawMap(); inspect(); table();
  try { history.replaceState(null, "", "#p" + id); } catch (e) {}
  if (!quiet) $("#insp").scrollIntoView({ block: "nearest", behavior: "smooth" }); }
const start = (location.hash.match(/^#p(\w+)$/) || [])[1];
sel = byId[start] ? start : [...P].sort((a, b) => b.lyd - a.lyd || b.conf - a.conf)[0].id;
drawMap(); inspect(); table(); yaml();
</script>
"""
