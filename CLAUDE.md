# midikit: rules for working in this repository

A toolkit for one composer's MIDI corpus (242 short polyphonic piano clips exported from Ableton
Live): analysis, tone-matching, recombination, generation.

## Rules
1. `corpus/raw/` is read-only. Never modify, rename or re-export the originals.
2. The canonical data is the note list in ticks (`io.Piece`). Every other view (layers, chords,
   text format, features) is derived and must be regenerable from it.
3. The composer is the ground truth. Detected centers, modes and layers carry a confidence;
   `corpus/overrides.yaml` always wins. Do not hard-code corrections anywhere else.
4. An LLM never reads or writes raw MIDI. It reads the compact text format (`textfmt.py`) and the
   style card, and calls the toolkit. Counting and statistics are always done in code.
5. Every output `.mid` is written through `provenance.export`, which validates it and writes a
   sidecar `.json` (sources, operation, parameters, seed, version). Anything random takes a seed.
6. There is no tempo in the corpus. Time is measured in ticks and beats, never milliseconds.
7. `data/` and `output/` are generated and git-ignored. Rebuild with `midikit build`.
8. New operations go in `api.Toolkit` first, then get a CLI command and an MCP tool that call it.

## Commands
- `uv sync --all-extras` then `uv run pytest` (34 tests; the round-trip test covers every corpus file)
- `uv run midikit build` rebuilds the catalog, text views, review sheet and `data/reports/report.html`
- `uv run midikit --help` lists everything else

## Layout
- `src/midikit/io.py` load/save · `meter.py` · `texture.py` onset groups, strums, layers ·
  `harmony.py` chords · `tonal.py` collection/center/mode/Lydian index/house profile ·
  `analysis.py` pipeline + cache · `features.py` · `similarity.py` · `textfmt.py` ·
  `transform.py` · `generate/markov.py` · `generate/llm.py` · `validate.py` · `provenance.py` ·
  `report.py` · `api.py` (service layer) · `cli.py` · `mcp_server.py`

## Conventions
- Chord labels are `<root in semitones above the center><quality>`, e.g. `0maj7`, `2maj`, `9min7`.
  Quality names never start with a digit (`maj6`, `dom7`, `pow`), so the root is unambiguous.
- Pitch names follow Live: MIDI 60 is C3.
- Composer's guidance (Dec 2026): the first chord of a loop is generally home; a piece with no
  fourth degree is major, not Lydian (many early pieces are plain major); the main generation use
  is 8-bar loops and continuations, not single layers.
- "Collection" means the parent major scale (`C-dia`); "center" is where home is. F lydian and
  A aeolian share the collection C-dia.
