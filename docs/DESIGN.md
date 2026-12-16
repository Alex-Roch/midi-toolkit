# Design notes

Two planning briefs preceded this code. They agreed on the architecture (code owns the data, an
LLM plans and reads summaries, originals are immutable, audit before generation) and disagreed
on what the corpus is. The corpus settled that.

## What the corpus turned out to be

| Brief A said | Brief B said | Measured |
|---|---|---|
| ~300 files | ~300 files | 242 |
| polyphonic: chords, melody, strums | mostly monophonic melodies | polyphonic: median peak of 6 simultaneous notes; 2 files of 242 stay at 2 or fewer |
| various time signatures, may change mid-piece | no meaningful meter | 239 in 4/4, two 6/8, one 6/4; no mid-piece changes |
| step-entered or performed, unknown | unknown | 201 exactly on the 1/16 grid; about 40 played in; 32 with one flat velocity |
| may lack time signatures | may be malformed | all clean Live exports: type 0, one track, 96 ticks per beat, no tempo |
| mostly diatonic | mostly diatonic | 222 never leave one seven-note collection; 74 use six or fewer pitch classes |

Two clips (222, 9999) do not end on a barline. Two pairs are near-duplicates (216/2162, 210/211).

## Taken from Brief A (`MIDI_PROJECT_BRIEF.md`)
- The texture layer: onset grouping in ticks, strum detection, melody/harmony/bass separation.
- Chord labels as semitones above the center, and the center-relative text format.
- Collection and center estimated separately; the Lydian index as a continuous measure including
  the major II chord; house-profile bootstrapping; `overrides.yaml`.
- Separate similarity matrices per aspect; layer swap; the three-part Markov design
  (harmony, then melody over it, then texture from the corpus).
- Seeds and sidecar provenance; one service layer behind both CLI and MCP.

## Taken from Brief B (`MIDI_Corpus_Tool_Recommendations.md`)
- Ranked candidates rather than a single key: every piece reports its second-best center and
  every mode that fits equally.
- Near-duplicate detection under transposition; interval-based motif search.
- A SQLite catalog (`data/catalog.sqlite`) instead of Parquet, so there is no pyarrow dependency.
- Configurable aspect weights for matching; retrieval and recombination before any neural model.
- The LLM emits a constrained, validated text plan, never note arrays.

## Changed from both
- **mido only.** symusic and music21 were dropped: 242 small files load in about a second with
  mido, which is pure Python and installs anywhere. music21's key analysis is major/minor only.
- **Durations are counted in sixteenths** (`#4*2`) instead of letter codes: any length is one
  token and bar arithmetic is checkable. Chord qualities never start with a digit, so `06` cannot
  be misread.
- **Harmonic similarity counts chords from the parent scale, not the center.** A loop then keeps
  the same description whichever of its chords is heard as home, so a center mistake does not
  move a piece to another family.
- **Classical MDS and Ward clustering** instead of UMAP: deterministic, no extra dependency.
- **No Streamlit app.** The static report covers browsing and review and works offline.
- **Phrases are bars.** The clips are 4 to 8 bar loops, so splicing works on bar ranges; cadence
  detection was not needed.

## The app (added in 0.2)

- **Qt (PySide6), not a web page.** The one hard requirement was dragging a clip from the program
  into Live the way a file is dragged from File Explorer. A browser page cannot start a file drag
  that another Windows program accepts; a native toolkit can. Qt puts a list of local files on the
  drag (`QMimeData.setUrls`), which Windows presents as `CF_HDROP`, the same format Explorer uses.
  Only the lean `PySide6-Essentials` wheel is needed.
- **Copy only.** Drags are offered as copies, so nothing in `corpus/raw` or `output` can be moved
  away by a drop.
- **A window over `api.Toolkit`.** Every button calls the same method as the CLI command and the
  MCP tool, on one worker thread, so the three cannot drift apart. The window only added four
  service methods: list outputs, delete an output (refuses anything outside `output/`), analyse a
  file, and set a label.
- **Preview sound without extra dependencies.** Notes are rendered to a WAV with numpy and played
  with `winsound` from the standard library. It is an audition tone, deliberately not an instrument.
- **Labels from the app** rewrite only the `pieces:` block of `overrides.yaml`; comment lines above
  it are kept.

## Known limits
- Center detection leans on the first bass note and bass duration. It has not been checked
  against the composer's own labels; that is what the review sheet is for. Brief A's target is
  90% agreement on confirmed pieces before trusting generation by mode.
- When a piece never sounds its 4th (or 7th), the mode cannot be decided from the notes. The tool
  takes the plainer reading (ionian over lydian or mixolydian, aeolian over dorian or phrygian)
  and lists the alternatives. This follows the composer: pieces without a fourth are major. The
  result is 78 Lydian pieces, all with a sounding raised fourth, 68 major and 93 Aeolian. Pieces
  1-80 hold only 4 of the Lydian ones; 81-235 hold 72.
- The first chord of a loop is treated as strong evidence of home, which the composer confirmed
  is generally right.
- Families overlap heavily (separation score about 0.13). They are neighbourhoods, not categories.
- The melody layer is the top voice. Chord tops count as melody where there is no separate tune.
- The Markov generator recombines habits; it has no sense of phrase direction. It is a baseline.
- `compose` is tested against a stand-in client only; it has not been run against the live API.
- The app was built and tested on Linux without a screen: loading, selection, generation, the
  results list and the file list a drag carries are covered by tests. The drop landing in Live and
  the preview sound through Windows have not been run on a Windows machine.
