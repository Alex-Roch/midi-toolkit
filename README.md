# midikit

A toolkit for one composer's MIDI corpus: understand it, tone-match pieces to each other,
recombine them, and generate new material in the same style. Output is ordinary `.mid` files
for Ableton Live.

The corpus (`corpus/raw/`, 242 clips) is short polyphonic piano material exported from Live:
single track, 96 ticks per beat, no tempo, mostly 4 to 8 bars of 4/4.

## Setup (Windows 11)

1. Install [uv](https://docs.astral.sh/uv/) in PowerShell:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. Clone the repository, then inside its folder:
   ```powershell
   uv sync --all-extras
   uv run midikit build
   ```
   `uv` downloads Python itself; nothing else needs installing. `build` takes a few seconds and
   writes `data\reports\report.html`. Open that file in a browser.
3. Double-click **`MIDI Toolkit.bat`** to open the app (next section). It runs step 2's
   `uv sync` for you, so after installing uv you can also start here.

Without uv: `py -3.11 -m venv .venv`, `.venv\Scripts\activate`, `pip install -e ".[gui,llm,mcp,dev]"`,
then use `midikit` instead of `uv run midikit`.

## The app

Double-click `MIDI Toolkit.bat` (or run `uv run midikit gui`). Right-click the file and choose
**Send to > Desktop (create shortcut)** if you want it on the desktop.

- **Your pieces** (left): every clip with its key, how sure the analysis is, Lydian colour, length
  and texture. Type to search, click a heading to sort. Selecting a piece shows it on the piano
  roll and makes it the piece the tabs work from.
- **Generate / Continue / Transform / Combine / Claude** (bottom middle): everything in the
  command table below, as buttons. Generate and Continue default to 8 bars and make four versions
  at a time; press again for four different ones.
- **Results** (bottom right): every file in `output\`, newest first, with its key and whether it
  passed the checks. Click one to see it; double-click to hear it.
- **Into Live:** drag any row of Results (or of Your pieces), or the dashed **Drag into Live** bar
  under the piano roll, and drop it on a clip slot or a MIDI track in Live, exactly as you would
  drag a file from File Explorer. Ctrl- or Shift-click several results to drag them together. Live
  copies the notes into your set, so deleting results later does not affect it.
- **Play** is a plain built-in sound for a quick listen, at the tempo you set next to it. The files
  themselves carry no tempo and follow your Live set.
- **Wrong key?** Pick the right home note and mode under the piano roll and press **Save label**.
  It is written to `corpus/overrides.yaml`, always wins, and the corpus is re-analysed.

If Live shows a "not allowed" cursor when you drag onto it: Windows blocks drags between a normal
program and one started "as administrator". Start Live normally
([Ableton's note on this](https://help.ableton.com/hc/en-us/articles/360011998859)). The files
are also on disk, so you can always add this project's `output` folder to **Places** in Live's
browser instead.

## First thing to do: review the tonal labels

Each piece gets a tonal center, a mode and a confidence. These are estimates. The report's
**review sheet** lists the least certain first (in the app: click the **Sure** heading). Correct a
label in the app with **Save label**, or from the command line with
`midikit label 17 --center A --mode lydian` (`--clear` to undo). Your corrections are kept in
`corpus/overrides.yaml`, always win, and also tune the analysis of every other piece (the "house
profile").

## Commands

Run `uv run midikit --help` for the full list. Pieces are referred to by their number.

| Goal | Command |
|---|---|
| Analyse everything, write the report | `midikit build` |
| Corpus summary | `midikit audit` |
| One piece in detail | `midikit info 17` |
| Pieces most like one, and why | `midikit neighbours 17` |
| Search | `midikit find --mode lydian --min-lydian 0.8` |
| Move a piece into another's key | `midikit match 17 --to 3` |
| ...into the same notes, a fifth away, or by best fit | `--relation collection`, `fifth_up`, `fifth_down`, `bestfit` |
| Change mode, same center | `midikit recolor 3 ionian` |
| Variations | `midikit vary 17 invert` (also `retrograde`, `augment`, `diminish`, `diatonic --steps 2`, `register --layer bass --octaves -1`, `restrum`) |
| Join bars of several pieces | `midikit splice 17:1-2 3:5-8` |
| Melody of one over harmony of another | `midikit swap --melody 17 --harmony 28` |
| Order pieces for smooth key changes | `midikit sequence 1 2 3 17 28` |
| Generate 8-bar loops (local) | `midikit generate --n 8 --like 106` or `--mode lydian --center F` |
| Continue a piece | `midikit continue 106 --n 4` (original + 8 new bars; `--alone` for the new bars only) |
| Generate (Claude) | `midikit compose --like 106 --bars 8 --notes "sparser melody"` |
| Text view of a piece | `midikit text 17` |
| Text file to MIDI | `midikit decode idea.txt` |
| Check any MIDI file | `midikit validate output\generated\x.mid` |
| List what has been made | `midikit outputs` |
| Correct a piece's key | `midikit label 17 --center A --mode lydian` |
| Open the app | `midikit gui` |

Every `.mid` in `output\` has a `.json` beside it recording the source pieces, the operation, its
parameters and the seed, so any result can be reproduced.

## How the analysis works

- **Texture.** Notes struck within 1/12 of a beat are one chord event; events whose notes are
  rolled in pitch order are strums. Each note is labelled melody (the top voice when struck),
  bass (the bottom voice in the low register) or harmony.
- **Harmony.** The piece is cut where the bass moves or a chord is struck, and each span is
  matched against chord templates. Labels are written from the tonal center: `0maj7` is the home
  chord, `2maj` the major chord a tone above it, `9min7` the minor seventh a sixth above.
- **Tonality.** Two separate questions. *Collection*: which seven-note scale covers the notes.
  *Center*: where home is, from the first bass note, how long each bass note and chord root lasts,
  where long melody notes rest, and the composer's own habits. The mode follows from the two. An
  ordinary key-finder calls F Lydian "C major" because the notes are identical; this one does not.
  A piece is only called Lydian if a raised fourth actually sounds; with no fourth at all it is
  read as major.
- **Lydian index** (0 to 1): how much raised fourth there is against natural fourth, how much
  major II chord, whether the raised fourth sounds over the home chord, and whether the IV chord
  is absent.
- **Families.** Pieces are compared on tonal colour, chords, melody and rhythm, each separately,
  ignoring key. The map in the report places similar pieces together.

## Generation

- `generate` is a Markov model trained on the corpus (or on one piece's neighbourhood with
  `--like`, or one mode). It picks a chord sequence, writes a melody over it using rhythms taken
  from real bars, and plays the chords with the accompaniment pattern of a corpus piece. It needs
  no network. It writes 8-bar loops unless told otherwise (`--bars`).
- `continue` writes new bars that follow an existing piece: same center and mode, the piece's own
  accompaniment pattern, chords chained on from its last chords and the melody picked up from its
  last note. By default the file is the original followed by the new bars.
- `compose` asks Claude to write a piece in the text format after reading the style card and the
  nearest pieces. The toolkit parses and checks the answer and sends problems back for revision.
  It needs an Anthropic API key: `setx ANTHROPIC_API_KEY "sk-ant-..."` (then open a new terminal).
- Every generated clip is checked: whole bars, notes in range, in the mode, and not quoting any
  corpus melody for more than 7 consecutive moves. The nearest corpus piece is named in the sidecar.

## Using it from a Claude session (MCP)

`midikit mcp` runs an MCP server exposing the same operations as tools, so Claude Desktop or
Claude Code can search the corpus, read pieces as text, transform them and write new ones
(`write_piece` validates and returns either a file or the errors to fix). Example entry for Claude
Desktop's `claude_desktop_config.json`:

```json
{"mcpServers": {"midikit": {"command": "uv",
  "args": ["--directory", "C:\\path\\to\\midi-toolkit", "run", "midikit", "mcp"]}}}
```

## The text format

```
# 106 | center=F mode=lydian | meter=4/4 | bars=8 | unit=1/16
b1  | H: 0maj7*16
    | M: 3'*4 #4'*2 5'*2 7'*8
    | B: 1,,*16
```

Degrees are counted from the center against the major scale, so the Lydian fourth is always `#4`.
`'` and `,` shift by octaves, `*n` is a length in sixteenths, `r` a rest, `~` a note held over the
barline. It is a lossy view (one note per line at a time, sixteenth grid, no velocities). The
whole corpus is about 63,000 tokens in this form.

## Not built yet

Ableton integration beyond drag-and-drop and the output folder (no Max for Live device, no
control of Live itself), neural models (Aria, Anticipatory Music Transformer),
and learned embeddings. See `docs/DESIGN.md` for what was taken from each planning brief and why.

## Tests

```powershell
uv run pytest
```
