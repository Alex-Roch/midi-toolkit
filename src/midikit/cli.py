"""Command line: `midikit <command>`. Run from the project folder (or pass --root)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .api import Toolkit

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Analyse, tone-match, recombine and generate MIDI from the corpus in corpus/raw.")
_state = {"root": Path("."), "cache": True}


@app.callback()
def main(root: Path = typer.Option(Path("."), "--root", help="Project folder containing corpus/raw."),
         no_cache: bool = typer.Option(False, "--no-cache", help="Re-analyse instead of using the cached analysis.")):
    _state["root"], _state["cache"] = root, not no_cache


def kit() -> Toolkit:
    return Toolkit(_state["root"], _state["cache"])


def show(obj) -> None:
    typer.echo(obj if isinstance(obj, str) else json.dumps(obj, indent=2, default=str))


def table(rows: list[dict], cols: list[str] | None = None) -> None:
    if not rows:
        typer.echo("(nothing)")
        return
    cols = cols or list(rows[0])
    widths = [max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    typer.echo("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        typer.echo("  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(cols, widths)))


def wrote(results) -> None:
    for r in results if isinstance(results, list) else [results]:
        if "path" not in r:
            typer.echo("FAILED: " + "; ".join(r.get("errors", [])))
            raise typer.Exit(1)
        a = r.get("analysis", {})
        status = "ok" if r.get("valid") else "INVALID: " + "; ".join(r.get("errors", []))
        typer.echo(f"{r['path']}  [{a.get('key', '?')}, {a.get('bars', '?')} bars, {status}]")
        for w in r.get("warnings", []):
            typer.echo(f"  note: {w}")


# ---------------------------------------------------------------- understand
@app.command()
def build():
    """Analyse the whole corpus; write the catalog, text views, review sheet and HTML report."""
    r = kit().build()
    typer.echo(f"Analysed {r['pieces']} pieces into {r['families']} families.")
    for k in ("report", "review_sheet", "audit", "style_card", "catalog", "text_dir"):
        typer.echo(f"  {k:13} {r[k]}")
    typer.echo(f"  whole corpus as text: about {r['text_tokens_total']:,} tokens")


@app.command()
def audit():
    """Corpus health in brief: modes, meters, textures, low-confidence pieces, anomalies."""
    show(kit().overview())


@app.command()
def info(piece: str):
    """Everything known about one piece."""
    show(kit().info(piece))


@app.command()
def text(piece: str):
    """A piece in the compact, center-relative text format."""
    typer.echo(kit().text(piece), nl=False)


@app.command()
def neighbours(piece: str, k: int = 8, aspect: Optional[str] = typer.Option(None, help="tonal, harmonic, melodic, rhythm or key")):
    """Pieces most like this one, and in what way."""
    table(kit().neighbours(piece, k, aspect), ["id", "tonality", "score", "tonal", "harmonic", "melodic", "rhythm", "key", "closest_in"])


@app.command()
def find(mode: Optional[str] = None, center: Optional[str] = None, min_lydian: Optional[float] = None,
         texture: Optional[str] = None, family: Optional[int] = None, max_confidence: Optional[float] = None):
    """List pieces by mode, center, Lydian index, texture, family or confidence."""
    table(kit().find(mode, center, min_lydian, texture, family, max_confidence))


@app.command("style-card")
def style_card_cmd():
    """House tendencies, computed from the corpus."""
    typer.echo(kit().style_card(), nl=False)


@app.command()
def sequence(pieces: list[str], start: Optional[str] = None):
    """Order pieces so that neighbours are tonally close."""
    table(kit().sequence(pieces, start))


# ---------------------------------------------------------------- tone-match / transform
@app.command()
def match(piece: str, to: str = typer.Option(..., "--to", help="Piece whose tonal frame to move into."),
          relation: str = typer.Option("same", help="same | collection | fifth_up | fifth_down | bestfit")):
    """Transpose a piece into another piece's tonal frame."""
    wrote(kit().match(piece, to, relation))


@app.command()
def transpose(piece: str, semitones: int):
    """Transpose by semitones."""
    wrote(kit().transpose(piece, semitones))


@app.command()
def recolor(piece: str, mode: str):
    """Change mode around the same center (e.g. lydian -> ionian lowers every #4)."""
    wrote(kit().recolor(piece, mode))


@app.command()
def vary(piece: str, op: str = typer.Argument(..., help="invert | retrograde | augment | diminish | diatonic | register | restrum"),
         steps: int = 1, octaves: int = 1, layer: str = "melody", seed: int = 0):
    """Melodic and rhythmic variations of one piece."""
    wrote(kit().vary(piece, op, steps, octaves, layer, seed))


@app.command()
def splice(parts: list[str] = typer.Argument(..., help='Pieces with optional bar ranges, e.g. 17:1-2 3:5-8'),
           no_match: bool = typer.Option(False, "--no-match", help="Keep each part in its own key.")):
    """Join bar ranges of several pieces, tone-matched to the first."""
    wrote(kit().splice(parts, not no_match))


@app.command()
def swap(melody: str = typer.Option(..., help="Piece to take the melody from."),
         harmony: str = typer.Option(..., help="Piece to take harmony and bass from.")):
    """Melody of one piece over the harmony of another."""
    wrote(kit().swap(melody, harmony))


# ---------------------------------------------------------------- generate
@app.command()
def generate(n: int = typer.Option(4, help="How many clips."), bars: int = 8, mode: Optional[str] = None,
             center: Optional[str] = None, like: Optional[str] = typer.Option(None, help="Train on this piece's neighbourhood."),
             family: Optional[int] = None, donor: Optional[str] = typer.Option(None, help="Piece whose accompaniment pattern to use."),
             seed: int = 0, order: int = 2, min_lydian: Optional[float] = None, meter: str = "4/4"):
    """New clips from the Markov generator (local, no API key)."""
    wrote(kit().generate(n, seed, bars, mode, center, like, family, donor, meter, order, min_lydian))


@app.command("continue")
def continue_cmd(piece: str, n: int = typer.Option(4, help="How many alternatives."), bars: int = 8, seed: int = 0,
                 order: int = 2, alone: bool = typer.Option(False, "--alone", help="Write only the new bars, without the original in front.")):
    """New bars that carry on from a piece, in its key and with its accompaniment pattern."""
    wrote(kit().continue_piece(piece, n, seed, bars, order, not alone))


@app.command()
def compose(like: Optional[str] = None, mode: Optional[str] = None, center: Optional[str] = None, bars: int = 8,
            lydian: Optional[float] = typer.Option(None, help="Target Lydian index, 0..1."),
            notes: str = typer.Option("", help="Extra instructions in plain words."),
            rounds: int = 3, donor: Optional[str] = None):
    """New clip written by Claude, validated and revised (needs ANTHROPIC_API_KEY)."""
    try:
        wrote(kit().compose(like, mode, center, bars, lydian, notes, rounds, donor, log=typer.echo))
    except RuntimeError as e:
        typer.echo(f"error: {e}")
        raise typer.Exit(1)


@app.command()
def decode(file: Path, name: str = "from_text", donor: Optional[str] = None):
    """Turn a text-format file into MIDI."""
    wrote(kit().decode_text(file.read_text(encoding="utf-8"), name, donor))


@app.command()
def validate(file: Path):
    """Check any MIDI file against the corpus (validity, range, novelty)."""
    show(kit().validate_file(str(file)))


@app.command()
def outputs():
    """List the clips in the output folder, newest first."""
    table([{"file": f"{r['folder']}/{r['file']}", "made by": r["operation"], "key": r["key"], "bars": r["bars"],
            "check": "?" if r["valid"] is None else ("ok" if r["valid"] else "INVALID"), "from": ",".join(r["sources"])}
           for r in kit().list_outputs()])


@app.command()
def label(piece: str, center: Optional[str] = typer.Option(None, help="Home note, e.g. F or Bb."),
          mode: Optional[str] = typer.Option(None, help="ionian, lydian, mixolydian, dorian, aeolian, phrygian or locrian."),
          clear: bool = typer.Option(False, "--clear", help="Remove your correction and go back to the estimate.")):
    """Correct a piece's key in corpus/overrides.yaml (your label always wins)."""
    if clear == (center is not None or mode is not None):
        typer.echo("error: give --center and/or --mode, or --clear")
        raise typer.Exit(1)
    try:
        show(kit().set_label(piece, None if clear else center, None if clear else mode))
    except (KeyError, ValueError) as e:
        typer.echo(f"error: {e}")
        raise typer.Exit(1)


@app.command()
def gui():
    """Open the window: browse, generate, listen, and drag clips into Live."""
    from .gui import main as run
    raise typer.Exit(run(["--root", str(_state["root"])]))


@app.command()
def mcp():
    """Run the MCP server (stdio) so a Claude session can call the toolkit."""
    from .mcp_server import run
    run(_state["root"])


if __name__ == "__main__":
    app()
