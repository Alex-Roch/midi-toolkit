"""MCP server exposing the toolkit to an LLM session (needs `pip install "midikit[mcp]"`).

The LLM reads summaries and the compact text format, and calls these tools; it never
handles MIDI bytes. `write_piece` is the generation loop: the model writes a piece in the
text format, the toolkit parses and validates it and returns either a file path or the
list of problems to fix.
"""
from __future__ import annotations

from pathlib import Path

from .api import Toolkit
from .textfmt import FORMAT_GUIDE


def create_server(root: str | Path = "."):
    try:                                    # mcp 2.x
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:                     # mcp 1.x
        from mcp.server.fastmcp import FastMCP

    kit = Toolkit(root)
    mcp = FastMCP("midikit", instructions=(
        "Tools for one composer's MIDI corpus. Pieces are identified by number. Tonal labels are estimates "
        "with a confidence; composer corrections live in corpus/overrides.yaml. Use these tools for all "
        "counting, searching and MIDI writing."))

    @mcp.tool()
    def corpus_overview() -> dict:
        """Counts by mode, meter and texture, low-confidence pieces, anomalies, near-duplicates."""
        return kit.overview()

    @mcp.tool()
    def style_card() -> str:
        """House tendencies of the corpus (harmony, melody, texture), computed from the analysis."""
        return kit.style_card()

    @mcp.tool()
    def piece_info(piece_id: str) -> dict:
        """Analysis of one piece: key, confidence, Lydian index, chords, texture, features."""
        return kit.info(piece_id)

    @mcp.tool()
    def piece_text(piece_id: str) -> str:
        """One piece in the compact center-relative text format (see text_format_guide)."""
        return kit.text(piece_id)

    @mcp.tool()
    def text_format_guide() -> str:
        """How to read and write the compact text format."""
        return FORMAT_GUIDE

    @mcp.tool()
    def find_pieces(mode: str | None = None, center: str | None = None, min_lydian: float | None = None,
                    texture: str | None = None, family: int | None = None, max_confidence: float | None = None) -> list[dict]:
        """Search the corpus by mode, center, Lydian index, texture, family or confidence."""
        return kit.find(mode, center, min_lydian, texture, family, max_confidence)

    @mcp.tool()
    def similar_pieces(piece_id: str, k: int = 8, aspect: str | None = None) -> list[dict]:
        """Nearest neighbours overall, or by one aspect: tonal, harmonic, melodic, rhythm, key."""
        return kit.neighbours(piece_id, k, aspect)

    @mcp.tool()
    def plan_sequence(piece_ids: list[str], start: str | None = None) -> list[dict]:
        """Order pieces so adjacent ones are tonally close."""
        return kit.sequence(piece_ids, start)

    @mcp.tool()
    def tone_match(piece_id: str, target_id: str, relation: str = "same") -> dict:
        """Transpose a piece into another's tonal frame. relation: same, collection, fifth_up, fifth_down, bestfit."""
        return kit.match(piece_id, target_id, relation)

    @mcp.tool()
    def transform(piece_id: str, op: str, semitones: int = 0, mode: str = "", steps: int = 1,
                  octaves: int = 1, layer: str = "melody", seed: int = 0) -> dict:
        """op: transpose (semitones), recolor (mode), invert, retrograde, augment, diminish,
        diatonic (steps), register (layer, octaves), restrum (seed)."""
        if op == "transpose":
            return kit.transpose(piece_id, semitones)
        if op == "recolor":
            return kit.recolor(piece_id, mode)
        return kit.vary(piece_id, op, steps, octaves, layer, seed)

    @mcp.tool()
    def splice(parts: list[str], tone_match: bool = True) -> dict:
        """Join bar ranges, e.g. ["17:1-2", "3:5-8"]; parts are transposed to the first one's center."""
        return kit.splice(parts, tone_match)

    @mcp.tool()
    def layer_swap(melody_from: str, harmony_from: str) -> dict:
        """Melody of one piece over the harmony and bass of another (tone-matched, clash-checked)."""
        return kit.swap(melody_from, harmony_from)

    @mcp.tool()
    def continue_piece(piece_id: str, n: int = 1, seed: int = 0, bars: int = 8, join: bool = True) -> list[dict]:
        """New bars that carry on from a piece (same key and accompaniment pattern). join=True
        writes the original followed by the continuation; False writes the new bars alone."""
        return kit.continue_piece(piece_id, n, seed, bars, join=join)

    @mcp.tool()
    def generate_markov(n: int = 1, seed: int = 0, bars: int = 8, mode: str | None = None, center: str | None = None,
                        like: str | None = None, family: int | None = None, donor: str | None = None) -> list[dict]:
        """New clips from the local Markov generator; each is validated and novelty-checked."""
        return kit.generate(n, seed, bars, mode, center, like, family, donor)

    @mcp.tool()
    def write_piece(text: str, name: str = "from_text", texture_donor: str | None = None) -> dict:
        """Submit a piece written in the text format. Returns the MIDI path, or the errors to fix.
        texture_donor: play the chords with that corpus piece's accompaniment pattern."""
        return kit.decode_text(text, name, texture_donor)

    @mcp.tool()
    def list_outputs() -> list[dict]:
        """Clips already written to the output folder, newest first, with key, bars and check result."""
        keep = ("path", "operation", "sources", "key", "bars", "valid", "warnings", "seed", "created")
        return [{k: r[k] for k in keep} for r in kit.list_outputs()]

    @mcp.tool()
    def validate_midi(path: str) -> dict:
        """Check a MIDI file: validity, range, collection fit, and novelty against the corpus."""
        return kit.validate_file(path)

    return mcp


def run(root: str | Path = ".") -> None:
    try:
        server = create_server(root)
    except ImportError as e:
        raise SystemExit('The MCP server needs the mcp package: pip install "midikit[mcp]"') from e
    server.run()


if __name__ == "__main__":
    run()
