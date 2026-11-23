"""Claude-in-the-loop generation.

Claude reads the style card, a few nearest-neighbour pieces in the compact text format
and a brief, then writes a new piece in that format. The toolkit parses and validates it
and sends any problems back; Claude revises, up to `rounds` times. Claude never touches
MIDI bytes: code decodes, checks and writes the file.

Needs the `anthropic` package (`pip install midikit[llm]`) and credentials
(`ANTHROPIC_API_KEY`, or a profile from `ant auth login`).
"""
from __future__ import annotations

import re
from dataclasses import replace

from ..analysis import Corpus, analyze_piece
from ..stylecard import style_card
from ..textfmt import FORMAT_GUIDE, TextFormatError, decode, encode, parse
from ..theory import PC_NAMES
from ..validate import validate
from .markov import Plan, realize

MODEL = "claude-opus-5-5"

SYSTEM = """You are composing in the style of one specific composer, working from an analysis of \
their own short piano pieces. You write music in a compact text format; a program turns it into MIDI \
and checks it.

{format_guide}

What makes a good answer:
- It sounds like the examples: similar harmonic vocabulary, harmonic rhythm, melodic range and motion. \
The style card gives the house tendencies.
- It is new. Do not quote an example's melody or copy its chord sequence wholesale; borrowing the \
manner is the point, borrowing the notes is not.
- The melody has shape: a motif that returns, varied, over the changing chords.
- It loops cleanly: the last bar should lead back to the first.

Reply with the piece only, in one fenced code block, starting with its header line. \
Use the id `new` in the header."""


def build_prompt(corpus: Corpus, examples: list[str], brief: dict) -> str:
    parts = ["<style_card>", style_card(corpus).strip(), "</style_card>", ""]
    for pid in examples:
        parts += [f'<example id="{pid}">', encode(corpus[pid]).strip(), "</example>", ""]
    ask = [f"Write a new {brief['bars']}-bar piece in {brief['meter']}, center {brief['center']}, mode {brief['mode']}."]
    if brief.get("lydian") is not None:
        ask.append(f"Aim for a Lydian index near {brief['lydian']:.1f} (0 = no raised fourth, 1 = raised fourth "
                   "throughout, major chord on degree 2).")
    if brief.get("notes"):
        ask.append(str(brief["notes"]))
    ask.append("Write all three lines (H, M, B) for every bar.")
    return "\n".join(parts + ask)


def extract_text(reply: str) -> str:
    m = re.search(r"```[a-z]*\n(.*?)```", reply, re.S)
    body = m.group(1) if m else reply
    start = body.find("#")
    return body[start:].strip() if start >= 0 else body.strip()


def text_to_piece(text: str, corpus: Corpus | None = None, donor: str | None = None):
    """Decode text into a Piece. With a donor piece, the written chords are played with
    that piece's accompaniment pattern instead of plain held chords."""
    tp = parse(text)
    dec = decode(tp)
    if donor is None or corpus is None:
        return dec.piece, tp
    grid = dec.piece.tpb // 4
    plan = Plan(tp.center, tp.mode, tp.num, tp.den, len(tp.bars))
    plan.chords = [(s // grid, e // grid, r, q) for s, e, r, q, _ in dec.chords]
    ref = tp.reference
    plan.melody = [(n.onset // grid, n.end // grid, n.pitch - ref) for n, l in zip(dec.piece.notes, dec.layers) if l == "melody"]
    piece, _ = realize(plan, corpus[donor], dec.piece.tpb)
    return replace(piece, piece_id=tp.piece_id), tp


def check_text(text: str, corpus: Corpus, donor: str | None = None) -> tuple[object | None, dict]:
    """Parse + decode + validate. Returns (piece or None, report) with human-readable problems."""
    try:
        piece, tp = text_to_piece(text, corpus, donor)
    except TextFormatError as e:
        return None, {"ok": False, "errors": [f"format: {e}"], "warnings": [], "metrics": {}}
    a = analyze_piece(piece, {"meter": f"{tp.num}/{tp.den}", "center": tp.center, "mode": tp.mode}, corpus.house)
    report = validate(a, corpus, check_novelty=True)
    return piece, report


def generate(corpus: Corpus, relations=None, like: str | None = None, mode: str | None = None,
             center: str | None = None, bars: int = 8, meter: str = "4/4", lydian: float | None = None,
             notes: str = "", n_examples: int = 5, rounds: int = 3, donor: str | None = None,
             model: str = MODEL, effort: str = "high", client=None, log=print) -> tuple[object | None, dict]:
    """Ask Claude for a piece, validate, and let it revise. Returns (Piece or None, info)."""
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("Claude generation needs the anthropic package: pip install \"midikit[llm]\"") from e
    try:
        client = client or anthropic.Anthropic()
    except (anthropic.AnthropicError, TypeError) as e:
        raise RuntimeError("no Anthropic credentials found: set ANTHROPIC_API_KEY or run `ant auth login`") from e
    if like is not None:
        anchor = corpus[like]
        mode = mode or anchor.tonal.mode
        center = center or PC_NAMES[anchor.tonal.center]
        ex = [str(like)] + ([r["id"] for r in relations.neighbours(like, n_examples - 1)] if relations else [])
    else:
        mode = mode or "lydian"
        pool = [a for a in corpus if a.tonal.mode == mode and a.meter.label == meter and a.bars <= 8]
        pool.sort(key=lambda a: -a.tonal.confidence)
        ex = [a.id for a in pool[:n_examples]]
        center = center or (PC_NAMES[pool[0].tonal.center] if pool else "F")
    brief = {"bars": bars, "meter": meter, "center": center, "mode": mode, "lydian": lydian, "notes": notes}
    messages = [{"role": "user", "content": build_prompt(corpus, ex, brief)}]
    info = {"model": model, "examples": ex, "brief": brief, "rounds": [], "texture_donor": donor}
    piece = None
    for rnd in range(1, rounds + 1):
        try:
            with client.beta.messages.stream(
                model=model, max_tokens=32000,
                system=SYSTEM.format(format_guide=FORMAT_GUIDE),
                thinking={"type": "adaptive"},
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                messages=messages,
            ) as stream:
                response = stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise RuntimeError("no valid Anthropic credentials: set ANTHROPIC_API_KEY or run `ant auth login`") from e
        except anthropic.RateLimitError as e:
            raise RuntimeError("rate limited by the Anthropic API; wait a moment and retry") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError("could not reach the Anthropic API (network)") from e
        except (anthropic.AnthropicError, TypeError) as e:
            raise RuntimeError(f"no usable Anthropic credentials (set ANTHROPIC_API_KEY or run `ant auth login`): {e}") from e
        if response.stop_reason == "refusal":
            info["rounds"].append({"round": rnd, "ok": False, "errors": ["the model declined the request"]})
            break
        reply = "".join(b.text for b in response.content if b.type == "text")
        text = extract_text(reply)
        piece, report = check_text(text, corpus, donor)
        info["rounds"].append({"round": rnd, "ok": report["ok"], "errors": report["errors"],
                               "warnings": report["warnings"], "text": text,
                               "tokens": {"in": response.usage.input_tokens, "out": response.usage.output_tokens}})
        log(f"round {rnd}: {'ok' if report['ok'] else '; '.join(report['errors'])}")
        if report["ok"]:
            info["validation"] = report
            return replace(piece, piece_id="claude"), info
        # keep the full content (thinking blocks included) so the model can continue its own reasoning
        messages.append({"role": "assistant", "content": response.content})
        problems = "\n".join(f"- {e}" for e in report["errors"])
        messages.append({"role": "user", "content": "The checker found problems. Fix them and send the whole piece again, "
                                                    f"in one code block.\n{problems}"})
    info["validation"] = info["rounds"][-1] if info["rounds"] else {}
    return None, info
