import json
from types import SimpleNamespace

from midikit.analysis import analyze_piece
from midikit.api import Toolkit
from midikit.generate import llm
from midikit.generate.markov import generate
from midikit.io import load_midi
from midikit.theory import MODES
from midikit.validate import validate

from conftest import ROOT


def test_markov_is_deterministic_valid_in_mode_and_new(corpus, relations):
    for mode, seed in (("lydian", 1), ("aeolian", 2), ("ionian", 3)):
        p1, info = generate(corpus, seed=seed, bars=4, mode=mode, center="D", relations=relations)
        p2, _ = generate(corpus, seed=seed, bars=4, mode=mode, center="D", relations=relations)
        assert p1.notes == p2.notes
        rep = info["validation"]
        assert rep["ok"], rep["errors"]
        assert {n.pitch % 12 for n in p1.notes} <= {(2 + s) % 12 for s in MODES[mode]}
        assert rep["metrics"]["novelty"]["melody_run"] <= 7
        assert p1.length_ticks == 4 * 4 * p1.tpb
    other, _ = generate(corpus, seed=99, bars=4, mode="lydian", center="D", relations=relations)
    assert other.notes != generate(corpus, seed=1, bars=4, mode="lydian", center="D", relations=relations)[0].notes


def test_corpus_piece_fails_its_own_novelty_check(corpus):
    rep = validate(corpus["3"], corpus, check_novelty=True)
    assert not rep["ok"] and rep["metrics"]["novelty"]["melody_nearest"] == "3"


def test_export_writes_midi_and_sidecar(tmp_path, corpus, relations):
    kit = Toolkit(ROOT)
    kit._corpus, kit._rel = corpus, relations
    kit.__class__.out = property(lambda self: tmp_path)
    try:
        r = kit.generate(n=1, seed=5, bars=4, like="3")[0]
        side = json.loads((tmp_path / "generated" / (r["path"].split("/")[-1].split("\\")[-1][:-4] + ".json")).read_text())
        assert side["seed"] == 5 and side["operation"] == "generate:markov" and side["valid"] and side["sources"]
        assert load_midi(r["path"]).notes
        m = kit.match("17", "3")
        assert m["valid"] and m["analysis"]["key"].startswith("G ")
        assert kit.recolor("3", "ionian")["analysis"]["key"] == "G ionian"
        assert kit.splice(["17:1-2", "3:5-8"])["analysis"]["bars"] == 6
        assert kit.swap("17", "28")["valid"]
        bad = kit.decode_text("# new | center=F mode=lydian | meter=4/4\nb1 | M: 1*3\n")
        assert bad["valid"] is False and "add up to 3" in bad["errors"][0]
    finally:
        kit.__class__.out = property(lambda self: self.root / "output")


GOOD = """# new | center=F mode=lydian | meter=4/4 | bars=2 | unit=1/16
b1  | H: 0maj7*16
    | M: 3'*4 #4'*2 5'*2 7'*8
    | B: 1,,*16
b2  | H: 2maj*8 0maj*8
    | M: 6'*6 #4'*2 3'*8
    | B: 2,,*8 1,,*8
"""


class FakeClient:
    """Stands in for anthropic.Anthropic: first reply has a bar that is too short."""
    def __init__(self):
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    def stream(self, **kw):
        self.calls.append(kw)
        text = GOOD.replace("7'*8", "7'*4") if len(self.calls) == 1 else GOOD
        msg = SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=10, output_tokens=10),
                              content=[SimpleNamespace(type="text", text=f"```\n{text}```")])

        class Ctx:
            def __enter__(self_inner):
                return SimpleNamespace(get_final_message=lambda: msg)

            def __exit__(self_inner, *a):
                return False
        return Ctx()


def test_claude_loop_revises_until_valid(corpus, relations):
    client = FakeClient()
    piece, info = llm.generate(corpus, relations, like="106", bars=2, rounds=3, client=client, log=lambda *_: None)
    assert piece is not None and len(client.calls) == 2
    assert not info["rounds"][0]["ok"] and "add up to 12" in info["rounds"][0]["errors"][0]
    assert info["rounds"][1]["ok"]
    assert "add up to 12" in client.calls[1]["messages"][-1]["content"]
    assert client.calls[0]["model"] == llm.MODEL and "<example id=\"106\">" in client.calls[0]["messages"][0]["content"]
    a = analyze_piece(piece, {"center": 5, "mode": "lydian"}, corpus.house)
    assert a.tonal.lydian_index > 0.5 and a.bars == 2


def test_text_with_donor_texture(corpus):
    piece, rep = llm.check_text(GOOD, corpus, donor="106")
    assert rep["ok"], rep["errors"]
    assert {n.pitch % 12 for n in piece.notes} <= {(5 + s) % 12 for s in MODES["lydian"]}


def test_continuation_carries_on_in_the_same_frame(corpus, relations):
    from midikit.generate.markov import continuation

    src = corpus["106"]
    p1, info = continuation(corpus, "106", seed=2, bars=8, relations=relations)
    p2, _ = continuation(corpus, "106", seed=2, bars=8, relations=relations)
    assert p1.notes == p2.notes and info["validation"]["ok"], info["validation"]["errors"]
    assert p1.length_ticks == 8 * src.meter.bar_ticks
    assert {n.pitch % 12 for n in p1.notes} <= {(src.tonal.center + s) % 12 for s in MODES[src.tonal.mode]}
    assert info["primed_with"] and info["texture_donor"] == "106"
    assert info["validation"]["metrics"]["novelty"]["melody_run"] <= 7


def test_continue_joins_original_and_new_bars(tmp_path, corpus, relations):
    kit = Toolkit(ROOT)
    kit._corpus, kit._rel = corpus, relations
    kit.__class__.out = property(lambda self: tmp_path)
    try:
        src = corpus["17"]
        r = kit.continue_piece("17", n=1, seed=1, bars=4)[0]
        joined = load_midi(r["path"])
        assert r["valid"] and joined.length_ticks == (src.bars + 4) * src.meter.bar_ticks
        head = sorted((n.onset, n.pitch) for n in joined.notes if n.onset < src.piece.length_ticks)
        assert head == sorted((n.onset, n.pitch) for n in src.piece.notes)
        alone = load_midi(kit.continue_piece("17", n=1, seed=1, bars=4, join=False)[0]["path"])
        assert alone.length_ticks == 4 * src.meter.bar_ticks
    finally:
        kit.__class__.out = property(lambda self: self.root / "output")
