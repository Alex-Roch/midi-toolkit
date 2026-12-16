"""The service-layer additions the window relies on: output listing, safe delete, labels."""
import shutil
import wave

import pytest

from conftest import ROOT
from midikit.api import Toolkit
from midikit.gui import audio


@pytest.fixture()
def kit(tmp_path, corpus, relations):
    k = Toolkit(ROOT, output_dir=tmp_path / "output")
    k._corpus, k._rel = corpus, relations
    return k


def test_outputs_are_listed_newest_first_with_sidecar_facts(kit):
    assert kit.list_outputs() == []
    kit.transpose("17", 2)
    made = kit.generate(n=2, seed=3, bars=4, like="106")
    rows = kit.list_outputs()
    assert len(rows) == 3
    assert {r["operation"] for r in rows} == {"transpose", "generate:markov"}
    gen = next(r for r in rows if r["path"] == made[0]["path"])
    assert gen["key"] == "F lydian" and gen["bars"] == 4 and gen["valid"] and gen["seed"] == 3 and gen["sources"]
    assert [r["mtime"] for r in rows] == sorted((r["mtime"] for r in rows), reverse=True)


def test_delete_only_touches_the_output_folder(kit):
    path = kit.transpose("17", 2)["path"]
    original = kit.piece_path("17")
    assert original.is_file() and original.parent.name == "raw"
    with pytest.raises(ValueError):
        kit.delete_output(original)
    with pytest.raises(ValueError):
        kit.delete_output(kit.out / "transformed" / "17_tr+2.json")
    assert original.is_file()
    removed = kit.delete_output(path)["removed"]
    assert len(removed) == 2 and kit.list_outputs() == []


def test_analyze_file_reads_an_output_in_the_key_it_was_built_in(kit):
    r = kit.recolor("3", "ionian")
    a = kit.analyze_file(r["path"])
    assert a.tonal.key_label == r["analysis"]["key"] == "G ionian" and a.bars == kit.corpus["3"].bars


def test_label_is_saved_wins_and_can_be_removed(tmp_path):
    raw = tmp_path / "corpus" / "raw"
    raw.mkdir(parents=True)
    for pid in ("1", "2", "3", "17", "86", "106", "107", "108"):
        shutil.copy(ROOT / "corpus" / "raw" / f"{pid}.mid", raw / f"{pid}.mid")
    ov = tmp_path / "corpus" / "overrides.yaml"
    ov.write_text("# my notes stay\npieces:\n  \"86\": {melody_floor: 60}\n", encoding="utf-8")
    kit = Toolkit(tmp_path)
    before = kit.corpus["17"].tonal
    assert before.source == "auto"
    r = kit.set_label("17", "a", "Lydian")
    assert r["key"] == "A lydian" and r["label_source"] == "override"
    text = ov.read_text(encoding="utf-8")
    assert text.startswith("# my notes stay\n") and '"17": {center: A, mode: lydian}' in text
    assert '"86": {melody_floor: 60}' in text
    assert Toolkit(tmp_path).corpus["17"].tonal.key_label == "A lydian"      # survives a restart
    with pytest.raises(ValueError):
        kit.set_label("17", mode="major-ish")
    kit.set_label("17")
    after = kit.corpus["17"].tonal
    assert after.source == "auto" and (after.center, after.mode) == (before.center, before.mode)
    assert '"17"' not in ov.read_text(encoding="utf-8") and '"86"' in ov.read_text(encoding="utf-8")


def test_preview_audio_matches_the_clip_length(tmp_path, corpus):
    piece = corpus["17"].piece
    seconds = audio.clip_seconds(piece, 120)
    assert seconds == pytest.approx(corpus["17"].bars * 4 * 0.5)
    looped, once = audio.render(piece, 120, loop=True), audio.render(piece, 120)
    assert len(looped) == round(seconds * audio.RATE)
    assert len(once) == len(looped) + int(audio.TAIL_SECONDS * audio.RATE)
    assert abs(int(looped.max())) > 20000 and abs(int(looped.min())) <= 32767
    wav = audio.write_wav(looped, tmp_path / "p.wav")
    with wave.open(str(wav)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getnframes()) == (audio.RATE, 1, len(looped))
