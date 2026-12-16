"""The window, driven without a screen. What cannot be tested here: the drop itself landing
in Live, and sound coming out of Windows."""
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QSettings, QUrl  # noqa: E402

from conftest import ROOT  # noqa: E402
from midikit.gui.app import MainWindow, create_app, find_root, operation_name  # noqa: E402
from midikit.gui.widgets import file_mime  # noqa: E402


def settle(app, win, seconds=120):
    end = time.time() + seconds
    app.processEvents()
    while (win.busy or win.corpus is None) and time.time() < end:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert not win.busy and win.corpus is not None


@pytest.fixture(scope="module")
def app():
    return create_app([])


@pytest.fixture()
def win(app, tmp_path, corpus, relations):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = MainWindow(ROOT, settings, output_dir=tmp_path / "output")
    w.kit._corpus, w.kit._rel = corpus, relations
    w.modal = False
    w.show()
    settle(app, w)
    yield w
    w.close()


def dragged_files(table) -> list[Path]:
    """What a drag of the table's selected rows would hand to another program."""
    rows = [table.proxy.mapToSource(i) for i in table.selectionModel().selectedRows()]
    mime = table.source.mimeData(rows)
    return [Path(u.toLocalFile()) for u in mime.urls()]


def test_a_dragged_file_is_offered_the_way_explorer_offers_it(tmp_path):
    f = tmp_path / "clip one.mid"
    f.write_bytes(b"MThd")
    mime = file_mime([f])
    assert mime.formats() == ["text/uri-list"]        # Qt turns this into CF_HDROP on Windows
    assert mime.urls() == [QUrl.fromLocalFile(str(f.resolve()))] and mime.urls()[0].isLocalFile()


def test_window_lists_the_corpus_and_follows_the_selection(app, win):
    assert win.corpus_model.rowCount() == 242
    assert win.source_id == "1" and win.title.text() == "Piece 1"
    win.search.setText("lydian")
    win.mode_filter.setCurrentIndex(win.mode_filter.findData("lydian"))
    n_lydian = win.corpus_table.proxy.rowCount()
    assert 0 < n_lydian < 242 and f"{n_lydian} of 242" in win.corpus_count.text()
    win._link("piece:106")
    assert win.corpus_table.proxy.rowCount() == 242
    assert win.source_id == "106" and win.title.text() == "Piece 106" and "F lydian" in win.subtitle.text()
    original = ROOT / "corpus" / "raw" / "106.mid"
    assert win.tile.path() == original and win.preview["kind"] == "corpus"
    assert dragged_files(win.corpus_table) == [original]
    assert win.label_center.currentText() == "F" and win.label_mode.currentData() == "lydian"
    assert win.con_btn.isEnabled() and "106" in win.con_btn.text()


def test_generated_clips_show_up_ready_to_drag(app, win):
    win._link("piece:106")
    win.gen_n.setValue(2)
    win.gen_bars.setValue(4)
    win.gen_seed.setValue(40)
    win.do_generate()
    settle(app, win)
    assert win.last_error == "" and win.out_model.rowCount() == 2 and win.gen_seed.value() == 42
    files = dragged_files(win.out_table)
    assert len(files) == 2 and all(f.is_file() and f.suffix == ".mid" for f in files)
    assert all(f.parent == win.kit.out / "generated" for f in files)
    assert win.preview["kind"] == "output" and win.tile.path() in files
    assert win.source_id == "106"                      # looking at a result keeps the working piece
    assert not win.label_row.isVisible() and "F lydian" in win.subtitle.text()

    win.con_n.setValue(1)
    win.con_bars.setValue(4)
    win.do_continue()
    settle(app, win)
    assert win.out_model.rowCount() == 3
    newest = dragged_files(win.out_table)
    assert len(newest) == 1 and newest[0].parent.name == "continued" and win.preview["analysis"].bars == 12

    win.remove_outputs([str(newest[0])])
    assert not newest[0].exists() and win.out_model.rowCount() == 2 and win.tile.path() is None


def test_a_failed_job_reports_and_leaves_the_window_usable(app, win):
    win.splice_parts.setText("17:1-2 nosuchpiece:1-2")
    win.do_splice()
    settle(app, win)
    assert "nosuchpiece" in win.last_error and win.gen_btn.isEnabled() and win.out_model.rowCount() == 0


def test_project_folder_is_found_and_operations_have_plain_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert find_root(ROOT) == ROOT
    assert find_root(tmp_path / "nowhere", str(ROOT)) == ROOT
    assert operation_name("vary:invert") == "Variation (invert)" and operation_name("match:same") == "Match key"
