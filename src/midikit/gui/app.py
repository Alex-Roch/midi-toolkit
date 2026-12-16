"""The MIDI Toolkit window: browse the corpus, make new clips, hear them, drag them into Live.

All music work goes through `api.Toolkit` on a worker thread; this file is only the window.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (QElapsedTimer, QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, QUrl,
                            Signal)
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from .. import __version__
from ..api import Toolkit
from ..theory import PC_NAMES
from . import audio
from .widgets import Column, DragTile, FileTable, FileTableModel, FilterProxy, PianoRoll, PieceCombo, is_dark

APP_NAME = "MIDI Toolkit"
MODE_NAMES = [("ionian", "Major (ionian)"), ("lydian", "Lydian"), ("mixolydian", "Mixolydian"),
              ("aeolian", "Minor (aeolian)"), ("dorian", "Dorian"), ("phrygian", "Phrygian"),
              ("locrian", "Locrian")]
RELATIONS = [("same", "The same key"), ("collection", "The same notes (relative key)"),
             ("fifth_up", "A fifth above"), ("fifth_down", "A fifth below"), ("bestfit", "Closest fit, least movement")]
VARIATIONS = [("invert", "Turn the melody upside down", None),
              ("retrograde", "Play the melody backwards", None),
              ("augment", "Half speed (twice as long)", None),
              ("diminish", "Double speed", None),
              ("diatonic", "Shift by scale steps", "Steps"),
              ("register", "Move the melody by octaves", "Octaves"),
              ("restrum", "New strum pattern from the corpus", "Pattern no.")]
OPERATION_NAMES = {"generate:markov": "Generate", "generate:continuation": "Continue", "generate:claude": "Claude",
                   "transpose": "Transpose", "recolor": "Change mode", "splice": "Splice",
                   "layer_swap": "Melody swap", "decode_text": "From text"}


_windows: list = []


def find_root(explicit: str | Path | None = None, remembered: str | None = None) -> Path | None:
    """The project folder: the one that contains corpus/raw. An explicit --root wins, then
    the folder the program was started in, then the folder used last time."""
    here = Path.cwd()
    candidates = [explicit, here, *here.parents[:2], remembered, Path(__file__).resolve().parents[3]]
    for c in candidates:
        if c and (Path(c) / "corpus" / "raw").is_dir():
            return Path(c).resolve()
    return None


def same_file(a: str | Path, b: str | Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def operation_name(op: str) -> str:
    if op in OPERATION_NAMES:
        return OPERATION_NAMES[op]
    head, _, tail = op.partition(":")
    if head == "match":
        return "Match key"
    if head == "vary":
        return f"Variation ({tail})"
    return op or "?"


def app_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#1f2933"))
    p.drawRoundedRect(2, 2, 60, 60, 12, 12)
    for x, y, w, c in ((10, 14, 20, "#ff9466"), (30, 22, 14, "#ff9466"), (44, 14, 10, "#ff9466"),
                       (10, 34, 44, "#8494a8"), (10, 42, 44, "#8494a8"), (10, 50, 26, "#6ea8f0"), (36, 50, 18, "#6ea8f0")):
        p.setBrush(QColor(c))
        p.drawRoundedRect(x, y, w, 5, 2, 2)
    p.end()
    return QIcon(pm)


# --------------------------------------------------------------------------- background work
class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str, str)
    progress = Signal(str)


class Job(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = _Signals()
        self.setAutoDelete(False)

    def run(self):
        try:
            result = self.fn(self.signals.progress.emit)
        except Exception as e:                      # shown to the user, never swallowed
            self.signals.failed.emit(f"{e}" or type(e).__name__, traceback.format_exc())
        else:
            self.signals.done.emit(result)


# --------------------------------------------------------------------------- the window
class MainWindow(QMainWindow):
    def __init__(self, root: str | Path, settings: QSettings | None = None, output_dir: str | Path | None = None,
                 use_cache: bool = True):
        super().__init__()
        self.root = Path(root).resolve()
        self.settings = settings or QSettings("midikit", APP_NAME)
        self.kit = Toolkit(self.root, use_cache, output_dir)
        self.corpus = None
        self.relations = None
        self.source_id: str | None = None           # the corpus piece the action tabs work on
        self.preview: dict | None = None            # what the piano roll shows
        self.busy = False
        self.modal = True                           # tests switch dialogs off
        self.last_error = ""
        self._jobs: set[Job] = set()
        self._file_cache: dict[tuple[str, float], object] = {}
        self._wav_n = 0
        self._out_sized = False
        self.player = audio.Player()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._clock = QElapsedTimer()
        self._tick = QTimer(self)
        self._tick.setInterval(33)
        self._tick.timeout.connect(self._advance_playhead)
        self._play_len = 0.0
        self._play_loop = False

        self.setWindowTitle(f"{APP_NAME} — {self.root.name}")
        self.setWindowIcon(app_icon())
        self._build_ui()
        self._build_menu()
        screen = QApplication.primaryScreen()
        room = screen.availableGeometry().size() if screen else None
        self.resize(min(1500, room.width()) if room else 1500, min(900, room.height()) if room else 900)
        geo = self.settings.value("geometry")
        if geo:
            self.restoreGeometry(geo)
        for name, split in (("split_main", self.split_main), ("split_right", self.split_right),
                            ("split_bottom", self.split_bottom)):
            state = self.settings.value(name)
            if state:
                split.restoreState(state)
        self._set_actions_enabled()
        QTimer.singleShot(0, self.load_corpus)

    # ---------------------------------------------------------------- layout
    def _build_ui(self):
        self.split_main = QSplitter(Qt.Orientation.Horizontal)
        self.split_right = QSplitter(Qt.Orientation.Vertical)
        self.split_bottom = QSplitter(Qt.Orientation.Horizontal)
        self.split_main.addWidget(self._corpus_panel())
        self.split_main.addWidget(self.split_right)
        self.split_right.addWidget(self._preview_panel())
        self.split_right.addWidget(self.split_bottom)
        self.split_bottom.addWidget(self._actions_panel())
        self.split_bottom.addWidget(self._results_panel())
        self.split_main.setSizes([462, 1038])
        self.split_right.setSizes([440, 420])
        self.split_bottom.setSizes([404, 634])
        for s in (self.split_main, self.split_right, self.split_bottom):
            s.setChildrenCollapsible(False)
        self.setCentralWidget(self.split_main)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(140)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)

    def _corpus_panel(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 10, 4, 6)
        head = QLabel("Your pieces")
        head.setObjectName("heading")
        lay.addWidget(head)
        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search: 106, F lydian, strummed…")
        self.search.setClearButtonEnabled(True)
        self.mode_filter = QComboBox()
        self.mode_filter.addItem("All modes", None)
        for key, label in MODE_NAMES:
            self.mode_filter.addItem(label, key)
        row.addWidget(self.search, 1)
        row.addWidget(self.mode_filter)
        lay.addLayout(row)

        cols = [
            Column("#", lambda r: r["id"], lambda r: int(r["id"]) if r["id"].isdigit() else 10**9, right=True),
            Column("Key", lambda r: r["key"], lambda r: (r["center_pc"] * 10 + r["mode_rank"]),
                   bold=lambda r: r["source"] == "override",
                   tip=lambda r: "Label set by you" if r["source"] == "override" else "Estimated; correct it on the right if it is wrong"),
            Column("Sure", lambda r: "you" if r["source"] == "override" else f"{round(r['confidence'] * 100)}%",
                   lambda r: 2.0 if r["source"] == "override" else r["confidence"], right=True,
                   colour=lambda r: "warn" if r["source"] != "override" and r["confidence"] < 0.25 else None,
                   tip=lambda r: "How clearly the piece points at this key"),
            Column("Lydian", lambda r: f"{r['lydian']:.2f}", lambda r: r["lydian"], right=True,
                   tip=lambda r: "0 = no Lydian colour, 1 = strongly Lydian"),
            Column("Bars", lambda r: str(r["bars"]), lambda r: r["bars"], right=True),
            Column("Texture", lambda r: r["texture"], tip=lambda r: r["anomalies"]),
            Column("Fam.", lambda r: str(r["family"]), lambda r: r["family"],
                   tip=lambda r: "Pieces in the same family sound alike"),
        ]
        self.corpus_model = FileTableModel(cols, lambda r: r["path"])
        proxy = FilterProxy(lambda r: f"{r['id']} {r['key']} {r['texture']} family{r['family']} {r['meter']}")
        self.corpus_table = FileTable(self.corpus_model, proxy)
        self.corpus_table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.corpus_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(self.corpus_table, 1)
        self.corpus_count = QLabel("")
        self.corpus_count.setObjectName("quiet")
        lay.addWidget(self.corpus_count)

        self.search.textChanged.connect(self._filter_corpus)
        self.mode_filter.currentIndexChanged.connect(self._filter_corpus)
        self.corpus_table.selectionModel().currentRowChanged.connect(lambda *_: self._corpus_row_chosen())
        self.corpus_table.clicked.connect(lambda *_: self._corpus_row_chosen())
        self.corpus_table.doubleClicked.connect(lambda *_: self.play())
        self.corpus_table.dragged.connect(self._after_drag)
        return box

    def _preview_panel(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 10, 10, 4)
        self.title = QLabel("Loading…")
        self.title.setObjectName("title")
        self.subtitle = QLabel("")
        self.subtitle.setObjectName("quiet")
        self.subtitle.setWordWrap(True)
        self.subtitle.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.title)
        lay.addWidget(self.subtitle)
        self.roll = PianoRoll()
        lay.addWidget(self.roll, 1)

        row = QHBoxLayout()
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.setMinimumWidth(92)
        self.play_btn.clicked.connect(self.toggle_play)
        self.loop_box = QCheckBox("Loop")
        self.loop_box.setChecked(self.settings.value("loop", "true") == "true")
        self.loop_box.setEnabled(self.player.can_loop)
        self.bpm = QSpinBox()
        self.bpm.setRange(40, 240)
        self.bpm.setSuffix(" bpm")
        self.bpm.setValue(int(self.settings.value("bpm", 110)))
        self.bpm.setToolTip("Only for listening here. The MIDI files carry no tempo: they follow Live's.")
        self.tile = DragTile()
        self.tile.dragged.connect(self._after_drag)
        self.reveal_btn = QPushButton("Show in folder")
        self.reveal_btn.clicked.connect(self.reveal)
        row.addWidget(self.play_btn)
        row.addWidget(self.loop_box)
        row.addWidget(self.bpm)
        row.addSpacing(10)
        row.addWidget(self.tile, 1)
        row.addWidget(self.reveal_btn)
        lay.addLayout(row)
        if not self.player.available:
            self.play_btn.setToolTip("No audio player found on this system")

        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        self.detail.linkActivated.connect(self._link)
        lay.addWidget(self.detail)

        self.label_row = QWidget()
        lr = QHBoxLayout(self.label_row)
        lr.setContentsMargins(0, 0, 0, 0)
        lr.addWidget(QLabel("Wrong key? Set it:"))
        self.label_center = QComboBox()
        self.label_center.addItems(PC_NAMES)
        self.label_mode = QComboBox()
        for key, label in MODE_NAMES:
            self.label_mode.addItem(label, key)
        self.label_save = QPushButton("Save label")
        self.label_save.clicked.connect(self.save_label)
        self.label_auto = QPushButton("Back to automatic")
        self.label_auto.clicked.connect(self.clear_label)
        for w in (self.label_center, self.label_mode, self.label_save, self.label_auto):
            lr.addWidget(w)
        lr.addStretch(1)
        lay.addWidget(self.label_row)
        self.label_row.hide()
        return box

    def _actions_panel(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 4, 4, 6)
        self.source_label = QLabel("Select a piece to work from")
        self.source_label.setObjectName("heading")
        lay.addWidget(self.source_label)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_generate(), "Generate")
        self.tabs.addTab(self._tab_continue(), "Continue")
        self.tabs.addTab(self._tab_transform(), "Transform")
        self.tabs.addTab(self._tab_combine(), "Combine")
        self.tabs.addTab(self._tab_claude(), "Claude")
        lay.addWidget(self.tabs, 1)
        return box

    @staticmethod
    def _spin(lo: int, hi: int, value: int, tip: str = "") -> QSpinBox:
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(value)
        if tip:
            s.setToolTip(tip)
        return s

    @staticmethod
    def _center_combo(first: str) -> QComboBox:
        c = QComboBox()
        c.addItem(first, None)
        for name in PC_NAMES:
            c.addItem(name, name)
        return c

    @staticmethod
    def _mode_combo(first: str | None) -> QComboBox:
        c = QComboBox()
        if first:
            c.addItem(first, None)
        for key, label in MODE_NAMES:
            c.addItem(label, key)
        return c

    def _tab_generate(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.gen_like = QComboBox()
        self.gen_like.addItem("Pieces like the selected one", True)
        self.gen_like.addItem("The whole corpus", False)
        self.gen_center = self._center_combo("Automatic")
        self.gen_mode = self._mode_combo("Automatic")
        self.gen_bars = self._spin(1, 64, 8)
        self.gen_n = self._spin(1, 24, 4)
        self.gen_seed = self._spin(0, 999999, int(self.settings.value("seed", 0)),
                                   "The same seed and settings always give the same clip")
        self.gen_advance = QCheckBox("New ones every time")
        self.gen_advance.setChecked(True)
        self.gen_advance.setToolTip("Move the seed on after each run, so the next run gives different clips")
        self.gen_btn = QPushButton("Generate")
        self.gen_btn.setObjectName("primary")
        self.gen_btn.clicked.connect(self.do_generate)
        form.addRow("Learn from", self.gen_like)
        form.addRow("Home note", self.gen_center)
        form.addRow("Mode", self.gen_mode)
        form.addRow("Bars", self.gen_bars)
        form.addRow("How many", self.gen_n)
        seed = QHBoxLayout()
        seed.addWidget(self.gen_seed)
        seed.addWidget(self.gen_advance, 1)
        form.addRow("Seed", seed)
        form.addRow(self.gen_btn)
        note = QLabel("New loops in your style, made on this computer from the chord moves, rhythms and "
                      "melodic habits of your pieces.")
        note.setObjectName("quiet")
        note.setWordWrap(True)
        form.addRow(note)
        return w

    def _tab_continue(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.con_bars = self._spin(1, 64, 8)
        self.con_n = self._spin(1, 24, 4)
        self.con_join = QCheckBox("Put the original in front")
        self.con_join.setChecked(True)
        self.con_join.setToolTip("On: original + new bars in one clip. Off: only the new bars.")
        self.con_btn = QPushButton("Continue the selected piece")
        self.con_btn.setObjectName("primary")
        self.con_btn.clicked.connect(self.do_continue)
        form.addRow("New bars", self.con_bars)
        form.addRow("How many versions", self.con_n)
        form.addRow("", self.con_join)
        form.addRow(self.con_btn)
        note = QLabel("Carries on from where the piece stops, in its key and with its accompaniment pattern. "
                      "Uses the seed on the Generate tab.")
        note.setObjectName("quiet")
        note.setWordWrap(True)
        form.addRow(note)
        return w

    def _tab_transform(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Move into another piece's key")
        f = QFormLayout(g)
        self.match_target = PieceCombo()
        self.match_rel = QComboBox()
        for key, label in RELATIONS:
            self.match_rel.addItem(label, key)
        self.match_btn = QPushButton("Match")
        self.match_btn.clicked.connect(self.do_match)
        f.addRow("Other piece", self.match_target)
        f.addRow("Land in", self.match_rel)
        f.addRow(self.match_btn)
        lay.addWidget(g)

        g = QGroupBox("Transpose or change mode")
        f = QFormLayout(g)
        self.tr_semis = self._spin(-24, 24, 2)
        self.tr_semis.setSuffix(" semitones")
        self.tr_btn = QPushButton("Transpose")
        self.tr_btn.clicked.connect(self.do_transpose)
        r = QHBoxLayout()
        r.addWidget(self.tr_semis, 1)
        r.addWidget(self.tr_btn)
        f.addRow(r)
        self.rec_mode = self._mode_combo(None)
        self.rec_btn = QPushButton("Change mode")
        self.rec_btn.clicked.connect(self.do_recolor)
        r = QHBoxLayout()
        r.addWidget(self.rec_mode, 1)
        r.addWidget(self.rec_btn)
        f.addRow(r)
        lay.addWidget(g)

        g = QGroupBox("Variation")
        f = QFormLayout(g)
        self.var_op = QComboBox()
        for key, label, _ in VARIATIONS:
            self.var_op.addItem(label, key)
        self.var_amount_label = QLabel("Amount")
        self.var_amount = self._spin(-12, 99, 1)
        self.var_btn = QPushButton("Make variation")
        self.var_btn.clicked.connect(self.do_vary)
        self.var_op.currentIndexChanged.connect(self._var_changed)
        f.addRow(self.var_op)
        f.addRow(self.var_amount_label, self.var_amount)
        f.addRow(self.var_btn)
        lay.addWidget(g)
        lay.addStretch(1)
        self._var_changed()
        return w

    def _tab_combine(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Splice bars from several pieces")
        f = QFormLayout(g)
        self.splice_parts = QLineEdit()
        self.splice_parts.setPlaceholderText("17:1-4  3:5-8   (piece:bars)")
        self.splice_add = QPushButton("Add selected")
        self.splice_add.setToolTip("Append the selected piece, all bars; edit the bar range afterwards")
        self.splice_add.clicked.connect(self._splice_add)
        r = QHBoxLayout()
        r.addWidget(self.splice_parts, 1)
        r.addWidget(self.splice_add)
        f.addRow(r)
        self.splice_match = QCheckBox("Move every part into the first part's key")
        self.splice_match.setChecked(True)
        f.addRow(self.splice_match)
        self.splice_btn = QPushButton("Splice")
        self.splice_btn.clicked.connect(self.do_splice)
        f.addRow(self.splice_btn)
        lay.addWidget(g)

        g = QGroupBox("Selected piece's melody over other chords")
        f = QFormLayout(g)
        self.swap_target = PieceCombo()
        self.swap_btn = QPushButton("Combine")
        self.swap_btn.clicked.connect(self.do_swap)
        f.addRow("Chords from", self.swap_target)
        f.addRow(self.swap_btn)
        lay.addWidget(g)
        lay.addStretch(1)
        return w

    def _tab_claude(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        self.cl_like = QCheckBox("Model it on the selected piece")
        self.cl_like.setChecked(True)
        self.cl_center = self._center_combo("Automatic")
        self.cl_mode = self._mode_combo("Automatic")
        self.cl_bars = self._spin(1, 32, 8)
        self.cl_lydian = QDoubleSpinBox()
        self.cl_lydian.setRange(-0.1, 1.0)
        self.cl_lydian.setSingleStep(0.1)
        self.cl_lydian.setDecimals(1)
        self.cl_lydian.setValue(-0.1)
        self.cl_lydian.setSpecialValueText("Automatic")
        self.cl_lydian.setToolTip("How Lydian it should sound: 0 = not at all, 1 = strongly")
        self.cl_rounds = self._spin(1, 6, 3, "How many times Claude may revise after the checks")
        self.cl_notes = QPlainTextEdit()
        self.cl_notes.setPlaceholderText("Anything else, in plain words: sparse melody, leave bar 4 open…")
        self.cl_notes.setFixedHeight(54)
        self.cl_btn = QPushButton("Compose with Claude")
        self.cl_btn.setObjectName("primary")
        self.cl_btn.clicked.connect(self.do_compose)
        self.cl_log = QLabel("")
        self.cl_log.setObjectName("quiet")
        self.cl_log.setWordWrap(True)
        form.addRow(self.cl_like)
        form.addRow("Home note", self.cl_center)
        form.addRow("Mode", self.cl_mode)
        form.addRow("Bars", self.cl_bars)
        form.addRow("Lydian colour", self.cl_lydian)
        form.addRow("Revisions", self.cl_rounds)
        form.addRow(self.cl_notes)
        form.addRow(self.cl_btn)
        form.addRow(self.cl_log)
        if not os.environ.get("ANTHROPIC_API_KEY"):
            self.cl_log.setText("Needs an Anthropic API key in the ANTHROPIC_API_KEY environment variable "
                                "(see the README). Everything else works without one.")
        return w

    def _results_panel(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(4, 4, 10, 6)
        row = QHBoxLayout()
        head = QLabel("Results")
        head.setObjectName("heading")
        hint = QLabel("drag rows straight into Live")
        hint.setObjectName("quiet")
        self.out_open = QPushButton("Open folder")
        self.out_open.clicked.connect(lambda: self._open_path(self.kit.out))
        self.out_delete = QPushButton("Delete")
        self.out_delete.clicked.connect(self.delete_selected)
        row.addWidget(head)
        row.addWidget(hint, 1)
        row.addWidget(self.out_open)
        row.addWidget(self.out_delete)
        lay.addLayout(row)

        def check(r):
            if r["valid"] is None:
                return "–"
            if not r["valid"]:
                return "problem"
            return "ok" if not r["warnings"] else f"ok, {len(r['warnings'])} note{'s' if len(r['warnings']) > 1 else ''}"

        cols = [
            Column("File", lambda r: r["file"], lambda r: r["file"].lower(), tip=lambda r: r["path"]),
            Column("Key", lambda r: r["key"]),
            Column("Bars", lambda r: "" if r["bars"] is None else str(r["bars"]), lambda r: r["bars"] or 0, right=True),
            Column("Check", check, tip=lambda r: "\n".join(r["errors"] + r["warnings"]),
                   colour=lambda r: "bad" if r["valid"] is False else ("warn" if r["warnings"] else None)),
            Column("Made by", lambda r: operation_name(r["operation"])),
            Column("From", lambda r: ", ".join(r["sources"]), tip=lambda r: "Corpus pieces this was made from"),
            Column("Made", lambda r: self._when(r["mtime"]), lambda r: r["mtime"], right=True),
        ]
        self.out_model = FileTableModel(cols, lambda r: r["path"])
        self.out_table = FileTable(self.out_model, FilterProxy(lambda r: r["file"]), multi=True)
        self.out_table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.out_table.sortByColumn(6, Qt.SortOrder.DescendingOrder)
        lay.addWidget(self.out_table, 1)
        self.out_table.selectionModel().currentRowChanged.connect(lambda *_: self._output_row_chosen())
        self.out_table.clicked.connect(lambda *_: self._output_row_chosen())
        self.out_table.doubleClicked.connect(lambda *_: self.play())
        self.out_table.dragged.connect(self._after_drag)
        return box

    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (("Open another project folder…", self.choose_root, None),
                                ("Open output folder", lambda: self._open_path(self.kit.out), None),
                                ("Open the corpus report", self.open_report, None),
                                ("Re-analyse and rebuild the report", self.rebuild, "F5")):
            act = QAction(text, self)
            act.triggered.connect(slot)
            if key:
                act.setShortcut(key)
            m.addAction(act)
        m.addSeparator()
        act = QAction("Quit", self)
        act.setShortcut("Ctrl+Q")
        act.triggered.connect(self.close)
        m.addAction(act)
        m = self.menuBar().addMenu("&Help")
        act = QAction("Dragging into Live", self)
        act.triggered.connect(self.help_drag)
        m.addAction(act)
        act = QAction(f"About {APP_NAME}", self)
        act.triggered.connect(lambda: QMessageBox.about(
            self, APP_NAME, f"{APP_NAME} {__version__}\n\nProject folder:\n{self.root}\n\nOutput folder:\n{self.kit.out}"))
        m.addAction(act)

    # ---------------------------------------------------------------- jobs
    def run_job(self, message: str, fn, on_done, exclusive: bool = False, on_progress=None) -> bool:
        """Run fn(progress) on the worker thread. One job at a time."""
        if self.busy:
            self.statusBar().showMessage("Still working on the last request…", 3000)
            return False
        self.busy = True
        self.statusBar().showMessage(message)
        self.progress.show()
        self._set_actions_enabled()
        if exclusive:
            self.centralWidget().setEnabled(False)
        job = Job(fn)
        self._jobs.add(job)

        def finish():
            self._jobs.discard(job)
            self.busy = False
            self.progress.hide()
            self.centralWidget().setEnabled(True)
            self._set_actions_enabled()

        def done(result):
            finish()
            self.statusBar().clearMessage()
            on_done(result)

        def failed(message, trace):
            finish()
            self.statusBar().showMessage("That did not work.", 6000)
            self.show_error(message, trace)

        job.signals.done.connect(done)
        job.signals.failed.connect(failed)
        if on_progress:
            job.signals.progress.connect(on_progress)
        self.pool.start(job)
        return True

    def show_error(self, message: str, trace: str = ""):
        box = QMessageBox(QMessageBox.Icon.Warning, APP_NAME, message, QMessageBox.StandardButton.Ok, self)
        if trace:
            box.setDetailedText(trace)
        self.last_error = message
        if self.modal:
            box.exec()

    def _set_actions_enabled(self):
        ready = self.corpus is not None and not self.busy
        has_source = ready and self.source_id is not None
        for b in (self.gen_btn, self.splice_btn, self.cl_btn):
            b.setEnabled(ready)
        for b in (self.con_btn, self.match_btn, self.tr_btn, self.rec_btn, self.var_btn, self.swap_btn,
                  self.splice_add):
            b.setEnabled(has_source)
        shown = self.preview is not None
        self.play_btn.setEnabled(shown and self.player.available)
        self.reveal_btn.setEnabled(shown)
        is_corpus = shown and self.preview["kind"] == "corpus"
        self.label_save.setEnabled(is_corpus and ready)
        self.label_auto.setEnabled(is_corpus and ready and self.preview["analysis"].tonal.source == "override")
        self.out_delete.setEnabled(not self.busy)

    # ---------------------------------------------------------------- corpus
    def load_corpus(self):
        def work(progress):
            return self.kit.corpus, self.kit.relations, self.kit.list_outputs()

        self.title.setText("Reading your pieces…")
        self.run_job("Analysing the corpus (a few seconds the first time)…", work, self._corpus_loaded, exclusive=True)

    def _corpus_loaded(self, result):
        self.corpus, self.relations, outputs = result
        self._file_cache.clear()
        mode_rank = {key: i for i, (key, _) in enumerate(MODE_NAMES)}
        rows = []
        for a in self.corpus:
            t = a.tonal
            rows.append({"id": a.id, "key": t.key_label, "center_pc": t.center, "mode": t.mode,
                         "mode_rank": mode_rank.get(t.mode, 9), "confidence": t.confidence,
                         "lydian": t.lydian_index, "bars": a.bars, "meter": a.meter.label,
                         "texture": a.texture["texture"], "family": self.relations.family.get(a.id, 0),
                         "source": t.source, "anomalies": "; ".join(a.piece.anomalies),
                         "path": str(self.kit.piece_path(a.id))})
        keep = self.source_id
        self.corpus_model.dark = self.out_model.dark = is_dark(self)
        self.corpus_model.set_rows(rows)
        for col, width in enumerate((42, 88, 46, 54, 42, 104)):
            self.corpus_table.setColumnWidth(col, width)
        pieces = [(r["id"], r["key"]) for r in rows]
        self.match_target.set_pieces(pieces)
        self.swap_target.set_pieces(pieces)
        self._filter_corpus()
        self._set_outputs(outputs)
        if not (keep and self.corpus_table.select_where(lambda r: r["id"] == keep)):
            if rows:
                self.corpus_table.selectRow(0)
        self._corpus_row_chosen()
        self._set_actions_enabled()
        self.statusBar().showMessage(f"{len(rows)} pieces ready. Pick one, make something, drag it into Live.", 8000)

    def _filter_corpus(self):
        mode = self.mode_filter.currentData()
        self.corpus_table.proxy.set_predicate((lambda r: r["mode"] == mode) if mode else None)
        self.corpus_table.proxy.set_text(self.search.text())
        shown, total = self.corpus_table.proxy.rowCount(), len(self.corpus_model.rows)
        self.corpus_count.setText(f"{total} pieces" if shown == total else f"{shown} of {total} pieces")

    def _corpus_row_chosen(self):
        row = self.corpus_table.current_row()
        if row is None or self.corpus is None:
            return
        self.show_corpus_piece(row["id"])

    def show_corpus_piece(self, piece_id: str):
        a = self.corpus[piece_id]
        self.source_id = a.id
        t = a.tonal
        self._show({"kind": "corpus", "id": a.id, "path": self.kit.piece_path(a.id), "analysis": a})
        self.title.setText(f"Piece {a.id}")
        self.subtitle.setText(f"{t.key_label}  ·  {a.bars} bars of {a.meter.label}  ·  {len(a.piece.notes)} notes  ·  "
                              f"{a.texture['texture']}  ·  family {self.relations.family.get(a.id, 0)}")
        near = self.relations.neighbours(a.id, 8)
        links = "  ".join(f'<a href="piece:{r["id"]}">{r["id"]}</a>' for r in near)
        chords = "  ".join(c.abs_label for c in a.chords[:10]) + (" …" if len(a.chords) > 10 else "")
        if t.source == "override":
            sure = "Key set by you."
        else:
            alt = f"{PC_NAMES[t.alt_center]} {t.alt_mode}" if t.alt_mode else ""
            sure = f"Key estimated, {round(t.confidence * 100)}% sure" + (f" (next guess: {alt})." if alt else ".")
        extra = f"<br><b>Note:</b> {'; '.join(a.piece.anomalies)}" if a.piece.anomalies else ""
        self.detail.setText(f"<b>Chords:</b> {chords}<br><b>Sounds most like:</b> {links}<br>{sure}{extra}")
        self.label_center.setCurrentIndex(t.center)
        self.label_mode.setCurrentIndex(max(0, self.label_mode.findData(t.mode)))
        self.label_row.show()
        self.source_label.setText(f"Work from piece {a.id}  ·  {t.key_label}")
        self.con_btn.setText(f"Continue piece {a.id}")
        self._set_actions_enabled()

    def _link(self, href: str):
        kind, _, value = href.partition(":")
        if kind == "piece":
            self.search.clear()
            self.mode_filter.setCurrentIndex(0)
            self.corpus_table.select_where(lambda r: r["id"] == value)
            self.show_corpus_piece(value)

    # ---------------------------------------------------------------- outputs
    @staticmethod
    def _when(mtime: float) -> str:
        d = datetime.fromtimestamp(mtime)
        return d.strftime("%H:%M") if d.date() == datetime.now().date() else d.strftime("%d %b %H:%M")

    def _set_outputs(self, rows: list[dict], select: list[str] | None = None):
        self.out_model.set_rows(rows)
        if not self._out_sized:
            for col, width in enumerate((214, 68, 38, 70, 76, 48)):
                self.out_table.setColumnWidth(col, width)
            self._out_sized = True
        if select:
            self.out_table.select_where(lambda r: any(same_file(r["path"], p) for p in select), extend=False)
            self._output_row_chosen()

    def _output_row_chosen(self):
        row = self.out_table.current_row()
        if row is not None:
            self.show_output(row)

    def show_output(self, row: dict):
        path = Path(row["path"])
        if not path.is_file():
            return
        key = (str(path), path.stat().st_mtime)
        try:
            a = self._file_cache.get(key) or self.kit.analyze_file(path)
        except Exception as e:
            self.show_error(f"Could not read {path.name}: {e}")
            return
        self._file_cache[key] = a
        self._show({"kind": "output", "path": path, "analysis": a, "row": row})
        self.title.setText(path.stem)
        seed = "" if row["seed"] is None else f"  ·  seed {row['seed']}"
        src = f"  ·  from {', '.join(row['sources'])}" if row["sources"] else ""
        self.subtitle.setText(f"{row['key'] or a.tonal.key_label}  ·  {a.bars} bars of {a.meter.label}  ·  "
                              f"{len(a.piece.notes)} notes  ·  {operation_name(row['operation'])}{src}{seed}")
        lines = []
        if row["valid"] is False:
            lines.append("<b>Problem:</b> " + "; ".join(row["errors"]))
        if row["warnings"]:
            lines.append("<b>Worth knowing:</b> " + "; ".join(row["warnings"]))
        if not lines and row["valid"]:
            lines.append("Passed the checks: whole bars, in range, in key, not a copy of an existing piece.")
        chords = "  ".join(c.abs_label for c in a.chords[:10]) + (" …" if len(a.chords) > 10 else "")
        self.detail.setText(f"<b>Chords:</b> {chords}<br>" + "<br>".join(lines))
        self.label_row.hide()
        self._set_actions_enabled()

    def _show(self, preview: dict):
        self.stop()
        self.preview = preview
        self.roll.set_analysis(preview["analysis"])
        self.tile.set_path(preview["path"])

    def refresh_outputs(self, select: list[str] | None = None):
        self._set_outputs(self.kit.list_outputs(), select)

    def delete_selected(self):
        rows = self.out_table.selected_rows()
        if not rows:
            self.statusBar().showMessage("Select the results to delete first.", 4000)
            return
        what = rows[0]["file"] if len(rows) == 1 else f"{len(rows)} files"
        ask = QMessageBox.question(self, APP_NAME, f"Delete {what} from the output folder?\n\n"
                                   "Clips already dragged into Live stay in your Live set.")
        if ask != QMessageBox.StandardButton.Yes:
            return
        self.remove_outputs([r["path"] for r in rows])

    def remove_outputs(self, paths: list[str]):
        if self.preview and self.preview["kind"] == "output" and any(same_file(self.preview["path"], p) for p in paths):
            self.stop()
            self.preview = None
            self.tile.set_path(None)
            self.roll.clear("Deleted")
            self.title.setText("")
            self.subtitle.setText("")
            self.detail.setText("")
        failed = []
        for p in paths:
            try:
                self.kit.delete_output(p)
            except (OSError, ValueError) as e:
                failed.append(f"{Path(p).name}: {e}")
        self.refresh_outputs()
        self._set_actions_enabled()
        if failed:
            self.show_error("Could not delete:\n" + "\n".join(failed))

    # ---------------------------------------------------------------- making things
    def _made(self, results, what: str):
        results = results if isinstance(results, list) else [results]
        paths = [r["path"] for r in results if r.get("path")]
        bad = [r for r in results if not r.get("path")]
        self.refresh_outputs(select=paths)
        if paths:
            n = len(paths)
            self.statusBar().showMessage(f"{what}: {n} clip{'s' if n > 1 else ''} ready. Drag from Results into Live.", 10000)
        if bad:
            self.show_error(f"{what} did not produce a usable clip:\n" + "\n".join("; ".join(r.get("errors", [])) for r in bad))

    def _need_source(self) -> str | None:
        if self.source_id is None:
            self.statusBar().showMessage("Select one of your pieces first.", 4000)
        return self.source_id

    def _next_seed(self, used: int) -> int:
        seed = self.gen_seed.value()
        if self.gen_advance.isChecked():
            self.gen_seed.setValue((seed + used) % 1000000)
        return seed

    def do_generate(self):
        like = self.source_id if self.gen_like.currentData() else None
        if self.gen_like.currentData() and like is None:
            return self._need_source()
        n, bars = self.gen_n.value(), self.gen_bars.value()
        mode, center = self.gen_mode.currentData(), self.gen_center.currentData()
        meter = self.corpus[like].meter.label if like else "4/4"
        seed = self._next_seed(n)
        self.run_job(f"Generating {n} clip{'s' if n > 1 else ''}…",
                     lambda progress: self.kit.generate(n, seed, bars, mode, center, like, meter=meter),
                     lambda r: self._made(r, "Generate"))

    def do_continue(self):
        src = self._need_source()
        if not src:
            return
        n, bars, join = self.con_n.value(), self.con_bars.value(), self.con_join.isChecked()
        seed = self._next_seed(n)
        self.run_job(f"Continuing piece {src}…",
                     lambda progress: self.kit.continue_piece(src, n, seed, bars, join=join),
                     lambda r: self._made(r, "Continue"))

    def _target(self, combo: PieceCombo) -> str | None:
        target = combo.piece_id()
        if target is None:
            self.statusBar().showMessage("Choose the other piece by its number.", 4000)
        return target

    def do_match(self):
        src, target = self._need_source(), self._target(self.match_target)
        if src and target:
            rel = self.match_rel.currentData()
            self.run_job("Matching keys…", lambda progress: self.kit.match(src, target, rel),
                         lambda r: self._made(r, "Match key"))

    def do_transpose(self):
        src = self._need_source()
        if src:
            semis = self.tr_semis.value()
            self.run_job("Transposing…", lambda progress: self.kit.transpose(src, semis),
                         lambda r: self._made(r, "Transpose"))

    def do_recolor(self):
        src = self._need_source()
        if src:
            mode = self.rec_mode.currentData()
            self.run_job("Changing mode…", lambda progress: self.kit.recolor(src, mode),
                         lambda r: self._made(r, "Change mode"))

    def _var_changed(self):
        label = VARIATIONS[self.var_op.currentIndex()][2]
        self.var_amount_label.setText(label or "Amount")
        self.var_amount.setEnabled(label is not None)
        self.var_amount_label.setEnabled(label is not None)

    def do_vary(self):
        src = self._need_source()
        if src:
            op, amount = self.var_op.currentData(), self.var_amount.value()
            self.run_job("Making a variation…",
                         lambda progress: self.kit.vary(src, op, steps=amount, octaves=amount, seed=max(0, amount)),
                         lambda r: self._made(r, "Variation"))

    def _splice_add(self):
        if self.source_id:
            a = self.corpus[self.source_id]
            text = self.splice_parts.text().strip()
            self.splice_parts.setText((text + "  " if text else "") + f"{a.id}:1-{a.bars}")

    def do_splice(self):
        parts = self.splice_parts.text().replace(",", " ").split()
        if len(parts) < 2:
            self.statusBar().showMessage("Give at least two parts, like 17:1-4 3:5-8.", 5000)
            return
        tone = self.splice_match.isChecked()
        self.run_job("Splicing…", lambda progress: self.kit.splice(parts, tone), lambda r: self._made(r, "Splice"))

    def do_swap(self):
        src, target = self._need_source(), self._target(self.swap_target)
        if src and target:
            self.run_job("Combining…", lambda progress: self.kit.swap(src, target),
                         lambda r: self._made(r, "Melody swap"))

    def do_compose(self):
        like = self.source_id if self.cl_like.isChecked() else None
        mode, center, bars = self.cl_mode.currentData(), self.cl_center.currentData(), self.cl_bars.value()
        lydian = self.cl_lydian.value() if self.cl_lydian.value() >= 0 else None
        notes, rounds = self.cl_notes.toPlainText().strip(), self.cl_rounds.value()
        self.cl_log.setText("Waiting for Claude…")

        def done(result):
            self.cl_log.setText("Done." if result.get("path") else "Claude's piece did not pass the checks.")
            self._made(result, "Claude")

        started = self.run_job(
            "Claude is composing (this can take a minute or two)…",
            lambda progress: self.kit.compose(like, mode, center, bars, lydian, notes, rounds, log=progress),
            done, on_progress=self.cl_log.setText)
        if not started:
            self.cl_log.setText("")

    # ---------------------------------------------------------------- labels
    def save_label(self):
        if not self.preview or self.preview["kind"] != "corpus":
            return
        pid, center, mode = self.preview["id"], self.label_center.currentText(), self.label_mode.currentData()
        self._relabel(f"Saving piece {pid} as {center} {mode} and re-analysing…",
                      lambda progress: self.kit.set_label(pid, center, mode))

    def clear_label(self):
        if not self.preview or self.preview["kind"] != "corpus":
            return
        pid = self.preview["id"]
        self._relabel(f"Removing your label for piece {pid} and re-analysing…",
                      lambda progress: self.kit.set_label(pid))

    def _relabel(self, message: str, fn):
        def work(progress):
            fn(progress)
            return self.kit.corpus, self.kit.relations, self.kit.list_outputs()

        self.run_job(message, work, self._corpus_loaded, exclusive=True)

    def rebuild(self):
        def work(progress):
            self.kit.reload()
            self.kit.build()
            return self.kit.corpus, self.kit.relations, self.kit.list_outputs()

        self.run_job("Re-analysing everything and rebuilding the report…", work, self._corpus_loaded, exclusive=True)

    # ---------------------------------------------------------------- listening
    def toggle_play(self):
        if self._tick.isActive():
            self.stop()
        else:
            self.play()

    def play(self):
        if not self.preview or not self.player.available:
            return
        self.stop()
        piece = self.preview["analysis"].piece
        loop = self.loop_box.isChecked() and self.player.can_loop
        bpm = self.bpm.value()
        try:
            samples = audio.render(piece, bpm, loop)
            folder = Path(tempfile.gettempdir()) / "midikit-preview"
            self._wav_n = (self._wav_n + 1) % 4
            wav = audio.write_wav(samples, folder / f"preview-{self._wav_n}.wav")
        except OSError as e:
            self.statusBar().showMessage(f"Could not prepare the preview: {e}", 6000)
            return
        if not self.player.play(wav, loop):
            self.statusBar().showMessage("Could not play the preview on this system.", 6000)
            return
        self._play_len = audio.clip_seconds(piece, bpm)
        self._play_loop = loop
        self._clock.start()
        self._tick.start()
        self.play_btn.setText("■  Stop")

    def stop(self):
        if self._tick.isActive():
            self.player.stop()
        self._tick.stop()
        self.roll.set_playhead(None)
        self.play_btn.setText("▶  Play")

    def _advance_playhead(self):
        t = self._clock.elapsed() / 1000.0
        if self._play_loop:
            self.roll.set_playhead((t % self._play_len) / self._play_len if self._play_len else 0)
        elif t >= self._play_len + audio.TAIL_SECONDS:
            self.stop()
        else:
            self.roll.set_playhead(min(1.0, t / self._play_len) if self._play_len else 0)

    # ---------------------------------------------------------------- files and folders
    def _after_drag(self, paths: list):
        n = len(paths)
        self.statusBar().showMessage(f"Dragged {Path(paths[0]).name}" if n == 1 else f"Dragged {n} files", 4000)

    def _open_path(self, path: Path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def reveal(self):
        if not self.preview:
            return
        path = Path(self.preview["path"])
        if sys.platform == "win32":
            subprocess.Popen(f'explorer /select,"{path}"')
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))

    def open_report(self):
        report = self.root / "data" / "reports" / "report.html"
        if report.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(report)))
        else:
            ask = QMessageBox.question(self, APP_NAME, "The report has not been built yet. Build it now?")
            if ask == QMessageBox.StandardButton.Yes:
                self.rebuild()

    def choose_root(self):
        folder = QFileDialog.getExistingDirectory(self, "Choose the project folder (it contains corpus/raw)", str(self.root))
        if not folder:
            return
        if not (Path(folder) / "corpus" / "raw").is_dir():
            self.show_error(f"{folder} has no corpus/raw folder with MIDI files in it.")
            return
        self.settings.setValue("root", folder)
        window = MainWindow(folder, self.settings)
        _windows.append(window)
        window.show()
        self.close()

    def help_drag(self):
        QMessageBox.information(self, "Dragging into Live", (
            "Drag any row from Results or Your pieces, or the dashed 'Drag into Live' bar, and drop it in Live:\n\n"
            "  •  on a clip slot in Session view, or\n"
            "  •  on a MIDI track's lane in Arrangement view, or\n"
            "  •  on the empty area below the tracks to make a new MIDI track.\n\n"
            "Select several results (Ctrl or Shift) to drag them together.\n\n"
            "The clip is copied into your Live set. The files hold notes only, no tempo, so they follow "
            "the set's tempo.\n\n"
            "If Live shows a 'not allowed' cursor: Windows blocks drags between a normal program and one "
            "started 'as administrator'. Start Live the normal way.\n\n"
            f"The files are also on disk here, so you can add the folder to Places in Live's browser:\n{self.kit.out}"))

    def closeEvent(self, event):
        self.stop()
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("split_main", self.split_main.saveState())
        self.settings.setValue("split_right", self.split_right.saveState())
        self.settings.setValue("split_bottom", self.split_bottom.saveState())
        self.settings.setValue("bpm", self.bpm.value())
        self.settings.setValue("loop", "true" if self.loop_box.isChecked() else "false")
        self.settings.setValue("seed", self.gen_seed.value())
        self.pool.waitForDone(2000)
        super().closeEvent(event)


STYLE = """
QLabel#title { font-size: 17pt; font-weight: 600; }
QLabel#heading { font-size: 11pt; font-weight: 600; }
QLabel#quiet { color: palette(placeholder-text); }
QPushButton#primary { font-weight: 600; padding: 6px 14px; }
QTableView { border: 1px solid palette(mid); }
QGroupBox { font-weight: 600; margin-top: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; }
"""


def create_app(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("midikit")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setWindowIcon(app_icon())
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="midikit-gui", description="The MIDI Toolkit window.")
    parser.add_argument("--root", help="Project folder containing corpus/raw (default: the current folder).")
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if sys.platform == "win32":                 # own taskbar button and icon, not Python's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("midikit.MIDIToolkit")
        except (AttributeError, OSError):
            pass
    app = create_app([sys.argv[0], *rest])

    def crash(kind, value, tb):
        text = "".join(traceback.format_exception(kind, value, tb))
        box = QMessageBox(QMessageBox.Icon.Critical, APP_NAME, f"Something went wrong:\n{value}")
        box.setDetailedText(text)
        box.exec()

    sys.excepthook = crash
    settings = QSettings("midikit", APP_NAME)
    root = find_root(args.root, settings.value("root"))
    if root is None:
        QMessageBox.information(None, APP_NAME, "Choose the project folder: the one that contains corpus/raw "
                                                "with your MIDI files.")
        folder = QFileDialog.getExistingDirectory(None, "Choose the project folder")
        root = find_root(folder) if folder else None
        if root is None:
            QMessageBox.critical(None, APP_NAME, "No corpus/raw folder found there. Nothing to open.")
            return 1
    settings.setValue("root", str(root))
    window = MainWindow(root, settings)
    _windows.append(window)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
