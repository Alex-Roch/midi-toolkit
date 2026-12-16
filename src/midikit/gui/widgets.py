"""Reusable pieces of the window: file drag-out, the tables, the piano roll, the drag tile."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtCore import (QAbstractTableModel, QMimeData, QModelIndex, QPoint, QRectF, QSize,
                            QSortFilterProxyModel, Qt, QUrl, Signal)
from PySide6.QtGui import QColor, QDrag, QFont, QFontMetrics, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QCompleter, QFrame, QHeaderView,
                               QSizePolicy, QTableView, QWidget)

from ..theory import pitch_name

LAYER_COLOURS = {  # (light theme, dark theme)
    "melody": ("#c2410c", "#ff9466"),
    "harmony": ("#6f7f93", "#8494a8"),
    "bass": ("#1f4f8f", "#6ea8f0"),
}


def is_dark(widget: QWidget) -> bool:
    return widget.palette().color(QPalette.ColorRole.Window).lightness() < 128


# --------------------------------------------------------------------------- dragging files out
def file_mime(paths: list[str | Path]) -> QMimeData:
    """The same thing File Explorer puts on a drag: a list of local files. On Windows Qt
    offers it as CF_HDROP, which is what Live (and every other program) accepts."""
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(Path(p).resolve())) for p in paths])
    return mime


def drag_pixmap(widget: QWidget, text: str) -> QPixmap:
    font = QFont(widget.font())
    font.setBold(True)
    fm = QFontMetrics(font)
    text = fm.elidedText(text, Qt.TextElideMode.ElideMiddle, 320)
    w, h = fm.horizontalAdvance(text) + 28, fm.height() + 14
    ratio = widget.devicePixelRatioF()
    pm = QPixmap(int(w * ratio), int(h * ratio))
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pal = widget.palette()
    p.setBrush(pal.color(QPalette.ColorRole.Highlight))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 6, 6)
    p.setPen(pal.color(QPalette.ColorRole.HighlightedText))
    p.setFont(font)
    p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, text)
    p.end()
    return pm


def start_file_drag(widget: QWidget, paths: list[str | Path]) -> bool:
    """Start an OS-level drag of existing files. Copy only: the files stay where they are."""
    paths = [Path(p) for p in paths if Path(p).is_file()]
    if not paths:
        return False
    drag = QDrag(widget)
    drag.setMimeData(file_mime(paths))
    label = paths[0].name if len(paths) == 1 else f"{len(paths)} MIDI files"
    pm = drag_pixmap(widget, label)
    drag.setPixmap(pm)
    drag.setHotSpot(QPoint(12, int(pm.height() / pm.devicePixelRatio() / 2)))
    drag.exec(Qt.DropAction.CopyAction, Qt.DropAction.CopyAction)
    return True


# --------------------------------------------------------------------------- tables of files
@dataclass
class Column:
    title: str
    text: Callable[[dict], str]
    sort: Callable[[dict], object] | None = None
    right: bool = False
    tip: Callable[[dict], str] | None = None
    bold: Callable[[dict], bool] | None = None
    colour: Callable[[dict], str | None] | None = None   # "bad" | "warn" | None


SORT_ROLE = Qt.ItemDataRole.UserRole
ROW_ROLE = Qt.ItemDataRole.UserRole + 1


class FileTableModel(QAbstractTableModel):
    """Rows are dicts; every row stands for one MIDI file on disk and can be dragged out."""

    def __init__(self, columns: list[Column], path_of: Callable[[dict], str | Path], parent=None):
        super().__init__(parent)
        self.columns = columns
        self.path_of = path_of
        self.rows: list[dict] = []
        self.dark = False

    def set_rows(self, rows: list[dict]) -> None:
        self.beginResetModel()
        self.rows = list(rows)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.columns[section].title
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row, col = self.rows[index.row()], self.columns[index.column()]
        if role == Qt.ItemDataRole.DisplayRole:
            return col.text(row)
        if role == SORT_ROLE:
            return col.sort(row) if col.sort else col.text(row)
        if role == ROW_ROLE:
            return row
        if role == Qt.ItemDataRole.TextAlignmentRole and col.right:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.ToolTipRole and col.tip:
            return col.tip(row) or None
        if role == Qt.ItemDataRole.FontRole and col.bold and col.bold(row):
            f = QFont()
            f.setBold(True)
            return f
        if role == Qt.ItemDataRole.ForegroundRole and col.colour:
            kind = col.colour(row)
            if kind == "bad":
                return QColor("#ff7b72" if self.dark else "#b42318")
            if kind == "warn":
                return QColor("#e3b341" if self.dark else "#8a5a00")
        return None

    # dragging rows out of the program
    def flags(self, index):
        f = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        return f | Qt.ItemFlag.ItemIsDragEnabled if index.isValid() else f

    def supportedDragActions(self):
        return Qt.DropAction.CopyAction

    def mimeTypes(self):
        return ["text/uri-list"]

    def mimeData(self, indexes):
        seen: list[str] = []
        for i in indexes:
            p = str(self.path_of(self.rows[i.row()]))
            if p not in seen and Path(p).is_file():
                seen.append(p)
        return file_mime(seen) if seen else None


class FilterProxy(QSortFilterProxyModel):
    def __init__(self, text_of: Callable[[dict], str], parent=None):
        super().__init__(parent)
        self._text_of = text_of
        self._words: list[str] = []
        self._pred: Callable[[dict], bool] | None = None
        self.setSortRole(SORT_ROLE)
        self.setSortCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)

    def set_text(self, text: str) -> None:
        self._words = text.lower().split()
        self.invalidate()

    def set_predicate(self, pred: Callable[[dict], bool] | None) -> None:
        self._pred = pred
        self.invalidate()

    def filterAcceptsRow(self, source_row, source_parent):
        row = self.sourceModel().rows[source_row]
        if self._pred and not self._pred(row):
            return False
        if self._words:
            hay = self._text_of(row).lower()
            return all(w in hay for w in self._words)
        return True


class FileTable(QTableView):
    """A sortable table whose rows drag out as files, exactly like rows in File Explorer."""
    dragged = Signal(list)

    def __init__(self, model: FileTableModel, proxy: FilterProxy, multi: bool = False, parent=None):
        super().__init__(parent)
        self.source = model
        self.proxy = proxy
        proxy.setSourceModel(model)
        self.setModel(proxy)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection if multi
                              else QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setDefaultDropAction(Qt.DropAction.CopyAction)
        self.setSortingEnabled(True)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(self.fontMetrics().height() + 8)
        self.horizontalHeader().setHighlightSections(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.horizontalHeader().setStretchLastSection(True)

    def selected_rows(self) -> list[dict]:
        rows = sorted({i.row() for i in self.selectionModel().selectedIndexes()})
        return [self.proxy.index(r, 0).data(ROW_ROLE) for r in rows]

    def selected_paths(self) -> list[str]:
        return [str(self.source.path_of(r)) for r in self.selected_rows()]

    def current_row(self) -> dict | None:
        i = self.currentIndex()
        return i.data(ROW_ROLE) if i.isValid() else None

    def select_where(self, pred: Callable[[dict], bool], extend: bool = False) -> bool:
        from PySide6.QtCore import QItemSelectionModel
        found = False
        if not extend:
            self.clearSelection()
        for r in range(self.proxy.rowCount()):
            idx = self.proxy.index(r, 0)
            if pred(idx.data(ROW_ROLE)):
                flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
                self.selectionModel().select(idx, flags)
                if not found:
                    self.selectionModel().setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.NoUpdate)
                    self.scrollTo(idx)
                found = True
                if self.selectionMode() == QAbstractItemView.SelectionMode.SingleSelection:
                    break
        return found

    def startDrag(self, supported_actions):
        paths = self.selected_paths()
        if start_file_drag(self, paths):
            self.dragged.emit(paths)


# --------------------------------------------------------------------------- piano roll
class PianoRoll(QWidget):
    """Notes over time, coloured by layer, with bar lines and a playhead."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._notes: list[tuple[int, int, int, int, str]] = []   # onset, dur, pitch, velocity, layer
        self._length = 0
        self._bar = 0
        self._beat = 0
        self._playhead: float | None = None
        self._empty = "Select a piece on the left"

    def clear(self, message: str | None = None) -> None:
        self._notes, self._length = [], 0
        if message:
            self._empty = message
        self.update()

    def set_analysis(self, a) -> None:
        self._notes = [(n.onset, n.dur, n.pitch, n.velocity, layer) for n, layer in zip(a.piece.notes, a.layers)]
        self._bar, self._beat = a.meter.bar_ticks, a.meter.beat_ticks
        self._length = max(a.piece.length_ticks, self._bar)
        self._playhead = None
        self.update()

    def set_playhead(self, fraction: float | None) -> None:
        self._playhead = fraction
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(640, 230)

    def paintEvent(self, event):
        p = QPainter(self)
        pal = self.palette()
        dark = is_dark(self)
        base = pal.color(QPalette.ColorRole.Base)
        text = pal.color(QPalette.ColorRole.Text)
        p.fillRect(self.rect(), base)
        if not self._notes:
            p.setPen(pal.color(QPalette.ColorRole.PlaceholderText))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty)
            p.end()
            return
        fm = p.fontMetrics()
        left, top, right, bottom = fm.horizontalAdvance("C#-2") + 10, fm.height() + 4, 6, 6
        w, h = self.width() - left - right, self.height() - top - bottom
        lo = min(n[2] for n in self._notes) - 2
        hi = max(n[2] for n in self._notes) + 2
        if hi - lo < 24:
            pad = (24 - (hi - lo)) // 2
            lo, hi = lo - pad, hi + (24 - (hi - lo)) - pad
        rows = hi - lo + 1
        row_h = h / rows
        x_of = lambda tick: left + w * tick / self._length
        y_of = lambda pitch: top + (hi - pitch) * row_h

        shade = QColor(text)
        shade.setAlpha(10 if dark else 9)
        line = QColor(text)
        for pitch in range(lo, hi + 1):
            if pitch % 12 in (1, 3, 6, 8, 10):
                p.fillRect(QRectF(left, y_of(pitch), w, row_h), shade)
            if pitch % 12 == 0:
                line.setAlpha(38)
                p.setPen(QPen(line, 1))
                y = y_of(pitch) + row_h
                p.drawLine(int(left), int(y), int(left + w), int(y))
                line.setAlpha(150)
                p.setPen(line)
                p.drawText(QRectF(0, y - fm.height(), left - 6, fm.height()),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, pitch_name(pitch))
        n_bars = -(-self._length // self._bar)
        beat_px = w * self._beat / self._length
        for b in range(n_bars + 1):
            x = x_of(min(b * self._bar, self._length))
            line.setAlpha(80)
            p.setPen(QPen(line, 1))
            p.drawLine(int(x), top, int(x), top + h)
            if b < n_bars and (n_bars <= 16 or b % 4 == 0):
                line.setAlpha(150)
                p.setPen(line)
                p.drawText(QRectF(x + 3, 0, 40, top), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, str(b + 1))
            if beat_px >= 9 and b < n_bars:
                line.setAlpha(26)
                p.setPen(QPen(line, 1))
                for k in range(1, self._bar // self._beat):
                    xb = x_of(b * self._bar + k * self._beat)
                    p.drawLine(int(xb), top, int(xb), top + h)

        p.setPen(Qt.PenStyle.NoPen)
        note_h = max(2.0, row_h - 1)
        for layer in ("harmony", "bass", "melody"):
            colour = QColor(LAYER_COLOURS[layer][1 if dark else 0])
            for onset, dur, pitch, vel, lay in self._notes:
                if lay != layer:
                    continue
                c = QColor(colour)
                c.setAlphaF(0.55 + 0.45 * vel / 127)
                x0, x1 = x_of(onset), x_of(min(onset + dur, self._length))
                p.fillRect(QRectF(x0, y_of(pitch) + (row_h - note_h) / 2, max(2.0, x1 - x0 - 1), note_h), c)

        if self._playhead is not None:
            x = left + w * max(0.0, min(1.0, self._playhead))
            p.setPen(QPen(pal.color(QPalette.ColorRole.Highlight), 2))
            p.drawLine(int(x), top, int(x), top + h)
        p.end()


# --------------------------------------------------------------------------- the drag tile
class DragTile(QFrame):
    """A big handle for the clip on screen: press and drag it into Live."""
    dragged = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._path: Path | None = None
        self._press: QPoint | None = None
        self.setMinimumHeight(46)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("Press and drag onto a MIDI track or clip slot in Live")
        self.set_path(None)

    def path(self) -> Path | None:
        return self._path

    def set_path(self, path: str | Path | None) -> None:
        self._path = Path(path) if path else None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self._path else Qt.CursorShape.ArrowCursor)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(320, 46)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        accent = pal.color(QPalette.ColorRole.Highlight)
        on = self._path is not None
        fill = QColor(accent)
        fill.setAlpha(34 if on else 0)
        edge = QColor(accent if on else pal.color(QPalette.ColorRole.PlaceholderText))
        pen = QPen(edge, 1.4, Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.setBrush(fill)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.drawRoundedRect(r, 7, 7)
        # grip dots
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(edge)
        gx, gy = r.left() + 14, r.center().y()
        for dx in (0, 6):
            for dy in (-6, 0, 6):
                p.drawEllipse(QRectF(gx + dx - 1.5, gy + dy - 1.5, 3, 3))
        tx = gx + 18
        area = QRectF(tx, r.top(), r.right() - tx - 8, r.height())
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        p.setPen(pal.color(QPalette.ColorRole.Text if on else QPalette.ColorRole.PlaceholderText))
        fm = QFontMetrics(f)
        if on:
            head = "Drag into Live"
            p.drawText(area, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, head)
            used = fm.horizontalAdvance(head) + 12
            p.setFont(self.font())
            name = QFontMetrics(self.font()).elidedText(self._path.name, Qt.TextElideMode.ElideMiddle,
                                                         int(area.width() - used))
            sub = QColor(pal.color(QPalette.ColorRole.Text))
            sub.setAlpha(170)
            p.setPen(sub)
            p.drawText(area.adjusted(used, 0, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
        else:
            p.drawText(area, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "Nothing to drag yet")
        p.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._path:
            self._press = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._press is None or not self._path:
            return
        if (event.position().toPoint() - self._press).manhattanLength() < QApplication.startDragDistance():
            return
        self._press = None
        if start_file_drag(self, [self._path]):
            self.dragged.emit([str(self._path)])
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseReleaseEvent(self, event):
        self._press = None
        if self._path:
            self.setCursor(Qt.CursorShape.OpenHandCursor)


# --------------------------------------------------------------------------- choosing a piece
class PieceCombo(QComboBox):
    """Type a piece number or pick from the list."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.completer().setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.completer().setFilterMode(Qt.MatchFlag.MatchStartsWith)
        self.setMinimumContentsLength(14)
        self._ids: list[str] = []

    def set_pieces(self, pieces: list[tuple[str, str]]) -> None:
        keep = self.piece_id()
        self.blockSignals(True)
        self.clear()
        self._ids = [pid for pid, _ in pieces]
        for pid, label in pieces:
            self.addItem(f"{pid}  ·  {label}", pid)
        self.blockSignals(False)
        if keep in self._ids:
            self.setCurrentIndex(self._ids.index(keep))
        elif self._ids:
            self.setCurrentIndex(0)

    def piece_id(self) -> str | None:
        typed = self.currentText().split("·")[0].strip().removesuffix(".mid")
        if typed in self._ids:
            return typed
        return None
