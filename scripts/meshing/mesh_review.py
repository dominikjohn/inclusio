"""
Review gallery for mesh_batch.py: one scan at a time, 8 side views + top + bottom of the
mesh and two cuts, for every iso of the sweep. The decision goes straight into the scan's
segmentation/mesh_status.json; the next mesh_batch.py run acts on it.

    python mesh_review.py              beamtime BASE_PATH of make_meshes.py
    python mesh_review.py beamtime=... other beamtime folder

Keys:
    Left / Right     previous / next iso (the proposed one is marked with *)
    Up / Down        previous / next scan in the list
    B                check at bin 1: previews at the iso shown + CHECK_OFFSETS at the PLY binning, made by the next
                     "1 Segment + mesh" (Maxwell); the scan comes back to review with them (marked NEW), OK on one of them
    O                OK: write the PLYs with the iso shown (not Return: Return after typing an iso
                     must rerun, not accept)
    R / Return       try the isos typed top right ("48", "44-52" = every 2nd, "44-52:1", "40, 44-48")
                     at the binning chosen next to them (preselected: the scan's sweep binning);
                     they run right away in the background (mesh_batch.py scans=<scan>, one scan after
                     the other), the scan comes back "to review" with the new previews; R in an empty
                     field puts the cursor there
    W                redo the shown iso's preview with / without the sheet filter ("remove flat sheets" + scale,
                     top right: cuts large flat amber sheets off the inclusion), in the background; the choice
                     holds for the whole scan (PLY), other isos made the other way are greyed out
    G                choose the iso by hand in the mesh GUI (napari, opens with this scan's preview;
                     "Use this iso" there accepts it, the scan is then "to mesh" -> PLYs)
    H                flag the scan (reason asked, e.g. needs extra work, empty scan; red in the launcher,
                     left out of review and batch until "Unflag" there)
    S                skip the scan (no mesh)
    A                show the amber previews (buttons "amber 24", "amber 32", "amber 40" after the isos: the
                     beamtime's amber iso -8 / 0 / +8 and 16, made in the background when a scan without them is shown;
                     A again = next one). O on an amber preview = this scan's amber iso (* marks it; also the
                     "iso" field in the amber row). "amber PLY" below the isos: from the scan, or
                     (region-of-interest scans whose amber surface is porous or broken) a box around the inclusion, each
                     side N % longer
    F5               reload (e.g. while the batch is running)
    click a view     that view big, click again for all views

Cuts: grey = data, orange = kept, blue = above iso but discarded.
"""

from pathlib import Path

import os
import sys
import time
import datetime

import make_meshes as mm
import mesh_status as ms
import ambcat_style

# ============================================================
# CONFIG
# ============================================================

# filters of the scan list: label -> states shown (None = all, "" = no status yet)
FILTERS = {
    # amber_missing: inclusion PLY written in the mesh GUI, amber not (ms.shown_state)
    "to review": ("proposed", "amber_missing"),
    "to mesh": ("", "ok", "rerun", "painted"),
    "finished": ("done",),
    "skipped / error": ("skip", "failed"),
    "all": None,
}

STATE_COLOURS = ambcat_style.STATE_COLOURS

SCRIPT_DIR = Path(__file__).resolve().parent

# binnings offered for more isos (the scan's own sweep binning is preselected)
TRY_BINNINGS = (1, 2, 4, 8)

# bin-1 check (bin 1 needs a higher iso than bin 4, its noise is not averaged away): previews at
# the iso chosen at bin 4 plus these steps, at the PLY binning, made by "1 Segment + mesh" on Maxwell
CHECK_OFFSETS = (10, 15, 20)
CHECK_BINNING = mm.FINAL_BINNING["incluse"]

# amber PLY of a scan (index 1 = box)
# the list re-reads the status files this often (scans finished elsewhere leave it)
REFRESH_SECONDS = 20

AMBER_MODES = ("from the scan", "box around the inclusion", "no amber (not in amber)")

# pixels of the numbers table below the views (scrolls when more isos were tried)
NUMBERS_HEIGHT = 190

# ============================================================
# GALLERY
# ============================================================

def main():

    for a in sys.argv[1:]:
        k, _, v = a.partition("=")
        if k == "beamtime":
            mm.BASE_PATH = Path(v)
        else:
            print(__doc__)
            sys.exit(1)

    # amber previews: which isos (beamtime's amber iso and binning from the shared settings)
    import mesh_batch
    mesh_batch.mm.BASE_PATH = mm.BASE_PATH
    mesh_batch.apply_settings()

    from qtpy.QtCore import Qt, QRect, QProcess, QTimer
    from qtpy.QtGui import QPixmap, QPainter, QColor, QFont, QKeySequence
    from qtpy.QtWidgets import (
        QApplication, QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QListWidgetItem,
        QComboBox, QLabel, QPushButton, QLineEdit, QFrame, QScrollArea, QSplitter, QSizePolicy, QButtonGroup,
        QCheckBox, QSpinBox, QInputDialog,
    )

    try:
        from qtpy.QtWidgets import QShortcut
    except ImportError:
        # Qt 6
        from qtpy.QtGui import QShortcut

    app = QApplication.instance() or QApplication(sys.argv)

    # ========================================================
    # SHEET VIEW (scaled sheet with labels, click = one view big)
    # ========================================================

    class SheetView(QLabel):

        def __init__(self):
            super().__init__()
            self.pixmap_ = None
            self.layout_ = None
            self.zoomed = None
            self.setMinimumSize(400, 300)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.setStyleSheet("background: #111;")

        def show_sheet(self, path, layout, message=None):
            self.pixmap_ = QPixmap(str(path)) if path and Path(path).exists() else None
            self.layout_ = layout
            self.message = message or ("preview image missing, possibly cleaned up" if path else "no sheet")
            self.update()

        def panel_rect(self, i):
            p = self.layout_["panel_pixels"]
            c = self.layout_["sheet_columns"]
            return QRect((i % c) * p, (i // c) * p, p, p)

        def target(self, w, h):
            """Rectangle in the widget where the sheet (or the zoomed panel) is drawn."""
            s = min(self.width() / w, self.height() / h)
            return QRect(int((self.width() - w * s) / 2), int((self.height() - h * s) / 2), int(w * s), int(h * s))

        def paintEvent(self, event):

            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#111"))

            if self.pixmap_ is None or self.pixmap_.isNull():
                painter.setPen(QColor("#ccc"))
                painter.drawText(self.rect().adjusted(40, 0, -40, 0), Qt.AlignCenter | Qt.TextWordWrap,
                                 getattr(self, "message", "no sheet"))
                return

            painter.setRenderHint(QPainter.SmoothPixmapTransform)

            names = self.layout_["panels"]

            if self.zoomed is not None:
                src = self.panel_rect(self.zoomed)
                dst = self.target(src.width(), src.height())
                painter.drawPixmap(dst, self.pixmap_, src)
                self.label(painter, dst.x(), dst.y(), names[self.zoomed] + "   (click for all views)")
                return

            dst = self.target(self.pixmap_.width(), self.pixmap_.height())
            painter.drawPixmap(dst, self.pixmap_)

            s = dst.width() / self.pixmap_.width()

            for i, name in enumerate(names):
                r = self.panel_rect(i)
                self.label(painter, dst.x() + r.x() * s, dst.y() + r.y() * s, name)

        def label(self, painter, x, y, text):
            font = QFont()
            font.setPointSize(11)
            painter.setFont(font)
            painter.setPen(QColor("black"))
            painter.drawText(int(x) + 7, int(y) + 17, text)
            painter.setPen(QColor("white"))
            painter.drawText(int(x) + 6, int(y) + 16, text)

        def mousePressEvent(self, event):

            if self.pixmap_ is None or self.layout_ is None:
                return

            if self.zoomed is not None:
                self.zoomed = None
                self.update()
                return

            dst = self.target(self.pixmap_.width(), self.pixmap_.height())
            s = dst.width() / self.pixmap_.width()

            pos = event.pos()
            x = (pos.x() - dst.x()) / s
            y = (pos.y() - dst.y()) / s

            p = self.layout_["panel_pixels"]
            c = self.layout_["sheet_columns"]

            i = int(y // p) * c + int(x // p)

            if 0 <= x < self.pixmap_.width() and 0 <= y < self.pixmap_.height() and i < len(self.layout_["panels"]):
                self.zoomed = i
                self.update()

    # ========================================================
    # WINDOW
    # ========================================================

    window = QWidget()
    window.setWindowTitle(f"inclusio – Review – {mm.BASE_PATH.name} – {ms.this_host()}")

    ambcat_style.apply_style(app, window)

    splitter = QSplitter()
    splitter.setHandleWidth(10)
    outer = QHBoxLayout(ambcat_style.scroll_body(window))
    outer.setContentsMargins(14, 14, 14, 14)
    outer.addWidget(splitter)

    # left: logo, filter + scan list
    left = QWidget()
    left_layout = QVBoxLayout(left)
    left_layout.setContentsMargins(0, 0, 6, 0)
    left_layout.setSpacing(8)

    brand = QHBoxLayout()
    brand.setSpacing(12)
    brand.addWidget(ambcat_style.brand_block(48))
    title = QLabel(ambcat_style.NAME_HTML + " · Review")
    title.setTextFormat(Qt.RichText)
    title.setObjectName("title")
    brand.addWidget(title)
    brand.addStretch(1)
    left_layout.addLayout(brand)

    filter_box = QComboBox()
    filter_box.addItems(list(FILTERS))
    left_layout.addWidget(filter_box)

    counts_label = QLabel()
    counts_label.setWordWrap(True)
    counts_label.setObjectName("subtitle")
    left_layout.addWidget(counts_label)

    scan_list = QListWidget()
    left_layout.addWidget(scan_list)

    reload_button = QPushButton("Reload (F5)")
    left_layout.addWidget(reload_button)

    splitter.addWidget(left)

    # right: header, iso buttons, sheet, numbers, actions
    right = QWidget()
    right_layout = QVBoxLayout(right)
    right_layout.setContentsMargins(6, 0, 0, 0)
    right_layout.setSpacing(8)

    top_row = QHBoxLayout()
    top_row.setSpacing(12)
    right_layout.addLayout(top_row)

    header = QLabel()
    header.setWordWrap(True)
    header.setTextFormat(Qt.RichText)
    header.setAlignment(Qt.AlignTop | Qt.AlignLeft)

    # "being edited by ..." (tag set when someone opens the scan in the mesh GUI; not a lock) + release
    editing_label = QLabel()
    editing_label.setTextFormat(Qt.RichText)
    editing_label.setWordWrap(True)
    release_button = QPushButton("Release")
    release_button.setToolTip("Removes the 'being edited' tag. The tag stays after the mesh GUI closes "
                              "and is removed when both PLYs are written.")
    editing_row = QHBoxLayout()
    editing_row.setContentsMargins(0, 0, 0, 0)
    editing_row.addWidget(editing_label)
    editing_row.addWidget(release_button)
    editing_row.addStretch(1)
    editing_box = QWidget()
    editing_box.setLayout(editing_row)
    editing_box.hide()

    header_column = QVBoxLayout()
    header_column.setSpacing(4)
    header_column.addWidget(header)
    header_column.addWidget(editing_box)
    header_column.addStretch(1)
    top_row.addLayout(header_column, stretch=1)

    # more isos for this scan: run right away in the background
    try_panel = QFrame()
    try_panel.setObjectName("panel")
    try_layout = QVBoxLayout(try_panel)
    try_layout.setContentsMargins(12, 10, 12, 10)
    try_layout.setSpacing(6)

    try_title = QLabel("TRY MORE ISOS")
    try_title.setObjectName("section")
    try_layout.addWidget(try_title)

    try_row = QHBoxLayout()
    try_edit = QLineEdit()
    try_edit.setPlaceholderText("48   or   44-52   or   44-52:1")
    try_edit.setToolTip("One iso, a range or a list, for example 40, 44-48, 60.\n"
                        "A range tries every 2nd iso, or every iso with :1. Isos that already have a preview "
                        "are skipped. Return or R starts them.")
    try_edit.setMinimumWidth(230)
    try_button = QPushButton("Try  [R]")
    bin_box = QComboBox()
    bin_box.addItems([str(b) for b in TRY_BINNINGS])
    bin_box.setToolTip("Binning of the new previews. Defaults to the scan's sweep binning. "
                       "Bin 1 is full resolution, much slower and needs a lot of memory.")
    bin_label = QLabel("bin")
    bin_label.setStyleSheet("background: transparent;")
    try_row.addWidget(try_edit, stretch=1)
    try_row.addWidget(bin_label)
    try_row.addWidget(bin_box)
    try_row.addWidget(try_button)
    try_layout.addLayout(try_row)

    try_hint = QLabel(" ")
    try_hint.setObjectName("hint")
    try_layout.addWidget(try_hint)

    # sheet filter of this scan: redo its previews with / without it
    sheet_row = QHBoxLayout()
    sheet_box = QCheckBox("remove flat sheets")
    sheet_box.setToolTip("Cuts large flat sheets, such as amber flow lines stuck to the animal, off the inclusion. "
                         "Apply a change with 'Redo this iso'. Wings are flat too, so check them.")
    sheet_scale = QSpinBox()
    sheet_scale.setRange(24, 400)
    sheet_scale.setSingleStep(8)
    sheet_scale.setValue(mm.SHEET_SCALE)
    sheet_scale.setToolTip("Sheet scale in voxels: the window size over which a sheet must be flat. "
                           "Larger values remove only large sheets. 80 worked well on cenak_100.")
    sheet_button = QPushButton("Redo this iso  [W]")
    sheet_row.addWidget(sheet_box)
    sheet_row.addWidget(sheet_scale)
    sheet_row.addWidget(sheet_button, stretch=1)
    try_layout.addLayout(sheet_row)

    run_label = QLabel("no trials running")
    run_label.setObjectName("hint")
    run_label.setWordWrap(True)
    try_layout.addWidget(run_label)

    for w in (try_title, try_hint, run_label, sheet_box):
        w.setStyleSheet("background: transparent;")

    ambcat_style.set_role(try_button, "primary")

    top_row.addWidget(try_panel, alignment=Qt.AlignTop)

    # one small button per iso (numbers only: scans may get many tried isos)
    # rows of preview buttons: inclusion isos (+ MANUAL = the newest preview with the hand work),
    # tophat (new sweeps only), amber; clicking a button only SHOWS that preview
    ROW_TITLES = {"inclusion": f"inclusion ({mesh_batch.VOLUME})", "tophat": f"inclusion ({mesh_batch.TOPHAT_VOLUME})",
                  "amber": "amber"}
    TITLE_WIDTH = 150
    ROWS = {}
    ROW_LINES = {}

    def button_row(name):
        line = QWidget()
        line_layout = QHBoxLayout(line)
        line_layout.setContentsMargins(0, 0, 0, 0)
        line_layout.setSpacing(6)
        title = QLabel(ROW_TITLES[name])
        title.setObjectName("section")
        title.setFixedWidth(TITLE_WIDTH)
        line_layout.addWidget(title)
        row = QHBoxLayout()
        row.setSpacing(4)
        line_layout.addLayout(row)
        line_layout.addStretch(1)
        ROWS[name] = row
        ROW_LINES[name] = line
        return line

    right_layout.addWidget(button_row("inclusion"))
    right_layout.addWidget(button_row("tophat"))
    right_layout.addWidget(button_row("amber"))

    def row_of(t):
        return {"amber": "amber", "tophat": "tophat"}.get(t.get("kind"), "inclusion")

    # amber of this scan: from the scan (preview "amber") or a box around the inclusion
    amber_line = QHBoxLayout()
    amber_line.setSpacing(6)
    amber_title = QLabel("amber PLY")
    amber_title.setObjectName("section")
    amber_title.setFixedWidth(TITLE_WIDTH)
    # makes the amber preview shown the scan's amber (clicking an amber button only shows it)
    amber_use = QPushButton("Use this amber")
    amber_use.setToolTip("Makes the shown amber preview the scan's amber iso, marked ✓ in the amber row. "
                         "Same as O on an amber preview.")
    amber_mode = QComboBox()
    amber_mode.addItems(list(AMBER_MODES))
    amber_mode.setToolTip("How the amber PLY of this scan is made. Saved right away.\n"
                          "Use the box for region-of-interest scans whose amber surface is porous or broken. "
                          "It is the bounding box of the inclusion PLY, with each side longer by the %.")
    amber_iso = QSpinBox()
    amber_iso.setRange(1, 254)
    amber_iso.setPrefix("iso ")
    amber_iso.setToolTip("Amber iso of this scan, used when the amber comes from the scan. Saved right away. "
                         "O on an amber preview also sets it.")
    amber_bigger = QSpinBox()
    amber_bigger.setRange(0, 300)
    amber_bigger.setSingleStep(10)
    amber_bigger.setSuffix(" % bigger")
    amber_bigger.setValue(round(100 * mm.AMBER_BOX_BIGGER))
    amber_bigger.setToolTip("How much longer each side of the box is than the inclusion. The centre stays the same.")
    amber_hint = QLabel("")
    amber_hint.setObjectName("hint")
    amber_hint.setTextFormat(Qt.RichText)
    amber_line.addWidget(amber_title)
    amber_line.addWidget(amber_use)
    amber_line.addWidget(amber_mode)
    amber_line.addWidget(amber_iso)
    amber_line.addWidget(amber_bigger)
    amber_line.addWidget(amber_hint)
    amber_line.addStretch(1)
    amber_write = QPushButton("Write amber PLY now")
    amber_write.setToolTip("Writes only the amber PLY of this scan, as chosen here, in the background. "
                           "The inclusion PLY is not changed. A box needs an existing inclusion PLY.")
    amber_line.addWidget(amber_write)
    right_layout.addLayout(amber_line)

    sheet_view = SheetView()
    right_layout.addWidget(sheet_view, stretch=1)

    numbers_label = QLabel()
    numbers_label.setTextFormat(Qt.RichText)
    numbers_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)

    # the table grows with every tried iso: scrolls instead of shrinking the views
    numbers_scroll = QScrollArea()
    numbers_scroll.setWidget(numbers_label)
    numbers_scroll.setWidgetResizable(True)
    numbers_scroll.setFrameShape(QFrame.NoFrame)
    numbers_scroll.setFixedHeight(NUMBERS_HEIGHT)
    right_layout.addWidget(numbers_scroll)

    actions = QHBoxLayout()
    right_layout.addLayout(actions)

    ok_button = QPushButton("OK, write PLYs with this iso  [O]")
    check_button = QPushButton("Check at bin 1  [B]")
    check_button.setToolTip("Queues bin-1 previews at the iso shown + " + ", ".join(f"{o}" for o in CHECK_OFFSETS)
                            + ". Bin 1 needs a higher iso because of noise.\nThe next '1 Segment + mesh' in the "
                              "launcher makes them on Maxwell. Then choose one here and press OK.")
    skip_button = QPushButton("Skip scan  [S]")
    hold_button = QPushButton("Flag scan  [H]")
    hold_button.setToolTip("Flags the scan and asks for a reason. Flagged scans are red in the launcher and are "
                           "left out of the review and the mesh batch until unflagged there.")
    gui_button = QPushButton("Choose iso in the mesh GUI  [G]")
    gui_button.setToolTip("Opens this scan in the napari mesh tool with the review's settings. Try isos with "
                          "'Update preview', then accept one with 'Use this iso'.")

    # the mesh GUI is the usual way: dark button on the left; OK is a plain one
    ambcat_style.set_role(gui_button, "primary")
    ambcat_style.set_role(skip_button, "danger")

    for w in (gui_button, ok_button, check_button, hold_button, skip_button):
        actions.addWidget(w)
    actions.addStretch(1)

    splitter.addWidget(right)
    splitter.setSizes([330, 1370])

    # ========================================================
    # STATE
    # ========================================================

    STATUSES = {}

    # trials started from here: scan -> isos (running first, then waiting), and the process
    TRYING = {}
    RUNNER = dict(proc=None, scan=None, closing=False, kind=None)
    # scans waiting for their amber preview (after the iso trials; failed ones are not queued again by themselves)
    AMBER_TODO = []
    # scans waiting for their amber PLY alone ("Write amber PLY now")
    AMBER_PLY_TODO = []
    # OK writes the PLYs right away (instead of leaving them 'to write PLYs' until the next 1 Segment + mesh)
    PLY_TODO = []

    # open mesh GUIs, one per scan (several at once, like the launcher; each needs a lot of memory)
    MESH_GUIS = {}
    GUI_TIP = {}

    # list rows of scans someone else has open in the mesh GUI
    EDITED_COLOUR = "#6A3FA0"
    EDITED_BACKGROUND = "#EEE8F7"

    # sheets of the current scan: list of (button text, entry), index of the shown one
    CURRENT = dict(scan=None, sheets=[], index=0)

    iso_group = QButtonGroup()
    iso_group.setExclusive(True)

    def load_statuses():
        """All scans of the beamtime with a status file, plus segmented scans without one."""

        STATUSES.clear()

        for path in sorted((mm.BASE_PATH / "processed").glob(f"*/segmentation/{ms.STATUS_NAME}")):
            scan = path.parent.parent.name
            STATUSES[scan] = ms.read_status(mm.BASE_PATH, scan)

        try:
            for scan, _ in mm.segmented_scans():
                STATUSES.setdefault(scan, {})
        except FileNotFoundError:
            pass

        # hidden scans and scans on hold (launcher) are not reviewed
        for scan in ms.left_out(mm.BASE_PATH):
            STATUSES.pop(scan, None)

    def state_of(scan):
        return STATUSES.get(scan, {}).get("state") or ""

    def shown_of(scan):
        """State for the list and the header: also "amber_missing" (inclusion PLY written, amber PLY not)."""
        return ms.shown_state(mm.BASE_PATH, scan, STATUSES.get(scan))

    def listed_scans():
        """The scans the list shows with the current filter (and what their row says)."""

        shown = FILTERS[filter_box.currentText()]

        # scans someone else has open in the mesh GUI go to the end
        def order(scan):
            return bool(ms.editing_elsewhere(STATUSES[scan])), scan

        return [(scan, shown_of(scan), tuple(STATUSES[scan].get("new_previews") or ()), scan in TRYING,
                 bool(busy_of(scan)), editor_of(scan))
                for scan in sorted(STATUSES, key=order)
                # scans with trials running stay in the list (they come back "to review")
                if shown is None or shown_of(scan) in shown or scan in TRYING]

    def editor_tag(scan):
        """"[user] " of whoever has the scan open in the mesh GUI (oneself too), else ""."""
        by = editor_of(scan)
        return f"[{by}] " if by else ""

    def editor_of(scan):
        """Who tagged the scan as being edited (anyone, oneself too), else None."""
        return (STATUSES.get(scan, {}).get("editing") or {}).get("by")

    def fill_list(keep_scan=None):

        scan_list.blockSignals(True)
        scan_list.clear()

        for scan, state, *_ in listed_scans():

            label = ms.display(state)
            new = STATUSES[scan].get("new_previews")
            if scan in TRYING:
                isos, binning = TRYING[scan]
                label = f"trying isos {', '.join(map(str, isos))} at bin {binning}"
            elif new:
                label += f" · NEW {', '.join(map(str, new))}"
            busy = busy_of(scan)
            if busy and scan not in TRYING:
                label += f" · {busy.get('what', 'busy')} on {busy.get('host', '?')}"
            editing = ms.editing_elsewhere(STATUSES[scan])
            # who has it open in the mesh GUI, before the name: [username] scan
            item = QListWidgetItem(("● " if new and scan not in TRYING else "") + editor_tag(scan) + f"{scan}   [{label}]")
            item.setData(Qt.UserRole, scan)
            item.setForeground(QColor(STATE_COLOURS.get(state, "#909090")))
            if new and scan not in TRYING:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setToolTip(f"New previews since you last looked: iso {', '.join(map(str, new))}")
            if editing:
                # someone else is on it: clearly different from the others
                item.setForeground(QColor(EDITED_COLOUR))
                item.setBackground(QColor(EDITED_BACKGROUND))
                font = item.font()
                font.setItalic(True)
                item.setFont(font)
                item.setToolTip(f"being edited in the mesh GUI by {ms.editing_text(editing)}")
            scan_list.addItem(item)

        scan_list.blockSignals(False)

        counts = {}
        for scan in STATUSES:
            label = ms.display(shown_of(scan))
            counts[label] = counts.get(label, 0) + 1

        counts_label.setText(" · ".join(f"{k} {n}" for k, n in sorted(counts.items())))

        row = 0

        for i in range(scan_list.count()):
            if scan_list.item(i).data(Qt.UserRole) == keep_scan:
                row = i

        if scan_list.count():
            scan_list.setCurrentRow(min(row, scan_list.count() - 1))
        else:
            show_scan(None)

    def show_scan(scan):

        CURRENT.update(scan=scan, sheets=[], index=0)

        for b in iso_group.buttons():
            iso_group.removeButton(b)
            for row in ROWS.values():
                row.removeWidget(b)
            # gone right away (deleteLater alone leaves it drawn until the event loop runs)
            b.hide()
            b.setParent(None)

        for w in (amber_mode, amber_iso, amber_bigger, amber_write):
            w.setEnabled(scan is not None)

        show_editing(scan)

        if scan is None:
            header.setText("nothing in this list")
            sheet_view.show_sheet(None, None)
            numbers_label.setText("")
            amber_hint.setText("")
            return

        status = STATUSES.get(scan, {})

        # retries finished: looked at now, mark gone (list entry updated in place)
        new_marks = status.get("new_previews")
        if new_marks and scan not in TRYING:
            status = STATUSES[scan] = ms.update_status(mm.BASE_PATH, scan, new_previews=None)
            item = scan_list.currentItem()
            if item is not None and item.data(Qt.UserRole) == scan:
                item.setText(editor_tag(scan) + f"{scan}   [{ms.display(shown_of(scan))}]")
                font = item.font()
                font.setBold(False)
                item.setFont(font)
                item.setToolTip("")

        state = state_of(scan)

        last = status.get("history", [[None, None, ""]])[-1]

        header.setText(
            f"<b style='font-size:15px'>{scan}</b> &nbsp; "
            f"<span style='color:{STATE_COLOURS.get(shown_of(scan), '#909090')}'><b>{ms.display(shown_of(scan))}</b></span>"
            + (f" &nbsp; proposed iso <b>{status['iso']}</b> ({status.get('proposed_by', '')})" if status.get("iso") is not None else "")
            + (" &nbsp; <span style='color:#d040d0'>remove area painted</span>" if status.get("painted") else "")
            + (" &nbsp; <span style='color:#1aa3b8'>flat sheets removed</span>" if status.get("sheets") else "")
            + (f"<br><span style='color:#d07000'><b>busy:</b> {ms.busy_text(busy_of(scan))} (another inclusio). "
               "Wait until it is done, then press F5.</span>" if busy_of(scan) else "")
            + (f"<br><span style='color:#555'>bin-{CHECK_BINNING} check of iso {status['check_from']} (bin "
               f"{status.get('binning')}): isos {', '.join(map(str, status.get('check_isos') or []))}"
               + (" (waiting for '1 Segment + mesh')" if state == "rerun" else "") + "</span>"
               if status.get("check_from") is not None else "")
            + ply_line(scan, state)
            + (f"<br><span style='color:#e03030'>{status['error']}</span>" if status.get("error") else "")
            + (f"<br><span style='color:#888'>{last[0]}: {last[2]}</span>" if last[0] else "")
        )

        # previews made with the other sheet choice than the scan has now (older trials without the field: unknown)
        sheets_on = sheet_choice(scan)[0]

        def old_filter(t):
            return "sheet_filter" in t and bool(t["sheet_filter"]) != sheets_on

        # when the preview was made (its contact sheet)
        def made_at(t):
            try:
                return Path(t["sheet"]).stat().st_mtime if t.get("sheet") else 0
            except OSError:
                return 0

        # hand work in the mesh GUI (paint, bubbles, cylinder, sheets): previews made before it do not show it
        # (the review should show the current state of the hand-drawn removal)
        mm.set_scan(scan)
        hand_time = mm.hand_work_time()

        def before_hand(t):
            return hand_time is not None and t.get("kind") != "amber" and made_at(t) < hand_time

        sheets = [
            (f"{t['iso']}" + (" *" if t["iso"] == status.get("iso") else "")
             + (f" · bin {t['binning']}" if t["binning"] != status.get("binning") else "")
, t)
            for t in status.get("trials", [])
        ]

        # no preview shows the hand work yet: one is made in the background at the iso last used in the mesh GUI
        # (else the proposed one), at the sweep binning, and shown when it is there
        trials_now = [t for t in status.get("trials", []) if not before_hand(t)]
        if (hand_time is not None and status.get("trials") and not trials_now and state == "proposed"
                and scan not in TRYING and not busy_of(scan)
                and (status.get("volume") or mm.inclusion_volume()) in mm.PAINT_VOLUMES):
            redo_with_hand_work(scan, status)

        # MANUAL: the newest preview made with the hand work, or a placeholder while it is made
        CURRENT["hand"] = hand_time is not None
        if hand_time is not None:
            # first in the row (the other previews come before the hand work)
            if trials_now:
                newest_hand = max(trials_now, key=made_at)
                sheets.insert(0, (f"MANUAL · {newest_hand['iso']}", newest_hand))
            elif status.get("trials"):
                sheets.insert(0, ("MANUAL …", dict(kind="manual")))

        # tophat previews (new sweeps only)
        for t in status.get("tophat_previews") or []:
            sheets.append((f"{t['iso']}" + (" *" if status.get("volume") == t.get("volume")
                                             and t["iso"] == status.get("iso") else ""), t))

        for t in status.get("final", []):
            sheets.append((f"final amber box +{t.get('bigger', 0):.0%}" if t.get("volume") == "box"
                           else f"final {t['volume']} bin {t['binning']} iso {t['iso']}", t))

        # the amber as the PLY would be made from the scan, at three isos (made in the background if missing)
        mm.set_scan(scan)
        chosen_amber = mm.amber_iso()
        ambers = mesh_batch.amber_previews(status)
        missing = mesh_batch.amber_previews_missing(status)
        failed = (status.get("amber_preview") or {}).get("error")
        amber_from_scan = mm.amber_choice()["mode"] == "scan"
        CURRENT["amber_chosen"] = chosen_amber if amber_from_scan else None
        for t in ambers:
            sheets.append((("✓ " if t["iso"] == CURRENT["amber_chosen"] else "") + f"{t['iso']}"
                           + (f" · bin {t['binning']}" if t["binning"] != mesh_batch.AMBER["binning"] else ""), t))
        if missing and not failed and RUNNER["scan"] != scan and not busy_of(scan):
            # the scan looked at goes first (the queue is this window's only: scans opened before wait behind it)
            if scan in AMBER_TODO:
                AMBER_TODO.remove(scan)
            AMBER_TODO.insert(0, scan)
            start_next_trial()
        waiting = scan in AMBER_TODO or (RUNNER["scan"] == scan and RUNNER["kind"] == "amber") \
            or amber_elsewhere(scan)
        # scan not in amber: no placeholder (nothing is made; an old failed preview does not matter)
        if (missing or failed) and mm.in_amber():
            amber = dict(kind="amber", error=failed) if failed and not waiting else dict(kind="amber")
            sheets.append(("amber …" if waiting else "amber (failed)" if amber.get("error") else "amber ?", amber))

        CURRENT["sheets"] = sheets

        # the preview made last (newest contact sheet) gets a red frame
        trials = status.get("trials", [])
        latest = max(trials, key=made_at) if len(trials) > 1 and any(map(made_at, trials)) else None

        for i, (text, t) in enumerate(sheets):
            b = QPushButton(text)
            b.setObjectName("small")
            if before_hand(t):
                b.setProperty("stale", True)
                b.setToolTip("Made before your last hand work in the mesh GUI, so it does not show it. "
                             "A preview with it is made in the background.")
            if old_filter(t):
                b.setProperty("stale", True)
                b.setToolTip("Made " + ("without" if sheets_on else "with") + " the sheet filter, which is now "
                             + ("on" if sheets_on else "off") + ". W redoes this iso.")
            if t.get("kind") == "amber":
                b.setToolTip("Amber as the PLY would be made from the scan at this iso. "
                             "O chooses the one shown."
                             + (f"\nFailed: {t['error']}\nClick to try again." if t.get("error") else "")
                             + ("\nBeing made in the background." if text.startswith("amber …") else ""))
            if t is latest:
                b.setProperty("latest", True)
                b.setToolTip((b.toolTip() + "\n" if b.toolTip() else "") + "Made last.")
            if t.get("kind") == "amber" and t.get("iso") is not None and t["iso"] == CURRENT["amber_chosen"]:
                b.setProperty("chosen", True)
                b.setToolTip("The scan's amber iso. The amber PLY is made at this iso.\n" + b.toolTip())
            if text.startswith("MANUAL"):
                b.setProperty("manual", True)
                b.setToolTip("The newest preview with your hand work from the mesh GUI"
                             + (", at the iso last used there." if t.get("iso") is not None
                                else ". It is being made in the background."))
            if t.get("kind") == "tophat":
                b.setToolTip((b.toolTip() + "\n" if b.toolTip() else "")
                             + "Tophat instead of bottomhat. O makes the scan's PLY from the tophat at this iso.")
            b.setCheckable(True)
            b.clicked.connect(lambda _, i=i: show_sheet(i))
            iso_group.addButton(b, i)
            ROWS[row_of(t)].addWidget(b)

        ROW_LINES["tophat"].setVisible(any(row_of(t) == "tophat" for _, t in sheets))
        ROW_LINES["amber"].setVisible(any(row_of(t) == "amber" for _, t in sheets))
        update_gui_button()

        # start with the proposed iso (or the final sheet when done)
        start = 0
        for i, (_, t) in enumerate(sheets):
            if t.get("kind") != "amber" and t.get("iso") == status.get("iso") and t.get("binning") == status.get("binning"):
                start = i
        # back from a bin-1 check: start at its first preview
        check = [i for i, (_, t) in enumerate(sheets) if t.get("kind") != "amber" and t.get("binning") == CHECK_BINNING
                 and t.get("iso") in (status.get("check_isos") or []) and status.get("binning") != CHECK_BINNING]
        if check and state == "proposed":
            start = check[0]
        # hand work: MANUAL (the newest preview that shows it, or its placeholder)
        if hand_time is not None:
            start = next((i for i, (text, _) in enumerate(sheets) if text.startswith("MANUAL")), start)
        if state == "done" and status.get("final"):
            # the final sheets come just before the amber previews
            start = len(sheets) - len(status["final"]) - sum(t.get("kind") == "amber" for _, t in sheets)

        if sweep_binning(scan) is not None and str(sweep_binning(scan)) in [bin_box.itemText(i) for i in range(bin_box.count())]:
            bin_box.setCurrentText(str(sweep_binning(scan)))

        update_try_hint()

        show_sheet_choice(scan)

        show_amber_choice(scan)

        show_sheet(start)

    def show_sheet(i):

        sheets = CURRENT["sheets"]

        if not sheets:
            sheet_view.show_sheet(None, None)
            numbers_label.setText("")
            return

        i = max(0, min(i, len(sheets) - 1))

        CURRENT["index"] = i

        t = sheets[i][1]
        scan = CURRENT["scan"]
        if t.get("kind") == "amber" and t.get("error") and scan not in AMBER_TODO and RUNNER["scan"] != scan:
            t.pop("error")
            (STATUSES.get(scan, {}).get("amber_preview") or {}).pop("error", None)
            AMBER_TODO.append(scan)
            start_next_trial()

        iso_group.button(i).setChecked(True)

        status = STATUSES.get(CURRENT["scan"], {})

        layout = dict(
            panels=status.get("panels", []),
            panel_pixels=status.get("panel_pixels", 500),
            sheet_columns=status.get("sheet_columns", 4),
        )

        sheet_view.zoomed = sheet_view.zoomed if sheet_view.layout_ == layout else None
        sheet_view.show_sheet(t.get("sheet"), layout,
                              amber_message(scan, t) if t.get("kind") == "amber"
                              else "the preview with your hand work is being made "
                                   "in the background" if t.get("kind") == "manual" else None)

        # "Use this amber": only for an amber preview that is not the scan's amber yet
        use = t.get("kind") == "amber" and t.get("iso") is not None and t["iso"] != CURRENT.get("amber_chosen")
        amber_use.setEnabled(use)
        amber_use.setText(f"Use amber {t['iso']}" if use else "Use this amber")

        # numbers: the shown iso highlighted and scrolled into view
        trials = status.get("trials", [])
        shown = sheets[i][1]
        numbers_label.setText(numbers_table(trials, status.get("iso"), shown, status.get("binning")))

        if shown in trials:
            numbers_label.adjustSize()
            row_height = numbers_label.sizeHint().height() / (len(trials) + 1)
            numbers_scroll.ensureVisible(0, int((trials.index(shown) + 1.5) * row_height), 0, int(2 * row_height))

    def busy_of(scan):
        """Busy mark of another inclusio (other window or server) working on this scan right now, else None."""

        own = [RUNNER["proc"].processId()] if RUNNER["proc"] is not None else []

        return ms.busy_elsewhere(STATUSES.get(scan, {}), own_pids=own)

    def amber_elsewhere(scan):
        """(host, started) if another inclusio is making this scan's amber preview."""

        busy = busy_of(scan)

        return (busy.get("host", "?"), busy.get("started", "")) if busy and busy.get("what") == "amber preview" else None

    def amber_message(scan, t):
        """What the view says while the amber preview is missing."""

        if t.get("sheet") and Path(t["sheet"]).exists():
            return None
        elsewhere = amber_elsewhere(scan)
        if elsewhere:
            return (f"Amber preview is being made by another inclusio on {elsewhere[0]} since {elsewhere[1][11:16]}. "
                    "Press F5 later to see it.")
        if RUNNER["scan"] == scan and RUNNER["kind"] == "amber":
            return ("Amber preview is being made in the background (" + f"{time.time() - RUNNER['started']:.0f} s"
                    + "). Without a cached amber this can take several minutes. "
                    "Keep the review open. The preview appears here when done.")
        if scan in AMBER_TODO:
            ahead = ([RUNNER["scan"]] if RUNNER["scan"] else []) + AMBER_TODO[:AMBER_TODO.index(scan)]
            return ("Amber preview is queued in this window, after "
                    f"{', '.join(ahead)}.")
        if t.get("error"):
            return f"Amber preview failed: {t['error']}\nClick 'amber' again to retry. Details are in the terminal."
        if t.get("sheet"):
            return "Amber preview image missing. It may have been cleaned up after the PLYs were written."
        return "no amber preview yet"

    def numbers_table(trials, proposed, shown=None, sweep=None):

        if not trials:
            return ""

        cells = "".join(
            f"<th style='padding:0 10px'>{h}</th>"
            for h in ("iso", "objects", "#2 / #1", "kept of above iso", "roughness", "triangles")
        )

        rows = [f"<tr>{cells}</tr>"]

        for t in trials:

            bold = "font-weight:bold;" if t["iso"] == proposed else ""
            if t is shown:
                bold += f"background:{ambcat_style.ACCENT_LIGHT};"

            values = (
                f"{t['iso']}{' *' if t['iso'] == proposed else ''}"
                + (f" · bin {t['binning']}" if sweep is not None and t["binning"] != sweep else ""),
                t["objects"],
                f"{t['second_to_first']:.3f}",
                f"{100 * t['kept_fraction_of_above_iso']:.1f} %",
                f"{t['roughness']:.1f}",
                f"{t['triangles'] / 1e6:.2f} M",
            )

            rows.append("<tr>" + "".join(f"<td align='right' style='padding:0 10px;{bold}'>{v}</td>" for v in values) + "</tr>")

        return "<table>" + "".join(rows) + "</table>"

    # ========================================================
    # DECISIONS
    # ========================================================

    def shown_trial():

        sheets = CURRENT["sheets"]

        if not sheets:
            return None

        t = sheets[CURRENT["index"]][1]

        # the amber preview and placeholders are not a choice
        if t.get("kind") in ("amber", "manual") or t.get("iso") is None:
            return None

        # final sheets are not a choice
        if t in STATUSES.get(CURRENT["scan"], {}).get("final", []):
            return None

        return t

    def decide(state, note, **fields):

        scan = CURRENT["scan"]

        if scan is None:
            return

        STATUSES[scan] = ms.update_status(mm.BASE_PATH, scan, state=state, note=note, **fields)

        print(f"[REVIEW] {scan}: {state} {note}")

        # next scan of the list (the decided one may leave the filtered list)
        row = scan_list.currentRow()
        next_scan = scan_list.item(row + 1).data(Qt.UserRole) if row + 1 < scan_list.count() else None

        fill_list(keep_scan=next_scan or scan)

    def accept():
        sheets = CURRENT["sheets"]
        shown = sheets[CURRENT["index"]][1] if sheets else {}
        if shown.get("kind") == "amber" and shown.get("iso") is not None:
            choose_amber_iso(int(shown["iso"]))
            return
        t = shown_trial()
        if t is None:
            print(f"[REVIEW] {CURRENT['scan']}: no finished preview shown (still being made?): OK needs one")
            return
        # the volume of the preview (tophat previews: the PLY from the tophat)
        extra = {"volume": t["volume"]} if t.get("volume") else {}
        scan = CURRENT["scan"]
        decide("ok", f"{t.get('volume', '')} iso {t['iso']} accepted".strip(), iso=t["iso"], binning=t["binning"],
               keep=t["keep"], **extra)
        write_plys_now(scan)

    def write_plys_now(scan):
        """The PLYs of an accepted scan in the background here (mesh_batch: inclusion at its final binning with the
        hand work, amber as chosen); not on a max-display node (too little memory for bin 1)."""

        if ms.this_host().startswith("max-display"):
            print(f"[REVIEW] {scan}: accepted; this is {ms.this_host()} (too little memory for the bin-1 PLY): "
                  "1 Segment + mesh in the launcher on the GPU node writes its PLYs")
            return

        if scan not in PLY_TODO and not (RUNNER["scan"] == scan and RUNNER["kind"] == "ply"):
            PLY_TODO.append(scan)
            print(f"[REVIEW] {scan}: writing its PLYs in the background (bin-1 inclusion: a few minutes)")
            start_next_trial()

    def check_bin1():
        """Queues bin-1 previews at the iso shown + CHECK_OFFSETS for the next '1 Segment + mesh'."""

        scan = CURRENT["scan"]
        t = shown_trial()

        if t is None or scan is None:
            return

        if busy_of(scan):
            print(f"[REVIEW] {scan}: busy ({ms.busy_text(busy_of(scan))}), try again when it is done (F5)")
            return

        base = int(t["iso"])
        tried = tried_isos(scan, CHECK_BINNING)
        isos = [i for i in (min(254, base + o) for o in CHECK_OFFSETS) if i not in tried]

        if not isos:
            print(f"[REVIEW] {scan}: bin-{CHECK_BINNING} previews of {base} + {CHECK_OFFSETS} are there already")
            return

        decide("rerun", f"bin-{CHECK_BINNING} check of iso {base}: isos {', '.join(map(str, isos))}",
               rerun_isos=isos, rerun_binning=CHECK_BINNING, check_from=base, check_isos=isos)

        print(f"[REVIEW] {scan}: bin-{CHECK_BINNING} check queued (isos {', '.join(map(str, isos))}); "
              "'1 Segment + mesh' in the launcher makes it on Maxwell")

    def sweep_binning(scan):

        status = STATUSES.get(scan, {})
        trials = status.get("trials", [])

        return status.get("binning") or (trials[0]["binning"] if trials else None)

    def tried_isos(scan, binning):
        """Isos with a preview at this binning."""

        return {t["iso"] for t in STATUSES.get(scan, {}).get("trials", []) if t["binning"] == binning}

    def new_isos():
        """(isos to try, already tried ones) of the field at the chosen binning, ValueError if unreadable."""

        isos = ms.parse_isos(try_edit.text())
        tried = tried_isos(CURRENT["scan"], int(bin_box.currentText()))

        return [i for i in isos if i not in tried], [i for i in isos if i in tried]

    def sheet_choice(scan):
        """(on, scale) of the scan's sheet filter as its previews were made."""

        mm.set_scan(scan)
        mode = mm.sheet_mode()

        if mode == "manual":
            return True, int((mm.sheet_settings() or {}).get("scale", mm.SHEET_SCALE))

        return mode == "auto", int(mm.auto_scale() or mm.SHEET_SCALE)

    def show_sheet_choice(scan):

        on, scale = sheet_choice(scan)

        for w in (sheet_box, sheet_scale):
            w.blockSignals(True)
        sheet_box.setChecked(on)
        sheet_scale.setValue(scale)
        for w in (sheet_box, sheet_scale):
            w.blockSignals(False)

        update_sheet_button()

    def update_sheet_button():

        scan = CURRENT["scan"]

        if scan is None:
            sheet_button.setEnabled(False)
            return

        on, scale = sheet_choice(scan)
        changed = sheet_box.isChecked() != on or (on and sheet_scale.value() != scale)

        sheet_scale.setEnabled(sheet_box.isChecked())
        sheet_button.setEnabled(changed and scan not in TRYING)
        sheet_button.setToolTip(
            "Remakes the shown iso's preview " + ("with" if sheet_box.isChecked() else "without")
            + " the sheet filter. The choice applies to the whole scan and its PLY. Other isos keep their "
              "old previews, greyed out." if changed else "Change 'remove flat sheets' or the scale first."
        )

    def ply_line(scan, state):
        """Header line: the PLYs written so far and how; warning if OK would replace a hand-made inclusion."""

        plys = ms.current_plys(mm.BASE_PATH, scan)

        if not plys:
            return ""

        def describe(name, e):
            label = {"incluse": "inclusion", "amber": "amber"}.get(name, name)
            if e.get("volume") == "box":
                how = f"box +{e.get('bigger', 0):.0%}"
            else:
                how = f"iso {e.get('iso')}, bin {e.get('binning')}"
            source = e.get("source") or "mesh GUI"
            return f"{label} v{e['version']} ({how}, {source}, {str(e.get('written_at', ''))[5:16].replace('T', ' ')})"

        line = "<br><span style='color:#555'>PLYs: " + " · ".join(describe(n, e) for n, e in sorted(plys.items())) + "</span>"

        incluse = plys.get("incluse", {})
        # only an inclusion PLY that exists (not for a scan with an amber PLY only)
        by_hand = bool(incluse) and (incluse.get("source") or "mesh GUI") == "mesh GUI"

        if by_hand and state not in ("done", "skip"):
            line += ("<br><span style='color:#d07000'>The inclusion PLY was made by hand. OK here would overwrite "
                     "it with the iso shown. To keep it, use 'Write amber PLY now' or Mark finished in the launcher."
                     "</span>")

        return line

    def choose_amber_iso(iso):
        """The scan's amber iso (amber from the scan; a chosen box stays, the iso is kept for later)."""

        scan = CURRENT["scan"]

        if scan is None:
            return

        mm.set_scan(scan)
        choice = mm.amber_choice()
        mm.set_amber_choice(choice["mode"], choice.get("bigger"), by="review", iso=iso)
        print(f"[REVIEW] {scan}: amber iso {iso}" + (" (the box is still chosen for the PLY)"
                                                      if choice["mode"] == "box" else ""))

        index = CURRENT["index"]
        show_scan(scan)
        show_sheet(index)

    def next_amber():
        """A: the scan's chosen amber preview, then the next one."""

        sheets = CURRENT["sheets"]
        ambers = [i for i, (_, t) in enumerate(sheets) if t.get("kind") == "amber"]

        if not ambers:
            return

        if CURRENT["index"] in ambers:
            show_sheet(ambers[(ambers.index(CURRENT["index"]) + 1) % len(ambers)])
            return

        chosen = [i for i in ambers if sheets[i][0].endswith("*")]
        show_sheet((chosen or ambers)[0])

    def write_amber_now():

        scan = CURRENT["scan"]

        if scan is None:
            return

        if busy_of(scan):
            print(f"[REVIEW] {scan}: busy ({ms.busy_text(busy_of(scan))}), try again when it is done (F5)")
            return

        mm.set_scan(scan)

        if mm.amber_choice()["mode"] == "box" and not (mm.MESH_DIR / f"{scan}_incluse.ply").exists():
            amber_hint.setText("<span style='color:#C0392B'>the box needs the inclusion PLY first</span>")
            return

        if scan not in AMBER_PLY_TODO and not (RUNNER["scan"] == scan and RUNNER["kind"] == "amber_ply"):
            AMBER_PLY_TODO.append(scan)
            start_next_trial()

    def show_amber_choice(scan):

        mm.set_scan(scan)
        choice = mm.amber_choice()

        for w in (amber_mode, amber_bigger, amber_iso):
            w.blockSignals(True)
        amber_iso.setValue(mm.amber_iso())
        amber_mode.setCurrentIndex({"box": 1, "none": 2}.get(choice["mode"], 0))
        amber_bigger.setValue(round(100 * choice.get("bigger", mm.AMBER_BOX_BIGGER)))
        for w in (amber_mode, amber_bigger, amber_iso):
            w.blockSignals(False)

        update_amber_hint()

    def update_amber_hint():

        box = amber_mode.currentIndex() == 1
        none = amber_mode.currentIndex() == 2
        amber_bigger.setEnabled(box)
        amber_iso.setEnabled(not box and not none and CURRENT["scan"] is not None)
        amber_write.setEnabled(not none)

        if none:
            amber_hint.setText("not in amber: only the inclusion PLY is made")
            return

        status = STATUSES.get(CURRENT["scan"], {})

        choice = mm.amber_choice() if CURRENT["scan"] else {}
        shape = (status.get("amber_preview") or {}).get("shape")

        # an amber PLY that does not match the choice (other kind, other box size)
        written = ms.current_plys(mm.BASE_PATH, CURRENT["scan"]).get("amber") if CURRENT["scan"] else None
        written_box = bool(written) and written.get("volume") == "box"
        mismatch = bool(written) and (written_box != box or (box and round(100 * written.get("bigger", 0))
                                                                  != amber_bigger.value())
                                      or (not box and written.get("iso") is not None
                                          and int(written["iso"]) != amber_iso.value()))

        amber_hint.setText(
            ("box around the inclusion PLY" if box else "✓ marks the scan's amber. Clicking a preview only shows "
                                                       "it. 'Use amber …' or O chooses it.")
            + (" (preselected because the amber looks like the reconstructed cylinder)"
               if box and str(choice.get("by", "")).startswith("automatic") else "")
            + (f" &nbsp; shape: round {shape['round']:.2f}, straight {shape['straight']:.2f}" if shape else "")
            + (" &nbsp; <span style='color:#C0392B'>the amber PLY written is "
               + (f"a box +{written.get('bigger', 0):.0%}" if written_box else f"from the scan, iso {written.get('iso')}")
               + ": 'Write amber PLY now' replaces it</span>" if mismatch else "")
        )

    def save_amber_choice():

        scan = CURRENT["scan"]

        if scan is None:
            return

        mm.set_scan(scan)

        if amber_mode.currentIndex() == 2:
            mm.set_amber_choice("none", by="review")
            print(f"[REVIEW] {scan}: not in amber, only the inclusion PLY")
        elif amber_mode.currentIndex() == 1:
            mm.set_amber_choice("box", amber_bigger.value() / 100, by="review")
            print(f"[REVIEW] {scan}: amber PLY = box, each side {amber_bigger.value()} % longer than the inclusion")
        else:
            mm.set_amber_choice("scan", iso=amber_iso.value(), by="review")
            print(f"[REVIEW] {scan}: amber PLY from the scan, iso {amber_iso.value()}")

        update_amber_hint()

    def redo_with_hand_work(scan, status):
        """A preview with the current paint / bubbles / cylinder cut (rerun of one iso in the background)."""

        volume = status.get("volume") or mm.inclusion_volume()
        iso = mm.last_gui_settings(volume).get("iso") or status.get("iso")
        binning = status.get("binning") or sweep_binning(scan)

        if iso is None or binning is None:
            return

        iso = int(round(float(iso)))
        TRYING[scan] = ([iso], binning)

        print(f"[REVIEW] {scan}: hand work newer than the previews: making iso {iso} (bin {binning}) with it", flush=True)

        # not decide(): the scan stays shown (decide moves on to the next one)
        STATUSES[scan] = ms.update_status(mm.BASE_PATH, scan, state="rerun",
                                          note=f"iso {iso} again with the hand work (paint / bubbles / cylinder)",
                                          rerun_isos=[iso], rerun_binning=binning)

        start_next_trial()

    def redo_with_sheets():

        scan = CURRENT["scan"]

        if scan is None or scan in TRYING or not sheet_button.isEnabled():
            return

        if busy_of(scan):
            print(f"[REVIEW] {scan}: busy ({ms.busy_text(busy_of(scan))}), try again when it is done (F5)")
            return

        # only the iso shown (redoing every preview takes too long)
        t = shown_trial()

        if t is None:
            print(f"[REVIEW] {scan}: no preview shown to redo")
            return

        isos, binning = [t["iso"]], t["binning"]

        scale = sheet_scale.value() if sheet_box.isChecked() else None

        mm.set_scan(scan)
        mm.choose_sheets(scale)

        TRYING[scan] = (isos, binning)

        decide("rerun", (f"iso {t['iso']} again with the sheet filter, scale {scale}") if scale
               else f"iso {t['iso']} again without the sheet filter",
               rerun_isos=isos, rerun_binning=binning)

        update_sheet_button()
        start_next_trial()

    def update_try_hint():

        if not try_edit.text().strip():
            try_hint.setText("one iso, a range or a list")
            return

        try:
            todo, tried = new_isos()
        except ValueError as e:
            try_hint.setText(f"<span style='color:#C0392B'>{e}</span>")
            return

        try_hint.setText(
            (f"tries {', '.join(map(str, todo))} at bin {bin_box.currentText()}" if todo else "nothing new")
            + (f" &nbsp;(already there: {', '.join(map(str, tried))})" if tried else "")
        )

    def rerun():

        scan = CURRENT["scan"]

        if scan is None:
            return

        if not try_edit.text().strip():
            try_edit.setFocus()
            return

        if busy_of(scan):
            try_hint.setText(f"<span style='color:#d07000'>busy: {ms.busy_text(busy_of(scan))}. "
                             "Try again when it is done (F5).</span>")
            return

        try:
            todo, tried = new_isos()
        except ValueError:
            update_try_hint()
            return

        binning = int(bin_box.currentText())

        if not todo:
            # all there: show the first of them
            for i, (_, t) in enumerate(CURRENT["sheets"]):
                if t.get("kind") != "amber" and t.get("iso") in tried and t.get("binning") == binning:
                    show_sheet(i)
                    break
            return

        if scan in TRYING:
            return

        TRYING[scan] = (todo, binning)
        try_edit.clear()

        decide("rerun", f"try iso{'s' if len(todo) > 1 else ''} {', '.join(map(str, todo))} at bin {binning}",
               rerun_isos=todo, rerun_binning=binning)

        start_next_trial()

    def start_next_trial():
        """One mesh_batch.py at a time; the scans asked for wait in TRYING."""

        if RUNNER["proc"] is not None:
            update_run_label()
            return

        waiting = [s for s in TRYING if s != RUNNER["scan"]]
        kind = "trials"

        if not waiting:
            waiting, kind = list(PLY_TODO), "ply"

        if not waiting:
            waiting, kind = list(AMBER_PLY_TODO), "amber_ply"

        if not waiting:
            waiting, kind = list(AMBER_TODO), "amber"

        if not waiting:
            RUNNER.update(scan=None, kind=None)
            update_run_label()
            return

        scan = waiting[0]

        # another server may have started on it since it was queued
        STATUSES[scan] = ms.read_status(mm.BASE_PATH, scan)
        busy = busy_of(scan)

        if busy:
            print(f"[REVIEW] {scan}: busy ({ms.busy_text(busy)}), its {kind} left out here")
            if kind == "amber":
                AMBER_TODO.remove(scan)
            elif kind == "amber_ply":
                AMBER_PLY_TODO.remove(scan)
            elif kind == "ply":
                PLY_TODO.remove(scan)
            else:
                TRYING.pop(scan, None)
            start_next_trial()
            return

        proc = QProcess(window)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.setWorkingDirectory(str(SCRIPT_DIR))

        def output():
            text = bytes(proc.readAllStandardOutput()).decode(errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()

        proc.readyReadStandardOutput.connect(output)
        proc.finished.connect(lambda code, _: trial_finished(scan, code))

        RUNNER.update(proc=proc, scan=scan, started=time.time(), kind=kind)

        proc.start(sys.executable, ["-u", str(SCRIPT_DIR / "mesh_batch.py"), f"scans={scan}",
                                    f"beamtime={mm.BASE_PATH}"]
                   + {"amber": ["amber_preview=1"], "amber_ply": ["amber_ply=1"]}.get(kind, []))

        if kind == "amber":
            AMBER_TODO.remove(scan)
            print(f"[REVIEW] {scan}: making the amber preview in the background")
        elif kind == "amber_ply":
            AMBER_PLY_TODO.remove(scan)
            print(f"[REVIEW] {scan}: writing the amber PLY alone in the background")
        elif kind == "ply":
            PLY_TODO.remove(scan)
            print(f"[REVIEW] {scan}: writing the PLYs (mesh_batch) in the background")
        else:
            isos, binning = TRYING[scan]
            print(f"[REVIEW] {scan}: trying isos {', '.join(map(str, isos))} at bin {binning} in the background")

        update_run_label()

    def trial_finished(scan, code):

        if RUNNER["closing"]:
            return

        if RUNNER["kind"] == "trials":
            TRYING.pop(scan, None)
        kind = RUNNER["kind"]
        RUNNER.update(proc=None, scan=None, kind=None)

        STATUSES[scan] = ms.read_status(mm.BASE_PATH, scan)

        print(f"[REVIEW] {scan}: {dict(amber='amber preview', amber_ply='amber PLY', ply='PLYs').get(kind, 'trials')} "
              "finished "
              f"(exit code {code}), "
              f"state {STATUSES[scan].get('state')}")

        # back in the list ("to review" again), the shown scan keeps its place
        fill_list(keep_scan=CURRENT["scan"])

        start_next_trial()

    def update_run_label():

        scan = RUNNER["scan"]

        if scan is None:
            run_label.setText("no trials running")
            return

        waiting = [s for s in TRYING if s != scan] + [f"{s} (PLYs)" for s in PLY_TODO] \
            + [f"{s} (amber PLY)" for s in AMBER_PLY_TODO] \
            + [f"{s} (amber)" for s in AMBER_TODO]

        isos, binning = TRYING.get(scan, ([], None))

        run_label.setText(
            (f"running: {scan} (amber preview)" if RUNNER["kind"] == "amber"
             else f"running: {scan} (amber PLY)" if RUNNER["kind"] == "amber_ply"
             else f"running: {scan} (writing PLYs)" if RUNNER["kind"] == "ply"
             else f"running: {scan} ({', '.join(map(str, isos))} at bin {binning})")
            + (f"<br>waiting: {', '.join(waiting)}" if waiting else "")
        )

    def update_gui_button():
        # hand work there: the button continues it
        gui_button.setText(("Continue editing in the mesh GUI  [G]" if CURRENT.get("hand") else
                            "Choose iso in the mesh GUI  [G]") + (f"  ({len(MESH_GUIS)} open)" if MESH_GUIS else ""))
        GUI_TIP.setdefault("tip", gui_button.toolTip())
        gui_button.setToolTip(GUI_TIP["tip"] + ("\nopen now: " + ", ".join(MESH_GUIS) if MESH_GUIS else ""))

    def open_mesh_gui():

        scan = CURRENT["scan"]

        if scan is None:
            return

        if scan in MESH_GUIS:
            print(f"[REVIEW] the mesh GUI of {scan} is open already (one per scan: both would save its paint)")
            return

        # the tag is written first (the GUI writes the same tag when it starts)
        try:
            STATUSES[scan] = ms.mark_editing(mm.BASE_PATH, scan)
            show_editing(scan)
        except OSError as e:
            print(f"[REVIEW] editing tag not written: {e}")

        print(f"[REVIEW] {scan}: opening the mesh GUI (takes a moment)")
        # the iso shown here is the start unless the GUI was used for this scan before
        t = shown_trial()
        shown = [f"iso={t['iso']}", f"binning={t['binning']}", f"keep={t['keep']}"] if t else []
        # a tophat preview opens the tophat
        if t and t.get("kind") == "tophat" and t.get("volume"):
            shown.append(f"volume={t['volume']}")

        # detached (otherwise closing the review kills the mesh GUIs it had opened, and their 'closed'
        # callback then hits the deleted window: abort, exit code 6). The GUI still writes into this terminal / the
        # launcher's log; a timer notices when it is closed.
        ok, pid = QProcess.startDetached(
            sys.executable, ["-u", str(SCRIPT_DIR / "make_meshes.py"), scan, "--review"] + shown, str(SCRIPT_DIR))

        if not ok:
            print(f"[REVIEW] {scan}: the mesh GUI could not be started")
            return

        MESH_GUIS[scan] = int(pid)
        update_gui_button()

        if not GUI_WATCH:
            timer = QTimer(window)
            timer.timeout.connect(watch_mesh_guis)
            timer.start(2000)
            GUI_WATCH.append(timer)

    GUI_WATCH = []

    def watch_mesh_guis():
        """The detached mesh GUIs that were closed: out of MESH_GUIS, scan re-read."""

        for scan, pid in list(MESH_GUIS.items()):
            try:
                os.kill(pid, 0)
                continue
            except ProcessLookupError:
                pass
            except PermissionError:
                continue
            MESH_GUIS.pop(scan, None)
            update_gui_button()
            print(f"[REVIEW] {scan}: mesh GUI closed, state "
                  f"{ms.display(ms.read_status(mm.BASE_PATH, scan).get('state') or '')}")
            auto_refresh()

    def show_editing(scan):

        editing = STATUSES.get(scan, {}).get("editing") if scan is not None else None
        editing_box.setVisible(bool(editing))

        if not editing:
            return

        own = not ms.editing_elsewhere(STATUSES[scan])
        editing_label.setText(
            f"<span style='color:#d07000'><b>being edited</b> in the mesh GUI by {ms.editing_text(editing)}"
            + (" (you)" if own else ". You can still open it.") + "</span>")

    def release_editing():

        scan = CURRENT["scan"]

        if scan is None:
            return

        STATUSES[scan] = ms.release_editing(mm.BASE_PATH, scan)
        print(f"[REVIEW] {scan}: 'being edited' tag released")
        fill_list(keep_scan=scan)

    def skip():
        decide("skip", "skipped in the review")

    def put_on_hold():

        scan = CURRENT["scan"]

        if scan is None or scan in TRYING:
            return

        reason, ok = QInputDialog.getText(window, "Flag scan",
                                          f"Reason for flagging {scan} "
                                          "(shown in the launcher):",
                                          text="")
        if not ok:
            return

        ms.set_on_hold(mm.BASE_PATH, [scan], reason.strip() or "flagged")
        print(f"[REVIEW] {scan}: flagged ({reason.strip()}); unflag it in the launcher")

        # out of the review, on to the next scan of the list
        row = scan_list.currentRow()
        next_scan = scan_list.item(row + 1).data(Qt.UserRole) if row + 1 < scan_list.count() else None
        STATUSES.pop(scan, None)
        fill_list(keep_scan=next_scan)

    def reload():
        scan = CURRENT["scan"]
        load_statuses()
        fill_list(keep_scan=scan)

    def auto_refresh():
        """Every REFRESH_SECONDS: re-reads the status files, so scans finished elsewhere (PLYs
        written in a mesh GUI or by 1 Segment + mesh) leave the list. The list is only rebuilt when it changed; if the scan
        shown left it, the next one is shown."""

        if QApplication.activeModalWidget() is not None:
            return

        before = listed_scans()

        for scan in list(STATUSES):
            try:
                STATUSES[scan] = ms.read_status(mm.BASE_PATH, scan)
            except (OSError, ValueError):
                pass
        for scan in ms.left_out(mm.BASE_PATH):
            STATUSES.pop(scan, None)

        after = listed_scans()

        if after == before:
            return

        current = CURRENT["scan"]
        still = {row[0] for row in after}

        if current not in still:
            names = [row[0] for row in before]
            later = names[names.index(current) + 1:] if current in names else []
            earlier = names[:names.index(current)][::-1] if current in names else []
            current = next((n for n in later + earlier if n in still), None)
            print(f"[REVIEW] {CURRENT['scan']} left the list ({ms.display(shown_of(CURRENT['scan']))})")

        fill_list(keep_scan=current)

    refresh_timer = QTimer(window)
    refresh_timer.timeout.connect(auto_refresh)
    refresh_timer.start(REFRESH_SECONDS * 1000)

    ok_button.clicked.connect(accept)
    check_button.clicked.connect(check_bin1)
    try_button.clicked.connect(rerun)
    sheet_button.clicked.connect(redo_with_sheets)
    sheet_box.toggled.connect(lambda _: update_sheet_button())
    sheet_scale.valueChanged.connect(lambda _: update_sheet_button())
    amber_mode.currentTextChanged.connect(lambda _: save_amber_choice())
    amber_write.clicked.connect(lambda: write_amber_now())
    amber_bigger.valueChanged.connect(lambda _: save_amber_choice())
    amber_iso.editingFinished.connect(lambda: amber_iso.value() != mm.amber_iso() and choose_amber_iso(amber_iso.value()))
    try_edit.textChanged.connect(lambda _: update_try_hint())
    bin_box.currentTextChanged.connect(lambda _: update_try_hint())
    skip_button.clicked.connect(skip)
    hold_button.clicked.connect(put_on_hold)
    gui_button.clicked.connect(open_mesh_gui)
    amber_use.clicked.connect(accept)
    release_button.clicked.connect(release_editing)
    reload_button.clicked.connect(reload)

    filter_box.currentTextChanged.connect(lambda _: fill_list(keep_scan=CURRENT["scan"]))

    scan_list.currentItemChanged.connect(
        lambda item, _: show_scan(item.data(Qt.UserRole) if item is not None else None)
    )

    shortcuts = {
        "Left": lambda: show_sheet(CURRENT["index"] - 1),
        "Right": lambda: show_sheet(CURRENT["index"] + 1),
        "Up": lambda: scan_list.setCurrentRow(max(0, scan_list.currentRow() - 1)),
        "Down": lambda: scan_list.setCurrentRow(min(scan_list.count() - 1, scan_list.currentRow() + 1)),
        "O": accept,
        "B": check_bin1,
        "R": rerun,
        "W": redo_with_sheets,
        "S": skip,
        "A": next_amber,
        "H": put_on_hold,
        "G": open_mesh_gui,
        "F5": reload,
    }

    # Return in the iso field = try them
    try_edit.returnPressed.connect(rerun)

    for key, action in shortcuts.items():
        sc = QShortcut(QKeySequence(key), window)
        sc.setContext(Qt.WindowShortcut)
        sc.activated.connect(action)

    # arrows are handled by the shortcuts, not by the list or the buttons
    for w in (scan_list, filter_box, bin_box, try_edit, ok_button, check_button, try_button, skip_button, hold_button,
              reload_button,
              gui_button, sheet_box, sheet_scale, sheet_button, amber_mode, amber_bigger, amber_write,
              release_button):
        w.setFocusPolicy(Qt.ClickFocus if w is try_edit else Qt.NoFocus)

    def close_event(event):
        # PLYs being written (OK): ask, closing stops them
        writing = ([RUNNER["scan"]] if RUNNER["kind"] == "ply" else []) + PLY_TODO
        if writing:
            from qtpy.QtWidgets import QMessageBox
            answer = QMessageBox.question(
                window, "inclusio – PLYs being written",
                f"The PLYs of {', '.join(writing)} are still being written. Closing stops this. The scans "
                "stay 'to write PLYs', and 1 Segment + mesh in the launcher writes them later.\n\nClose anyway?")
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        if MESH_GUIS:
            print(f"[REVIEW] closing; the mesh GUIs of {', '.join(MESH_GUIS)} stay open")
        for timer in GUI_WATCH:
            timer.stop()
        # unfinished trials stay "to mesh" (trial): 1 Segment + mesh in the launcher does them
        RUNNER["closing"] = True
        if RUNNER["proc"] is not None:
            print(f"[REVIEW] stopping the trials of {RUNNER['scan']}; it and the waiting scans stay "
                  "'to mesh', 1 Segment + mesh in the launcher does them")
            RUNNER["proc"].kill()
            RUNNER["proc"].waitForFinished(3000)
        event.accept()

    window.closeEvent = close_event

    load_statuses()
    fill_list()

    print(f"[REVIEW] {len(STATUSES)} scans in {mm.BASE_PATH}")

    ambcat_style.place_window(app, window, "mesh review", 0.75, 0.8)

    window.show()

    return app, window


if __name__ == "__main__":
    app, window = main()
    app.exec_()
