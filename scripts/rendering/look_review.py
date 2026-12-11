"""
Look gallery (inclusio, between steps 3 and 4): per scan the inclusion's look previews (look_preview.py) at a few
subsurface values, one row per value (dark and dull .. pale and waxy), the proposed one marked with *. The choice
goes into the scan's segmentation/look/look.json; 4 Render then renders with it (renders made with another
value are redone).

    python look_review.py              beamtime of the launcher (make_meshes.BASE_PATH)
    python look_review.py beamtime=... other beamtime folder

Keys and mouse:
    Up / Down        previous / next scan in the list
    1 .. 9           choose the value of that row
    O                OK: choose the proposed value
    click a preview  that view big; Left / Right: the same camera at the other values; click again or Esc: back
    "Add values" field (bottom): values or ranges ("0.0035", "0.003-0.005" = every 0.0005, "0.003-0.005:0.00025",
                     "0.0005, 0.004")
      Render previews (or Return)  renders previews of them for this scan in the background (look_preview.py
                     add=1, same cameras and size); they appear as extra rows
      Choose without preview       chooses the one value typed there directly
    F5               reload
After a choice the next scan still waiting is shown.
"""

from pathlib import Path

import sys
import socket

import make_meshes as mm
import mesh_status as ms
import splat_batch as sb
import look_rule
import ambcat_style

# ============================================================
# CONFIG
# ============================================================

FILTERS = ("to choose", "chosen", "all")

# pixels of one preview in the gallery (cropped to the inclusion, look.json "crop"): 5 values fit on the screen
THUMB = 165

# behind the (transparent) look previews; mid grey so the brightness of the inclusion can be judged
PREVIEW_BACKGROUND = "#8c8c8c"

# free space around the crop box (share of its size)
CROP_MARGIN = 0.06

SCRIPT_DIR = Path(__file__).resolve().parent

# more values: default step of a range, at most this many new values per run
RANGE_STEP = 0.0005
MAX_NEW_VALUES = 12

# ============================================================
# VALUES
# ============================================================

def parse_values(text):
    """'0.0035', '0.003-0.005' (every RANGE_STEP, end included), '0.003-0.005:0.00025', comma separated."""

    values = []

    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        span, _, step = part.partition(":")
        lo, sep, hi = span.partition("-")
        lo = float(lo)
        if not sep:
            values.append(lo)
            continue
        hi, step = float(hi), float(step) if step else RANGE_STEP
        if step <= 0 or hi < lo:
            raise ValueError(part)
        n = int(round((hi - lo) / step))
        values += [lo + i * step for i in range(n + 1)]
        if abs(values[-1] - hi) > step * 1e-6:
            values.append(hi)

    values = sorted({round(v, 8) for v in values})

    if not values or any(not 0 < v < 1 for v in values):
        raise ValueError(text)

    return values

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

    from qtpy.QtCore import Qt, QProcess
    from qtpy.QtGui import QPixmap, QKeySequence
    from qtpy.QtWidgets import (
        QApplication, QWidget, QHBoxLayout, QVBoxLayout, QGridLayout, QListWidget, QListWidgetItem, QComboBox,
        QLabel, QPushButton, QLineEdit, QScrollArea, QSplitter, QMessageBox,
    )

    try:
        from qtpy.QtWidgets import QShortcut
    except ImportError:
        # Qt 6
        from qtpy.QtGui import QShortcut

    app = QApplication.instance() or QApplication(sys.argv)

    window = QWidget()
    window.setWindowTitle(f"inclusio – Choose look – {mm.BASE_PATH.name} – {ambcat_style.this_host()}")

    ambcat_style.apply_style(app, window)

    splitter = QSplitter()
    splitter.setHandleWidth(10)
    outer = QHBoxLayout(ambcat_style.scroll_body(window))
    outer.setContentsMargins(14, 14, 14, 14)
    outer.addWidget(splitter)

    # left: logo, filter, scan list
    left = QWidget()
    left_layout = QVBoxLayout(left)
    left_layout.setContentsMargins(0, 0, 6, 0)
    left_layout.setSpacing(8)

    brand = QHBoxLayout()
    brand.setSpacing(12)
    brand.addWidget(ambcat_style.brand_block(48))
    title = QLabel(ambcat_style.NAME_HTML + " · Look")
    title.setObjectName("title")
    brand.addWidget(title)
    brand.addStretch(1)
    left_layout.addLayout(brand)

    filter_box = QComboBox()
    filter_box.addItems(list(FILTERS))
    left_layout.addWidget(filter_box)

    counts_label = QLabel()
    counts_label.setObjectName("subtitle")
    left_layout.addWidget(counts_label)

    scan_list = QListWidget()
    left_layout.addWidget(scan_list)

    reload_button = QPushButton("Reload (F5)")
    left_layout.addWidget(reload_button)

    splitter.addWidget(left)

    # right: header, explanation, rows of previews, other value
    right = QWidget()
    right_layout = QVBoxLayout(right)
    right_layout.setContentsMargins(6, 0, 0, 0)
    right_layout.setSpacing(8)

    scan_label = QLabel()
    scan_label.setObjectName("title")
    right_layout.addWidget(scan_label)

    info_label = QLabel()
    info_label.setObjectName("subtitle")
    info_label.setWordWrap(True)
    right_layout.addWidget(info_label)

    hint = QLabel(
        "Subsurface value: how deep light gets into the inclusion, relative to its local thickness. "
        "Too small looks dark and dull, too big looks pale and waxy. In between gives vibrant colours with "
        "variation on the surface. Click a value or press its number to choose it. O chooses the proposed one (*). "
        "Click a preview to see it big.")
    hint.setObjectName("hint")
    hint.setWordWrap(True)
    right_layout.addWidget(hint)

    zoom_label = QLabel()
    zoom_label.setObjectName("section")
    zoom_label.hide()
    right_layout.addWidget(zoom_label)

    grid_host = QWidget()
    grid = QGridLayout(grid_host)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(8)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(grid_host)
    right_layout.addWidget(scroll, 1)

    other = QHBoxLayout()
    other.addWidget(QLabel("Add values:"))
    other_edit = QLineEdit()
    other_edit.setPlaceholderText("e.g. 0.0035, 0.003-0.005, 0.02")
    other_edit.setMaximumWidth(300)
    other_edit.setToolTip("Values or ranges in reference-scene units, comma separated. A range like 0.003-0.005 "
                          "steps by 0.0005. Give another step with 0.003-0.005:0.00025.")
    other.addWidget(other_edit)
    preview_button = QPushButton("Render previews")
    ambcat_style.set_role(preview_button, "primary")
    preview_button.setToolTip("Renders previews of the typed values for this scan in the background. "
                              "They appear as extra rows after a few minutes. Return in the field does the same.")
    other.addWidget(preview_button)
    other_button = QPushButton("Choose without preview")
    other_button.setToolTip("Chooses the single typed value for this scan right away, without a preview.")
    other.addWidget(other_button)
    run_label = QLabel()
    run_label.setObjectName("hint")
    other.addWidget(run_label, 1)
    right_layout.addLayout(other)

    splitter.addWidget(right)
    splitter.setSizes([330, 1070])

    # ========================================================
    # DATA
    # ========================================================

    LOOKS = {}
    CURRENT = {"scan": None, "values": []}
    # the preview shown big (row = value, col = camera), None: the gallery
    ZOOM = {"row": None, "col": None}
    RUNNER = {"proc": None, "scan": None, "values": None}

    def load_looks():

        LOOKS.clear()
        hidden = ms.read_hidden(mm.BASE_PATH)

        for path in sorted((mm.BASE_PATH / "processed").glob(f"*/segmentation/{sb.LOOK_DIR_NAME}/look.json")):
            scan = path.parents[2].name
            if scan in hidden:
                continue
            # only scans whose meshing is finished and whose previews show the current PLY with the current shader
            # (a reset scan, back in meshing, would otherwise leave its old previews in the list)
            if ms.read_status(mm.BASE_PATH, scan).get("state") != "done" or not sb.look_previews_current(mm.BASE_PATH, scan):
                continue
            look = sb.read_look(mm.BASE_PATH, scan)
            if look.get("luma"):
                # proposal of the current rule (look_rule.py may be newer than the previews)
                look["proposed"] = look_rule.propose(look)
                LOOKS[scan] = look

    def state_text(look):
        return f"chosen {look['chosen']:g}" if look.get("chosen") is not None else "to choose"

    def fill_list(select=None):

        shown = filter_box.currentText()
        scan_list.blockSignals(True)
        scan_list.clear()

        for scan, look in LOOKS.items():
            chosen = look.get("chosen") is not None
            if shown == "to choose" and chosen or shown == "chosen" and not chosen:
                continue
            item = QListWidgetItem(f"{scan}\n    {state_text(look)}")
            item.setData(Qt.UserRole, scan)
            scan_list.addItem(item)

        scan_list.blockSignals(False)

        waiting = sum(1 for l in LOOKS.values() if l.get("chosen") is None)
        counts_label.setText(f"{waiting} to choose, {len(LOOKS) - waiting} chosen")

        scans = [scan_list.item(i).data(Qt.UserRole) for i in range(scan_list.count())]
        if scans:
            scan_list.setCurrentRow(scans.index(select) if select in scans else 0)
        else:
            show(None)

    def clear_grid():
        while grid.count():
            w = grid.takeAt(0).widget()
            if w is not None:
                # gone at once (deleteLater alone leaves the old previews drawn until the next event loop pass)
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def preview_pixmap(look, folder, value, col):
        """Preview of this value and camera, cropped to the inclusion (same part for every value)."""

        pixmap = QPixmap(str(folder / look["images"][value][col]))
        crops = look.get("crop") or []
        box = crops[col] if col < len(crops) else None
        if not pixmap.isNull() and box:
            x0, y0, x1, y1 = box
            side = max(x1 - x0, y1 - y0) * (1 + 2 * CROP_MARGIN)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            pixmap = pixmap.copy(int(cx - side / 2), int(cy - side / 2), int(side), int(side))
        return pixmap

    def zoom(row, col):
        """That preview big (or back to the gallery when it is shown already)."""

        if ZOOM["row"] == row and ZOOM["col"] == col:
            row = col = None
        ZOOM.update(row=row, col=col)
        show(CURRENT["scan"], keep_zoom=True)

    def zoom_step(step):
        if ZOOM["row"] is not None:
            ZOOM["row"] = max(0, min(len(CURRENT["values"]) - 1, ZOOM["row"] + step))
            show(CURRENT["scan"], keep_zoom=True)

    def unzoom():
        if ZOOM["row"] is not None:
            ZOOM.update(row=None, col=None)
            show(CURRENT["scan"], keep_zoom=True)

    def show(scan, keep_zoom=False):

        clear_grid()
        if not keep_zoom or scan != CURRENT["scan"]:
            ZOOM.update(row=None, col=None)
        CURRENT["scan"] = scan
        zoom_label.hide()

        if scan is None:
            scan_label.setText("no scans with look previews" if not LOOKS else "nothing in this filter")
            info_label.setText("Run 3 Render look previews in the launcher first.")
            CURRENT["values"] = []
            return

        look = LOOKS[scan]
        folder = sb.look_dir(mm.BASE_PATH, scan)
        values = look["values"]
        CURRENT["values"] = values

        scan_label.setText(scan)
        t = look.get("thickness", {})
        p = t.get("percentiles", {})
        info_label.setText(
            f"{state_text(look)} · proposed {look['proposed']:g} ({look_rule.RULE}) · thickness median "
            f"{float(p.get('50', 0)) * 1000:.0f} voxels, {float(t.get('share_full', 0)) * 100:.0f} % full "
            f"scattering · previews {look.get('size')} px, {look.get('made_at', '')}")

        zoomed = ZOOM["row"] is not None and ZOOM["row"] < len(values)

        if zoomed:
            # value buttons in a column on the left, the one preview big next to them
            column = QWidget()
            column_layout = QVBoxLayout(column)
            column_layout.setContentsMargins(0, 0, 0, 0)
            column_layout.setSpacing(8)
            grid.addWidget(column, 0, 0, Qt.AlignTop)

        for row, value in enumerate(values):

            v = float(value)
            mark = " *" if look["proposed"] is not None and abs(v - look["proposed"]) < 1e-12 else ""
            button = QPushButton(f"{row + 1}   {value}{mark}")
            button.setMinimumWidth(150)
            button.setToolTip(f"Choose {value} for {scan}"
                              + (" (proposed)" if mark else "") + f". Brightness: "
                              + ", ".join(f"{l:.2f}" for l in look["luma"].get(value, []) if l is not None))
            if look.get("chosen") is not None and abs(v - float(look["chosen"])) < 1e-12:
                ambcat_style.set_role(button, "primary")
            button.clicked.connect(lambda _=False, v=v: choose(v))
            button.setFocusPolicy(Qt.NoFocus)

            if zoomed:
                if row == ZOOM["row"]:
                    button.setText(button.text() + "   ◀")
                column_layout.addWidget(button)
                continue

            grid.addWidget(button, row, 0, Qt.AlignVCenter)

            for col in range(len(look["images"].get(value, []))):
                label = QLabel()
                pixmap = preview_pixmap(look, folder, value, col)
                if not pixmap.isNull():
                    label.setPixmap(pixmap.scaled(THUMB, THUMB, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                label.setStyleSheet(f"background: {PREVIEW_BACKGROUND}; border-radius: 6px;")
                label.setCursor(Qt.PointingHandCursor)
                label.setToolTip(f"{value}, camera {col + 1}: click to see it big")
                label.mousePressEvent = lambda _e, r=row, c=col: zoom(r, c)
                grid.addWidget(label, row, col + 1)

        if zoomed:
            value, col = values[ZOOM["row"]], ZOOM["col"]
            big = QLabel()
            area = scroll.viewport().size()
            side = max(200, min(area.width() - 200, area.height() - 16))
            pixmap = preview_pixmap(look, folder, value, col)
            if not pixmap.isNull():
                big.setPixmap(pixmap.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            big.setStyleSheet(f"background: {PREVIEW_BACKGROUND}; border-radius: 6px;")
            big.setCursor(Qt.PointingHandCursor)
            big.mousePressEvent = lambda _e: unzoom()
            grid.addWidget(big, 0, 1, Qt.AlignTop | Qt.AlignLeft)
            zoom_label.setText(f"VALUE {value} · CAMERA {col + 1} OF {len(look['images'][value])}   —   "
                               "Left/Right: other values · click or Esc: back to all previews")
            zoom_label.show()

    def choose(value, how="look review"):

        scan = CURRENT["scan"]

        if scan is None:
            return

        sb.choose_look(mm.BASE_PATH, scan, value, how)
        print(f"[LOOK] {scan}: subsurface value {value:g} chosen ({how}); next: 4 Render", flush=True)

        LOOKS[scan] = {**sb.read_look(mm.BASE_PATH, scan), "proposed": LOOKS[scan]["proposed"]}

        # next scan still waiting
        waiting = [s for s, l in LOOKS.items() if l.get("chosen") is None]
        after = [s for s in waiting if s > scan] or waiting
        fill_list(select=after[0] if after else scan)

    def choose_row(row):
        if row < len(CURRENT["values"]):
            choose(float(CURRENT["values"][row]))

    def choose_proposed():
        if CURRENT["scan"] is not None and LOOKS[CURRENT["scan"]]["proposed"] is not None:
            choose(LOOKS[CURRENT["scan"]]["proposed"], "look review: proposed")

    def choose_other():
        try:
            values = parse_values(other_edit.text())
        except ValueError:
            values = []
        if len(values) != 1:
            run_label.setText("Choose without preview needs exactly one value between 0 and 1, usually 0.001-0.003")
            return
        other_edit.clear()
        choose(values[0], "look review: typed")

    def on_light_node():
        """True if the user still wants to render here although this is a max-display node."""

        from ambcat_meshes import GPU_NODE, LIGHT_NODES

        host = socket.gethostname()
        if not host.startswith(LIGHT_NODES):
            return True

        answer = QMessageBox.question(
            window, "inclusio – wrong machine?",
            f"You are on {host.split('.')[0]}, not on the GPU node {GPU_NODE}. Blender previews are very slow "
            f"here.\n\nRender anyway?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

        return answer == QMessageBox.Yes

    def preview_more():

        scan = CURRENT["scan"]

        if scan is None:
            return

        if RUNNER["proc"] is not None:
            run_label.setText(f"previews of {RUNNER['scan']} are still running (one run at a time)")
            return

        try:
            values = parse_values(other_edit.text())
        except ValueError:
            run_label.setText("values: numbers between 0 and 1 or ranges like 0.003-0.005")
            return

        there = {float(v) for v in LOOKS[scan]["values"]}
        new = [v for v in values if not any(abs(v - t) < 1e-9 for t in there)]

        if not new:
            run_label.setText("all these values have previews already")
            return

        if len(new) > MAX_NEW_VALUES:
            run_label.setText(f"at most {MAX_NEW_VALUES} new values at once ({len(new)} asked)")
            return

        if not on_light_node():
            return

        blender = sb.settings(mm.BASE_PATH)["blender_path"]
        args = ["-b", "--python", str(SCRIPT_DIR / "look_preview.py"), "--", str(sb.mesh_dir(mm.BASE_PATH, scan)),
                "values=" + ",".join(f"{v:g}" for v in new), "add=1", f"out={sb.look_dir(mm.BASE_PATH, scan)}"]

        proc = QProcess(window)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        # Blender's output into the launcher's log pane (our stdout)
        proc.readyReadStandardOutput.connect(
            lambda: print(bytes(proc.readAllStandardOutput()).decode(errors="replace"), end="", flush=True))

        def finished(code, _status):
            RUNNER.update(proc=None, scan=None, values=None)
            run_label.setText("" if code == 0 else f"previews of {scan} failed (exit code {code}). See the log.")
            print(f"[LOOK] {scan}: previews of {', '.join(f'{v:g}' for v in new)} "
                  + ("done" if code == 0 else f"failed (exit code {code})"), flush=True)
            reload()
            if CURRENT["scan"] != scan:
                fill_list(select=scan)

        proc.finished.connect(finished)

        print(f"[LOOK] {scan}: previews of {', '.join(f'{v:g}' for v in new)} ({blender})", flush=True)
        proc.start(blender, args)

        RUNNER.update(proc=proc, scan=scan, values=new)
        other_edit.clear()
        run_label.setText(f"rendering previews of {', '.join(f'{v:g}' for v in new)} for {scan} "
                          "(takes a few minutes)")

    def reload():
        load_looks()
        fill_list(select=CURRENT["scan"])

    def current_changed(row):
        show(scan_list.item(row).data(Qt.UserRole) if row >= 0 else None)

    def move(step):
        row = scan_list.currentRow() + step
        if 0 <= row < scan_list.count():
            scan_list.setCurrentRow(row)

    scan_list.currentRowChanged.connect(current_changed)
    filter_box.currentTextChanged.connect(lambda _: fill_list(select=CURRENT["scan"]))
    reload_button.clicked.connect(reload)
    other_button.clicked.connect(choose_other)
    preview_button.clicked.connect(preview_more)
    other_edit.returnPressed.connect(preview_more)

    shortcuts = {"O": choose_proposed, "F5": reload, "Up": lambda: move(-1), "Down": lambda: move(1),
                 "Left": lambda: zoom_step(-1), "Right": lambda: zoom_step(1), "Escape": unzoom}
    shortcuts.update({str(i + 1): (lambda i=i: choose_row(i)) for i in range(9)})

    for key, action in shortcuts.items():
        sc = QShortcut(QKeySequence(key), window)
        sc.setContext(Qt.WindowShortcut)
        sc.activated.connect(action)

    for w in (scan_list, filter_box, reload_button, other_button, preview_button):
        w.setFocusPolicy(Qt.NoFocus)
    other_edit.setFocusPolicy(Qt.ClickFocus)

    def close_event(event):
        if RUNNER["proc"] is not None:
            print(f"[LOOK] stopping the previews of {RUNNER['scan']} (the ones already there stay)", flush=True)
            RUNNER["proc"].kill()
            RUNNER["proc"].waitForFinished(3000)
        event.accept()

    window.closeEvent = close_event

    load_looks()
    fill_list()

    print(f"[LOOK] {len(LOOKS)} scans with look previews in {mm.BASE_PATH}")

    ambcat_style.place_window(app, window, "look review", 0.7, 0.8)

    window.show()

    return app, window


if __name__ == "__main__":
    app, window = main()
    app.exec_()
