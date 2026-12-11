"""
3D clean-up window of the mesh GUI ("Clean up in 3D"; similar to ZBrush: turn the model around and take stray
parts off it with a brush).

The kept objects at the remove grid's binning (REMOVE_BINNING, bin 4) are drawn with VTK in a window of their own
(not the napari canvas). Strokes go straight into the mesh GUI's paint (labels + painting axis on the remove grid;
axis PAINT_AS_IS = taken as painted, never filled in between), so previews, trials, batch and the PLYs at every
binning use them, exactly like paint made in the slices.

    left drag      turn the model (with a brush: only when the drag starts beside the model; shift = always turn)
    right drag     zoom (also the wheel)       middle drag: move
    R  remove brush (magenta)     P  protect brush (green)     D  delete a piece (click)     V  only turn
    [ ]  brush smaller / bigger   Ctrl+Z  undo   U  update (mesh again: shows what 'keep' drops after a cut)
    Ctrl+S  save and close        Esc  cancel (asks)

The brush takes a ball of remove-grid cells (4 voxels) around the point of the surface under the mouse; what it
takes disappears at once. "Delete a piece" removes a whole separate kept object (never the biggest one: cut its
connection with the brush, 'keep' then drops the rest).
Opened by make_meshes.py (button "Clean up in 3D"); open_window() is the entry point.
"""

import time

import numpy as np

# ============================================================
# CONFIG
# ============================================================

# colours (0-255): the model, protected parts, the brush circle per mode
MODEL_COLOUR = (222, 186, 140)
PROTECT_COLOUR = (90, 215, 90)
CIRCLE_COLOURS = dict(remove=(1.0, 0.2, 1.0), protect=(0.4, 1.0, 0.4), piece=(1.0, 0.6, 0.1), view=(0.8, 0.8, 0.8))

BACKGROUND = ((0.10, 0.10, 0.12), (0.28, 0.29, 0.33))

# a fast mouse leaves gaps: dabs at most this share of the radius apart along the stroke
DAB_SPACING = 0.5

# brush radius limits (unbinned voxels) and the factor of [ / ]
BRUSH_MIN = 4
BRUSH_MAX = 2000
BRUSH_STEP = 1.25

MODES = ("view", "remove", "protect", "piece")
MODE_TEXT = dict(view="Turn [V]", remove="Remove brush [R]", protect="Protect brush [P]",
                 piece="Delete a piece [D]")

HELP = ("Left drag on the model paints or picks a piece. Left drag beside the model, or with Shift, turns the "
        "view. Right drag or wheel zooms, middle drag moves. [ ] brush size, Ctrl+Z undo, U update, "
        "Ctrl+S save and close.")

# ============================================================
# CELLS AND FACES (no VTK: testable on their own)
# ============================================================


def face_cells(verts, faces, shape, rb):
    """Flat index of the remove-grid cell holding each triangle's centre (verts x, y, z in unbinned voxels)."""

    centre = verts[faces].mean(axis=1)[:, ::-1]                    # z, y, x
    index = np.floor(centre / rb).astype(np.int64)

    for k in range(3):
        np.clip(index[:, k], 0, shape[k] - 1, out=index[:, k])

    return np.ravel_multi_index(index.T, shape)


def ball_cells(p, r, shape, rb):
    """Flat indices of the remove-grid cells whose centre lies within r of p (z, y, x; unbinned voxels)."""

    p = np.asarray(p, np.float64)
    half = (rb - 1) / 2.0
    lo = np.maximum(np.ceil((p - r - half) / rb).astype(int), 0)
    hi = np.minimum(np.floor((p + r - half) / rb).astype(int), np.asarray(shape) - 1)

    if np.any(hi < lo):
        return np.zeros(0, np.int64)

    z, y, x = (np.arange(lo[k], hi[k] + 1) for k in range(3))
    d2 = (((z * rb + half - p[0]) ** 2)[:, None, None] + ((y * rb + half - p[1]) ** 2)[None, :, None]
          + ((x * rb + half - p[2]) ** 2)[None, None, :])
    inside = np.nonzero(d2 <= r * r)

    return np.ravel_multi_index((inside[0] + lo[0], inside[1] + lo[1], inside[2] + lo[2]), shape)


def faces_in(S, cells):
    """Triangles whose centre lies in one of the cells (flat indices)."""

    if not len(cells) or not len(S["sorted"]):
        return np.zeros(0, np.int64)

    cells = np.unique(cells)
    lo = np.searchsorted(S["sorted"], cells, "left")
    hi = np.searchsorted(S["sorted"], cells, "right")
    n = hi - lo
    lo, n = lo[n > 0], n[n > 0]

    if not len(n):
        return np.zeros(0, np.int64)

    start = np.repeat(lo - np.concatenate(([0], np.cumsum(n)[:-1])), n)

    return S["order"][start + np.arange(n.sum())]


def flat(S):
    """The paint labels and axes as flat views (edited in place: they are the mesh GUI's arrays)."""

    labels = S["labels"]()

    if labels.shape != S["axes"].shape or not labels.flags.c_contiguous:
        raise RuntimeError("the paint changed under the 3D window (another volume chosen?)")

    return labels.reshape(-1), S["axes"].reshape(-1)


def new_state(build, labels, axes, rb, remove, protect, as_is, radius, say=print):
    """State of a session. build(): dict(verts, faces, kept, offset) of the kept objects with the current paint
    (None if nothing); labels(): the paint labels (remove grid); axes: painting axis per cell (same shape)."""

    return dict(build=build, labels=labels, axes=axes, rb=rb, remove=remove, protect=protect, as_is=as_is,
                radius=float(radius), mode="remove", say=say, strokes=[], stroke=None, generation=0, changed=False,
                last=None, painting=False, poly=None)


def load_mesh(S):
    """(Re)builds the model from the current paint. False if there is nothing to show."""

    t0 = time.time()
    mesh = S["build"]()

    if mesh is None or not len(mesh["faces"]):
        S["say"]("Nothing kept, so there is no surface to show. Is iso too high?")
        return False

    shape = S["labels"]().shape
    S.update(verts=np.ascontiguousarray(mesh["verts"], np.float32), faces=np.ascontiguousarray(mesh["faces"],
             np.int64), kept=mesh["kept"], offset=np.asarray(mesh.get("offset", (0, 0, 0)), np.float64))
    S["face_cell"] = face_cells(S["verts"], S["faces"], shape, S["rb"])
    S["order"] = np.argsort(S["face_cell"], kind="stable")
    S["sorted"] = S["face_cell"][S["order"]]
    S["hidden"] = np.zeros(len(S["faces"]), bool)
    S["colours"] = np.empty((len(S["faces"]), 3), np.uint8)
    S["colours"][:] = MODEL_COLOUR
    S["colours"][S["labels"]().reshape(-1)[S["face_cell"]] == S["protect"]] = PROTECT_COLOUR
    S["generation"] += 1

    print(f"[3D] model: {len(S['faces'])} triangles at bin {S['rb']} ({time.time() - t0:.1f} s)")

    return True


def begin_stroke(S):

    S["stroke"] = dict(cells=[], labels=[], axes=[], generation=S["generation"], what=S["mode"])


def record(S, cells, labels, axes, label):
    """Paints label into the cells (flat), remembering the old values for undo; updates the shown model."""

    if not len(cells):
        return

    if S["stroke"] is None:
        begin_stroke(S)

    st = S["stroke"]
    st["cells"].append(cells)
    st["labels"].append(labels[cells].copy())
    st["axes"].append(axes[cells].copy())

    labels[cells] = label
    axes[cells] = S["as_is"]
    S["changed"] = True

    faces = faces_in(S, cells)

    if label == S["remove"]:
        S["hidden"][faces] = True
    else:
        S["colours"][faces] = PROTECT_COLOUR


def dab(S, p):
    """One touch of the brush at p (z, y, x unbinned) in the current mode (remove / protect)."""

    labels, axes = flat(S)
    cells = ball_cells(p, S["radius"], S["labels"]().shape, S["rb"])

    # remove: only unpainted cells (green stays green); protect: only unpainted cells (removed stays removed)
    cells = cells[labels[cells] == 0]

    record(S, cells, labels, axes, S["remove"] if S["mode"] == "remove" else S["protect"])


def stroke_to(S, p):
    """Dabs from the last point of the stroke to p (gaps of a fast mouse filled)."""

    p = np.asarray(p, np.float64)

    if S["last"] is not None:
        gap = np.linalg.norm(p - S["last"])
        n = int(np.ceil(gap / max(1.0, DAB_SPACING * S["radius"])))
        for t in np.arange(1, n) / n:
            dab(S, S["last"] + t * (p - S["last"]))

    dab(S, p)
    S["last"] = p


def end_stroke(S):

    st = S["stroke"]
    S["stroke"] = None
    S["last"] = None

    if st is None or not st["cells"]:
        return 0

    st = dict(st, cells=np.concatenate(st["cells"]), labels=np.concatenate(st["labels"]),
              axes=np.concatenate(st["axes"]))
    S["strokes"].append(st)

    return len(st["cells"])


def piece_at(S, p):
    """Kept object label at p (z, y, x unbinned): the most common one in the 5^3 voxels around it, 0 if none."""

    kept = S["kept"]
    b = S["rb"]
    i = np.round((np.asarray(p) - S["offset"] - (b - 1) / 2.0) / b).astype(int)
    lo = np.maximum(i - 2, 0)
    hi = np.minimum(i + 3, kept.shape)
    near = kept[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    near = near[near > 0]

    if not near.size:
        return 0

    values, counts = np.unique(near, return_counts=True)

    return int(values[np.argmax(counts)])


def delete_piece(S, p):
    """Removes the whole kept object at p (all its cells; protect inside it too). Returns (label, cells) or a text
    why not."""

    label = piece_at(S, p)

    if not label:
        return "no kept object there"

    if label == 1:
        return ("this is the biggest object. Cut the stray part off with the Remove brush, then press U to see "
                "it dropped.")

    labels, axes = flat(S)
    b = S["rb"]
    zyx = np.nonzero(S["kept"] == label)
    # kept is binned like the remove grid (b == rb): one voxel = one cell
    off = (S["offset"] / b).astype(int)
    shape = S["labels"]().shape
    idx = [np.clip(zyx[k] + off[k], 0, shape[k] - 1) for k in range(3)]
    cells = np.unique(np.ravel_multi_index(idx, shape))
    cells = cells[labels[cells] != S["remove"]]

    begin_stroke(S)
    record(S, cells, labels, axes, S["remove"])
    end_stroke(S)

    return label, len(cells)


def undo(S):
    """Takes back the last stroke. Returns True if the model must be built again (stroke before an update)."""

    if not S["strokes"]:
        return False

    st = S["strokes"].pop()
    labels, axes = flat(S)
    labels[st["cells"]] = st["labels"]
    axes[st["cells"]] = st["axes"]

    if st["generation"] != S["generation"]:
        return True

    faces = faces_in(S, st["cells"])
    S["hidden"][faces] = False
    S["colours"][faces] = MODEL_COLOUR
    S["colours"][faces[labels[S["face_cell"][faces]] == S["protect"]]] = PROTECT_COLOUR

    return False


def undo_all(S):
    """Every stroke of the session taken back (Cancel)."""

    while S["strokes"]:
        st = S["strokes"].pop()
        labels, axes = flat(S)
        labels[st["cells"]] = st["labels"]
        axes[st["cells"]] = st["axes"]


def summary(S):

    removed = sum(len(st["cells"]) for st in S["strokes"] if st["what"] in ("remove", "piece"))
    protected = sum(len(st["cells"]) for st in S["strokes"] if st["what"] == "protect")

    return (f"{len(S['strokes'])} strokes: {removed} cells removed, {protected} protected, cell size "
            f"{S['rb']}^3 voxels")

# ============================================================
# VTK SCENE
# ============================================================


def make_scene(S, renderer):
    """Model actor + brush circle in the renderer; S gets show() (push the model to VTK) and pick(x, y)."""

    import vtk
    from vtk.util import numpy_support as ns

    poly = vtk.vtkPolyData()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetScalarModeToUseCellData()
    mapper.ScalarVisibilityOn()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetSpecular(0.15)
    renderer.AddActor(actor)

    circle = vtk.vtkRegularPolygonSource()
    circle.GeneratePolygonOff()
    circle.SetNumberOfSides(64)
    circle_mapper = vtk.vtkPolyDataMapper2D()
    circle_mapper.SetInputConnection(circle.GetOutputPort())
    circle_actor = vtk.vtkActor2D()
    circle_actor.SetMapper(circle_mapper)
    circle_actor.GetProperty().SetLineWidth(2)
    circle_actor.VisibilityOff()
    renderer.AddViewProp(circle_actor)

    renderer.GradientBackgroundOn()
    renderer.SetBackground(*BACKGROUND[0])
    renderer.SetBackground2(*BACKGROUND[1])

    picker = vtk.vtkWorldPointPicker()

    def set_points():
        points = vtk.vtkPoints()
        points.SetData(ns.numpy_to_vtk(S["verts"], deep=1))
        poly.SetPoints(points)
        # smooth shading: point normals of the whole model, computed once per model
        whole = vtk.vtkPolyData()
        whole.SetPoints(points)
        whole.SetPolys(cell_array(np.arange(len(S["faces"]))))
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(whole)
        normals.SplittingOff()
        normals.ConsistencyOff()
        normals.ComputePointNormalsOn()
        normals.ComputeCellNormalsOff()
        normals.Update()
        poly.GetPointData().SetNormals(normals.GetOutput().GetPointData().GetNormals())

    def cell_array(which):
        conn = S["faces"][which].reshape(-1)
        offsets = np.arange(0, len(conn) + 1, 3, dtype=np.int64)
        cells = vtk.vtkCellArray()
        cells.SetData(ns.numpy_to_vtkIdTypeArray(offsets, deep=1), ns.numpy_to_vtkIdTypeArray(conn, deep=1))
        return cells

    def show(new_model=False):
        if new_model:
            set_points()
        shown = np.flatnonzero(~S["hidden"])
        poly.SetPolys(cell_array(shown))
        colours = ns.numpy_to_vtk(np.ascontiguousarray(S["colours"][shown]), deep=1,
                                  array_type=vtk.VTK_UNSIGNED_CHAR)
        colours.SetName("colours")
        poly.GetCellData().SetScalars(colours)
        poly.Modified()

    def pick(x, y):
        """Surface point (z, y, x unbinned) under display pixel (x, y), None beside the model (depth buffer of
        the last frame)."""
        if renderer.GetZ(x, y) >= 0.999999:
            return None
        picker.Pick(x, y, 0, renderer)
        return np.asarray(picker.GetPickPosition(), np.float64)[::-1]

    def draw_circle(x, y, p):
        """Brush outline at display (x, y) with the brush radius at surface point p."""
        if p is None or S["mode"] == "view":
            circle_actor.VisibilityOff()
            return
        if S["mode"] == "piece":
            pixels = 8.0
        else:
            up = np.asarray(renderer.GetActiveCamera().GetViewUp(), np.float64)
            a, b = [], []
            for q, out in ((p[::-1], a), (p[::-1] + S["radius"] * up / np.linalg.norm(up), b)):
                renderer.SetWorldPoint(*q, 1.0)
                renderer.WorldToDisplay()
                out.extend(renderer.GetDisplayPoint()[:2])
            pixels = max(2.0, float(np.hypot(b[0] - a[0], b[1] - a[1])))
        circle.SetCenter(x, y, 0)
        circle.SetRadius(pixels)
        circle_actor.GetProperty().SetColor(*CIRCLE_COLOURS[S["mode"]])
        circle_actor.VisibilityOn()

    S.update(show=show, pick=pick, draw_circle=draw_circle, actor=actor, renderer=renderer)

# ============================================================
# WINDOW
# ============================================================


def open_window(build, labels, axes, on_done, rb, remove, protect, as_is, radius, title="Clean up in 3D"):
    """The 3D clean-up window (Qt + VTK). on_done(saved, changed) is called once when it closes. Returns the
    window (keep a reference) or None if there is nothing to show."""

    import vtk
    import qtpy
    import vtkmodules.qt
    # VTK's Qt widget on the same Qt binding as napari (it would take the first one it finds)
    vtkmodules.qt.PyQtImpl = qtpy.API_NAME
    from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QKeySequence
    from qtpy.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QSpinBox, QButtonGroup,
                                QShortcut, QMessageBox, QApplication)

    window = QWidget()
    window.setWindowTitle(title)
    window.resize(1250, 900)

    status = QLabel()
    status.setWordWrap(True)

    def say(text):
        status.setText(text)
        print(f"[3D] {text}")

    S = new_state(build, labels, axes, rb, remove, protect, as_is, radius, say)

    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        ok = load_mesh(S)
    finally:
        QApplication.restoreOverrideCursor()

    if not ok:
        on_done(False, False)
        return None

    layout = QVBoxLayout(window)
    layout.setContentsMargins(6, 6, 6, 6)
    bar = QHBoxLayout()
    layout.addLayout(bar)

    mode_group = QButtonGroup(window)
    mode_group.setExclusive(True)
    mode_buttons = {}

    for mode in MODES:
        button = QPushButton(MODE_TEXT[mode])
        button.setCheckable(True)
        mode_group.addButton(button)
        mode_buttons[mode] = button
        bar.addWidget(button)

    bar.addWidget(QLabel("  brush radius"))
    size_box = QSpinBox()
    size_box.setRange(BRUSH_MIN, BRUSH_MAX)
    size_box.setSuffix(" voxels")
    size_box.setValue(int(radius))
    size_box.setToolTip("Brush radius in unbinned voxels. [ and ] change it.")
    size_box.setKeyboardTracking(False)
    bar.addWidget(size_box)

    undo_button = QPushButton("Undo [Ctrl+Z]")
    update_button = QPushButton("Update [U]")
    update_button.setToolTip("Mesh again to see what 'keep' drops after a cut.")
    save_button = QPushButton("Save and close [Ctrl+S]")
    cancel_button = QPushButton("Cancel")
    bar.addStretch(1)
    for button in (undo_button, update_button, save_button, cancel_button):
        bar.addWidget(button)

    vtk_widget = QVTKRenderWindowInteractor(window)
    layout.addWidget(vtk_widget, 1)
    help_label = QLabel(HELP)
    help_label.setWordWrap(True)
    layout.addWidget(help_label)
    layout.addWidget(status)

    renderer = vtk.vtkRenderer()
    render_window = vtk_widget.GetRenderWindow()
    render_window.AddRenderer(renderer)
    iren = render_window.GetInteractor()

    make_scene(S, renderer)
    S["show"](new_model=True)
    renderer.ResetCamera()

    style = vtk.vtkInteractorStyleTrackballCamera()
    iren.SetInteractorStyle(style)

    DONE = dict(done=False)

    def render():
        render_window.Render()

    def set_mode(mode):
        S["mode"] = mode
        mode_buttons[mode].setChecked(True)
        if mode == "view":
            S["draw_circle"](0, 0, None)
            render()

    for mode, button in mode_buttons.items():
        button.clicked.connect(lambda _=False, m=mode: set_mode(m))

    set_mode("remove")

    def set_radius(value):
        S["radius"] = float(value)

    size_box.valueChanged.connect(set_radius)

    def press(obj, event):
        x, y = iren.GetEventPosition()
        if S["mode"] == "view" or iren.GetShiftKey():
            style.OnLeftButtonDown()
            return
        p = S["pick"](x, y)
        if p is None:
            style.OnLeftButtonDown()
            return
        if S["mode"] == "piece":
            out = delete_piece(S, p)
            if isinstance(out, str):
                say(f"Not deleted: {out}")
            else:
                say(f"Piece #{out[0]} deleted ({out[1]} cells). " + summary(S))
                S["show"]()
                render()
            return
        S["painting"] = True
        begin_stroke(S)
        stroke_to(S, p)
        S["show"]()
        S["draw_circle"](x, y, p)
        render()

    def move(obj, event):
        x, y = iren.GetEventPosition()
        if S["painting"]:
            p = S["pick"](x, y)
            if p is not None:
                stroke_to(S, p)
                S["show"]()
            S["draw_circle"](x, y, p)
            render()
            return
        style.OnMouseMove()
        # while turning / zooming the style draws itself; the circle only when the mouse just moves
        if S["mode"] != "view" and style.GetState() == 0:
            S["draw_circle"](x, y, S["pick"](x, y))
            render()

    def release(obj, event):
        if S["painting"]:
            S["painting"] = False
            n = end_stroke(S)
            if n:
                say(summary(S))
            return
        style.OnLeftButtonUp()

    style.AddObserver("LeftButtonPressEvent", press)
    style.AddObserver("MouseMoveEvent", move)
    style.AddObserver("LeftButtonReleaseEvent", release)
    # VTK's own keys (e / q quit the program, w / s wireframe, r reset, ...) are switched off: Qt shortcuts below
    style.AddObserver("CharEvent", lambda obj, event: None)
    style.AddObserver("KeyPressEvent", lambda obj, event: None)

    def rebuild():
        camera = renderer.GetActiveCamera()
        saved = [camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(), camera.GetParallelScale(),
                 camera.GetViewAngle()]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ok = load_mesh(S)
        finally:
            QApplication.restoreOverrideCursor()
        if ok:
            S["show"](new_model=True)
            camera.SetPosition(saved[0])
            camera.SetFocalPoint(saved[1])
            camera.SetViewUp(saved[2])
            camera.SetParallelScale(saved[3])
            renderer.ResetCameraClippingRange()
            render()
        return ok

    def do_undo():
        if not S["strokes"]:
            say("Nothing to undo")
            return
        if undo(S):
            say("Undone. Updating the model ...")
            rebuild()
        else:
            S["show"]()
            render()
        say("Undone. " + summary(S))

    def do_update():
        say("Updating ...")
        if rebuild():
            say("Updated. " + summary(S))

    def finish(saved):
        if DONE["done"]:
            return
        DONE["done"] = True
        if not saved:
            undo_all(S)
        try:
            vtk_widget.Finalize()
        except Exception:
            pass
        on_done(saved, S["changed"] and saved)

    def do_save():
        finish(True)
        window.close()

    def do_cancel():
        if S["strokes"] and QMessageBox.question(
                window, "Clean up in 3D", f"Discard the strokes?\n{summary(S)}") != QMessageBox.Yes:
            return
        finish(False)
        window.close()

    def change_radius(factor):
        size_box.setValue(int(round(min(BRUSH_MAX, max(BRUSH_MIN, S["radius"] * factor)))))

    undo_button.clicked.connect(do_undo)
    update_button.clicked.connect(do_update)
    save_button.clicked.connect(do_save)
    cancel_button.clicked.connect(do_cancel)

    keys = [("V", lambda: set_mode("view")), ("R", lambda: set_mode("remove")), ("P", lambda: set_mode("protect")),
            ("D", lambda: set_mode("piece")), ("[", lambda: change_radius(1 / BRUSH_STEP)),
            ("]", lambda: change_radius(BRUSH_STEP)), (QKeySequence.Undo, do_undo), ("U", do_update),
            (QKeySequence.Save, do_save), ("Esc", do_cancel)]

    for key, action in keys:
        shortcut = QShortcut(QKeySequence(key), window)
        shortcut.setContext(Qt.WindowShortcut)
        shortcut.activated.connect(action)

    def close_event(event):
        if DONE["done"]:
            event.accept()
            return
        if not S["strokes"]:
            finish(False)
            event.accept()
            return
        answer = QMessageBox.question(window, "Clean up in 3D", f"Keep the strokes?\n{summary(S)}",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if answer == QMessageBox.Cancel:
            event.ignore()
            return
        finish(answer == QMessageBox.Save)
        event.accept()

    window.closeEvent = close_event

    # test hooks
    window.sculpt_state = S
    window.sculpt_render = render

    window.show()
    vtk_widget.Initialize()
    vtk_widget.setFocus()
    render()
    say(f"{len(S['faces'])} triangles at bin {rb}. Remove brush: drag over the parts to take off.")

    return window
