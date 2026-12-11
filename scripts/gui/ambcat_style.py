"""
Look of the AMBCAT Qt windows (launcher ambcat_meshes.py, gallery mesh_review.py): neutral colours,
one stylesheet, logo and window icon. Only Qt, no napari.
"""

from pathlib import Path

import os

# no link to the desktop's X session manager: a session manager (e.g. of a FastX desktop) may drop a window that
# is busy for minutes, and libICE then ends the whole process on the broken pipe ("ICE default IO error handler
# doing an exit(), errno = 32"). inclusio needs nothing from the session manager; windows started from the
# launcher inherit this.
os.environ.pop("SESSION_MANAGER", None)

# ============================================================
# CONFIG
# ============================================================

ASSETS = Path(__file__).resolve().parent / "assets"

LOGO = ASSETS / "ambcat_logo.png"
ICON = ASSETS / "ambcat_icon.png"

# neutral colours (the logo keeps its own colours, the interface does not repeat them)
ACCENT = "#2F3640"
ACCENT_DARK = "#1E232A"
ACCENT_LIGHT = "#E9ECF0"
DANGER = "#B42318"
DANGER_DARK = "#8F1D14"
BACKGROUND = "#F5F6F8"
PANEL = "#FFFFFF"
BORDER = "#D9DDE3"
TEXT = "#1F2328"
MUTED = "#6B7280"
LOG_BG = "#1E2227"
LOG_TEXT = "#D6DAE0"

# one colour and icon per step of the main workflow (buttons and the states waiting for that step)
STEPS = {
    "segment": dict(colour="#0F766E", dark="#0B5C55", light="#9CC9C3", icon="step_segment.png"),
    "mesh": dict(colour="#1D4ED8", dark="#1740AE", light="#A9BCEF", icon="step_mesh.png"),
    "review": dict(colour="#B45309", dark="#92430A", light="#E3BC94", icon="step_review.png"),
    "paint": dict(colour="#7E22CE", dark="#6419A6", light="#CDA9EC", icon="step_paint.png"),
    # choosing the look of the inclusion (a step of its own, separate from the review)
    "look": dict(colour="#4D7C0F", dark="#3F6212", light="#B5CC95", icon="step_look.png"),
    "render": dict(colour="#475569", dark="#334155", light="#B4BDC9", icon="step_render.png"),
    "splat": dict(colour="#BE185D", dark="#9D174D", light="#EBA9C5", icon="step_splat.png"),
}

# scan states in lists and headers (same meaning in launcher and gallery)
STATE_COLOURS = {
    # waiting for the user: the colour of the step the scan waits for
    "unsegmented": STEPS["segment"]["colour"],
    "partial": STEPS["segment"]["colour"],
    "segmented": STEPS["mesh"]["colour"],
    "": STEPS["mesh"]["colour"],
    "rerun": STEPS["mesh"]["colour"],
    "painted": STEPS["mesh"]["colour"],
    "ok": STEPS["mesh"]["colour"],
    "amber_missing": STEPS["review"]["colour"],
    "proposed": STEPS["review"]["colour"],
    "paint": STEPS["paint"]["colour"],
    # running, finished, problems
    "segmenting": "#14B8A6",
    "binning": "#14B8A6",
    "done": "#2F6B2A",
    "failed": "#C0392B",
    # not ready / left out
    "stitch": "#A3A9B2",
    "no reco": "#A3A9B2",
    "raw only": "#A3A9B2",
    "subscan": "#A3A9B2",
    "split": "#A3A9B2",
    "skip": "#9A8F85",
    "hidden": "#A3A9B2",
    "hold": "#C0392B",
    # after meshing: renders and splats for the website
    "previews": STEPS["look"]["colour"],
    "previewing": "#84CC16",
    "queued": "#8E7CC3",
    "render": STEPS["render"]["colour"],
    "look": STEPS["look"]["colour"],
    "rendering": "#94A3B8",
    "splat": STEPS["splat"]["colour"],
    "splatting": "#F472B6",
    "splatted": "#2F6B2A",
}

STYLESHEET = f"""
QWidget {{
    background: {BACKGROUND};
    color: {TEXT};
    font-size: 13px;
}}
QLabel#title {{
    color: {TEXT};
    font-size: 22px;
    font-weight: bold;
}}
QLabel#subtitle, QLabel#hint {{
    color: {MUTED};
}}
QLabel#next {{
    background: {ACCENT_LIGHT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px 10px;
}}
QLabel#columns {{
    color: {MUTED};
    font-weight: bold;
    padding-left: 11px;
}}
QLabel#section {{
    color: {MUTED};
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1px;
}}
QPushButton {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 7px 14px;
}}
QPushButton:hover {{
    border-color: {ACCENT};
    background: {ACCENT_LIGHT};
}}
QPushButton:pressed {{
    background: {BORDER};
}}
QPushButton:disabled {{
    color: #A8AEB6;
    background: #F0F2F4;
}}
QPushButton#small {{
    padding: 3px 10px;
    font-size: 12px;
}}
QPushButton[role="primary"] {{
    background: {ACCENT};
    border: 1px solid {ACCENT_DARK};
    color: white;
    font-weight: bold;
}}
QPushButton[role="primary"]:hover {{
    background: {ACCENT_DARK};
}}
QPushButton[role="primary"]:disabled {{
    background: #AEB4BC;
    border-color: #AEB4BC;
}}
""" + "".join(
    f"""
QPushButton[step="{name}"] {{
    background: {c["colour"]};
    border: 1px solid {c["dark"]};
    color: white;
    font-weight: bold;
    padding: 7px 16px 7px 12px;
}}
QPushButton[step="{name}"]:hover {{
    background: {c["dark"]};
}}
QPushButton[step="{name}"]:disabled {{
    background: {c["light"]};
    border-color: {c["light"]};
}}
"""
    for name, c in STEPS.items()
) + f"""
QPushButton[role="danger"] {{
    color: {DANGER};
    border-color: #E8C4C0;
}}
QPushButton[role="danger"]:disabled {{
    color: #A8AEB6;
    border-color: {BORDER};
    background: #F0F2F4;
}}
QPushButton[role="danger"]:hover {{
    background: #FCEDEB;
    border-color: {DANGER};
}}
QPushButton:checked {{
    background: {ACCENT};
    border-color: {ACCENT_DARK};
    color: white;
}}
QPushButton#small[latest="true"] {{
    border: 2px solid {DANGER};
    color: {DANGER};
    font-weight: bold;
}}
QPushButton#small[latest="true"]:checked {{
    color: white;
}}
QPushButton#small[chosen="true"] {{
    border: 2px solid #D68910;
    background: #FDF2E0;
    color: #8A5A00;
    font-weight: bold;
}}
QPushButton#small[chosen="true"]:checked {{
    background: {ACCENT};
    color: white;
}}
QPushButton#small[stale="true"] {{
    color: #A7ADB5;
    border-style: dashed;
}}
QPushButton#small[stale="true"]:checked {{
    color: white;
}}
QPushButton#small[manual="true"] {{
    border: 2px solid #6A3FA0;
    color: #6A3FA0;
    font-weight: bold;
}}
QPushButton#small[manual="true"]:checked {{
    background: #6A3FA0;
    color: white;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 6px 8px;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {ACCENT};
}}
QComboBox::drop-down {{
    border: none;
    width: 26px;
}}
QComboBox::down-arrow {{
    image: url("{(ASSETS / "chevron_down.png").as_posix()}");
    width: 12px;
    height: 8px;
    margin-right: 10px;
}}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    border: none;
    width: 22px;
    background: transparent;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{(ASSETS / "chevron_up.png").as_posix()}");
    width: 10px;
    height: 7px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{(ASSETS / "chevron_down.png").as_posix()}");
    width: 10px;
    height: 7px;
}}
QComboBox QAbstractItemView {{
    background: {PANEL};
    selection-background-color: {ACCENT_LIGHT};
    selection-color: {TEXT};
}}
QListWidget {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 4px;
}}
QListWidget::item {{
    padding: 3px 6px;
    border-radius: 6px;
}}
QListWidget::item:selected {{
    background: {ACCENT_LIGHT};
    color: {TEXT};
}}
QListWidget::item:hover {{
    background: #F1F3F6;
}}
QPlainTextEdit {{
    background: {LOG_BG};
    color: {LOG_TEXT};
    border: none;
    border-radius: 10px;
    padding: 8px;
}}
QSplitter::handle {{
    background: {BACKGROUND};
}}
QCheckBox {{
    spacing: 6px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {BORDER};
    border-radius: 4px;
    background: {PANEL};
}}
QCheckBox::indicator:hover {{
    border-color: {ACCENT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT_DARK};
}}
QFrame#panel {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QTabWidget::pane {{
    background: {BACKGROUND};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 10px;
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {MUTED};
    padding: 7px 16px;
    margin-right: 4px;
    border: 1px solid transparent;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}}
QTabBar::tab:selected {{
    background: {BACKGROUND};
    color: {TEXT};
    border-color: {BORDER};
    border-bottom-color: {BACKGROUND};
}}
QTabBar::tab:hover:!selected {{
    color: {TEXT};
}}
QToolTip {{
    background: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
}}
"""

# ============================================================
# HELPERS
# ============================================================

def apply_style(app, window):
    """Stylesheet on the whole application, logo icon on the window."""

    from qtpy.QtGui import QIcon

    app.setStyleSheet(STYLESHEET)

    if ICON.exists():
        icon = QIcon(str(ICON))
        app.setWindowIcon(icon)
        window.setWindowIcon(icon)


def scroll_body(window):
    """Content widget inside a scroll area that fills the window: the window can then be made smaller than its
    content (otherwise a launcher taller than the screen leaves the buttons at the bottom out of reach and the
    window cannot be resized). Build the window's layout on the returned widget."""

    from qtpy.QtWidgets import QScrollArea, QVBoxLayout, QWidget, QFrame

    outer = QVBoxLayout(window)
    outer.setContentsMargins(0, 0, 0, 0)

    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    outer.addWidget(area)

    body = QWidget()
    body.setObjectName("scrollBody")
    area.setWidget(body)

    return body


def place_window(app, window, name, width_share, height_share):
    """Opens the window at the size it had when it was last closed (per user, ~/.ambcat_user.json), else at this
    share of the free screen area; never larger than the screen, centred. Call it right before window.show(), after
    the window's own closeEvent is set (it is wrapped to remember the size), so windows do not have to be resized
    every time they open."""

    import mesh_status

    screen = (window.screen() if hasattr(window, "screen") and window.screen() else app.primaryScreen())
    free = screen.availableGeometry()

    saved = mesh_status.read_user().get("window_sizes", {}).get(name)
    width, height = saved if saved else (free.width() * width_share, free.height() * height_share)

    # a window never opens bigger than the screen (it keeps its minimum width though)
    width = max(min(int(width), free.width()), window.minimumSizeHint().width())
    height = min(int(height), free.height())

    window.resize(width, height)
    window.move(free.x() + max(0, (free.width() - window.width()) // 2),
                free.y() + max(0, (free.height() - window.height()) // 2))

    own_close = window.closeEvent

    def close_event(event):
        own_close(event)
        if event.isAccepted():
            try:
                sizes = mesh_status.read_user().get("window_sizes", {})
                sizes[name] = [window.width(), window.height()]
                mesh_status.write_user(window_sizes=sizes)
            except OSError:
                pass

    window.closeEvent = close_event


def logo_label(height):
    """QLabel with the logo scaled to this height (empty label if the file is missing)."""

    from qtpy.QtCore import Qt
    from qtpy.QtGui import QPixmap
    from qtpy.QtWidgets import QLabel

    label = QLabel()
    label.setStyleSheet("background: transparent;")

    if LOGO.exists():
        pixmap = QPixmap(str(LOGO))
        # sharp on high-resolution screens
        ratio = label.devicePixelRatioF() if hasattr(label, "devicePixelRatioF") else 1.0
        pixmap = pixmap.scaledToHeight(int(height * ratio), Qt.SmoothTransformation)
        pixmap.setDevicePixelRatio(ratio)
        label.setPixmap(pixmap)

    return label


# name in the window headers (plain text, no highlighting)
NAME_HTML = "inclusio"


def set_step(button, step):
    """Button of a workflow step: its colour and icon (STEPS)."""

    from qtpy.QtCore import QSize
    from qtpy.QtGui import QIcon

    button.setProperty("step", step)

    icon = ASSETS / STEPS[step]["icon"]

    if icon.exists():
        button.setIcon(QIcon(str(icon)))
        button.setIconSize(QSize(18, 18))

    button.style().unpolish(button)
    button.style().polish(button)


def set_role(button, role):
    """Button style: "primary" (dark, main steps) or "danger" (red outline)."""

    button.setProperty("role", role)
    button.style().unpolish(button)
    button.style().polish(button)


# ============================================================
# WINDOW BADGE (several inclusio windows on several servers)
# ============================================================

# one colour per window (random at the start), so windows of different servers / runs are told apart at a glance
WINDOW_COLOURS = ("#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#42D4F4", "#F032E6", "#9A6324",
                  "#469990", "#800000", "#808000", "#000075", "#BFEF45", "#DCBEFF")


def this_host():

    import socket

    return socket.gethostname().split(".")[0]


def window_colour():

    import random

    global _WINDOW_COLOUR

    if "_WINDOW_COLOUR" not in globals():
        _WINDOW_COLOUR = random.choice(WINDOW_COLOURS)

    return _WINDOW_COLOUR


def brand_block(height):
    """Logo with this window's colour box at its top left and the server name under it."""

    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QWidget, QLabel, QVBoxLayout, QHBoxLayout, QFrame

    block = QWidget()
    block.setStyleSheet("background: transparent;")
    column = QVBoxLayout(block)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(2)

    row = QHBoxLayout()
    row.setSpacing(6)

    box = QFrame()
    size = max(12, height // 4)
    box.setFixedSize(size, size)
    box.setStyleSheet(f"background: {window_colour()}; border-radius: 3px;")
    box.setToolTip(f"Random colour that marks this window. Running on {this_host()}.")

    row.addWidget(box, alignment=Qt.AlignTop)
    row.addWidget(logo_label(height))
    column.addLayout(row)

    host = QLabel(this_host())
    host.setObjectName("hint")
    host.setStyleSheet("background: transparent; font-size: 11px;")
    host.setAlignment(Qt.AlignRight)
    host.setToolTip("Server this window and its background jobs run on.")
    column.addWidget(host)

    return block
