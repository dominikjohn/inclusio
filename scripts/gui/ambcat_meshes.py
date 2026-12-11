"""
inclusio (AMBCAT): one window for the whole pipeline: choose scans, segment, mesh, review, paint,
render and splat.

    python inclusio.py           (or python ambcat_meshes.py; on the GPU node max-hzgg014: segmentation and meshing need its GPUs / RAM)

The list shows every scan of the beamtime (scan_overview.py); scans that are not segmented yet have
the states unsegmented / partial / segmenting (or stitch / no reco / raw only: MATLAB first).
The buttons start the existing scripts (their output goes into the log pane):

    Segment + mesh          multigpu_segmentation_DoG_batch.py <queue>   (unsegmented / partial scans;
                            queue + log in scratch_cc/_ambcat_queues, resumes partial scans), then for them
                            and the segmented selected scans mesh_batch.py scans=...   (sweeps, reruns, PLYs,
                            depending on the state; scans wait while a batch runs)
    Review                  mesh_review.py            (gallery: OK / other iso / mesh GUI (paint there) / skip)
    Flag...                 "flagged" (with a reason: extra work needed, empty scan, ...): red, left out of
                            review and mesh batch until unflagged (shared file
                            processed/ambcat_on_hold_scans.json)
    Render selected         splat_batch.py step=render   (Blender renders of the PLYs, meshed scans; first
                                                         look previews of scans without a chosen look)
    Choose look             look_review.py            (gallery: subsurface value of the inclusion per scan)
    Splat selected          splat_batch.py step=splat    (Spirula trains the splats, rendered scans)
    View splats             view_splats.py <scan>     (the trained splats of one scan in the browser)
    Open in mesh GUI        make_meshes.py <scan>     (one scan, by hand)
    Mark finished           scans that already have PLYs (e.g. from the mesh GUI) -> finished
    Reset selected          scans back to "to segment" (segmentation in scratch_cc deleted, box on by default) or
                            "to mesh"; status file kept as a backup; PLYs and paint stay
    Clean up finished       done scans (selected, or all): delete the previews of the isos not chosen and
                            the binned cache; PLYs, final sheets and the accepted iso's sheet stay
    Pause (header)          stops the runs working on the selected scans (asks first; a run stops for all its scans)
    F5                      re-reads the scan list (new segmented scans; also every 5 min) and all states

    Hide selected...        hides scans for everyone (broken, not needed; shared file
                            processed/ambcat_hidden_scans.json); filter "hidden" shows them, Unhide

Select scans with click, shift-click (range) and ctrl-click. The states refresh by themselves.
"""

from pathlib import Path

import os
import sys
import time
import signal
import subprocess

import inclusio_paths
import make_meshes as mm
import mesh_batch as mb
import mesh_status as ms
import splat_batch as sb
import cluster

from ambcat_window import load_settings
import scan_overview as so
import ambcat_style

# ============================================================
# CONFIG
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# seconds between re-reading the states
REFRESH_SECONDS = 15

# heavy jobs belong on the GPU node: started on a machine whose name begins with one of these, the launcher warns
# first (a render started on max-display takes ages; those nodes have no real GPU and little RAM)
GPU_NODE = "max-hzgg014"
LIGHT_NODES = ("max-display",)

# what the warning is about (the review gallery, paint mode and the splat viewer are light)
HEAVY_PROCESSES = {"binning": "reco binning", "segmentation": "segmentation", "batch": "meshing", "previews": "look previews", "render": "rendering",
                   "splat": "splat training", "comparison": "comparison render", "mesh GUI": "the mesh GUI"}

# the scan list itself (new reconstructions / segmentations) is read again this often (and with F5)
RESCAN_SECONDS = 300

# Settings -> Beamtime: the table grows with its rows up to this many, then scrolls
BEAM_TABLE_ROWS = 12

# About tab in the Settings (edit here)
IMPRINT = dict(
    text="Part of AMBCAT: micro-CT scans of amber inclusions (PETRA III, beamline P05, DESY) turned into "
         "meshes, renders and gaussian splats for the online catalogue.",
    rows=[
        ("Website", "<a href='https://ambcat.science3d.org'>ambcat.science3d.org</a>"),
        ("Developed by", "Dominik John and Jörg U. Hammel"),
        ("Contact", "<a href='mailto:dominik.john@tum.de'>dominik.john@tum.de</a>"),
        ("Code", "<a href='https://github.com/dominikjohn/inclusio'>github.com/dominikjohn/inclusio</a>"),
        ("Uses", "napari, VTK, cc3d, scikit-image, pyfqmr, CuPy, Qt, Blender, "
                 "<a href='https://github.com/harry7557558/spirula-studio'>Spirula Studio</a> (GPL)"),
    ],
)

# states meshing works on (failed: redoes the failed step, retry=1)
MESH_STATES = ("segmented", "rerun", "painted", "ok", "failed")

# queue files and logs of the segmentations started here (home quota is too small)
QUEUE_DIR_NAME = "_ambcat_queues"

# segmentation status of scan_overview.py -> state shown in the list (segmented scans show the
# mesh state instead, "segmented" = no mesh batch run yet)
SEG_STATES = {
    "todo": "unsegmented",
    "partial": "partial",
    "needs_stitch": "stitch",
    "split": "split",
    "no_input": "no reco",
    "no_reco": "raw only",
    "subscan": "subscan",
}

# filters of the scan list: label -> shown state labels (mesh_status.DISPLAY), None = all except hidden
# and subscans
FILTERS = {
    "all (except hidden)": None,
    "your turn (anything to do)": ("to segment", "to mesh", "to write PLYs", "to review", "amber PLY missing",
                                   "to preview look", "to choose look", "to render", "to splat"),
    "to segment": ("to segment",),
    "to mesh": ("to mesh", "to write PLYs"),
    "to review": ("to review", "amber PLY missing"),
    "segmenting": ("binning reco", "segmenting"),
    "to preview look": ("to preview look",),
    "to choose look": ("to choose look",),
    "to render": ("to render",),
    "to splat": ("to splat",),
    "previews / rendering / splatting": ("making look previews", "rendering", "splatting", "queued on the cluster"),
    "splats ready": ("splats ready",),
    "meshed (PLYs written)": ("finished", "to preview look", "making look previews", "to choose look", "to render",
                              "rendering", "to splat", "splatting",
                              "splats ready"),
    "error": ("error",),
    "not ready (needs reco / stitching)": ("needs reco", "needs stitching"),
    "skipped": ("skipped",),
    "flagged": ("flagged",),
    "hidden": ("hidden",),
    "subscans (height steps _a, _b, _step00, ...)": ("subscan",),
    "split into steps": ("split into steps",),
}

STATE_COLOURS = ambcat_style.STATE_COLOURS

# explanation of each internal state (tooltip of the list rows)
STATE_HELP = {
    "unsegmented": "Reconstructed, not segmented yet. Next: 1 Segment + mesh.",
    "partial": "Segmentation was interrupted and some chunks are missing. Next: 1 Segment + mesh, which resumes it.",
    "segmenting": "Being segmented by this window. The numbers show chunks done / needed.",
    "binning": "A binned copy of the reco is being made (Bin reco...). The numbers show slices done / planned. "
               "The scan is then segmented again from the copy.",
    "stitch": "Only height steps (_a, _b, _step00, ...). Stitch them in MATLAB first, then the scan becomes "
              "'to segment'. If they cannot be stitched, use Split into steps.",
    "split": "Split into its height steps, which are processed as scans of their own. "
             "Unsplit makes it wait for stitching again.",
    "no reco": "Folder in processed/ but no reconstructed slices. Reconstruct it first (MATLAB).",
    "raw only": "Only raw data. Reconstruct it first (MATLAB).",
    "subscan": "Height step of the scan with the same name minus the suffix. Nothing to do here, the stitched "
               "scan is the one that gets processed. Only shown with the filter 'subscans'.",
    "segmented": "Segmented, not meshed yet. Next: 1 Segment + mesh (iso sweep with previews).",
    "proposed": "Previews ready, an iso is proposed. Next: 2 Review.",
    "rerun": "The review asked for another iso. Next: 1 Segment + mesh, which makes that preview in seconds.",
    "painted": "Painted. Next: 1 Segment + mesh for new previews with the paint, then review again.",
    "ok": "Iso accepted in the review. Next: 1 Segment + mesh writes the PLYs.",
    "amber_missing": "The inclusion PLY was written in the mesh GUI, the amber PLY was not. Next: 2 Review and "
                     "'Write amber PLY now' for this scan. 1 Segment + mesh also writes just the amber if the "
                     "inclusion was saved at the accepted iso.",
    "done": "PLYs written. Optional: Clean up previews deletes the previews of the other isos.",
    "previews": "PLYs written. Next: 3 Look previews (the inclusion at a few subsurface values, takes minutes), "
                "then Choose look.",
    "previewing": "Blender is making the look previews.",
    "queued": "Waiting for a node on the GPU cluster (SLURM). Pause cancels the job.",
    "render": "Look chosen. Next: 4 Render. Tick 'also splat "
              "afterwards' to train the splats in the same run.",
    "look": "Look previews ready. Next: Choose look (the inclusion's subsurface value), then 4 Render.",
    "rendering": "Blender is rendering. The numbers show images done / needed.",
    "splat": "Renders complete. Next: 5 Splat trains the gaussian splats with Spirula.",
    "splatting": "Spirula is training the splats.",
    "splatted": "Splats ready: splat/<scan>_inclusion.ply and _amber_with_inclusion.ply (website: -0 and -1).",
    "skip": "Skipped in the review, no mesh for this scan. Reset selected starts it over.",
    "failed": "Meshing failed, see the last column. Run 1 Segment + mesh to redo the failed step, or Reset selected.",
    "hidden": "Hidden for everyone, reason in the last column. "
              "Only shown with the filter 'hidden', where Unhide brings it back.",
    "hold": "Flagged, reason in the last column. The review and the mesh batch skip it. "
            "Work on it with Open in mesh GUI, then Unflag.",
}

# names in the meshes / splats columns
MESH_LABELS = {"incluse": "inclusion"}
SPLAT_LABELS = {"inclusion": "inclusion", "amber_with_inclusion": "amber"}

# next step of a scan in this state (row tooltip; numbers = buttons)
BATCH_ACTION = {
    "unsegmented": "1: segment",
    "partial": "1: resume",
    "stitch": "stitch (MATLAB)",
    "no reco": "reconstruct",
    "raw only": "reconstruct",
    "subscan": "",
    "split": "",
    "segmented": "1: iso sweep",
    "painted": "1: new sweep",
    "rerun": "1: trial",
    "ok": "1: write PLYs",
    "amber_missing": "2: write amber PLY",
    "proposed": "2: review",
    "failed": "see error",
    "previews": "3: look previews",
    "look": "choose look",
    "render": "4: render",
    "splat": "5: train splats",
    "hidden": "",
    "hold": "see the reason, then Unflag",
}

# ============================================================
# WINDOW
# ============================================================

def about_html():
    """Imprint for the About tab (IMPRINT above + the version of this checkout)."""

    try:
        version = subprocess.run(["git", "-C", str(SCRIPT_DIR), "log", "-1", "--format=%h, %cs"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        version = ""

    rows = "".join(f"<tr><td style='color:#6B7280; padding-right:14px'>{k}</td><td>{v}</td></tr>"
                   for k, v in IMPRINT["rows"])

    return (f"<p style='font-size:18px'><b>inclusio</b></p><p>{IMPRINT['text']}</p>"
            f"<table cellspacing='4'>{rows}"
            f"<tr><td style='color:#6B7280; padding-right:14px'>Version</td><td>{version or 'unknown'}</td></tr>"
            f"</table>")


def kill_tree(proc):
    """Kills a QProcess and everything it started (Blender, Spirula, GPU workers would keep running otherwise)."""

    pid = int(proc.processId())

    try:
        table = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout.split()
        children = {}
        for child, parent in zip(table[0::2], table[1::2]):
            children.setdefault(int(parent), []).append(int(child))
    except OSError:
        children = {}

    tree, todo = [], [pid]
    while todo:
        p = todo.pop()
        tree.append(p)
        todo += children.get(p, [])

    # first a polite stop of the script itself (the splat viewer then closes its Firefox and cleans up),
    # then everything it started (pids from before: they stay known when the script is gone)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass

    proc.waitForFinished(2000)

    # children first, so the parent cannot start new ones
    for p in reversed(tree[1:]):
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass

    proc.kill()


def main():

    from qtpy.QtCore import Qt, QProcess, QTimer
    from qtpy.QtGui import QColor, QFontDatabase, QTextCursor
    from qtpy.QtWidgets import (
        QApplication, QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem, QLineEdit,
        QComboBox, QLabel, QPushButton, QPlainTextEdit, QSplitter, QAbstractItemView, QCheckBox,
    )

    app = QApplication.instance() or QApplication(sys.argv)

    window = QWidget()
    window.setWindowTitle(f"inclusio – {mm.BASE_PATH.name} – {ms.this_host()}")

    ambcat_style.apply_style(app, window)

    layout = QVBoxLayout(ambcat_style.scroll_body(window))
    layout.setContentsMargins(18, 14, 18, 14)
    layout.setSpacing(10)

    # header: logo, title, beamtime
    header = QHBoxLayout()
    header.setSpacing(16)
    layout.addLayout(header)

    header.addWidget(ambcat_style.brand_block(64))

    titles = QVBoxLayout()
    titles.setSpacing(2)
    title = QLabel(ambcat_style.NAME_HTML)
    title.setTextFormat(Qt.RichText)
    title.setObjectName("title")
    subtitle = QLabel("AMBCAT  ·  <a href='about'>About</a>  ·  beamtime")
    subtitle.setObjectName("subtitle")
    subtitle.setTextFormat(Qt.RichText)

    # beamtime switcher: the beamtimes saved in Settings -> Beamtime (with aliases)
    beamtime_box = QComboBox()
    beamtime_box.setSizeAdjustPolicy(QComboBox.AdjustToContents)
    beamtime_box.setToolTip("Switch the beamtime (only for you). Add, remove or name beamtimes in the Settings.")

    subtitle_row = QHBoxLayout()
    subtitle_row.setSpacing(8)
    subtitle_row.addWidget(subtitle)
    subtitle_row.addWidget(beamtime_box)
    subtitle_row.addStretch(1)

    titles.addStretch(1)
    titles.addWidget(title)
    titles.addLayout(subtitle_row)
    titles.addStretch(1)
    header.addLayout(titles, stretch=1)

    pause_button = QPushButton("⏸  Pause")
    header.addWidget(pause_button)

    settings_button = QPushButton("⚙  Settings")
    settings_button.setToolTip("Your beamtimes and the shared settings of this beamtime")
    header.addWidget(settings_button)

    splitter = QSplitter(Qt.Vertical)
    layout.addWidget(splitter, stretch=1)

    # ========================================================
    # SCAN LIST
    # ========================================================

    top = QWidget()
    top_layout = QVBoxLayout(top)
    top_layout.setContentsMargins(0, 0, 0, 0)
    top_layout.setSpacing(8)

    filter_row = QHBoxLayout()
    top_layout.addLayout(filter_row)

    search = QLineEdit()
    search.setPlaceholderText("Filter by name, e.g. cenak_09")
    search.setToolTip("Show only scans whose name contains this text")
    filter_row.addWidget(search, stretch=2)

    state_filter = QComboBox()
    state_filter.addItems(list(FILTERS))
    state_filter.setToolTip("Show only scans in these states. Hover over a row to see what its state means.")
    filter_row.addWidget(state_filter, stretch=1)

    font = QFontDatabase.systemFont(QFontDatabase.FixedFont)

    # column names above the list (same fixed-width layout as the rows, see row_text)
    columns_label = QLabel()
    columns_label.setFont(font)
    columns_label.setObjectName("columns")
    columns_label.setToolTip(
        "iso: the proposed or accepted iso of the inclusion, then the iso of the written amber mesh. "
        "Empty until meshing gets there.\n"
        "meshes: the PLY surfaces in segmentation/mesh, used for rendering.\n"
        "splats: the trained gaussian splats in segmentation/splat, for the website."
    )
    top_layout.addWidget(columns_label)

    scan_list = QListWidget()
    scan_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
    scan_list.setToolTip("Click, shift-click for a range, ctrl-click to add, ctrl-A for all shown. "
                         "Hover over a row for its state.")
    scan_list.setFont(font)
    top_layout.addWidget(scan_list, stretch=1)

    # ========================================================
    # BUTTONS
    # ========================================================

    # segmentation and meshing in one step (nothing to do by hand between them)
    segment_button = QPushButton("1  Segment + mesh selected")
    previews_button = QPushButton("3  Render look previews")
    render_button = QPushButton("4  Render selected")
    splat_button = QPushButton("5  Splat selected")
    look_button = QPushButton("Choose look")
    # renders, then the splats in the same run; remembered per user
    then_splat = QCheckBox("also splat afterwards")
    then_splat.setChecked(bool(ms.read_user().get("render_then_splat", False)))
    then_splat.setToolTip("Train the splats of each scan right after its renders, "
                          "in the same run as 4 Render")
    then_splat.toggled.connect(lambda on: ms.write_user(render_then_splat=bool(on)))
    # look previews, renders and splats as SLURM jobs on the GPU cluster instead of this machine;
    # remembered per user
    on_cluster = QCheckBox("on the GPU cluster (SLURM)")
    on_cluster.setChecked(bool(ms.read_user().get("use_cluster", False)))
    on_cluster.setToolTip("Send 3 Look previews, 4 Render and 5 Splat to the GPU cluster as SLURM jobs, one node "
                          "per scan, instead of running them here. Works from any node. "
                          "The jobs keep running when inclusio is closed. Pause cancels them.")
    on_cluster.toggled.connect(lambda on: ms.write_user(use_cluster=bool(on)))
    again_button = QPushButton("Render again...")
    review_button = QPushButton("2  Review")
    review_button.setToolTip("Open the gallery of all scans waiting for review, not only the selected ones")
    hold_button = QPushButton("Flag...")
    gui_button = QPushButton("Open in mesh GUI")
    view_button = QPushButton("View saved PLYs")
    splat_view_button = QPushButton("View splats")
    test_button = QPushButton("Comparison render...")
    hide_button = QPushButton("Hide selected...")
    split_button = QPushButton("Split into steps...")
    done_button = QPushButton("Mark finished")
    # a finished scan back into the review (e.g. debris left after the bin-1 PLY)
    back_button = QPushButton("Back to review...")
    reset_button = QPushButton("Reset selected")
    # binned copy of the reco before segmentation (e.g. a scan reconstructed at rawbin1, such as mfn_002)
    bin_button = QPushButton("Bin reco...")
    reset_button.setToolTip("Send scans back to 'to segment' or 'to mesh'. "
                            "PLYs and paint stay.")
    clean_button = QPushButton("Clean up finished")
    clean_button.setToolTip("Finished scans (selected, or all): delete the previews of "
                            "unchosen isos and the binned cache. PLYs and final sheets stay.")

    pause_button.setEnabled(False)

    for b, step in ((segment_button, "mesh"), (review_button, "review"),
                    (previews_button, "look"), (render_button, "render"), (look_button, "look"),
                    (splat_button, "splat")):
        ambcat_style.set_step(b, step)

    for b in (reset_button, pause_button):
        ambcat_style.set_role(b, "danger")

    # main steps of the round trip
    steps_label = QLabel("MESH PREPARATION")
    steps_label.setToolTip(
        "The usual order for every scan:\n"
        "1  Segment + mesh: GPU segmentation, then the iso sweep with previews.\n"
        "   Needs the GPU node max-hzgg014.\n"
        "2  Review: accept an iso (O), ask for another (R), or open the mesh GUI (G)\n"
        "   to paint away debris and write the PLYs there.\n"
        "Then 1 again to write the PLYs of the accepted scans. Repeat 1 and 2 until nothing is waiting.\n"
        "After that, VISUALIZATION: 3 Look previews, Choose look, 4 Render and 5 Splat."
    )
    steps_label.setObjectName("section")
    top_layout.addWidget(steps_label)

    steps = QHBoxLayout()
    steps.setSpacing(8)
    top_layout.addLayout(steps)

    for w in (segment_button, review_button, hold_button):
        steps.addWidget(w)
    steps.addStretch(1)

    # after meshing: renders and splats for the website
    publish_label = QLabel("VISUALIZATION")
    publish_label.setObjectName("section")
    publish_label.setToolTip(
        "3  Look previews: the inclusion at a few subsurface values, minutes per scan.\n"
        "Choose look: pick the subsurface value per scan, from dark to waxy. One is proposed.\n"
        "4  Render: Blender renders the saved PLYs from all sides, inclusion only and amber with inclusion.\n"
        "5  Splat: Spirula trains one gaussian splat per variant, both GPUs at once.\n"
        "Result: splat/<scan>_inclusion.ply and _amber_with_inclusion.ply (website: <sample id>-0 / -1).\n"
        "Needs the GPU node max-hzgg014 unless sent to the cluster."
    )
    top_layout.addWidget(publish_label)

    publish = QHBoxLayout()
    publish.setSpacing(8)
    top_layout.addLayout(publish)

    for w in (previews_button, look_button, render_button, then_splat, splat_button):
        publish.addWidget(w)
    publish.addSpacing(12)
    publish.addWidget(on_cluster)
    publish.addStretch(1)

    # tools
    tools_label = QLabel("TOOLS")
    tools_label.setObjectName("section")
    top_layout.addWidget(tools_label)

    # two rows (one row does not fit into the window); "View saved PLYs" is hidden;
    # "Comparison render..." tests depth / normal maps and transparent glass
    for row_widgets in ((splat_view_button, gui_button, done_button, reset_button, clean_button),
                        (back_button, hide_button, split_button, bin_button, again_button, test_button)):
        tools = QHBoxLayout()
        tools.setSpacing(8)
        top_layout.addLayout(tools)
        for w in row_widgets:
            tools.addWidget(w)
        tools.addStretch(1)

    view_button.hide()


    splitter.addWidget(top)

    # ========================================================
    # LOG
    # ========================================================

    log = QPlainTextEdit()
    log.setReadOnly(True)
    log.setFont(font)
    log.setMaximumBlockCount(20000)
    splitter.addWidget(log)

    splitter.setSizes([560, 260])
    splitter.setHandleWidth(10)

    def write_log(text):
        log.moveCursor(QTextCursor.End)
        log.insertPlainText(text)
        log.moveCursor(QTextCursor.End)
        # also into the terminal the launcher was started from (output of the scripts it runs, e.g. the mesh GUI)
        try:
            sys.__stdout__.write(text)
            sys.__stdout__.flush()
        except (AttributeError, OSError, ValueError):
            pass

    # ========================================================
    # STATES
    # ========================================================

    # scan -> dict(seg=segmentation status (scan_overview), status=mesh status, meshes=PLYs written)
    SCANS = {}

    # scans of the running segmentation, renders and splat runs
    SEGMENTING = set()
    # scans of the running bin_reco.py (Bin reco...)
    BINNING = set()
    PREVIEWING = set()
    RENDERING = set()
    SPLATTING = set()
    # scans of the running render that also get their splats in that run
    THEN_SPLAT = set()
    MESHING = set()
    TESTING = set()
    # 1 Segment + mesh: scans meshed when the running segmentation ends, and scans waiting for the running batch
    THEN_MESH = set()
    MESH_QUEUE = []

    # hidden scans of the beamtime and scans on hold (shared files), {scan: {reason, by, at}}
    HIDDEN = {}
    ON_HOLD = {}
    # scans split into their height steps (shared file)
    SPLIT = {}
    # scans with a job on the GPU cluster: {scan: entry of cluster.running (job, task, step, state, ...)}
    CLUSTER = {}

    def load_scans():
        """All scans of the beamtime with their segmentation status (counts files: can take a moment)."""

        SCANS.clear()

        so.BASE_PATH = mm.BASE_PATH

        write_log(f"[GUI] reading the scans of {mm.BASE_PATH} ...\n")
        app.processEvents()

        for seg in so.collect_scans():
            SCANS[seg["name"]] = dict(seg=seg, status={}, meshes=[], splats=[], amber_iso=None, stage=None,
                                      progress=None)

        HIDDEN.clear()
        HIDDEN.update(ms.read_hidden(mm.BASE_PATH))
        ON_HOLD.clear()
        ON_HOLD.update(ms.read_on_hold(mm.BASE_PATH))

    def steps_of(base):
        """Height steps (_a, _b, _step00, ...) of a scan that has a folder of its own, listed as subscans."""
        return sorted(s for s in SCANS if SCANS[s]["seg"]["status"] == "subscan"
                      and base_of(s) == base) if base in SCANS else []

    def base_of(scan):
        """The scan a height step belongs to (name without _a / _step00 / a step letter in the middle), else None."""
        m = ms.height_step(scan, SCANS)
        return m["base"] if m else None

    def split_target(scan):
        """The scan whose height steps a Split of this selection would make scans of their own, else None:
        a scan 'needs stitching', a scan with its own folder whose steps are hidden as subscans (e.g.
        a stitched scan, or an aborted scan and its repeat), or one of those subscans (-> its base)."""
        state = state_of(scan)
        if state == "stitch":
            return scan
        if state == "subscan":
            return base_of(scan) if base_of(scan) not in SPLIT else None
        return scan if scan not in SPLIT and steps_of(scan) else None

    def unsplit_target(scan):
        """The split scan this selection would unsplit, else None (also a step of a split scan)."""
        if state_of(scan) == "split" or scan in SPLIT:
            return scan
        return base_of(scan) if base_of(scan) in SPLIT else None

    def has_chunks(scan):
        """The segmentation chunks are in scratch_cc."""
        return SCANS[scan]["seg"]["status"] == "done"

    def chunks_gone(scan):
        """Finished (PLYs written) but its chunks are no longer in scratch_cc (scratch_cc gets cleared
        for space; the results are all in processed/<scan>/segmentation): stays finished, renders and splats go on."""
        return not has_chunks(scan) and SCANS[scan]["status"].get("state") == "done"

    def segmented(scan):
        return has_chunks(scan) or chunks_gone(scan)

    def refresh_states():
        """Re-reads the mesh status files, the hidden scans and the progress of a running segmentation."""

        # other people may hide or unhide scans
        HIDDEN.clear()
        HIDDEN.update(ms.read_hidden(mm.BASE_PATH))
        ON_HOLD.clear()
        ON_HOLD.update(ms.read_on_hold(mm.BASE_PATH))
        SPLIT.clear()
        SPLIT.update(ms.read_split(mm.BASE_PATH))
        CLUSTER.clear()
        CLUSTER.update(cluster.running(mm.BASE_PATH))

        views = int(sb.settings(mm.BASE_PATH)["render_views"])

        for scan, entry in SCANS.items():

            if scan in SEGMENTING:
                entry["seg"] = so.scan_status(scan)

            if scan in BINNING:
                entry["bin_progress"] = ms.binned_progress(mm.BASE_PATH, scan)

            # no chunks (any more): a finished scan's status still counts
            if not has_chunks(scan):
                entry["status"] = (ms.read_status(mm.BASE_PATH, scan)
                                   if ms.status_path(mm.BASE_PATH, scan).exists() else {})

            if not segmented(scan):
                continue

            entry["status"] = ms.read_status(mm.BASE_PATH, scan)

            mesh_dir = mm.BASE_PATH / "processed" / scan / "segmentation" / "mesh"
            versions = ms.ply_versions(mm.BASE_PATH, scan)
            entry["meshes"] = [MESH_LABELS.get(n, n) + (f" v{versions[n]}" if n in versions else "")
                               for n in mm.MESH_NAMES if (mesh_dir / f"{scan}_{n}.ply").exists()]

            # trained splats (segmentation/splat/<scan>_<variant>.ply)
            splat_dir = sb.splat_dir(mm.BASE_PATH, scan)
            entry["splats"] = [SPLAT_LABELS.get(v, v) for v in sb.VARIANTS
                               if (splat_dir / f"{scan}_{v}.ply").exists()]

            # inclusion PLY written, amber PLY not, scan not finished (shown as "amber PLY missing")
            entry["amber_missing"] = ms.amber_missing(mm.BASE_PATH, scan, entry["status"])

            # iso of the written amber PLY (None: not written yet, the default is shown)
            entry["amber_iso"] = None

            if (mesh_dir / f"{scan}_amber.ply").exists():
                settings_file = mm.BASE_PATH / "processed" / scan / "segmentation" / "export_settings.json"
                try:
                    entry["amber_iso"] = load_settings(settings_file).get("meshes", {}).get("amber_mask", {}).get("iso")
                except (OSError, ValueError):
                    pass

            # after meshing: how far the renders and splats are (files in segmentation/splat)
            if entry["status"].get("state") == "done":
                entry["stage"] = sb.stage(mm.BASE_PATH, scan, views)
                entry["progress"] = (sb.render_progress(mm.BASE_PATH, scan, views)
                                     if scan in RENDERING or CLUSTER.get(scan, {}).get("step") in ("render", "both")
                                     else None)

        fill_list()

    def state_of(scan):

        if scan in BINNING:
            return "binning"

        if scan in SEGMENTING:
            return "segmenting"

        if scan in HIDDEN:
            return "hidden"

        if scan in ON_HOLD:
            return "hold"

        if not segmented(scan):
            return SEG_STATES.get(SCANS[scan]["seg"]["status"], SCANS[scan]["seg"]["status"])

        return SCANS[scan]["status"].get("state") or "segmented"

    def stage_of(scan):
        """What the list shows: the state, and after meshing how far renders and splats are."""

        state = state_of(scan)

        # inclusion written in the mesh GUI, amber not
        if state in ("ok", "proposed") and SCANS[scan].get("amber_missing"):
            return "amber_missing"

        if state != "done":
            return state

        # a job on the GPU cluster: queued, or running its step
        job = CLUSTER.get(scan)
        if job:
            if job["state"] in ("PENDING", "CONFIGURING", "REQUEUED"):
                return "queued"
            if job["step"] == "look":
                return "previewing"
            if job["step"] == "splat" or (job["step"] == "both" and SCANS[scan]["stage"] in ("splat", "splatted")):
                return "splatting"
            return "rendering"

        if scan in PREVIEWING:
            return "previewing"

        if scan in RENDERING:
            # render and splat in one run: once its renders are complete the scan is splatting
            if scan in THEN_SPLAT and SCANS[scan]["stage"] in ("splat", "splatted"):
                return "splatting"
            return "rendering"

        if scan in SPLATTING:
            return "splatting"

        return SCANS[scan]["stage"] or "render"

    def selected_scans():
        return [scan_list.item(i).data(Qt.UserRole) for i in range(scan_list.count())
                if scan_list.item(i).isSelected()]

    # rows currently in the list, so a refresh without changes leaves it (and its scroll position) alone
    SHOWN_ROWS = []

    def fill_list():

        keep = set(selected_scans())

        shown = FILTERS[state_filter.currentText()]
        text = search.text().lower()

        width = max([len(s) for s in SCANS] + [10])

        def row_text(scan, state, isos, meshes, splats, error):
            return f"{scan:<{width}}  {state:<33}{isos:<24}{meshes:<24}{splats:<20}{error}"

        columns_label.setText(row_text("scan", "state", "iso (inclusion, amber)", "meshes (version)", "splats", "error"))

        rows = []

        for scan in sorted(SCANS):

            status, meshes = SCANS[scan]["status"], SCANS[scan]["meshes"]
            state = stage_of(scan)

            label = ms.display(state)

            if shown is None and label in ("hidden", "subscan", "split into steps"):
                continue

            if shown is not None and label not in shown:
                continue

            if text and text not in scan.lower():
                continue

            iso = status.get("iso")

            seg = SCANS[scan]["seg"]

            # progress of a running step right after the state
            shown_state = label
            if state == "segmenting":
                shown_state = f"{label} {seg['done']}/{seg['expected']}"
            elif state == "binning" and SCANS[scan].get("bin_progress"):
                shown_state = "{} {}/{}".format(label, *SCANS[scan]["bin_progress"])
            elif state == "rendering" and SCANS[scan]["progress"]:
                shown_state = "{} {}/{}".format(label, *SCANS[scan]["progress"])
            if scan in CLUSTER and state != "queued":
                shown_state += " (cluster)"

            # worked on by another inclusio (other server or window) right now
            busy = ms.busy_elsewhere(status, own_pids=[pr.processId() for pr in PROCESSES.values()
                                                       if pr.state() != QProcess.NotRunning])
            if busy:
                shown_state = f"{busy.get('what', 'busy')} on {busy.get('host', '?')}"

            # only real values: proposed / accepted inclusion iso, iso of a written amber PLY (no defaults)
            amber = SCANS[scan]["amber_iso"]

            if amber is not None:
                isos = f"{iso if iso is not None else '–'}, {amber}"
            else:
                isos = str(iso) if iso is not None else ""

            line = row_text(
                scan,
                shown_state,
                isos,
                ", ".join(meshes),
                ", ".join(SCANS[scan]["splats"]),
                (f"{HIDDEN[scan]['reason']} ({HIDDEN[scan].get('by', '')})" if state == "hidden"
                 else f"{ON_HOLD[scan]['reason']} ({ON_HOLD[scan].get('by', '')})" if state == "hold"
                 # height steps: which ones (split: processed as scans of their own)
                 else SCANS[scan]["seg"].get("note", "") if state in ("stitch", "split")
                 else "segmentation chunks deleted (results kept)" if chunks_gone(scan)
                 else (status.get("error") or ""))[:80],
            )

            rows.append((scan, state, label, line))

        if rows != SHOWN_ROWS:

            # rebuilding the list would jump to the top: keep the scroll position (and the selection)
            scroll = scan_list.verticalScrollBar().value()

            scan_list.blockSignals(True)
            scan_list.clear()

            for scan, state, label, line in rows:

                item = QListWidgetItem(line)
                item.setData(Qt.UserRole, scan)
                nxt = BATCH_ACTION.get(state)
                item.setToolTip(f"{scan}: {label}\n{STATE_HELP.get(state, '')}" + (f"\nnext: {nxt}" if nxt else ""))
                item.setForeground(QColor(STATE_COLOURS.get(state, "#909090")))
                scan_list.addItem(item)

                if scan in keep:
                    item.setSelected(True)

            # lay out the new rows first, otherwise the scroll range is not known yet
            scan_list.doItemsLayout()
            scan_list.verticalScrollBar().setValue(scroll)
            scan_list.blockSignals(False)

            SHOWN_ROWS[:] = rows

        update_hints()

    def update_hints():

        sel = selected_scans()

        # every button says how many of the selected scans it would act on (inactive if none)
        def count_text(base, n, after="selected"):
            return f"{base} {n} {after}" if n else f"{base} (none selected)"

        def running(name):
            proc = PROCESSES.get(name)
            return proc is not None and proc.state() != QProcess.NotRunning

        # to segment (unless the segmentation runs already) + to mesh (queued if a batch runs)
        n_seg = sum(state_of(s) in ("unsegmented", "partial") for s in sel) if not running("segmentation") else 0
        n_mesh = sum(state_of(s) in MESH_STATES and s not in MESHING and s not in MESH_QUEUE for s in sel)
        segment_button.setText(count_text("1  Segment + mesh", n_seg + n_mesh))
        segment_button.setEnabled(n_seg + n_mesh > 0)
        segment_button.setToolTip(
            "Scans to segment: GPU segmentation, then meshing. Keep this window open until it is "
            "finished.\nSegmented scans: meshing. It does what the state needs: an iso sweep, the "
            "requested isos, the PLYs, or a retry of the failed step.\n"
            "If meshing is already running, the scans wait and start after it."
        )

        if sel and all(s in HIDDEN for s in sel):
            hide_button.setText(f"Unhide {len(sel)} selected")
            hide_button.setToolTip("Show these scans again for everyone")
        else:
            n_hide = sum(s not in HIDDEN for s in sel)
            hide_button.setText(count_text("Hide", n_hide, "selected..."))
            hide_button.setToolTip(
                "Hide the selected scans for everyone. Asks for a reason. "
                "The filter 'hidden' shows them again and lets you unhide them."
            )
        hide_button.setEnabled(bool(sel))

        n_stitch = len({split_target(s) for s in sel} - {None})
        n_split = len({unsplit_target(s) for s in sel} - {None}) if not n_stitch else 0
        if n_split and not n_stitch:
            split_button.setText(f"Unsplit {n_split} selected")
            split_button.setToolTip("The height steps wait for stitching again. "
                                    "What was made from the steps stays on disk.")
        else:
            split_button.setText(count_text("Split", n_stitch, "into steps..."))
            split_button.setToolTip(
                "Process the height steps (_a, _b, _step00, ...) of the selected scans as scans of their own, "
                "for everyone. Use it for scans that cannot be stitched, or whose steps are hidden as subscans."
            )
        split_button.setEnabled(bool(n_split or n_stitch))

        n_bin = len(bin_targets(sel))
        bin_button.setText(count_text("Bin reco:", n_bin, "selected..."))
        bin_button.setEnabled(n_bin > 0 and not running("binning"))
        bin_button.setToolTip(
            "Make a binned copy of the reco, e.g. 4 x 4 x 4 for a huge rawbin1 scan, and segment from it. "
            "The old segmentation is deleted, the mesh status reset and hand work moved to a backup. "
            "Can also undo a binning. "
            "Needs the GPU node. One binning at a time."
            + (" A binning is running now." if running("binning") else "")
        )

        if sel and all(s in ON_HOLD for s in sel):
            hold_button.setText(f"Unflag {len(sel)} selected")
            hold_button.setToolTip("Remove the flag. The scans continue where they were.")
        else:
            n_hold = sum(s not in ON_HOLD and s not in HIDDEN for s in sel)
            hold_button.setText(count_text("Flag", n_hold, "selected..."))
            hold_button.setToolTip(
                "Flag the selected scans for everyone, with a reason. They show red, and the review and the "
                "mesh batch skip them until unflagged. "
                "Open in mesh GUI still works on them."
            )
        hold_button.setEnabled(bool(sel))

        n_previews = sum(stage_of(s) == "previews" for s in sel)
        previews_button.setText(count_text("3  Look previews:", n_previews))
        previews_button.setEnabled(n_previews > 0 and (on_cluster.isChecked() or not running("previews")))
        previews_button.setToolTip("Render only the look previews of the selected meshed scans: the inclusion at a few "
                                   "subsurface values, minutes per scan. Then Choose look.")

        n_render = sum(stage_of(s) == "render" for s in sel)
        render_button.setText(count_text("4  Render", n_render) + (" + splat" if n_render and then_splat.isChecked()
                                                                   else ""))
        render_button.setEnabled(n_render > 0 and (on_cluster.isChecked() or not running("render")))
        render_button.setToolTip("Blender renders of the selected scans with their chosen look, both variants. "
                                 "With 'also splat afterwards' the splats follow in the same run. "
                                 "Scans without a look need 3 Look previews and Choose look first.")

        n_look = sum(stage_of(s) == "look" for s in SCANS)
        look_button.setText(f"Choose look ({n_look} waiting)" if n_look else "Choose look")
        look_button.setToolTip("Open the look previews of all scans, not only the selected ones. Choose the "
                               "inclusion's subsurface value per scan, then 4 Render.")

        n_splat = sum(stage_of(s) == "splat" for s in sel)
        splat_button.setText(count_text("5  Splat", n_splat))
        splat_button.setEnabled(n_splat > 0 and (on_cluster.isChecked() or not running("splat")))
        splat_button.setToolTip("Train the splats of the selected rendered scans with Spirula, on both GPUs")

        n_again = len(again_scans(sel))
        again_button.setText(count_text("Render again:", n_again, "selected..."))
        again_button.setEnabled(n_again > 0)
        again_button.setToolTip(
            "Start the renders and splats of the selected scans over, e.g. with another look. "
            "The old splat folder is kept in segmentation/splat_previous/<time>/. "
            "Not while they render or splat."
        )

        # pause: the runs that work on selected scans
        paused = runs_of(sel)
        n_pause = len(set(sel) & (set().union(*[RUN_SCANS[n] for n in paused]) | set(CLUSTER))) if paused else \
            len(set(sel) & set(CLUSTER))
        pause_button.setText(f"⏸  Pause {n_pause} selected" if n_pause else "⏸  Pause")
        pause_button.setEnabled(bool(n_pause))
        pause_button.setToolTip(
            "Stop what runs on the selected scans. A run stops for all scans it was started with. "
            "Asks first. Segmentation and rendering "
            "resume later. Meshing and splat training redo the scan they were on."
        )

        with_ply = [s for s in sel if segmented(s) and SCANS[s]["meshes"] and state_of(s) not in ("done", "hidden")]
        done_button.setText(count_text("Mark", len(with_ply), "finished") if with_ply else "Mark finished (none selected)")
        done_button.setEnabled(bool(with_ply))
        done_button.setToolTip(
            "Set the selected scans that already have PLYs, e.g. from the mesh GUI, to 'finished'. "
            "Meshing then leaves them alone."
        )

        n_reset = len(reset_scans(sel))
        n_back = len(back_scans(sel))
        back_button.setText(count_text("Back to review:", n_back, "selected..."))
        back_button.setEnabled(n_back > 0)
        back_button.setToolTip(
            "Send finished scans back to 'to review' with their previews and iso, e.g. to paint away debris. "
            "The old PLYs stay until new ones are saved and are then kept as an earlier version. "
            "Redo 4 Render and 5 Splat afterwards. "
            "Needs the segmentation chunks in scratch_cc."
        )

        reset_button.setText(count_text("Reset", n_reset))
        reset_button.setEnabled(n_reset > 0)
        reset_button.setToolTip(
            "Start the selected scans over. By default the segmentation is deleted too "
            "and 1 Segment + mesh segments them again. Without it they go back "
            "to 'to mesh'. PLYs, paint and versions stay, and the old mesh status is backed up."
        )

        done_sel = [s for s in sel if state_of(s) == "done"]
        done_all = [s for s in SCANS if state_of(s) == "done"]
        if sel:
            clean_button.setText(f"Clean up previews of {len(done_sel)} meshed" if done_sel
                                 else "Clean up previews (none selected)")
            clean_button.setEnabled(bool(done_sel))
        else:
            clean_button.setText(f"Clean up previews of all {len(done_all)} meshed" if done_all
                                 else "Clean up previews (none)")
            clean_button.setEnabled(bool(done_all))
        clean_button.setToolTip(
            "For finished scans (selected, or all if nothing is selected): delete the previews "
            "of unchosen isos and leftover binned volumes. The PLYs, their versions, "
            "the final sheets and the sheet of the accepted iso stay. Asks first."
        )

        tests = sb.tests_of(mm.BASE_PATH, sel[0]) if len(sel) == 1 else []
        with_splats = sel[0] if len(sel) == 1 and (SCANS[sel[0]]["splats"] or tests) else None
        splat_view_button.setEnabled(with_splats is not None)
        splat_view_button.setToolTip(
            (f"{with_splats}: " if with_splats else "")
            + "Open the trained splats of one scan in the browser, one tab per variant. "
              "With comparison renders, a menu lets you choose which. "
              "Select exactly one scan with splats."
        )

        single_meshed = sel[0] if len(sel) == 1 and SCANS[sel[0]]["meshes"] else None
        test_button.setEnabled(single_meshed is not None and not running("comparison"))
        test_button.setToolTip(
            (f"{single_meshed}: " if single_meshed else "")
            + "Render and splat one meshed scan with other settings into segmentation/splat_tests/<name>, "
              "to compare. The normal renders and splats stay."
        )

        with_saved = sel[0] if len(sel) == 1 and SCANS[sel[0]]["meshes"] else None
        view_button.setEnabled(with_saved is not None)
        view_button.setToolTip(
            (f"{with_saved}: " if with_saved else "") + "Open the saved PLYs of one scan in a 3D window. "
            "Big meshes are shown simplified, the files are not changed. Select exactly one scan with saved PLYs."
        )

        single = sel[0] if len(sel) == 1 and has_chunks(sel[0]) else None
        gui_button.setEnabled(single is not None)
        gui_button.setToolTip(
            (f"{single}: " if single else "") + "Open one segmented scan in the napari mesh tool "
            "to set the iso, paint and write PLYs by hand"
        )


    # ========================================================
    # PROCESSES
    # ========================================================

    PROCESSES = {}

    def is_running(name):
        proc = PROCESSES.get(name)
        return proc is not None and proc.state() != QProcess.NotRunning

    def wrong_node_ok(what):
        """On a light node (max-display*): asks whether to start anyway, cancel, or quit inclusio. True = go on."""

        import socket
        from qtpy.QtWidgets import QMessageBox

        host = socket.gethostname()

        if not host.startswith(LIGHT_NODES):
            return True

        box = QMessageBox(window)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("inclusio – wrong machine?")
        box.setText(f"You are on {host.split('.')[0]}, not on the GPU node {GPU_NODE}.")
        box.setInformativeText(
            f"{what[0].upper() + what[1:]} needs the GPUs and memory of {GPU_NODE}. Here it is very slow "
            f"or fails.\n\nBetter: quit, log in to {GPU_NODE} (ssh {GPU_NODE}) and start inclusio there.")
        go = box.addButton("Start anyway", QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        quit_button = box.addButton("Quit inclusio", QMessageBox.DestructiveRole)
        box.setDefaultButton(box.buttons()[1])
        box.exec_()

        if box.clickedButton() is quit_button:
            window.close()
            return False

        if box.clickedButton() is go:
            write_log(f"[GUI] {what} started on {host} anyway (not {GPU_NODE})\n")
            return True

        write_log(f"[GUI] {what} not started (on {host}, not {GPU_NODE})\n")
        return False

    def start(name, args, on_finish=None):
        """Runs an inclusio script (by file name, from its step folder) with the same python; output into the log
        pane."""

        if name in PROCESSES and PROCESSES[name].state() != QProcess.NotRunning:
            write_log(f"[GUI] {name} is already running\n")
            return None

        heavy = HEAVY_PROCESSES.get("mesh GUI" if name.startswith("mesh GUI") else name)

        if heavy and not wrong_node_ok(heavy):
            return None

        proc = QProcess(window)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.setWorkingDirectory(str(SCRIPT_DIR))

        env = proc.processEnvironment()
        if env.isEmpty():
            from qtpy.QtCore import QProcessEnvironment
            env = QProcessEnvironment.systemEnvironment()
        # unbuffered, so the log pane follows the progress
        env.insert("PYTHONUNBUFFERED", "1")
        # the beamtime shown here, not whatever ~/.ambcat_user.json says by now (another launcher may have switched)
        env.insert("AMBCAT_BEAMTIME", str(mm.BASE_PATH))
        proc.setProcessEnvironment(env)

        proc.readyReadStandardOutput.connect(
            lambda: write_log(bytes(proc.readAllStandardOutput()).decode(errors="replace"))
        )

        def finished(code, _status):
            write_log(f"\n[GUI] {name} finished (exit code {code}) {time.strftime('%H:%M:%S')}\n")
            try:
                refresh_states()
                if on_finish:
                    on_finish()
            except Exception:
                # an exception in a Qt slot aborts the whole launcher (and orphans the windows it started)
                import traceback
                write_log(f"[GUI] error after {name} finished (the launcher keeps running):\n"
                          + traceback.format_exc())

        proc.finished.connect(finished)

        write_log(f"\n[GUI] {time.strftime('%H:%M:%S')} python {' '.join(args)}\n")

        proc.start(sys.executable, ["-u", str(inclusio_paths.script(args[0]))] + args[1:])

        PROCESSES[name] = proc

        return proc

    def segment_and_mesh():
        """1 Segment + mesh: segmented scans go to meshing now, scans to segment are segmented
        and then meshed when the segmentation run ends."""

        sel = selected_scans()

        to_mesh = [s for s in sel if state_of(s) in MESH_STATES]
        to_segment = [s for s in sel if state_of(s) in ("unsegmented", "partial")]

        if is_running("segmentation") and to_segment:
            write_log(f"[GUI] a segmentation is already running. Start these again when it is done: "
                      f"{', '.join(to_segment[:8])}\n")
            to_segment = []

        left = [s for s in sel if s not in to_mesh and s not in to_segment]
        if left:
            write_log(f"[GUI] nothing to segment or mesh for: {', '.join(left[:8])}{' ...' if len(left) > 8 else ''}\n")

        if not to_mesh and not to_segment:
            write_log("[GUI] select scans 'to segment' or 'to mesh' first\n")
            return

        if to_segment:
            segment(to_segment)

        if to_mesh:
            mesh_scans(to_mesh)

    def is_running(name):
        proc = PROCESSES.get(name)
        return proc is not None and proc.state() != QProcess.NotRunning

    def mesh_scans(scans):
        """mesh_batch.py for these scans; while a batch runs they wait and start after it."""

        scans = [s for s in scans if s in SCANS and state_of(s) in MESH_STATES and s not in MESHING and s not in MESH_QUEUE]

        if not scans:
            return

        if is_running("batch"):
            MESH_QUEUE.extend(scans)
            write_log(f"[GUI] meshing is already running, {', '.join(scans)} will start after it\n")
            update_hints()
            return

        args = ["mesh_batch.py", "scans=" + ",".join(scans)]

        # scans with an error redo their failed step
        if any(state_of(s) == "failed" for s in scans):
            args.append("retry=1")

        def finished():
            MESHING.clear()
            waiting = list(MESH_QUEUE)
            MESH_QUEUE.clear()
            update_hints()
            if waiting:
                mesh_scans(waiting)

        if start("batch", args, on_finish=finished):
            MESHING.update(scans)
            update_hints()

    def segment(todo, ask=True):

        from qtpy.QtWidgets import QMessageBox

        answer = QMessageBox.Yes if not ask else QMessageBox.question(
            window,
            "Segment scans",
            f"Segment {len(todo)} scan(s) on the GPUs of this node, then mesh them?\n\n" + "\n".join(todo[:15])
            + ("\n..." if len(todo) > 15 else "")
            + "\n\nThis takes a while per scan. Keep this window open until it is finished. "
              "Closing it stops the segmentation, and partial scans resume later. Meshing "
              "starts when the segmentation is done.",
        )

        if answer != QMessageBox.Yes:
            return

        queue_dir = mm.BASE_PATH / "scratch_cc" / QUEUE_DIR_NAME
        queue_dir.mkdir(parents=True, exist_ok=True)

        queue = queue_dir / f"queue_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        queue.write_text(f"# beamtime: {mm.BASE_PATH}\n" + "\n".join(todo) + "\n")

        write_log(f"[GUI] queue {queue} (log next to it)\n")

        started_on = mm.BASE_PATH

        def finished():
            # the list may hold another beamtime by now (switched) or have been re-read without a scan (renamed,
            # hidden as a height step): such scans are skipped (otherwise a KeyError after a
            # beamtime switch aborts the launcher, and with it the mesh GUIs it has started)
            gone = sorted(s for s in SEGMENTING if s not in SCANS)
            for scan in SEGMENTING:
                if scan in SCANS:
                    SCANS[scan]["seg"] = so.scan_status(scan)
            SEGMENTING.clear()
            refresh_states()
            if mm.BASE_PATH != started_on:
                write_log(f"[GUI] the segmentation ran on {started_on}, this window now shows {mm.BASE_PATH}: "
                          f"no automatic meshing. Switch back and use 1 Segment + mesh for the segmented scans\n")
                THEN_MESH.clear()
                return
            if gone:
                write_log(f"[GUI] no longer in the list (not meshed automatically): {', '.join(gone)}\n")
            # chained: the scans segmented completely go on to meshing (paused: THEN_MESH was emptied)
            ready = [s for s in sorted(THEN_MESH) if s in SCANS and state_of(s) in MESH_STATES]
            THEN_MESH.clear()
            if ready:
                write_log(f"[GUI] segmentation done, meshing {', '.join(ready)}\n")
                mesh_scans(ready)

        if start("segmentation", ["multigpu_segmentation_DoG_batch.py", str(queue)], on_finish=finished):
            SEGMENTING.update(todo)
            THEN_MESH.update(todo)
            fill_list()

    def publish_step(name, scans, active, step=None, then=None):
        """Starts splat_batch.py for these scans as process name (step: splat_batch's step, default the name);
        active: the set shown as running; then: a set that also holds the scans while running (THEN_SPLAT)."""

        if not scans:
            return

        if on_cluster.isChecked():
            submit_to_cluster(step or name, scans)
            return

        def finished():
            active.clear()
            if then is not None:
                then.clear()
            # re-reads the files: to splat / splats ready
            refresh_states()

        if start(name, ["splat_batch.py", f"step={step or name}", "scans=" + ",".join(scans)], on_finish=finished):
            active.update(scans)
            if then is not None:
                then.update(scans)
            fill_list()

    def submit_to_cluster(step, scans):
        """The step (look / render / splat / both) for these scans as one SLURM array job (cluster.py)."""

        from qtpy.QtWidgets import QMessageBox

        scans = [s for s in scans if s not in CLUSTER]
        if not scans:
            return

        s = sb.settings(mm.BASE_PATH)
        answer = QMessageBox.question(
            window, "GPU cluster",
            f"Send {len(scans)} scan(s) to the GPU cluster ({s['cluster_partition']}"
            + (f", {s['cluster_constraint']}" if str(s['cluster_constraint']).strip() else "")
            + f", at most {s['cluster_parallel']} at once, {s['cluster_time']} and {s['cluster_memory']} each)?\n\n"
            + "\n".join(scans[:15]) + ("\n..." if len(scans) > 15 else "")
            + f"\n\nStep: {step}. The jobs keep running when inclusio is closed. Pause cancels them.")
        if answer != QMessageBox.Yes:
            return

        try:
            job = cluster.submit(mm.BASE_PATH, step, scans, s)
        except (RuntimeError, OSError) as e:
            write_log(f"[CLUSTER] not submitted: {e}\n")
            QMessageBox.warning(window, "GPU cluster", f"Not submitted:\n\n{e}")
            return

        write_log(f"[CLUSTER] job {job}: {step} for {len(scans)} scan(s) ({', '.join(scans[:8])}"
                  f"{' ...' if len(scans) > 8 else ''}); logs in {mm.BASE_PATH / 'scratch_cc' / cluster.LOG_DIR}\n")
        refresh_states()

    def again_scans(scans):
        """Meshed scans with renders / splats or a chosen look, not rendering or splatting right now."""

        return [s for s in scans if state_of(s) == "done" and s not in PREVIEWING | RENDERING | SPLATTING | TESTING
                and s not in CLUSTER
                and (sb.has_renders(mm.BASE_PATH, s) or sb.chosen_subsurface(mm.BASE_PATH, s) is not None)]

    def render_again():

        from qtpy.QtWidgets import QMessageBox, QCheckBox

        scans = again_scans(selected_scans())

        if not scans:
            write_log("[GUI] select rendered / splatted scans (not rendering or splatting right now)\n")
            return

        def look_text(scan):
            value = sb.chosen_subsurface(mm.BASE_PATH, scan)
            return f"look {value:g}" if value is not None else "no look chosen"

        box = QMessageBox(window)
        box.setWindowTitle("Render again")
        box.setIcon(QMessageBox.Question)
        box.setText(
            f"Start renders and splats of {len(scans)} scan(s) over?\n\n"
            + "\n".join(f"{s}   ({look_text(s)})" for s in scans[:15]) + ("\n..." if len(scans) > 15 else "")
            + "\n\nTheir splat folder (renders, photos, splats) moves to segmentation/splat_previous/<time>/. "
              "Nothing is deleted. Then run Choose look if the look was dropped, 4 Render and 5 Splat.\n"
              "The render settings are the shared ones on the Visualization tab of the Settings."
        )
        choose = QCheckBox("Choose the look again (previews are kept)")
        choose.setChecked(True)
        box.setCheckBox(choose)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)

        if box.exec_() != QMessageBox.Yes:
            return

        for scan in scans:
            try:
                moved, dropped = sb.render_again(mm.BASE_PATH, scan, choose_look=choose.isChecked())
            except OSError as e:
                write_log(f"[GUI] {scan}: could not move the splat folder ({e})\n")
                continue
            write_log(f"[GUI] {scan}: " + (f"renders / splats moved to {moved.parent.name}/{moved.name}"
                                          if moved else "no renders to move")
                      + (f"; look {dropped:g} dropped, choose it again" if dropped is not None else "") + "\n")

        refresh_states()

    def previews_selected():
        publish_step("previews", [s for s in selected_scans() if stage_of(s) == "previews"], PREVIEWING, step="look")

    def render_selected():
        scans = [s for s in selected_scans() if stage_of(s) == "render"]
        if then_splat.isChecked():
            publish_step("render", scans, RENDERING, step="both", then=THEN_SPLAT)
        else:
            publish_step("render", scans, RENDERING)

    def splat_selected():
        publish_step("splat", [s for s in selected_scans() if stage_of(s) == "splat"], SPLATTING)

    # process name -> the scans it was started with
    RUN_SCANS = {"binning": BINNING, "segmentation": SEGMENTING, "batch": MESHING, "previews": PREVIEWING, "render": RENDERING,
                 "splat": SPLATTING,
                 "comparison": TESTING}

    RUN_NAMES = {"binning": "reco binning", "segmentation": "segmentation", "batch": "meshing", "previews": "look previews",
                 "render": "rendering (and splats, if ticked)", "splat": "splat training",
                 "comparison": "comparison render"}

    def runs_of(scans):
        """Running processes that work on any of these scans."""

        return [name for name, active in RUN_SCANS.items()
                if PROCESSES.get(name) is not None and PROCESSES[name].state() != QProcess.NotRunning
                and active & set(scans)]

    def pause():

        from qtpy.QtWidgets import QMessageBox

        sel = selected_scans()
        names = runs_of(sel)
        on_cluster_sel = [s for s in sel if s in CLUSTER]

        if not names and not on_cluster_sel:
            return

        lines = [f"GPU cluster: {len(on_cluster_sel)} scan(s) (their jobs are cancelled)"] if on_cluster_sel else []
        for name in names:
            others = sorted(RUN_SCANS[name] - set(sel))
            lines.append(f"{RUN_NAMES[name]}: {len(RUN_SCANS[name])} scan(s)"
                         + (f", also stops the unselected {', '.join(others[:6])}{' ...' if len(others) > 6 else ''}"
                            if others else ""))

        answer = QMessageBox.question(
            window, "Pause",
            "Stop these runs?\n\n" + "\n".join(lines)
            + "\n\nRestart them with their step button. Segmentation and rendering resume where they "
              "stopped. Meshing and splat training redo the scan they were on.",
        )

        if answer != QMessageBox.Yes:
            return

        if on_cluster_sel:
            message = cluster.cancel(mm.BASE_PATH, on_cluster_sel)
            write_log(f"[CLUSTER] cancelled: {', '.join(on_cluster_sel)}" + (f" ({message})" if message else "") + "\n")
            refresh_states()

        for name in names:
            proc = PROCESSES.get(name)
            if proc is not None and proc.state() != QProcess.NotRunning:
                write_log(f"[GUI] pausing the {RUN_NAMES[name]} ({len(RUN_SCANS[name])} scans)\n")
                # nothing chained after a pause (no meshing after a stopped segmentation, no waiting batch)
                if name == "segmentation":
                    THEN_MESH.clear()
                if name == "batch":
                    MESH_QUEUE.clear()
                kill_tree(proc)

    # one review / look gallery per beamtime (so a review still saving on one beamtime does not block the
    # review of another after switching)
    def review():
        start(f"review {mm.BASE_PATH.name}", ["mesh_review.py", f"beamtime={mm.BASE_PATH}"])

    def choose_look():
        start(f"look review {mm.BASE_PATH.name}", ["look_review.py", f"beamtime={mm.BASE_PATH}"])

    def view_saved():
        sel = selected_scans()
        if len(sel) == 1 and SCANS[sel[0]]["meshes"]:
            start("PLY viewer", ["view_meshes.py", sel[0]])

    def view_splats():

        from qtpy.QtGui import QCursor
        from qtpy.QtWidgets import QMenu

        sel = selected_scans()
        if len(sel) != 1:
            return

        scan = sel[0]
        tests = sb.tests_of(mm.BASE_PATH, scan)

        # with comparison renders: which splats
        extra = []
        if tests:
            menu = QMenu(window)
            choices = {}
            if SCANS[scan]["splats"]:
                choices[menu.addAction("Normal splats")] = []
            for test in reversed(tests):
                menu.addSeparator()
                choices[menu.addAction(f"Comparison {test}")] = [f"test={test}"]
                if SCANS[scan]["splats"]:
                    choices[menu.addAction(f"Comparison {test} next to the normal ones")] = [f"test={test}", "compare=1"]
            chosen = menu.exec_(QCursor.pos())
            if chosen is None:
                return
            extra = choices[chosen]
        elif not SCANS[scan]["splats"]:
            return

        # one viewer at a time: the next scan replaces it
        proc = PROCESSES.get("splat viewer")
        if proc is not None and proc.state() != QProcess.NotRunning:
            kill_tree(proc)
            proc.waitForFinished(3000)
        start("splat viewer", ["view_splats.py", scan, f"beamtime={mm.BASE_PATH}"] + extra)

    def comparison_render():

        from qtpy.QtWidgets import QDialog, QFormLayout, QDialogButtonBox, QSpinBox, QCheckBox

        sel = selected_scans()
        if len(sel) != 1 or not SCANS[sel[0]]["meshes"]:
            return

        scan = sel[0]
        shared = sb.settings(mm.BASE_PATH)

        dialog = QDialog(window)
        dialog.setWindowTitle(f"inclusio – Comparison render – {scan}")
        dialog.setMinimumWidth(460)
        form = QFormLayout(dialog)

        note = QLabel("Renders and splats this scan with other settings into its own folder, to compare in "
                      "View splats. The normal renders and splats are not touched. High settings are slow: "
                      "3072 px with 2048 samples takes minutes per image.")
        note.setWordWrap(True)
        note.setObjectName("hint")
        form.addRow(note)

        def spin(value, low, high, step):
            box = QSpinBox()
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setValue(int(value))
            return box

        # render setup: the normal one or a profile (render_views.PROFILES / train_splats.PROFILES)
        setup = QComboBox()
        setup.addItem("current setup", "")
        setup.addItem("v2 (50 mm, two camera shells, dome light, tuned Spirula settings)", "v2")
        setup.setToolTip("v2: 50 mm lens, cameras on two shells, dome light, tuned materials and Spirula "
                         "settings. Renders are deleted after training. Starts at 1500 cameras and 3072 px, "
                         "half of the full 3000 cameras at 4096 px.")
        size = spin(3072, 256, 8192, 256)
        samples = spin(2048, 1, 16384, 64)
        views = spin(shared["render_views"], 10, 6000, 10)
        fmt = QComboBox()
        fmt.addItems(["exr", "png"])
        fmt.setCurrentText(str(shared["render_format"]))
        geometry = QCheckBox("depth and normal maps")
        geometry.setChecked(sb.as_bool(shared["render_geometry"]))
        geometry.setToolTip("Blender writes a depth and a normal map per image, and Spirula trains with them. "
                            "For the amber they show the glass surface.")
        glass = QCheckBox("transparent glass (amber)")
        glass.setChecked(sb.as_bool(shared["render_transparent_glass"]))
        glass.setToolTip("The background seen through the amber becomes transparent. "
                         "This makes the look-through darker.")
        variant_boxes = {v: QCheckBox(v.replace("_", " ")) for v in sb.variants_of(mm.BASE_PATH, scan)}
        for box in variant_boxes.values():
            box.setChecked(True)
        name = QLineEdit()
        name.setToolTip("Folder name in segmentation/splat_tests. An existing name continues that test, "
                        "or renders anew if the settings differ.")

        def suggest():
            if setup.currentData():
                name.setText(f"{setup.currentData()}_{size.value()}px_{samples.value()}s_{views.value()}v")
                return
            name.setText(f"{size.value()}px_{samples.value()}s" + ("" if views.value() == int(shared["render_views"])
                                                                   else f"_{views.value()}v")
                         + ("_depth" if geometry.isChecked() else "") + ("_glass" if glass.isChecked() else ""))

        def setup_changed():
            v2 = bool(setup.currentData())
            if v2:
                # starting point: half of the reference setup's 3000 cameras, 3072 instead of 4096 px
                size.setValue(3072)
                samples.setValue(512)
                views.setValue(1500)
                fmt.setCurrentText("exr")
                geometry.setChecked(True)
                glass.setChecked(False)
            for box in (geometry, glass, fmt):
                box.setEnabled(not v2)
            suggest()

        setup.currentIndexChanged.connect(lambda _: setup_changed())

        for box in (size, samples, views):
            box.valueChanged.connect(lambda _: suggest())
        geometry.toggled.connect(lambda _: suggest())
        glass.toggled.connect(lambda _: suggest())
        suggest()

        form.addRow("Setup", setup)
        form.addRow("Image size (pixels)", size)
        form.addRow("Samples", samples)
        form.addRow("Cameras", views)
        form.addRow("Image format", fmt)
        form.addRow("", geometry)
        form.addRow("", glass)
        for box in variant_boxes.values():
            form.addRow("", box)
        form.addRow("Name", name)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Render and splat")
        form.addRow(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)

        if dialog.exec_() != QDialog.Accepted:
            return

        variants = [v for v, box in variant_boxes.items() if box.isChecked()]
        test = "".join(c if c.isalnum() or c in "-_." else "_" for c in name.text().strip())

        if not variants or not test:
            write_log("[GUI] comparison render: choose at least one variant and a name\n")
            return

        if is_running("render") or is_running("splat"):
            write_log("[GUI] note: a normal render or splat run shares the GPUs, both will be slower\n")

        def finished():
            TESTING.clear()
            update_hints()

        if start("comparison", ["splat_batch.py", "step=both", f"scans={scan}", f"test={test}",
                                f"size={size.value()}", f"samples={samples.value()}", f"views={views.value()}",
                                f"format={fmt.currentText()}", f"variants={','.join(variants)}",
                                f"geometry={int(geometry.isChecked())}",
                                f"transparent_glass={int(glass.isChecked())}",
                                f"profile={setup.currentData()}"],
                 on_finish=finished):
            TESTING.add(scan)
            update_hints()

    def mesh_gui():
        sel = selected_scans()
        if not sel:
            write_log("[GUI] select a scan first\n")
            return
        # one mesh GUI per scan: several scans can be open at once (the next one loads while you work in another);
        # the same scan twice is refused (both would save its paint)
        start(f"mesh GUI {mm.BASE_PATH.name} {sel[0]}", ["make_meshes.py", sel[0]])

    def open_settings(tab=None):

        from qtpy.QtWidgets import (
            QDialog, QFormLayout, QDialogButtonBox, QSpinBox, QDoubleSpinBox, QFileDialog, QMessageBox, QTabWidget,
            QCheckBox, QTableWidget, QTableWidgetItem,
        )

        dialog = QDialog(window)
        dialog.setWindowTitle("inclusio – Settings")
        dialog.resize(640, 0)

        outer = QVBoxLayout(dialog)
        outer.setSpacing(10)

        # one tab per topic (a single column does not fit on smaller screens, e.g. remote desktops)
        tabs = QTabWidget()
        outer.addWidget(tabs)
        current = []

        def page(title, note=None):
            widget = QWidget()
            box = QVBoxLayout(widget)
            box.setSpacing(10)
            if note:
                hint = QLabel(note)
                hint.setObjectName("hint")
                hint.setWordWrap(True)
                box.addWidget(hint)
            tabs.addTab(widget, title)
            current[:] = [box]
            return box

        def section(title, note=None):
            box = current[0]
            label = QLabel(title)
            label.setObjectName("section")
            box.addWidget(label)
            if note:
                hint = QLabel(note)
                hint.setObjectName("hint")
                hint.setWordWrap(True)
                box.addWidget(hint)
            form = QFormLayout()
            box.addLayout(form)
            return form

        def spin(value, low, high, step=1, tip=""):
            box = QSpinBox()
            box.setRange(low, high)
            box.setSingleStep(step)
            box.setValue(int(value))
            box.setToolTip(tip)
            return box

        # personal: beamtime
        page("Beamtime")
        form = section("YOUR BEAMTIMES", "Only for you (stored in ~/.ambcat_user.json). Switch between them in "
                                         "the list at the top of the window. The launcher, meshing, review and "
                                         "mesh GUI all use the one chosen there. Double-click an alias to "
                                         "name a beamtime.")
        beam_table = QTableWidget(0, 2)
        beam_table.setHorizontalHeaderLabels(["alias", "folder"])
        beam_table.horizontalHeader().setStretchLastSection(True)
        beam_table.verticalHeader().setVisible(False)
        beam_table.setSelectionBehavior(QTableWidget.SelectRows)
        beam_table.setMinimumHeight(160)

        def fit_beam_table():
            # as tall as its rows, up to BEAM_TABLE_ROWS (with a fixed height of ~5 rows a sixth
            # beamtime would be half hidden below the edge and look as if it could not be added)
            rows = beam_table.rowCount()
            row_h = beam_table.verticalHeader().defaultSectionSize()
            shown = min(max(rows, 4), BEAM_TABLE_ROWS)
            beam_table.setFixedHeight(beam_table.horizontalHeader().height() + shown * row_h
                                      + 2 * beam_table.frameWidth() + 2)

        def add_beam_row(path, alias=""):
            r = beam_table.rowCount()
            beam_table.insertRow(r)
            beam_table.setItem(r, 0, QTableWidgetItem(alias))
            folder = QTableWidgetItem(str(path))
            folder.setFlags(folder.flags() & ~Qt.ItemIsEditable)
            folder.setToolTip(str(path) + ("  (current)" if Path(path) == mm.BASE_PATH else ""))
            if Path(path) == mm.BASE_PATH:
                f = folder.font()
                f.setBold(True)
                folder.setFont(f)
            beam_table.setItem(r, 1, folder)

        for b in ms.user_beamtimes(mm.BASE_PATH):
            add_beam_row(b["path"], b["alias"])
        beam_table.resizeColumnToContents(0)
        beam_table.setColumnWidth(0, max(140, beam_table.columnWidth(0)))
        fit_beam_table()

        def add_beamtime():
            path = QFileDialog.getExistingDirectory(dialog, "Beamtime folder (holds processed/)",
                                                    str(mm.BASE_PATH.parent))
            if not path:
                return
            if not (Path(path) / "processed").is_dir():
                QMessageBox.warning(dialog, "Settings", f"{path} has no processed/ folder")
                return
            if any(beam_table.item(r, 1).text() == path for r in range(beam_table.rowCount())):
                return
            add_beam_row(path)
            fit_beam_table()
            beam_table.scrollToBottom()
            beam_table.editItem(beam_table.item(beam_table.rowCount() - 1, 0))

        def remove_beamtime():
            for r in sorted({i.row() for i in beam_table.selectedIndexes()}, reverse=True):
                if Path(beam_table.item(r, 1).text()) == mm.BASE_PATH:
                    QMessageBox.information(dialog, "Settings", "The current beamtime cannot be removed. Switch to "
                                                                "another one first in the list at the top.")
                    continue
                beam_table.removeRow(r)
            fit_beam_table()

        beam_buttons = QHBoxLayout()
        add_beam = QPushButton("Add beamtime...")
        remove_beam = QPushButton("Remove selected")
        add_beam.clicked.connect(add_beamtime)
        remove_beam.clicked.connect(remove_beamtime)
        beam_buttons.addWidget(add_beam)
        beam_buttons.addWidget(remove_beam)
        beam_buttons.addStretch(1)
        form.addRow(beam_table)
        form.addRow(beam_buttons)

        # shared defaults
        defaults = {**mb.CODE_DEFAULTS, **sb.DEFAULTS}
        v = {**defaults, **ms.read_settings(mm.BASE_PATH)}

        # shared: where the reconstructed slices of this beamtime are
        form = section(f"RECONSTRUCTED SLICES OF {mm.BASE_PATH.name}",
                       "Shared: for everyone on this beamtime. Empty = automatic: "
                       + ", then ".join(ms.RECO_PATTERNS) + ". If several folders match, the one with the "
                       "most tifs is used.")
        reco_edit = QLineEdit(v["reco_folder"])
        reco_edit.setPlaceholderText("automatic")
        reco_edit.setToolTip("Folder below processed/<scan>/ with the slices to segment, e.g. "
                             "reco_phase/tie_regPar_p00p00/float_rawBin2. * is allowed. Empty = automatic.")
        form.addRow("Reco folder", reco_edit)

        shared_note = (f"Shared: for everyone working on {mm.BASE_PATH.name} (stored in processed/{ms.SETTINGS_NAME}). "
                       "The scripts read these when they start.")

        page("Inclusion", shared_note)
        form = section("PREVIEWS  (iso sweep)")
        volume_box = QComboBox()
        volume_box.addItems([n for n in mm.VOLUMES if n != "amber_mask"])
        volume_box.setCurrentText(v["preview_volume"])
        form.addRow("Volume", volume_box)
        preview_binning = spin(v["preview_binning"], 1, 16, tip="binning of the previews (iso sweep)")
        form.addRow("Binning", preview_binning)
        isos_edit = QLineEdit(", ".join(str(i) for i in v["preview_isos"]))
        isos_edit.setToolTip("isos of the previews, comma separated")
        form.addRow("Isos", isos_edit)
        proposed = spin(v["proposed_iso"], 0, 255, tip="the preview closest to this iso is proposed "
                                                       "(unless parts break off below it)")
        form.addRow("Proposed iso", proposed)
        preview_sheets = spin(v["preview_sheets"], 0, 400, 8,
                              tip="Cuts large flat sheets, such as amber flow lines stuck to the animal, off the "
                                  "inclusion in the previews and the PLY. The value is the sheet scale in voxels "
                                  "(80 worked on cenak_100), 0 = off. Adds ~15 s per preview iso. The mesh GUI can "
                                  "switch it per scan.")
        preview_sheets.setSpecialValueText("off")
        form.addRow("Remove flat sheets", preview_sheets)
        protect_min = spin(v["protect_min_voxels"], 0, 10 ** 8, 100,
                           tip="Separate pieces touching the green (protect) paint are kept only from this size "
                               "on, in voxels at full resolution (1000 = 10 x 10 x 10). This drops noise specks "
                               "inside the green brush. 0 = keep every piece.")
        form.addRow("Protected pieces from (voxels)", protect_min)

        form = section("PLY")
        incl_binning = spin(v["incluse_binning"], 1, 16)
        form.addRow("Binning", incl_binning)
        incl_smooth = spin(v["incluse_smoothing"], 0, 200, tip="smoothing iterations, 0 = off")
        form.addRow("Smoothing", incl_smooth)
        incl_keep = QDoubleSpinBox()
        incl_keep.setRange(0.05, 1.0)
        incl_keep.setSingleStep(0.05)
        incl_keep.setValue(float(v["incluse_triangles"] or 1.0))
        incl_keep.setToolTip("share of the triangles kept by the decimation (1 = full mesh)")
        form.addRow("Triangles kept (share)", incl_keep)

        page("Amber", shared_note)
        form = section("PLY")
        amber_iso = spin(v["amber_iso"], 0, 255, tip="Amber is grey 64 and air 0, so 32 is halfway")
        form.addRow("Iso", amber_iso)
        amber_binning = spin(v["amber_binning"], 1, 16)
        form.addRow("Binning", amber_binning)
        amber_smooth = spin(v["amber_smoothing"], 0, 200, tip="smoothing iterations, 0 = off")
        form.addRow("Smoothing", amber_smooth)
        amber_tri = spin(v["amber_triangles"], 10_000, 50_000_000, 50_000, tip="triangles of the written amber PLY")
        form.addRow("Triangles", amber_tri)
        amber_cav = spin(v["amber_cavity_voxels"], 0, 100_000_000, 1000,
                         tip="Closed holes smaller than this (voxels) are filled, e.g. noise pockets")
        form.addRow("Fill cavities below (voxels)", amber_cav)
        amber_open = spin(v["amber_opening_voxels"], 0, 64, tip="removes spikes and flakes thinner than ~2 x this")
        form.addRow("Remove thin parts (voxels)", amber_open)

        page("Visualization", shared_note)
        form = section("RENDERING  (steps 3 look previews, 4 render)")
        current[0].itemAt(current[0].count() - 2).widget().setToolTip(
            "Blender renders of the saved PLYs, from cameras spread evenly around the object. "
            "Changing cameras or image size re-renders scans that are not complete yet."
        )
        render_views = spin(v["render_views"], 10, 2000, 10, tip="number of camera views per variant")
        form.addRow("Cameras", render_views)
        render_size = spin(v["render_size"], 256, 4096, 256, tip="width = height of the images (pixels)")
        form.addRow("Image size (pixels)", render_size)
        render_samples = spin(v["render_samples"], 1, 4096, 16, tip="Cycles samples per pixel (more = less noise)")
        form.addRow("Samples", render_samples)
        format_box = QComboBox()
        format_box.addItems(["exr", "png"])
        format_box.setCurrentText(str(v["render_format"]))
        format_box.setToolTip("exr: linear light values. The training turns them into screen colours with an "
                              "ACES curve like Blender's. png: the ACES look is baked in. Changing it "
                              "renders again.")
        form.addRow("Image format", format_box)
        geometry_box = QCheckBox("Depth and normal maps")
        geometry_box.setChecked(sb.as_bool(v["render_geometry"]))
        geometry_box.setToolTip("Blender also writes a depth and a normal map per image, and Spirula trains "
                                "with them. For the amber they describe the glass surface. Try a comparison "
                                "render first. Scans already rendered only get maps with Render again.")
        form.addRow("", geometry_box)
        glass_box = QCheckBox("Transparent glass (amber)")
        glass_box.setChecked(sb.as_bool(v["render_transparent_glass"]))
        glass_box.setToolTip("The background seen through the amber becomes transparent instead of showing "
                             "the environment photo. This makes the amber look grey. "
                             "Changing it renders the amber variant "
                             "again.")
        form.addRow("", glass_box)
        blender_edit = QLineEdit(str(v["blender_path"]))
        blender_edit.setToolTip("the Blender executable on Maxwell")
        form.addRow("Blender", blender_edit)

        form = section("SPLATS  (step 5, Spirula Studio, one variant per GPU)")
        preset_box = QComboBox()
        preset_box.addItems(["synthetic", "centered-object", "3dgs"])
        preset_box.setCurrentText(str(v["splat_preset"]))
        preset_box.setToolTip("synthetic: rendered images with constant exposure (our case)")
        form.addRow("Preset", preset_box)
        quality_box = QComboBox()
        quality_box.addItems(["low", "medium", "high", "ultra"])
        quality_box.setCurrentText(str(v["splat_quality"]))
        form.addRow("Quality", quality_box)
        splat_iter = spin(v["splat_iterations"], 0, 1_000_000, 1000, tip="training steps, 0 = what preset and quality give")
        form.addRow("Iterations (0 = default)", splat_iter)
        depth_weight = QDoubleSpinBox()
        depth_weight.setDecimals(3)
        depth_weight.setRange(0.0, 1.0)
        depth_weight.setSingleStep(0.01)
        depth_weight.setValue(float(v["splat_depth_weight"]))
        depth_weight.setToolTip("Only with depth maps: weight of Spirula's depth loss. 0 = maps not used. "
                                "Spirula's default is 0.05.")
        form.addRow("Depth map weight", depth_weight)
        normal_weight = QDoubleSpinBox()
        normal_weight.setDecimals(3)
        normal_weight.setRange(0.0, 1.0)
        normal_weight.setSingleStep(0.005)
        normal_weight.setValue(float(v["splat_normal_weight"]))
        normal_weight.setToolTip("Only with normal maps: weight of Spirula's normal loss. Spirula's default is 0.01.")
        form.addRow("Normal map weight", normal_weight)

        form = section("GPU CLUSTER  (when 'on the GPU cluster' is ticked)")
        cl_partition = QLineEdit(str(v["cluster_partition"]))
        cl_partition.setToolTip("SLURM partition. On allgpu, the shared GPU nodes, jobs may be preempted and "
                                "are then requeued.")
        form.addRow("Partition", cl_partition)
        cl_constraint = QLineEdit(str(v["cluster_constraint"]))
        cl_constraint.setToolTip("GPU type as node features, e.g. A100|H100. Maxwell selects GPUs this way, "
                                 "not with --gres. Empty = any GPU node of the partition.")
        form.addRow("GPU type (constraint)", cl_constraint)
        cl_time = QLineEdit(str(v["cluster_time"]))
        cl_time.setToolTip("time limit per scan, days-hours:minutes:seconds")
        form.addRow("Time per scan", cl_time)
        cl_memory = QLineEdit(str(v["cluster_memory"]))
        cl_memory.setToolTip("memory per scan, e.g. 128G")
        form.addRow("Memory per scan", cl_memory)
        cl_parallel = spin(v["cluster_parallel"], 1, 200, tip="scans (= GPU nodes) at the same time")
        form.addRow("Scans at once", cl_parallel)

        # imprint
        about = page("About")
        about_label = QLabel(about_html())
        about_label.setWordWrap(True)
        about_label.setTextFormat(Qt.RichText)
        about_label.setOpenExternalLinks(True)
        about_label.setTextInteractionFlags(Qt.TextBrowserInteraction)
        about.addWidget(about_label)

        for i in range(tabs.count()):
            tabs.widget(i).layout().addStretch(1)

        # as high as the tallest tab (otherwise Qt squeezes the rows of wrapped notes)
        tabs.setMinimumHeight(max(tabs.widget(i).sizeHint().height() for i in range(tabs.count()))
                              + tabs.tabBar().sizeHint().height() + 30)

        if tab is not None:
            tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index(tab))

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        defaults_button = buttons.addButton("Reset shared settings", QDialogButtonBox.ResetRole)
        outer.addWidget(buttons)

        def values():
            isos = sorted({int(x) for x in isos_edit.text().replace(";", ",").split(",") if x.strip()})
            keep = round(incl_keep.value(), 2)
            return dict(
                reco_folder=ms.reco_pattern(reco_edit.text()),
                preview_volume=volume_box.currentText(),
                preview_binning=preview_binning.value(),
                preview_isos=isos,
                proposed_iso=proposed.value(),
                preview_sheets=preview_sheets.value(),
                protect_min_voxels=protect_min.value(),
                incluse_binning=incl_binning.value(),
                incluse_smoothing=incl_smooth.value(),
                incluse_triangles=None if keep >= 1.0 else keep,
                amber_iso=amber_iso.value(),
                amber_binning=amber_binning.value(),
                amber_smoothing=amber_smooth.value(),
                amber_triangles=amber_tri.value(),
                amber_cavity_voxels=amber_cav.value(),
                amber_opening_voxels=amber_open.value(),
                render_views=render_views.value(),
                render_size=render_size.value(),
                render_samples=render_samples.value(),
                render_format=format_box.currentText(),
                render_geometry=geometry_box.isChecked(),
                render_transparent_glass=glass_box.isChecked(),
                blender_path=blender_edit.text().strip() or sb.DEFAULTS["blender_path"],
                splat_preset=preset_box.currentText(),
                splat_quality=quality_box.currentText(),
                splat_iterations=splat_iter.value(),
                splat_depth_weight=round(depth_weight.value(), 4),
                splat_normal_weight=round(normal_weight.value(), 4),
                cluster_partition=cl_partition.text().strip() or sb.DEFAULTS["cluster_partition"],
                cluster_constraint=cl_constraint.text().strip(),
                cluster_time=cl_time.text().strip() or sb.DEFAULTS["cluster_time"],
                cluster_memory=cl_memory.text().strip() or sb.DEFAULTS["cluster_memory"],
                cluster_parallel=cl_parallel.value(),
            )

        def save():

            try:
                new = values()
            except ValueError:
                QMessageBox.warning(dialog, "Settings", "Isos: whole numbers separated by commas")
                return

            # personal: the saved beamtimes with their aliases
            saved = [dict(path=beam_table.item(r, 1).text(), alias=(beam_table.item(r, 0).text() or "").strip())
                     for r in range(beam_table.rowCount())]
            if saved != ms.user_beamtimes(mm.BASE_PATH):
                ms.write_user(beamtimes=saved, beamtime=str(mm.BASE_PATH))
                write_log(f"[GUI] your beamtimes: {', '.join(ms.beamtime_label(b) for b in saved)}\n")

            # only the values that differ from the built-in ones go into the shared file
            shared = {k: x for k, x in new.items() if x != defaults[k]}
            if shared != ms.read_settings(mm.BASE_PATH):
                ms.write_settings(mm.BASE_PATH, shared)
                write_log(f"[GUI] shared settings of {mm.BASE_PATH.name} saved\n")

            dialog.accept()
            reload()

        def back_to_defaults():
            answer = QMessageBox.question(dialog, "Settings", f"Reset the shared settings of {mm.BASE_PATH.name} to "
                                                              "the built-in defaults for everyone?")
            if answer == QMessageBox.Yes:
                ms.write_settings(mm.BASE_PATH, {})
                write_log(f"[GUI] shared settings of {mm.BASE_PATH.name} back to the defaults\n")
                dialog.accept()
                reload()

        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        defaults_button.clicked.connect(back_to_defaults)

        dialog.exec_()

    def fill_beamtimes():
        """The header's beamtime list (saved beamtimes, the current one selected)."""

        beamtime_box.blockSignals(True)
        beamtime_box.clear()
        for b in ms.user_beamtimes(mm.BASE_PATH):
            beamtime_box.addItem(ms.beamtime_label(b), b["path"])
            beamtime_box.setItemData(beamtime_box.count() - 1, b["path"], Qt.ToolTipRole)
        beamtime_box.setCurrentIndex(max(0, beamtime_box.findData(str(mm.BASE_PATH))))
        beamtime_box.blockSignals(False)

    def switch_beamtime(path):
        """Work on another beamtime (the header's list or Settings)."""

        from qtpy.QtWidgets import QMessageBox

        path = Path(path)

        if path == mm.BASE_PATH:
            return

        why = ms.beamtime_problem(path)
        if why:
            QMessageBox.warning(window, "Beamtime", f"{path} cannot be used:\n\n{why}")
            fill_beamtimes()
            return

        running = [name for name, proc in PROCESSES.items() if proc.state() != QProcess.NotRunning]
        if running:
            write_log(f"[GUI] still running: {', '.join(running)}. They go on. Switch back to see their scans or "
                      "pause them\n")

        ms.write_user(beamtime=str(path))
        mm.BASE_PATH = path
        write_log(f"[GUI] your beamtime is now {path}\n")
        reload()

    beamtime_box.activated.connect(lambda i: switch_beamtime(beamtime_box.itemData(i)))
    fill_beamtimes()

    def reload():
        # beamtime may have changed (header list or settings)
        fill_beamtimes()
        window.setWindowTitle(f"inclusio – {mm.BASE_PATH.name} – {ms.this_host()}")
        # shared defaults of the beamtime (amber iso column, ...)
        mb.apply_settings()
        load_scans()
        # also reads the PLY versions
        refresh_states()

    def reset_scans(scans):
        """Scans Reset acts on: segmented, or partly segmented (chunks in scratch_cc), not hidden."""

        return [s for s in scans if s not in HIDDEN
                and (segmented(s) or SCANS[s]["seg"]["status"] == "partial" or s in SEGMENTING)]

    def reset():

        from qtpy.QtWidgets import QMessageBox, QCheckBox

        sel = reset_scans(selected_scans())

        if not sel:
            write_log("[GUI] select the (segmented) scans to reset first\n")
            return

        batch = PROCESSES.get("batch")

        if batch is not None and batch.state() != QProcess.NotRunning:
            write_log("[GUI] meshing is running, stop it or wait before resetting\n")
            return

        segmenting = sorted(set(sel) & SEGMENTING)

        if segmenting:
            write_log("[GUI] being segmented right now, pause the segmentation first: " + ", ".join(segmenting) + "\n")
            return

        # a mesh batch / trials of another window or server on the scan
        own = [pr.processId() for pr in PROCESSES.values() if pr.state() != QProcess.NotRunning]
        busy = {s: ms.busy_elsewhere(ms.read_status(mm.BASE_PATH, s), own_pids=own) for s in sel}
        busy = {s: b for s, b in busy.items() if b}

        if busy:
            write_log("[GUI] busy elsewhere, not reset: "
                      + "; ".join(f"{s} ({ms.busy_text(b)})" for s, b in busy.items()) + "\n")
            return

        sizes = {s: ms.segmentation_size(mm.BASE_PATH, s) for s in sel}
        total = sum(size for _, size in sizes.values())

        box = QMessageBox(window)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Reset scans")
        box.setText(
            f"Reset {len(sel)} scan(s)?\n\n" + "\n".join(sel[:15]) + ("\n..." if len(sel) > 15 else "")
            + "\n\nThe mesh status is kept as a backup file. PLYs, their versions, "
              "paint, bubbles, cylinder and sheet settings stay.\n\n"
              "The chosen look is dropped too. After new meshes, the scan needs 3 Look previews "
              "and Choose look again.\n\n"
              "With the box ticked, the segmentation is deleted as well. Only the folders inclusio writes in "
              "scratch_cc/<scan> are removed: " + ", ".join(ms.SEGMENTATION_DIRS) + f" ({total / 1e9:.1f} GB). "
              "The scans go to 'to segment' and "
              "1 Segment + mesh segments and meshes them again. Without it they go to 'to mesh'."
        )
        also_seg = QCheckBox("Also delete the segmentation")
        also_seg.setChecked(True)
        box.setCheckBox(also_seg)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.No)

        if box.exec_() != QMessageBox.Yes:
            return

        with_seg = also_seg.isChecked()

        for scan in sel:
            # no chained meshing of a scan that is about to lose its chunks
            THEN_MESH.discard(scan)
            if scan in MESH_QUEUE:
                MESH_QUEUE.remove(scan)

            backup = ms.reset_status(mm.BASE_PATH, scan)
            look = sb.forget_look(mm.BASE_PATH, scan)
            line = f"[GUI] {scan} reset" + (f" (old status: {backup.name})" if backup else " (had no status)")

            if with_seg:
                try:
                    n, size, left = ms.delete_segmentation(mm.BASE_PATH, scan)
                    line += f"; segmentation deleted ({n} files, {size / 1e9:.1f} GB)"
                    if left:
                        line += (f"; NOT deleted, not made by inclusio, still in scratch_cc/{scan}: "
                                 + ", ".join(left[:10]) + (" ..." if len(left) > 10 else ""))
                except OSError as e:
                    line += f"; segmentation NOT (fully) deleted: {e}"
                # chunk counts of the scan again (cheap, unlike re-reading all scans)
                try:
                    SCANS[scan]["seg"].update(so.scan_status(scan))
                except Exception as e:
                    line += f" (status not re-read: {e}; F5 reloads)"

            write_log(line + ("; look choice dropped" if look else "") + "\n")

        refresh_states()

    def bin_targets(scans):
        """Scans Bin reco... acts on: reconstructed, not a height step waiting for stitching, nothing running on them."""

        return [s for s in scans if s in SCANS and s not in HIDDEN and s not in MESHING and s not in MESH_QUEUE
                and state_of(s) not in ("stitch", "subscan", "split", "no reco", "raw only", "segmenting", "binning")
                and SCANS[s]["seg"].get("n_slices")]

    def bin_reco():

        from qtpy.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QComboBox as Combo, QCheckBox as Check

        sel = bin_targets(selected_scans())

        if not sel:
            write_log("[GUI] select reconstructed scans first (not while they are segmented or meshed)\n")
            return

        if is_running("binning"):
            write_log("[GUI] a binning is already running. Start these when it is done\n")
            return

        own = [pr.processId() for pr in PROCESSES.values() if pr.state() != QProcess.NotRunning]
        busy = {s: ms.busy_elsewhere(ms.read_status(mm.BASE_PATH, s), own_pids=own) for s in sel}
        busy = {s: b for s, b in busy.items() if b}
        if busy:
            write_log("[GUI] busy elsewhere, not binned: "
                      + "; ".join(f"{s} ({ms.busy_text(b)})" for s, b in busy.items()) + "\n")
            return

        # what each scan has now (header of its first original slice)
        lines = []
        for scan in sel:
            info = ms.binned_info(mm.BASE_PATH, scan)
            reco = ms.find_reco(mm.BASE_PATH, scan, binned=False)
            try:
                import tifffile
                first = sorted(reco["path"].glob("*.tif"))[0]
                with tifffile.TiffFile(first) as tif:
                    page = tif.pages[0]
                    shape, item = page.shape, page.dtype.itemsize
                size = f"{reco['n_slices']} slices {shape[0]} x {shape[1]}, " \
                       f"{reco['n_slices'] * shape[0] * shape[1] * item / 1e12:.2f} TB"
            except Exception:
                shape, size = None, f"{reco['n_slices']} slices"
            now = (f"; binned x{info.get('factor')} now" + ("" if info.get("done") else " (unfinished)")) if info else ""
            lines.append((scan, shape, reco["n_slices"],
                          f"{scan}: {reco['path'].relative_to(mm.BASE_PATH / 'processed' / scan)}, {size}{now}"))

        dialog = QDialog(window)
        dialog.setWindowTitle("Bin reco")
        form = QFormLayout(dialog)

        text = QLabel()
        text.setWordWrap(True)
        form.addRow(text)

        factor_box = Combo()
        for f in (2, 3, 4, 6, 8):
            factor_box.addItem(f"{f} x {f} x {f}", f)
        factor_box.addItem("original reco (undo the binning)", 0)
        factor_box.setCurrentIndex(2)
        form.addRow("Binning", factor_box)

        then_seg = Check("then segment and mesh them (1 Segment + mesh)")
        then_seg.setChecked(True)
        form.addRow(then_seg)

        def describe():
            f = factor_box.currentData()
            rows = []
            for scan, shape, n, line in lines[:12]:
                if f and shape:
                    line += f"  ->  {n // f} slices {shape[0] // f} x {shape[1] // f}"
                rows.append(line)
            text.setText(
                ("Binned copy of the reco, segmented from then on:" if f else
                 "Back to the original reco (the binned copy is deleted):") + "\n\n" + "\n".join(rows)
                + ("\n..." if len(lines) > 12 else "")
                + "\n\nWhen it is done, everything made from the old reco no longer fits. The segmentation "
                  "and look previews are deleted and the mesh status is reset, with a backup. Paint, bubbles, "
                  "cylinder and sheets move to "
                  "segmentation/hand_work_before_binning_<time>/. PLYs stay until new ones are written.\n\n"
                  "Reading the whole reco takes about an hour for a 3 TB scan. Keep this window open. "
                  "Settings in voxels, such as the sheet scale, are physically larger on binned data."
            )
        factor_box.currentIndexChanged.connect(describe)
        describe()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Start")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec_() != QDialog.Accepted:
            return

        factor = factor_box.currentData()
        chain = then_seg.isChecked()
        started_on = mm.BASE_PATH
        args = ["bin_reco.py", "scans=" + ",".join(sel)] + ([f"factor={factor}"] if factor else ["undo=1"])

        def finished():
            for scan in BINNING:
                if scan in SCANS:
                    try:
                        SCANS[scan]["seg"].update(so.scan_status(scan))
                    except Exception as e:
                        write_log(f"[GUI] {scan}: segmentation state not re-read ({e}); F5 reloads\n")
            scans = sorted(s for s in BINNING if s in SCANS)
            BINNING.clear()
            refresh_states()
            if not chain or mm.BASE_PATH != started_on:
                return
            ready = [s for s in scans if state_of(s) in ("unsegmented", "partial")]
            if not ready:
                return
            if is_running("segmentation"):
                write_log(f"[GUI] a segmentation runs already: start 1 Segment + mesh for {', '.join(ready)} "
                          f"when it is done\n")
                return
            write_log(f"[GUI] binning done, segmenting {', '.join(ready)}\n")
            segment(ready, ask=False)

        # nothing chained behind the old reco any more
        for scan in sel:
            THEN_MESH.discard(scan)

        if start("binning", args, on_finish=finished):
            BINNING.update(sel)
            fill_list()
            update_hints()

    def back_scans(scans):
        """Finished scans with their chunks that nothing works on right now."""

        return [s for s in scans if state_of(s) == "done" and has_chunks(s) and s not in CLUSTER
                and s not in PREVIEWING | RENDERING | SPLATTING | TESTING | MESHING]

    def back_to_review():

        from qtpy.QtWidgets import QMessageBox

        sel = selected_scans()
        scans = back_scans(sel)
        no_chunks = [s for s in sel if chunks_gone(s)]

        if no_chunks:
            write_log(f"[GUI] no segmentation chunks any more (segment them again first): {', '.join(no_chunks)}\n")

        if not scans:
            return

        answer = QMessageBox.question(
            window, "Back to review",
            f"Put {len(scans)} finished scan(s) back into the review?\n\n" + "\n".join(scans[:15])
            + ("\n..." if len(scans) > 15 else "")
            + "\n\nThey keep their previews and iso. In the review, G opens the mesh GUI to paint away what is "
              "left, and Save and exit writes new PLYs. The old ones are kept as an earlier version. "
              "Redo the renders and splats afterwards with 4 Render and 5 Splat.")

        if answer != QMessageBox.Yes:
            return

        for scan in scans:
            ms.update_status(mm.BASE_PATH, scan, state="proposed", note="back to review (launcher)",
                             new_previews=None)
            write_log(f"[GUI] {scan}: back to review\n")

        refresh_states()

    def mark_done():

        from qtpy.QtWidgets import QMessageBox

        scans = [s for s in selected_scans()
                 if segmented(s) and SCANS[s]["meshes"] and state_of(s) not in ("done", "hidden")]

        if not scans:
            write_log("[GUI] select scans that have PLYs and are not finished yet\n")
            return

        answer = QMessageBox.question(
            window,
            "Mark as finished",
            f"Set {len(scans)} scan(s) to 'finished'?\n\n"
            + "\n".join(f"{s}   ({', '.join(SCANS[s]['meshes'])})" for s in scans[:15])
            + "\n\nThe PLYs are kept as they are; meshing leaves these scans alone.",
        )

        if answer != QMessageBox.Yes:
            return

        for scan in scans:
            ms.update_status(mm.BASE_PATH, scan, state="done",
                             note=f"marked done in the launcher (PLYs: {', '.join(SCANS[scan]['meshes'])})")
            write_log(f"[GUI] {scan} marked finished\n")

        refresh_states()

    def hold():

        from qtpy.QtWidgets import QInputDialog

        sel = selected_scans()

        if not sel:
            return

        if all(s in ON_HOLD for s in sel):

            ms.set_on_hold(mm.BASE_PATH, sel, None)
            write_log(f"[GUI] unflagged: {', '.join(sel)}\n")

        else:

            scans = [s for s in sel if s not in ON_HOLD and s not in HIDDEN]

            if not scans:
                return

            reason, ok = QInputDialog.getText(
                window,
                "Flag scans",
                f"Flag {len(scans)} scan(s)?\n"
                "Paint mode, the review and the mesh batch skip them until unflagged.\n"
                "Reason (shown in the list, e.g. empty scan):",
                text="",
            )

            if not ok:
                return

            ms.set_on_hold(mm.BASE_PATH, scans, reason.strip() or "flagged")
            write_log(f"[GUI] flagged ({reason.strip()}): {', '.join(scans)}\n")

        refresh_states()

    def hide():

        from qtpy.QtWidgets import QMessageBox, QInputDialog

        sel = selected_scans()

        if not sel:
            return

        if all(s in HIDDEN for s in sel):

            answer = QMessageBox.question(window, "Unhide scans", f"Show {len(sel)} scan(s) again for everyone?\n\n"
                                          + "\n".join(sel[:15]))
            if answer != QMessageBox.Yes:
                return

            ms.set_hidden(mm.BASE_PATH, sel, None)
            by_name = [s for s in sel if HIDDEN[s].get("by") == "name rule"]
            if by_name:
                write_log(f"[GUI] stay hidden (not part of AMBCAT by their name, mesh_status.NOT_PROJECT): "
                          f"{', '.join(by_name)}\n")
            write_log(f"[GUI] unhidden: {', '.join(s for s in sel if s not in by_name) or 'none'}\n")

        else:

            scans = [s for s in sel if s not in HIDDEN]

            reason, ok = QInputDialog.getText(
                window,
                "Hide scans",
                f"Hide {len(scans)} scan(s) for everyone working on {mm.BASE_PATH.name}?\n"
                "Reason (shown in the list):",
                text="broken scan",
            )

            if not ok:
                return

            ms.set_hidden(mm.BASE_PATH, scans, reason.strip() or "hidden")
            write_log(f"[GUI] hidden ({reason.strip()}): {', '.join(scans)}\n")

        refresh_states()

    def split_steps():

        from qtpy.QtWidgets import QMessageBox, QInputDialog

        sel = selected_scans()
        to_split = sorted({split_target(s) for s in sel} - {None})
        to_join = sorted({unsplit_target(s) for s in sel} - {None})

        if to_join and not to_split:

            answer = QMessageBox.question(
                window, "Unsplit scans",
                f"Turn the steps of {len(to_join)} scan(s) back into height steps?\n\n" + "\n".join(to_join[:15])
                + "\n\nThey wait for stitching again, or are hidden as subscans if the scan has its own folder. "
                "What was made from the steps stays on disk.")
            if answer != QMessageBox.Yes:
                return

            ms.set_split(mm.BASE_PATH, to_join, None)
            write_log(f"[GUI] unsplit: {', '.join(to_join)}\n")

        elif to_split:

            notes = {s: SCANS[s]["seg"].get("note", "") if state_of(s) == "stitch"
                     else "steps: " + ", ".join(steps_of(s)) for s in to_split}
            reason, ok = QInputDialog.getText(
                window, "Split into steps",
                f"Process the height steps of {len(to_split)} scan(s) as scans of their own (for everyone)?\n\n"
                + "\n".join(f"{s}   ({notes[s]})" for s in to_split[:15])
                + "\n\nReason (shown in the list):",
                text="cannot be stitched",
            )
            if not ok:
                return

            ms.set_split(mm.BASE_PATH, to_split, reason.strip() or "split")
            write_log(f"[GUI] split into steps ({reason.strip()}): {', '.join(to_split)}; the steps are in the "
                      "list now (to segment)\n")

        else:
            return

        # the steps appear / disappear as scans: read the scan list again
        reload()

    def clean_up():

        from qtpy.QtWidgets import QMessageBox

        sel = selected_scans() or [s for s in SCANS if state_of(s) == "done"]

        done = [s for s in sel if state_of(s) == "done"]

        if not done:
            write_log("[GUI] no finished scans among the selected ones\n")
            return

        leftovers = {s: ms.finished_leftovers(mm.BASE_PATH, s) for s in done}

        n_files = sum(len(f) for f, _ in leftovers.values())
        size = sum(b for _, b in leftovers.values())

        if not n_files:
            write_log(f"[GUI] nothing to clean in {len(done)} finished scan(s)\n")
            return

        answer = QMessageBox.question(
            window,
            "Clean up finished scans",
            f"Delete {n_files} files ({size / 1e9:.2f} GB) of {len(done)} finished scan(s)?\n\n"
            "Previews of unchosen isos, including manual trials, and the binned cache.\n"
            "Kept: the PLYs, the final sheets and the sheet of the accepted iso.",
        )

        if answer != QMessageBox.Yes:
            return

        for scan in done:
            n, b = ms.clean_finished(mm.BASE_PATH, scan)
            if n:
                write_log(f"[GUI] {scan}: {n} files deleted ({b / 1e6:.0f} MB)\n")

        refresh_states()

    segment_button.clicked.connect(segment_and_mesh)
    previews_button.clicked.connect(previews_selected)
    render_button.clicked.connect(render_selected)
    then_splat.toggled.connect(lambda _: update_hints())
    splat_button.clicked.connect(splat_selected)
    pause_button.clicked.connect(pause)
    review_button.clicked.connect(review)
    look_button.clicked.connect(choose_look)
    again_button.clicked.connect(render_again)
    gui_button.clicked.connect(mesh_gui)
    view_button.clicked.connect(view_saved)
    splat_view_button.clicked.connect(view_splats)
    test_button.clicked.connect(comparison_render)
    reset_button.clicked.connect(reset)
    back_button.clicked.connect(back_to_review)
    done_button.clicked.connect(mark_done)
    hide_button.clicked.connect(hide)
    split_button.clicked.connect(split_steps)
    bin_button.clicked.connect(bin_reco)
    hold_button.clicked.connect(hold)
    clean_button.clicked.connect(clean_up)
    settings_button.clicked.connect(lambda: open_settings())
    subtitle.linkActivated.connect(lambda _: open_settings("About"))

    search.textChanged.connect(lambda _: fill_list())
    state_filter.currentTextChanged.connect(lambda _: fill_list())
    scan_list.itemSelectionChanged.connect(update_hints)
    # F5: read the scan list again (new reconstructions / segmentations; also every few minutes by itself)
    from qtpy.QtWidgets import QShortcut
    from qtpy.QtGui import QKeySequence
    QShortcut(QKeySequence("F5"), window, activated=reload)

    timer = QTimer(window)
    timer.timeout.connect(refresh_states)
    timer.start(REFRESH_SECONDS * 1000)

    rescan_timer = QTimer(window)
    rescan_timer.timeout.connect(reload)
    rescan_timer.start(RESCAN_SECONDS * 1000)

    def close_event(event):
        running = [n for n, p in PROCESSES.items() if p.state() != QProcess.NotRunning]
        if running:
            write_log(f"[GUI] still running: {', '.join(running)}. Closing this window stops them\n")
        for p in PROCESSES.values():
            if p.state() != QProcess.NotRunning:
                kill_tree(p)
                p.waitForFinished(3000)
        event.accept()

    window.closeEvent = close_event

    # a beamtime this user may not read (e.g. the default 11016663 for someone outside that beamtime, which would
    # end the launcher with a PermissionError): say so and let them choose another one
    def ensure_beamtime():
        from qtpy.QtWidgets import QMessageBox, QFileDialog

        while True:
            why = ms.beamtime_problem(mm.BASE_PATH)
            if why is None:
                return
            print(f"[GUI] beamtime {mm.BASE_PATH} cannot be used: {why}")
            box = QMessageBox(QMessageBox.Warning, "inclusio – beamtime",
                              f"The beamtime {mm.BASE_PATH} cannot be used:\n\n{why}\n\nChoose the folder of a "
                              "beamtime you take part in (the folder that contains processed/).")
            choose = box.addButton("Choose beamtime folder...", QMessageBox.AcceptRole)
            box.addButton("Quit", QMessageBox.RejectRole)
            box.exec_()
            if box.clickedButton() is not choose:
                sys.exit(0)
            folder = QFileDialog.getExistingDirectory(None, "Beamtime folder (with processed/ inside)",
                                                      "/asap3/petra3/gpfs/p05")
            if folder and ms.beamtime_problem(folder) is None:
                mm.BASE_PATH = Path(folder)
                ms.write_user(beamtime=str(folder))
                print(f"[GUI] your beamtime is now {folder}")

    ensure_beamtime()

    reload()

    write_log(
        "Mesh preparation: 1 Segment + mesh the selected scans (overnight for many), then 2 Review. "
        "Accept, or paint in the mesh GUI with G. Then 1 again writes the PLYs. Repeat until "
        "nothing waits.\n"
        "Then for the website: 3 Look previews, Choose look, 4 Render, 5 Splat (GPU node max-hzgg014).\n"
    )

    # the size it had last time, else 60 % x 75 % of the screen, centred; after the layout: never below its
    # minimum width
    ambcat_style.place_window(app, window, "launcher", 0.6, 0.75)

    window.show()

    return app, window


if __name__ == "__main__":
    app, window = main()
    app.exec_()
