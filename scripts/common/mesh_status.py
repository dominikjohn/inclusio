"""
Mesh status per scan: processed/<scan>/segmentation/mesh_status.json.

Shared by mesh_batch.py (writes trials and PLYs), mesh_review.py (gallery, the reviewer's decision)
and the mesh GUI. Only paths, no napari, no make_meshes import.

States (in the order a scan normally goes through them):

    proposed   batch made an iso sweep and proposes one iso          -> review
    rerun      review asked for another iso                          -> batch
    paint      (legacy, not set by the current scripts: painting happens in the mesh GUI from the review;
               read_status shows such scans as proposed = back to review)
    painted    painted, sweep must be redone with the paint          -> batch
    ok         review accepted an iso                                -> batch writes the PLYs
    done       PLYs written (final sheets in the gallery)
    skip       review: no mesh for this scan (bad scan, ...)
    failed     batch error (message in "error"), cleared by the next batch run if fixed
"""

from pathlib import Path

import os
import re
import sys
import json
import getpass
import datetime

# extra packages (vtk, cc3d, pyfqmr) next to the repository: activate_environment.sh puts them on PYTHONPATH; a
# terminal with only the mamba environment activated lacks them (e.g. "No module named 'vtk'" in an amber write),
# so every script that imports this module adds them itself
PYLIBS = Path(os.environ.get("INCLUSIO_PYLIBS") or Path(__file__).resolve().parents[3] / "ambcat-pylibs")

if PYLIBS.is_dir() and str(PYLIBS) not in sys.path:
    sys.path.append(str(PYLIBS))

# ============================================================
# OUTPUT WHEN THE PARENT WINDOW IS GONE
# ============================================================

class SurvivingOutput:
    """stdout / stderr of a script started by the launcher or the review (a pipe into their log pane). When that
    window dies (e.g. the launcher aborts, after which every print of a mesh GUI it had started would raise
    BrokenPipeError and break the buttons), the output goes on into a log file instead:
    <beamtime>/scratch_cc/_ambcat_logs/orphaned/<script>_<host>_<pid>.log (else nowhere)."""

    def __init__(self, stream):
        self.stream = stream
        self.lost = False

    def fallback(self):
        import socket
        self.lost = True
        try:
            folder = Path(user_beamtime()) / "scratch_cc" / "_ambcat_logs" / "orphaned"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{Path(sys.argv[0]).stem}_{socket.gethostname().split('.')[0]}_{os.getpid()}.log"
            self.stream = open(folder / name, "a", buffering=1, errors="replace")
            self.stream.write(f"[OUTPUT] {datetime.datetime.now():%Y-%m-%d %H:%M:%S} the window that showed this "
                              f"output is gone; continued here\n")
        except Exception:
            self.stream = open(os.devnull, "w")

    def write(self, text):
        try:
            return self.stream.write(text)
        except (BrokenPipeError, ConnectionResetError, ValueError, OSError):
            if self.lost:
                return len(text)
            self.fallback()
            return self.write(text)

    def flush(self):
        try:
            self.stream.flush()
        except (BrokenPipeError, ConnectionResetError, ValueError, OSError):
            if not self.lost:
                self.fallback()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.stream, name)


def guard_output():
    """Wraps stdout / stderr when they go into a pipe (started by another window); terminals and IPython stay as
    they are."""

    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        try:
            piped = not isinstance(stream, SurvivingOutput) and not stream.isatty() and stream.fileno() >= 0
        except Exception:
            piped = False
        if piped and "IPython" not in sys.modules:
            setattr(sys, name, SurvivingOutput(stream))


guard_output()

# ============================================================
# CONFIG
# ============================================================

STATUS_NAME = "mesh_status.json"

# scans that are not part of AMBCAT (names with DPC_000, DPC_015, ...): hidden automatically for
# everyone, reason NOT_PROJECT_REASON (not in the hidden file, so Unhide cannot show them; change this pattern)
NOT_PROJECT = re.compile(r"DPC_?\d+", re.IGNORECASE)
NOT_PROJECT_REASON = "not part of AMBCAT (DPC scan, hidden by its name)"

STATES = ("proposed", "rerun", "paint", "painted", "ok", "done", "skip", "failed")

# what the windows show for each state (internal names above + the segmentation states of the
# launcher): every label says what has to happen next. Several internal states share a label
# (e.g. all "to mesh"), the launcher's "next step" column says what exactly happens.
DISPLAY = {
    "raw only": "needs reco",
    "no reco": "needs reco",
    "stitch": "needs stitching",
    "subscan": "subscan",
    "split": "split into steps",
    "unsegmented": "to segment",
    "partial": "to segment",
    "segmenting": "segmenting",
    # bin_reco.py running from the launcher (Bin reco...)
    "binning": "binning reco",
    "segmented": "to mesh",
    "": "to mesh",
    "rerun": "to mesh",
    "painted": "to mesh",
    # iso accepted, the next "1 Segment + mesh" writes the PLYs (labelled so to avoid confusion with "to mesh")
    "ok": "to write PLYs",
    "proposed": "to review",
    # inclusion PLY written (mesh GUI), amber PLY not (amber_missing())
    "amber_missing": "amber PLY missing",
    "paint": "to paint",
    "done": "finished",
    "skip": "skipped",
    "failed": "error",
    "hidden": "hidden",
    "hold": "flagged",
    # after meshing (launcher, splat_batch.stage)
    "previews": "to preview look",
    "previewing": "making look previews",
    # a job on the GPU cluster waiting for a node (launcher, cluster.py)
    "queued": "queued on the cluster",
    "render": "to render",
    "look": "to choose look",
    "rendering": "rendering",
    "splat": "to splat",
    "splatting": "splatting",
    "splatted": "splats ready",
}

# groups of the shown labels for the counts line
DISPLAY_GROUPS = (
    ("your turn", ("to segment", "to mesh", "to write PLYs", "to review", "amber PLY missing", "to preview look",
                   "to choose look", "to render", "to splat")),
    ("running", ("binning reco", "segmenting", "making look previews", "rendering", "splatting", "queued on the cluster")),
    ("finished", ("finished", "splats ready")),
    ("problems", ("error", "flagged")),
    ("not ready (MATLAB first)", ("needs reco", "needs stitching")),
    ("left out", ("skipped",)),
)


def display(state):
    """Label shown for an internal state."""

    return DISPLAY.get(state or "", state)


# scans hidden for everyone working on the beamtime (broken, not needed, ...): one shared file
# in the beamtime's processed folder, {scan: {reason, by, at}}
HIDDEN_NAME = "ambcat_hidden_scans.json"

# flagged scans (internal name: on hold; e.g. needs extra work, empty scan): shown in red, left out of paint mode,
# the review gallery and the mesh batch until released; same layout, own shared file
HOLD_NAME = "ambcat_on_hold_scans.json"

# scans whose height steps cannot be stitched: the steps <scan>_a, <scan>_b (or _step00, ...)
# are processed as scans of their own; same layout, {scan without suffix: {reason, by, at}}
SPLIT_NAME = "ambcat_split_scans.json"

# height steps of a scan: <scan>_a, <scan>_b, ... (also seen: _aa), and <scan>_step00, <scan>_step_01 (e.g. beamtime
# 11021617)
HEIGHT_STEP = re.compile(r"^(?P<base>.+)_(?P<step>[a-z]{1,2}|step_?\d+)$")

# a step letter in the middle of the name (e.g. smfh_042_a_plagiodrymo_w / smfh_042_b_plagiodrymo_w are the steps
# of smfh_042_plagiodrymo_w; matching only the end would make them steps "w" of scans that do not exist)
STEP_TOKEN = re.compile(r"^[a-z]{1,2}$")

# a step at the end counts on its own (no sibling, no scan of the base name) only with these letters, or _stepNN:
# a lone _a may wait for its _b; a lone "_w" is part of the name
LONE_STEPS = ("a", "aa")


def height_step(name, names):
    """dict(base, step) if name is a height step among names (all scan folders of the beamtime, processed and raw),
    else None. At the end: <base>_a, _b, _aa, _step00, _step_01, if the base scan or another step of it exists (a
    lone _a / _aa / _stepNN counts too). In the middle: <prefix>_a_<rest>, if <prefix>_b_<rest> (another short
    letter at the same place) exists and the letters there include a (steps start at a: _m_ / _f_ are no steps);
    base = <prefix>_<rest>."""

    names = names if isinstance(names, (set, frozenset, dict)) else set(names)

    m = HEIGHT_STEP.match(name)

    if m:
        base, step = m["base"], m["step"]
        if (base in names or step in LONE_STEPS or step.startswith("step")
                or any(o != name and HEIGHT_STEP.match(o) and HEIGHT_STEP.match(o)["base"] == base for o in names
                       if o.startswith(base + "_"))):
            return dict(base=base, step=step)

    parts = name.split("_")

    for i in range(1, len(parts) - 1):

        if not STEP_TOKEN.match(parts[i]):
            continue

        prefix, rest = "_".join(parts[:i]) + "_", "_" + "_".join(parts[i + 1:])

        letters = {o[len(prefix):len(o) - len(rest)] for o in names
                   if o.startswith(prefix) and o.endswith(rest) and len(o) > len(prefix) + len(rest)}
        letters = {x for x in letters if STEP_TOKEN.match(x)}

        if len(letters) > 1 and letters & set(LONE_STEPS):
            return dict(base="_".join(parts[:i] + parts[i + 1:]), step=parts[i])

    return None


def beamtime_names(base_path):
    """Folder names in processed/ and raw/ of the beamtime (the context height_step needs)."""

    names = set()

    for sub in ("processed", "raw"):
        try:
            names |= {e.name for e in os.scandir(Path(base_path) / sub) if e.is_dir()}
        except OSError:
            pass

    return names

# ============================================================
# READ / WRITE
# ============================================================

def status_path(base_path, scan):

    return Path(base_path) / "processed" / scan / "segmentation" / STATUS_NAME


def read_status(base_path, scan):
    """Status dict of the scan, {} if there is none yet."""

    path = status_path(base_path, scan)

    if not path.exists():
        return {}

    status = json.loads(path.read_text())

    # legacy state "paint" (painting is done in the mesh GUI when writing the PLYs):
    # such scans are back to review (written as such by the next update)
    if status.get("state") == "paint":
        status["state"] = "proposed"

    return status


def update_status(base_path, scan, note=None, **fields):
    """Re-reads the file and merges the fields (the gallery and the batch can run at the same time).
    A new "state" is added to the history with the time and the note."""

    status = read_status(base_path, scan)

    status["scan"] = scan

    if "state" in fields:

        if fields["state"] not in STATES:
            raise ValueError(f"unknown state {fields['state']}")

        status.setdefault("history", []).append([
            datetime.datetime.now().isoformat(timespec="seconds"),
            fields["state"],
            note or "",
        ])

    status.update(fields)

    path = status_path(base_path, scan)

    # never make processed/<scan> of a scan this beamtime does not have (a wrong beamtime would leave stray folders)
    if not path.parent.parent.is_dir():
        raise FileNotFoundError(f"{scan} is not a scan of {base_path} (no {path.parent.parent})")

    path.parent.mkdir(parents=True, exist_ok=True)

    # own temporary name per process and thread (the busy heartbeat writes from a thread of its own)
    import os, threading
    tmp = path.with_name(f"{path.name}.{this_host()}_{os.getpid()}_{threading.get_ident()}.part")
    tmp.write_text(json.dumps(status, indent=2))
    tmp.replace(path)

    return status


def parse_isos(text, step=2, most=40):
    """Isos typed in the review: "48", "44-52" (every 2nd: 44, 46, ..., 52), "44-52:1" (every one),
    "40, 44-48, 60" (mixed). Sorted, without repeats. Raises ValueError for anything else or > most isos."""

    isos = set()

    for part in text.replace(";", ",").replace(" ", ",").split(","):

        if not part:
            continue

        span, _, every = part.partition(":")
        low, dash, high = span.partition("-")

        if dash:
            low, high, every = int(low), int(high), int(every or step)
            if every < 1:
                raise ValueError("step must be 1 or more")
            isos.update(range(min(low, high), max(low, high) + 1, every))
            # the end of the range is always tried
            isos.add(max(low, high))
        else:
            isos.add(int(low))

    if any(not 0 <= i <= 255 for i in isos):
        raise ValueError("isos are 0 .. 255")

    if len(isos) > most:
        raise ValueError(f"{len(isos)} isos, at most {most} at once")

    return sorted(isos)


def reset_status(base_path, scan):
    """Scan back to "no status" (new): the status file is renamed to a backup, nothing else is touched
    (PLYs, painted area, trials, cache stay). Returns the backup path or None."""

    path = status_path(base_path, scan)

    if not path.exists():
        return None

    backup = path.with_name(f"{path.name}.reset_{datetime.datetime.now():%Y%m%d_%H%M%S}")
    path.replace(backup)

    return backup


# what the segmentation (multigpu_segmentation_DoG_batch.py, scan_overview.CHUNK_SUBDIRS) and the mesh cache
# (make_meshes.CACHE_DIR_NAME) write into scratch_cc/<scan>. A reset deletes these folders and nothing else
# (other people's files may sit in scratch_cc/<scan> too).
SEGMENTATION_DIRS = (
    "incluse_chunks",
    "amber_chunks",
    "mask_chunks",
    "inverse_mask_chunks",
    "tophat_chunks",
    "bottomhat_chunks",
    "mesh_cache",
)


def segmentation_folder(base_path, scan):
    """scratch_cc/<scan>: the segmentation chunks (DoG, top-hat, bottom-hat, masks) and the mesh cache made from
    them (SEGMENTATION_DIRS)."""

    # "_ambcat_logs", "_ambcat_queues" and other names starting with "_" are not scans
    if not scan or "/" in scan or scan in (".", "..") or scan.startswith("_"):
        raise ValueError(f"not a scan name: {scan!r}")

    return Path(base_path) / "scratch_cc" / scan


def segmentation_size(base_path, scan):
    """(number of files, bytes) in the SEGMENTATION_DIRS of scratch_cc/<scan>; (0, 0) if there are none."""

    folder = segmentation_folder(base_path, scan)
    n, size = 0, 0

    for d in SEGMENTATION_DIRS:
        # a link is only unlinked by delete_segmentation: what it points to does not count
        if (folder / d).is_symlink():
            continue
        for root, _, files in os.walk(folder / d):
            for name in files:
                try:
                    size += (Path(root) / name).stat().st_size
                    n += 1
                except OSError:
                    pass

    return n, size


def delete_segmentation(base_path, scan):
    """Deletes the SEGMENTATION_DIRS in scratch_cc/<scan> (Reset also resets the segmentation),
    so the scan is segmented again from the reco. Anything else in scratch_cc/<scan> stays; the folder itself is
    removed only when it is empty afterwards. Hand work, PLYs, looks, renders and splats live in processed/<scan>
    and are not touched. Returns (number of files, bytes deleted, names of the other things left in the folder)."""

    import shutil

    folder = segmentation_folder(base_path, scan)
    n, size = segmentation_size(base_path, scan)

    if not folder.is_dir():
        return 0, 0, []

    for d in SEGMENTATION_DIRS:
        # a link named like one of ours: drop the link, never what it points to
        if (folder / d).is_symlink():
            (folder / d).unlink()
        elif (folder / d).is_dir():
            shutil.rmtree(folder / d)

    left = sorted(e.name for e in os.scandir(folder))

    if not left:
        folder.rmdir()

    return n, size, left


# hand-work files of the inclusion (make_meshes: REMOVE_FILE, REMOVE_AXES_FILE, BUBBLES_FILE, CYLINDER_FILE, SLABS_FILE,
# SHEETS_FILE, BIG_SHEETS_FILE, RIMS_FILE): the newest file time is the time of the last hand work
# (make_meshes.hand_work_time)
HAND_WORK_SUFFIXES = ("_remove.tif", "_remove_axes.tif", "_bubbles.tif", "_cylinder.json", "_slabs.json",
                      "_sheets.tif", "_big_sheets.tif", "_sheet_rims.tif")


def hand_work_time(base_path, scan):
    """Newest time of the scan's inclusion hand-work files, None without any."""

    seg = Path(base_path) / "processed" / scan / "segmentation"
    times = []

    for suffix in HAND_WORK_SUFFIXES:
        try:
            times.append((seg / f"{scan}{suffix}").stat().st_mtime)
        except OSError:
            pass

    return max(times) if times else None


def manual_trial(base_path, scan, status=None):
    """The scan's MANUAL preview: the newest inclusion trial made after the last hand work (as the review shows it),
    None if there is none."""

    status = read_status(base_path, scan) if status is None else status
    hand = hand_work_time(base_path, scan)

    if hand is None:
        return None

    def made_at(t):
        try:
            return Path(t["sheet"]).stat().st_mtime if t.get("sheet") else 0
        except OSError:
            return 0

    after = [t for t in status.get("trials", []) if made_at(t) >= hand]

    return max(after, key=made_at) if after else None


def finished_leftovers(base_path, scan):
    """Files of a finished ("done") scan that are not part of the result: sweep previews of the isos
    not chosen (sheets + numbers in segmentation/mesh_trials, also manual trials) and binned volumes
    in scratch_cc/<scan>/mesh_cache. Kept: the PLYs, the final sheets and the sheet of the accepted iso.
    Returns (files, bytes); empty if the scan is not done."""

    status = read_status(base_path, scan)

    if status.get("state") != "done":
        return [], 0

    keep = {Path(t["sheet"]).name for t in status.get("final", []) if t.get("sheet")}

    for t in status.get("trials", []):
        if (t["iso"], t["binning"]) == (status.get("iso"), status.get("binning")) and t.get("sheet"):
            keep.add(Path(t["sheet"]).name)

    # the MANUAL preview (made with the hand work, e.g. at another binning) stays too
    manual = manual_trial(base_path, scan, status)
    if manual is not None and manual.get("sheet"):
        keep.add(Path(manual["sheet"]).name)

    # every sheet comes with a .json of the same name
    keep |= {Path(name).with_suffix(".json").name for name in keep}

    trial_dir = Path(base_path) / "processed" / scan / "segmentation" / "mesh_trials"
    cache_dir = Path(base_path) / "scratch_cc" / scan / "mesh_cache"

    files = [f for f in sorted(trial_dir.glob("*")) if f.is_file() and f.name not in keep]
    files += sorted(cache_dir.glob("*.npy"))

    return files, sum(f.stat().st_size for f in files)


def clean_finished(base_path, scan):
    """Deletes finished_leftovers and drops the deleted isos from the status (the gallery shows
    the accepted iso and the final sheets). Returns (number of files, bytes)."""

    files, size = finished_leftovers(base_path, scan)

    if not files:
        return 0, 0

    for f in files:
        f.unlink(missing_ok=True)

    status = read_status(base_path, scan)

    manual = manual_trial(base_path, scan, status)

    trials = [
        t for t in status.get("trials", [])
        if (t["iso"], t["binning"]) == (status.get("iso"), status.get("binning")) or t is manual
    ]

    update_status(base_path, scan, trials=trials)

    return len(files), size


def ply_versions(base_path, scan):
    """{save_as: current version} from segmentation/mesh/versions.json (make_meshes writes it)."""

    path = Path(base_path) / "processed" / scan / "segmentation" / "mesh" / "versions.json"

    if not path.exists():
        return {}

    current = {}

    for e in json.loads(path.read_text()):
        current[e["save_as"]] = max(current.get(e["save_as"], 0), e["version"])

    return current


def current_plys(base_path, scan):
    """{save_as: versions.json entry of the PLY in use} (inclusion / amber written so far, newest version)."""

    path = Path(base_path) / "processed" / scan / "segmentation" / "mesh" / "versions.json"
    mesh = path.parent

    if not path.exists():
        return {}

    current = {}

    for e in json.loads(path.read_text()):
        if (mesh / f"{scan}_{e['save_as']}.ply").exists() and e["version"] >= current.get(e["save_as"], {}).get("version", -1):
            current[e["save_as"]] = e

    return current


def marks_path(base_path, name):

    return Path(base_path) / "processed" / name


def read_marks(base_path, name):
    """{scan: {reason, by, at}} of a shared marks file of the beamtime (HIDDEN_NAME, HOLD_NAME)."""

    path = marks_path(base_path, name)

    if not path.exists():
        return {}

    return json.loads(path.read_text())


def set_marks(base_path, name, scans, reason=None):
    """Marks the scans (reason given) or removes the mark (reason None). Re-reads the file first,
    since other people may change it at the same time."""

    marks = read_marks(base_path, name)

    for scan in scans:
        if reason is None:
            marks.pop(scan, None)
        else:
            marks[scan] = dict(
                reason=reason,
                by=getpass.getuser(),
                at=datetime.datetime.now().isoformat(timespec="seconds"),
            )

    path = marks_path(base_path, name)

    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(marks, indent=2, sort_keys=True))
    tmp.replace(path)

    return marks


def hidden_path(base_path):

    return marks_path(base_path, HIDDEN_NAME)


def read_hidden(base_path):
    """{scan: {reason, by, at}} of the hidden scans of the beamtime: the hidden file, plus the scans not part of
    AMBCAT by their name (NOT_PROJECT; their stitched names too, so a group of DPC height steps is hidden)."""

    hidden = read_marks(base_path, HIDDEN_NAME)

    names = beamtime_names(base_path)
    names |= {m["base"] for m in (height_step(n, names) for n in names if NOT_PROJECT.search(n)) if m}

    for name in names:
        if NOT_PROJECT.search(name) and name not in hidden:
            hidden[name] = dict(reason=NOT_PROJECT_REASON, by="name rule", at="")

    return hidden


def set_hidden(base_path, scans, reason=None):
    """Hides the scans (reason given) or shows them again (reason None)."""

    return set_marks(base_path, HIDDEN_NAME, scans, reason)


def read_on_hold(base_path):
    """{scan: {reason, by, at}} of the flagged scans (internal name: on hold)."""

    return read_marks(base_path, HOLD_NAME)


def set_on_hold(base_path, scans, reason=None):
    """Flags the scans (reason given) or unflags them (reason None)."""

    return set_marks(base_path, HOLD_NAME, scans, reason)


def read_split(base_path):
    """{scan: {reason, by, at}} of the scans whose height steps are processed separately (not stitched)."""

    return read_marks(base_path, SPLIT_NAME)


def set_split(base_path, scans, reason=None):
    """Splits the scans into their height steps (reason given) or back to 'needs stitching' (reason None)."""

    return set_marks(base_path, SPLIT_NAME, scans, reason)


def height_step_to_skip(base_path, name, split=None, names=None):
    """The stitched scan's name if name is a height step that waits for stitching (not split), else None."""

    m = height_step(name, names if names is not None else beamtime_names(base_path))

    if not m:
        return None

    if split is None:
        split = read_split(base_path)

    return None if m["base"] in split else m["base"]


def left_out(base_path):
    """Scans the paint mode, the review gallery and the mesh batch leave alone: hidden or on hold."""

    return set(read_hidden(base_path)) | set(read_on_hold(base_path))


# shared defaults of a beamtime (launcher Settings; values that differ from the built-in ones)
SETTINGS_NAME = "ambcat_mesh_settings.json"

# personal settings (which beamtime this user works on), small file in the home
USER_FILE = Path.home() / ".ambcat_user.json"


def settings_path(base_path):

    return Path(base_path) / "processed" / SETTINGS_NAME


def read_settings(base_path):
    """Shared defaults of the beamtime: {key: value} (keys starting with _ are notes)."""

    path = settings_path(base_path)

    if not path.exists():
        return {}

    return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}


def write_settings(base_path, values):
    """values: only the keys that differ from the built-in defaults ({} = all built-in)."""

    path = settings_path(base_path)

    if not values:
        path.unlink(missing_ok=True)
        return

    data = dict(values)
    data["_changed_by"] = getpass.getuser()
    data["_changed_at"] = datetime.datetime.now().isoformat(timespec="seconds")

    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    tmp.replace(path)


def read_user():

    if not USER_FILE.exists():
        return {}

    try:
        return json.loads(USER_FILE.read_text())
    except ValueError:
        return {}


def write_user(**values):

    data = {**read_user(), **values}

    tmp = USER_FILE.with_name(USER_FILE.name + ".part")

    # personal settings (beamtime, window sizes): a full home folder must not stop anything
    try:
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(USER_FILE)
    except OSError as e:
        print(f"[SETTINGS] WARNING: cannot save {USER_FILE} ({e}); home folder full?", flush=True)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False

    return True


# where the reconstructed slices of a scan are (input of the segmentation). Beamtimes differ (e.g.
# 11021617 has them in reco_phase/tie_regPar_p00p00/float_rawBin2): the shared setting reco_folder (a path below
# processed/<scan>/, * allowed), else these patterns in this order: the first pattern with tifs wins, of several
# folders matching it the one with the most tifs. reco/binning_2 e.g. for beamtime 11008917 (2020); reco/float* for
# other float reconstructions such as reco/float32_rawbin1 (e.g. mfn_002 of 11021617; rawBin2 preferred when a
# scan has both); any other reco/binning_* only after everything else (binning_1 would have twice the slices)
RECO_PATTERNS = ("reco/float_rawBin2", "reco_phase/*/float_rawBin2", "reco/binning_2", "reco_phase/*/binning_2",
                 "reco/float*", "reco_phase/*/float*", "reco/binning*", "reco_phase/*/binning*")


def count_tifs(folder):

    try:
        return sum(1 for e in os.scandir(folder) if e.name.endswith((".tif", ".tiff")))
    except OSError:
        return 0


def reco_pattern(text):
    """The Reco folder setting as a pattern below processed/<scan>/ (a setting such as "/reco/binning_2" with a
    leading slash must not reach glob, which refuses absolute patterns). A full path is cut after
    processed/<scan>/; a leading slash or ./ is dropped."""

    text = str(text).strip().replace("\\", "/")

    if "/processed/" in text:
        # .../processed/<some scan>/reco/... -> reco/...
        text = text.split("/processed/", 1)[1].partition("/")[2]

    while text.startswith(("/", "./")):
        text = text[2:] if text.startswith("./") else text[1:]

    return text.rstrip("/")


# binned reco (for very large scans, e.g. mfn_002 at rawbin1 is ~790 G voxels): bin_reco.py writes
# processed/<scan>/reco_binned/<name>/ + reco_binned/binned.json {source, factor, name, n_slices, done, ...};
# find_reco takes it (over the patterns and the beamtime's reco folder) once it is complete.
BINNED_DIR_NAME = "reco_binned"


def binned_info(base_path, scan):
    """binned.json of the scan's binned reco (bin_reco.py), {} if there is none."""

    path = Path(base_path) / "processed" / scan / BINNED_DIR_NAME / "binned.json"

    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def binned_folder(base_path, scan, info=None):
    """The folder of the binned slices, None if the scan has no binned reco (finished or not)."""

    info = binned_info(base_path, scan) if info is None else info

    return Path(base_path) / "processed" / scan / BINNED_DIR_NAME / info["name"] if info.get("name") else None


def binned_progress(base_path, scan):
    """(slices written, slices planned) of the scan's binned reco, None without one."""

    info = binned_info(base_path, scan)
    folder = binned_folder(base_path, scan, info)

    if folder is None:
        return None

    return count_tifs(folder), info.get("n_slices", 0)


def find_reco(base_path, scan, settings=None, binned=True):
    """dict(path, n_slices, others, binned): the folder with the scan's reconstructed slices (path = the first
    pattern's folder and n_slices 0 if none has tifs); others = further folders with tifs that were not taken.
    A finished binned reco (bin_reco.py) wins, binned = its binned.json ({} otherwise); binned=False: the
    original reco (what bin_reco.py bins)."""

    scan_dir = Path(base_path) / "processed" / scan

    if binned:
        info = binned_info(base_path, scan)
        folder = binned_folder(base_path, scan, info)
        if info.get("done") and folder is not None:
            n = count_tifs(folder)
            # incomplete (files deleted by hand): the original reco, until bin_reco.py is run again
            if n and n == info.get("n_slices"):
                return dict(path=folder, n_slices=n, others=[Path(info["source"])] if info.get("source") else [],
                            binned=info)

    if settings is None:
        settings = read_settings(base_path)

    own = reco_pattern(settings.get("reco_folder") or "")
    patterns = [own] if own else list(RECO_PATTERNS)

    for pattern in patterns:

        try:
            matches = list(scan_dir.glob(pattern))
        except (ValueError, NotImplementedError) as e:
            # a pattern glob cannot use: no folder, and the launcher stays alive
            print(f"[RECO] reco folder pattern {pattern!r} not usable ({e})")
            matches = []

        found = sorted(((count_tifs(p), str(p)) for p in matches if p.is_dir()), reverse=True)
        found = [(n, p) for n, p in found if n]

        if found:
            return dict(path=Path(found[0][1]), n_slices=found[0][0], others=[Path(p) for _, p in found[1:]],
                        binned={})

    return dict(path=scan_dir / patterns[0].replace("*", "?"), n_slices=0, others=[], binned={})


def no_amber(base_path, scan):
    """True if the scan is marked "not in amber" (segmentation/<scan>_amber.json mode "none"):
    no amber previews, no amber PLY, no amber splat; only the inclusion."""

    path = Path(base_path) / "processed" / scan / "segmentation" / f"{scan}_amber.json"

    try:
        return json.loads(path.read_text()).get("mode") == "none"
    except (OSError, ValueError):
        return False


def amber_missing(base_path, scan, status):
    """True if the inclusion PLY is written but the amber PLY is not and the scan is not finished (e.g. Save and
    exit in the mesh GUI wrote the inclusion, the amber was skipped or failed, then O in the review left the scan
    "ok" = shown as waiting for meshing). Only for states ok / proposed; scans not in amber never."""

    if (status or {}).get("state") not in ("ok", "proposed"):
        return False

    mesh = Path(base_path) / "processed" / scan / "segmentation" / "mesh"

    return ((mesh / f"{scan}_incluse.ply").exists() and not (mesh / f"{scan}_amber.ply").exists()
            and not no_amber(base_path, scan))


def shown_state(base_path, scan, status):
    """State for the lists: "amber_missing" (see amber_missing) else the status state."""

    return "amber_missing" if amber_missing(base_path, scan, status) else ((status or {}).get("state") or "")


def beamtime_problem(path):
    """Why this beamtime folder cannot be used (no processed/ folder, no read permission), else None. A
    user without access to the default beamtime would otherwise get a PermissionError and the launcher would stop;
    only a beamtime's participants may read it (DESY access lists)."""

    processed = Path(path) / "processed"

    try:
        if not processed.is_dir():
            return f"{processed} does not exist (or is not reachable from {this_host()})"
        os.listdir(processed)
        with os.scandir(processed) as entries:
            for e in entries:
                if e.name.endswith(".json"):
                    with open(e.path):
                        pass
    except PermissionError:
        return (f"no permission to read {processed}: only the participants of this beamtime can (ask its PI to "
                "add you, or choose a beamtime you take part in)")
    except OSError as e:
        return f"{processed}: {e}"

    return None


def user_beamtime():
    """Beamtime folder chosen by this user in the launcher (None = the default of the scripts). A script started by
    the launcher gets the launcher's beamtime in AMBCAT_BEAMTIME (with two launchers on two beamtimes, a batch
    reading ~/.ambcat_user.json could pick up the other one's choice and run on the wrong beamtime)."""

    return os.environ.get("AMBCAT_BEAMTIME") or read_user().get("beamtime")


def user_beamtimes(current=None):
    """Beamtimes saved by this user (Settings -> Beamtime): [{"path", "alias"}], the current one
    (current, else the chosen one) always included."""

    user = read_user()
    saved = [dict(path=str(b["path"]), alias=str(b.get("alias", ""))) for b in user.get("beamtimes", [])
             if b.get("path")]

    current = str(current or user.get("beamtime") or "")

    if current and all(b["path"] != current for b in saved):
        saved.insert(0, dict(path=current, alias=""))

    return saved


def beamtime_label(beamtime):
    """Shown name of a saved beamtime: "alias (folder)" or the folder name."""

    name = Path(beamtime["path"]).name

    return f"{beamtime['alias']}  ({name})" if beamtime.get("alias") else name


def all_statuses(base_path, scans):
    """{scan: status} for the given scan names (scans without a status file get {})."""

    return {scan: read_status(base_path, scan) for scan in scans}


def scans_in_state(base_path, scans, state):

    return [scan for scan in scans if read_status(base_path, scan).get("state") == state]


# ============================================================
# BUSY MARKS (several inclusio windows / servers on one beamtime)
# ============================================================

# a scan being worked on by a batch (or a review's background run) carries status "busy" = {host, pid, what,
# started}; other servers leave it alone (batch skips it, review offers no trials on it, launcher shows where it
# runs). A killed run leaves its mark: on the same host it is gone when the process is; on another host it counts
# for BUSY_HOURS (one server meshing in the background must not get in the way of the review)
BUSY_HOURS = 6

# heartbeat (without it, two launchers can show different states: a killed run on another server keeps its scan
# marked, e.g. "iso trials on max-display007", for 6 h, while its own server already sees the mark as stale): the marking
# process renews busy["beat"] every BEAT_SECONDS from a thread; a mark from another host whose beat is older than
# BEAT_STALE_SECONDS is stale (long GIL-holding steps like cc3d / VTK can delay a beat by minutes). Marks without a
# beat (older inclusio) keep the BUSY_HOURS rule.
BEAT_SECONDS = 60
BEAT_STALE_SECONDS = 15 * 60

BEATING = set()                 # (base_path, scan) marked by this process
BEAT_THREAD = {}


def beat_loop():

    import os, time

    while True:

        time.sleep(BEAT_SECONDS)

        for base_path, scan in list(BEATING):
            try:
                busy = read_status(base_path, scan).get("busy")
                if busy and busy.get("host") == this_host() and busy.get("pid") == os.getpid():
                    update_status(base_path, scan, busy={
                        **busy, "beat": datetime.datetime.now().isoformat(timespec="seconds")})
                else:
                    BEATING.discard((base_path, scan))
            except Exception as error:
                print(f"[BUSY] heartbeat of {scan} failed: {error}")


def this_host():

    import socket

    return socket.gethostname().split(".")[0]


def mark_busy(base_path, scan, what):

    import os, threading

    now = datetime.datetime.now().isoformat(timespec="seconds")

    status = update_status(base_path, scan, busy=dict(host=this_host(), pid=os.getpid(), what=what, started=now,
                                                      beat=now))

    BEATING.add((base_path, scan))

    if "thread" not in BEAT_THREAD:
        BEAT_THREAD["thread"] = threading.Thread(target=beat_loop, daemon=True, name="busy heartbeat")
        BEAT_THREAD["thread"].start()

    return status


def clear_busy(base_path, scan):
    """Removes this process's mark (a mark of another process stays)."""

    import os

    busy = read_status(base_path, scan).get("busy")

    BEATING.discard((base_path, scan))

    if busy and busy.get("host") == this_host() and busy.get("pid") == os.getpid():
        update_status(base_path, scan, busy=None)


def busy_elsewhere(status, own_pids=()):
    """The busy mark of another process that still counts, else None. own_pids: processes of this window."""

    import os

    busy = status.get("busy")

    if not busy:
        return None

    if busy.get("host") == this_host():

        if busy.get("pid") in (os.getpid(), *own_pids):
            return None

        try:
            os.kill(int(busy["pid"]), 0)
        except (OSError, KeyError, ValueError):
            # the process is gone: the mark is stale
            return None

        return busy

    # another host: its pid cannot be checked; a beat shows the run is alive
    try:
        if busy.get("beat"):
            age = (datetime.datetime.now() - datetime.datetime.fromisoformat(busy["beat"])).total_seconds()
            return busy if age < BEAT_STALE_SECONDS else None
        age = (datetime.datetime.now() - datetime.datetime.fromisoformat(busy["started"])).total_seconds()
    except (KeyError, ValueError, TypeError):
        return None

    return busy if age < BUSY_HOURS * 3600 else None


def busy_text(busy):

    return f"{busy.get('what', 'busy')} on {busy.get('host', '?')} since {str(busy.get('started', ''))[11:16]}"


# ============================================================
# EDITING TAG (who has a scan open in the mesh GUI)
# ============================================================

# opening a scan in the mesh GUI (launcher or review) tags it "editing" = {by, host, at}. Not a
# lock: others can still open it, but their review shows "being edited by ..." and lists the scan at the end. The
# tag stays when the GUI closes (the work may go on later); "Release" in the review removes it, so does writing
# both PLYs (scan done).


def mark_editing(base_path, scan):

    return update_status(base_path, scan, editing=dict(
        by=getpass.getuser(), host=this_host(), at=datetime.datetime.now().isoformat(timespec="seconds")))


def release_editing(base_path, scan):

    return update_status(base_path, scan, editing=None)


def editing_elsewhere(status):
    """The editing tag of another user, else None (one's own tag does not count)."""

    editing = status.get("editing")

    return editing if editing and editing.get("by") != getpass.getuser() else None


def editing_text(editing):

    at = str(editing.get("at", ""))

    return f"{editing.get('by', '?')} (on {editing.get('host', '?')} since {at[:10]} {at[11:16]})"
