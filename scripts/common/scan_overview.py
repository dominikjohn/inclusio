from pathlib import Path

import math
import os
import re

# ============================================================
# CONFIG
# ============================================================

BASE_PATH = Path(
    "/asap3/petra3/gpfs/p05/2023/data/11016663"
)

# the beamtime the user chose in the launcher (personal file ~/.ambcat_user.json)
try:
    import mesh_status
    if mesh_status.user_beamtime():
        BASE_PATH = Path(mesh_status.user_beamtime())
except ImportError:
    pass

# must match multigpu_segmentation_DoG_batch.py
CHUNK_DEPTH = 256

CHUNK_SUBDIRS = (
    "incluse_chunks",
    "amber_chunks",
    "mask_chunks",
    "inverse_mask_chunks",
    "tophat_chunks",
    "bottomhat_chunks",
)

QUEUE_FILE = (
    Path.home()
    / "ambcat"
    / f"queue_{BASE_PATH.name}.txt"
)

# height steps: <name>_a, <name>_b, ... (also seen: _aa), <name>_step00 / _step_01, or a letter in the middle
# (<prefix>_a_<rest>, with a sibling): mesh_status.height_step
HEIGHT_STEP = mesh_status.HEIGHT_STEP

# ============================================================
# HELPERS
# ============================================================

def list_dirs(folder):

    if not folder.is_dir():
        return []

    return sorted(
        e.name
        for e in os.scandir(folder)
        if e.is_dir()
    )


def count_tifs(folder):

    if not folder.is_dir():
        return 0

    return sum(
        1
        for e in os.scandir(folder)
        if e.name.endswith((".tif", ".tiff"))
    )


# shared settings of BASE_PATH (reco_folder), read once per collect_scans
SETTINGS = {}


def scan_status(name):

    # reco folder: reco/float_rawBin2 or reco_phase/*/float_rawBin2 (auto) or the beamtime's setting
    reco = mesh_status.find_reco(BASE_PATH, name, SETTINGS.get(str(BASE_PATH)))
    n_slices = reco["n_slices"]

    out_dir = (
        BASE_PATH
        / "scratch_cc"
        / name
    )

    expected = math.ceil(
        n_slices / CHUNK_DEPTH
    )

    # the least complete chunk folder decides
    done = (
        min(
            count_tifs(out_dir / d)
            for d in CHUNK_SUBDIRS
        )
        if out_dir.is_dir()
        else 0
    )

    if n_slices == 0:
        status = "no_input"
    elif done >= expected:
        status = "done"
    elif out_dir.is_dir():
        status = "partial"
    else:
        status = "todo"

    return dict(
        name=name,
        status=status,
        n_slices=n_slices,
        done=done,
        expected=expected,
        reco=str(reco["path"]),
        note=(f"no tifs in {(SETTINGS.get(str(BASE_PATH)) or {}).get('reco_folder') or ' or '.join(mesh_status.RECO_PATTERNS)}"
              if n_slices == 0 else
              f"reco binned x{reco['binned'].get('factor')} ({reco['path'].relative_to(BASE_PATH / 'processed' / name)})"
              if reco.get("binned") else
              f"reco from {reco['path'].relative_to(BASE_PATH / 'processed' / name)}"
              + (f" ({len(reco['others'])} more folders with tifs)" if reco["others"] else "")),
    )

# ============================================================
# OVERVIEW
# ============================================================

SCANS = []      # every scan with its status, filled by overview()
TODO = []       # scans that can be segmented (todo + partial), numbered for select()


def collect_scans():
    """Every scan of BASE_PATH with its segmentation status (no printing; also used by ambcat_meshes.py)."""

    SETTINGS.clear()
    SETTINGS[str(BASE_PATH)] = mesh_status.read_settings(BASE_PATH)

    processed = list_dirs(
        BASE_PATH / "processed"
    )

    processed_set = set(processed)

    raw = list_dirs(
        BASE_PATH / "raw"
    )

    scans = []

    # height steps (<scan>_a, <scan>_b, ...) of a scan that exists under exactly that name (processed or
    # raw): listed as "subscan" only (no action of their own; the launcher hides them like hidden scans)
    all_names = processed_set | set(raw)

    # scans split into their height steps (cannot be stitched): the steps are scans of their own
    split = mesh_status.read_split(BASE_PATH)

    def subscan_of(name):
        m = mesh_status.height_step(name, all_names)
        return m["base"] if m and m["base"] in all_names and m["base"] not in split else None

    for name in sorted(all_names):

        base = subscan_of(name)

        if base:
            scans.append(dict(
                name=name,
                status="subscan",
                n_slices=0,
                done=0,
                expected=0,
                note=f"height step of {base}",
            ))

    # height steps without their stitched scan -> grouped by the stitched name
    steps = {}

    for name in processed:

        if subscan_of(name):
            continue

        m = mesh_status.height_step(name, all_names)

        if m:
            steps.setdefault(
                m["base"], []
            ).append(m["step"])
            if m["base"] not in split:
                continue

        scans.append(
            scan_status(name)
        )

    for base, letters in sorted(steps.items()):

        # stitched folder exists -> already listed above
        if base in processed_set:
            continue

        scans.append(dict(
            name=base,
            status="split" if base in split else "needs_stitch",
            n_slices=0,
            done=0,
            expected=0,
            note=("processed as separate scans: " if base in split else "steps: ") + ",".join(sorted(letters)),
        ))

    listed = {s["name"] for s in scans}

    for name in raw:

        if name in processed_set or name in listed:
            continue

        scans.append(dict(
            name=name,
            status="no_reco",
            n_slices=0,
            done=0,
            expected=0,
            note="raw only",
        ))

    scans.sort(key=lambda s: s["name"])

    return scans


def overview(show_all=False):

    global SCANS, TODO

    SCANS = collect_scans()

    TODO = [
        s for s in SCANS
        if s["status"] in ("todo", "partial")
    ]

    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print()
    print("=====================================")
    print(f"BEAMTIME {BASE_PATH}")
    print("=====================================")

    if show_all:

        print()
        print(f"{'status':<13} {'slices':>6} {'chunks':>7}  name")

        for s in SCANS:

            chunks = f"{s['done']}/{s['expected']}" if s["expected"] else ""

            print(
                f"{s['status']:<13} "
                f"{s['n_slices'] or '':>6} "
                f"{chunks:>7}  "
                f"{s['name']}  {s['note']}"
            )

    for status in ("needs_stitch", "no_input", "no_reco"):

        names = [
            s["name"] for s in SCANS
            if s["status"] == status
        ]

        if names and not show_all:

            print()
            print(f"--- {status} ({len(names)}) ---")

            for s in SCANS:
                if s["status"] == status:
                    print(f"      {s['name']}  {s['note']}")

    print()
    print(f"--- READY FOR SEGMENTATION ({len(TODO)}) ---")
    print(f"{'idx':>4} {'status':<8} {'slices':>6} {'chunks':>7}  name")

    for i, s in enumerate(TODO):

        print(
            f"{i:>4} "
            f"{s['status']:<8} "
            f"{s['n_slices']:>6} "
            f"{s['done']:>3}/{s['expected']:<3}  "
            f"{s['name']}"
        )

    counts = {}

    for s in SCANS:
        counts[s["status"]] = counts.get(s["status"], 0) + 1

    print()
    print(
        "Summary: "
        + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    )
    print("=====================================")
    print()

    return TODO

# ============================================================
# SELECTION
# ============================================================

def parse_indices(spec):

    if spec in (None, "", "none"):
        return []

    if spec == "all":
        return list(range(len(TODO)))

    idx = []

    for part in str(spec).replace(" ", "").split(","):

        if "-" in part:
            a, b = part.split("-")
            idx.extend(range(int(a), int(b) + 1))
        else:
            idx.append(int(part))

    return idx


def select(spec="all", exclude=None):
    """spec / exclude: "all", "0-5,8,12" or a list of indices from the TODO table."""

    if not isinstance(spec, str):
        spec = ",".join(map(str, spec))

    if exclude is not None and not isinstance(exclude, str):
        exclude = ",".join(map(str, exclude))

    skip = set(
        parse_indices(exclude)
    )

    names = [
        TODO[i]["name"]
        for i in parse_indices(spec)
        if i not in skip
    ]

    print(f"Selected {len(names)} scans:")

    for n in names:
        print(f"   {n}")

    return names


def save_queue(names, path=QUEUE_FILE):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        f"# beamtime: {BASE_PATH}\n"
        + "\n".join(names)
        + "\n"
    )

    print(f"Queue with {len(names)} scans written to {path}")

    return path

# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    overview()

    print("Next:")
    print("   overview(show_all=True)              # full table incl. done scans")
    print('   queue = select("all")                # or select("0-5,8"), select("all", exclude="3,7")')
    print("   save_queue(queue)")
