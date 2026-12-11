"""
Binned copy of a scan's reco, made before segmentation (for very large scans, e.g. mfn_002 of 11021617 is
rawbin1, ~6600^2 x 18,300 slices = 3.2 TB of float chunks, too big to segment and mesh comfortably).

    python bin_reco.py scans=a,b [factor=4] [workers=8] [beamtime=...]
    python bin_reco.py scans=a undo=1                 # back to the original reco

Writes processed/<scan>/reco_binned/<name>/<scan>_<name>_NNNNN.tif (float32, mean of factor^3 voxels; a rest of
fewer than factor slices / rows / columns at the end is dropped) and reco_binned/binned.json. <name> says the
binning relative to the raw data when the source folder name has it (float32_rawbin1 x 4 -> float_rawBin4), else
<source>_x<factor>. Resumes: slices that exist are skipped. Also started by the launcher (TOOLS "Bin reco...").

mesh_status.find_reco takes the binned folder once it is complete, so the scan list, the segmentation and
everything after it use the binned slices.

When a scan's binned reco is complete, what was made from the old reco no longer fits and is cleared:
- the segmentation in scratch_cc/<scan> (chunk folders + mesh_cache only: deleted, it can be made again)
- the mesh status (renamed to a backup, like Reset) and the look previews
- the hand work (paint, bubbles, cylinder, sheets; stored in voxels of the old reco) -> moved to
  processed/<scan>/segmentation/hand_work_before_binning_<time>/ (kept, but it does not line up any more)
PLYs and their versions stay until new ones are written. undo=1 deletes reco_binned (can be made again) and
clears the same things.

Settings in voxels (DoG sigmas of the segmentation, sheet scale, cavity limit, ...) are physically factor x larger
on a binned reco, and its PLYs are factor x smaller in Blender units than an unbinned one.
"""

from pathlib import Path

import os
import re
import sys
import json
import time
import shutil
import getpass
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import tifffile

import mesh_status as ms

# ============================================================
# CONFIG
# ============================================================

DEFAULT_BEAMTIME = "/asap3/petra3/gpfs/p05/2023/data/11016663"

# binning in z, y and x (e.g. 4 for mfn_002: rawbin1 -> rawBin4)
FACTOR = 4

# slices binned at the same time (threads: reading is I/O, numpy releases the GIL); each holds ~2 source slices
# (6600^2 float32: ~350 MB)
WORKERS = 8

# a progress line at most this often
PRINT_SECONDS = 30

# hand work in voxels of the reco (make_meshes: REMOVE_FILE, ..., CYLINDER_FILE, SHEETS_FILE + its json)
HAND_WORK_SUFFIXES = ("_remove.tif", "_remove_axes.tif", "_amber_remove.tif", "_amber_remove_axes.tif",
                      "_bubbles.tif", "_cylinder.json", "_slabs.json", "_sheets.tif", "_sheets.json", "_big_sheets.tif",
                      "_big_sheets.json", "_sheet_rims.tif", "_sheet_rims.json")

# ============================================================
# HELPERS
# ============================================================


def log(text):

    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {text}", flush=True)


def binned_name(source, factor):
    """float32_rawbin1 x 4 -> float_rawBin4, reco/binning_2 x 2 -> float_rawBin4, else <source>_x<factor>."""

    m = re.search(r"(?:rawbin|binning)_?(\d+)", source.name, re.IGNORECASE)

    return f"float_rawBin{int(m.group(1)) * factor}" if m else f"{source.name}_x{factor}"


def write_info(base, scan, info):

    path = base / "processed" / scan / ms.BINNED_DIR_NAME / "binned.json"
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(info, indent=1))
    part.replace(path)


def bin_slice(files, out, factor, shape):
    """Mean of factor source slices, then of factor x factor pixel blocks; written as out (atomic)."""

    acc = None

    for f in files:
        img = tifffile.imread(f)
        if img.shape != shape:
            raise ValueError(f"{f.name}: shape {img.shape}, the first slice has {shape}")
        img = img.astype(np.float32, copy=False)
        if acc is None:
            acc = img.copy()
        else:
            acc += img

    ny, nx = shape[0] // factor, shape[1] // factor
    acc = acc[:ny * factor, :nx * factor].reshape(ny, factor, nx, factor).sum(axis=(1, 3))
    acc /= float(factor ** 3)

    part = out.with_name(out.name + ".part")
    tifffile.imwrite(part, acc.astype(np.float32, copy=False))
    part.replace(out)


def clear_old_results(base, scan, why):
    """What was made from the scan's previous reco: segmentation deleted, mesh status reset, look dropped, hand
    work moved aside. Returns lines for the log."""

    lines = []

    n, size, left = ms.delete_segmentation(base, scan)
    if n:
        lines.append(f"segmentation deleted ({n} files, {size / 1e9:.1f} GB)")
    if left:
        lines.append(f"not deleted (not made by inclusio) in scratch_cc/{scan}: {', '.join(left[:10])}")

    backup = ms.reset_status(base, scan)
    if backup:
        lines.append(f"mesh status reset (old: {backup.name})")

    try:
        import splat_batch
        if splat_batch.forget_look(base, scan, why=why):
            lines.append("look previews deleted")
    except Exception as e:
        lines.append(f"look not checked ({e})")

    seg_dir = base / "processed" / scan / "segmentation"
    hand = [seg_dir / f"{scan}{suffix}" for suffix in HAND_WORK_SUFFIXES if (seg_dir / f"{scan}{suffix}").exists()]

    if hand:
        aside = seg_dir / f"hand_work_before_binning_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        aside.mkdir()
        for f in hand:
            f.replace(aside / f.name)
        lines.append(f"hand work moved to {aside.name}: {', '.join(f.name for f in hand)}")

    return lines


# ============================================================
# BIN / UNDO
# ============================================================


def bin_scan(base, scan, factor, workers):
    """Bins the scan's original reco. Returns True when the binned reco is complete."""

    if ms.height_step_to_skip(base, scan):
        log(f"[SKIP] {scan}: height step, stitch first")
        return False

    reco = ms.find_reco(base, scan, binned=False)
    source = reco["path"]
    files = sorted(source.glob("*.tif"))

    if not files:
        log(f"[SKIP] {scan}: no tifs in {source}")
        return False

    n_out = len(files) // factor

    if n_out == 0:
        log(f"[SKIP] {scan}: only {len(files)} slices, fewer than the factor {factor}")
        return False

    root = base / "processed" / scan / ms.BINNED_DIR_NAME
    name = binned_name(source, factor)
    info = ms.binned_info(base, scan)

    # another factor or source: the old binned reco goes (it can be made again)
    if info and (info.get("factor") != factor or info.get("source") != str(source) or info.get("name") != name):
        old = ms.binned_folder(base, scan, info)
        log(f"[BIN] {scan}: binned reco x{info.get('factor')} of {info.get('source')} is replaced by x{factor}")
        if old is not None and old.is_dir():
            shutil.rmtree(old)
        (root / "binned.json").unlink(missing_ok=True)
        info = {}

    out_dir = root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    with tifffile.TiffFile(files[0]) as tif:
        shape = tif.pages[0].shape

    if info.get("done") and ms.count_tifs(out_dir) == n_out:
        log(f"[BIN] {scan}: binned reco x{factor} complete already ({out_dir})")
        return True

    info = dict(source=str(source), source_slices=len(files), source_shape=list(shape), factor=factor, name=name,
                n_slices=n_out, shape=[shape[0] // factor, shape[1] // factor], done=False,
                started_at=datetime.datetime.now().isoformat(timespec="seconds"), by=getpass.getuser(),
                host=ms.this_host())
    write_info(base, scan, info)

    outs = [out_dir / f"{scan}_{name}_{k:05d}.tif" for k in range(n_out)]
    todo = [k for k in range(n_out) if not outs[k].exists()]

    # leftovers of an interrupted run
    for f in out_dir.glob("*.part"):
        f.unlink()

    log(f"[BIN] {scan}: {len(files)} slices {shape[0]} x {shape[1]} from {source} -> {n_out} slices "
        f"{shape[0] // factor} x {shape[1] // factor} in {out_dir} ({len(todo)} to do, {workers} workers)")

    t0 = time.time()
    last = 0.0
    done = 0

    with ThreadPoolExecutor(workers) as pool:

        futures = {pool.submit(bin_slice, files[k * factor:(k + 1) * factor], outs[k], factor, shape): k
                   for k in todo}

        for future in as_completed(futures):

            future.result()
            done += 1

            if time.time() - last > PRINT_SECONDS or done == len(todo):
                last = time.time()
                elapsed = last - t0
                eta = elapsed / done * (len(todo) - done)
                log(f"[BIN] {scan}: {n_out - len(todo) + done}/{n_out} slices "
                    f"({(n_out - len(todo) + done) / n_out:.1%}), elapsed {datetime.timedelta(seconds=int(elapsed))}, "
                    f"ETA {datetime.timedelta(seconds=int(eta))}")

    if ms.count_tifs(out_dir) != n_out:
        log(f"[ERROR] {scan}: {ms.count_tifs(out_dir)} binned slices, expected {n_out}; run again")
        return False

    # first clear what was made from the old reco, then switch: an interruption in between leaves the old reco
    # in use (a rerun only does the switch)
    for line in clear_old_results(base, scan, why=f"reco binned x{factor}"):
        log(f"[BIN] {scan}: {line}")

    info.update(done=True, finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
    write_info(base, scan, info)

    log(f"[BIN] {scan}: done, the scan is 'to segment' with the binned reco")

    return True


def undo_scan(base, scan):
    """Deletes the binned reco: the scan goes back to its original reco (to segment)."""

    info = ms.binned_info(base, scan)
    root = base / "processed" / scan / ms.BINNED_DIR_NAME

    if not info and not root.is_dir():
        log(f"[UNDO] {scan}: no binned reco")
        return

    was_used = bool(info.get("done"))

    if root.is_dir():
        shutil.rmtree(root)

    log(f"[UNDO] {scan}: binned reco deleted ({root})")

    if was_used:
        for line in clear_old_results(base, scan, why="binned reco removed"):
            log(f"[UNDO] {scan}: {line}")


# ============================================================
# MAIN
# ============================================================


def parse_args(argv):

    args = dict(scans="", factor=str(FACTOR), workers=str(WORKERS), beamtime="", undo="0")

    for a in argv:

        k, eq, v = a.partition("=")

        if not eq or k not in args:
            print(f"[ERROR] unknown option {a} (see the top of {Path(__file__).name})")
            sys.exit(1)

        args[k] = v

    base = Path(args["beamtime"] or ms.user_beamtime() or DEFAULT_BEAMTIME)
    scans = [s for s in args["scans"].split(",") if s]

    if not scans:
        print("[ERROR] scans=a,b needed")
        sys.exit(1)

    factor = int(args["factor"])

    if factor < 2:
        print("[ERROR] factor must be 2 or more")
        sys.exit(1)

    return base, scans, factor, max(1, int(args["workers"])), args["undo"] == "1"


def main():

    base, scans, factor, workers, undo = parse_args(sys.argv[1:])

    log(f"[MAIN] beamtime {base}, {'undo' if undo else f'binning x{factor}'}: {', '.join(scans)}")

    failed = []

    for scan in scans:

        if not (base / "processed" / scan).is_dir():
            log(f"[SKIP] {scan}: no processed/{scan}")
            failed.append(scan)
            continue

        try:
            if undo:
                undo_scan(base, scan)
            elif not bin_scan(base, scan, factor, workers):
                failed.append(scan)
        except Exception as e:
            import traceback
            log(f"[ERROR] {scan}: {e}\n{traceback.format_exc()}")
            failed.append(scan)

    log(f"[MAIN] finished" + (f", not done: {', '.join(failed)}" if failed else ""))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
