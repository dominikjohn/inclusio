"""
Segmentation of the inclusion and the amber (difference of Gaussians, GPU).

Reads a queue file written by scan_overview.py (one scan name per line)
and segments all scans with one worker process per GPU.

    python multigpu_segmentation_DoG_batch.py                 # default queue file
    python multigpu_segmentation_DoG_batch.py my_queue.txt

Resumable: finished chunks are skipped, so after a crash just start it again.
"""

from pathlib import Path

import os
import re
import sys
import time
import datetime

import numpy as np
import tifffile


from scipy.ndimage import binary_fill_holes

from skimage.filters import threshold_triangle

from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed
)
from concurrent.futures.process import BrokenProcessPool

import multiprocessing as mp

# ============================================================
# CONFIG
# ============================================================

# used if the queue file has no "# beamtime:" header
BASE_PATH = Path(
    "/asap3/petra3/gpfs/p05/2023/data/11016663"
)

SUB_DIR = Path(
    "reco/float_rawBin2"
)

QUEUE_FILE = (
    Path.home()
    / "ambcat"
    / f"queue_{BASE_PATH.name}.txt"
)

CHUNK_DEPTH = 256
OVERLAP = 24

FILLHOLES_WORKERS = 8

# host RAM per voxel of an extended chunk while it is processed (slices, bottomhat, tophat, their sum, mask, incluse,
# amber, ...: ~30 bytes) and the share of the free RAM the workers may use together: fewer workers than GPUs when
# the slices are huge (e.g. mfn_002: 5k x 5k slices = ~230 GB per chunk)
HOST_BYTES_PER_VOXEL = 32
HOST_MEMORY_SHARE = 0.8

# only the first N chunks per scan, for testing
TEST_MODE = False
TEST_CHUNKS = 2

CHUNK_SUBDIRS = (
    "incluse_chunks",
    "amber_chunks",
    "mask_chunks",
    "inverse_mask_chunks",
    "tophat_chunks",
    "bottomhat_chunks",
)


# ============================================================
# LOGGING
# ============================================================

LOG_FILE = None


def log(msg):

    line = (
        f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} "
        f"{msg}"
    )

    print(line, flush=True)

    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")


def fmt_time(seconds):

    return str(
        datetime.timedelta(seconds=int(seconds))
    )

# ============================================================
# FILL HOLES
# ============================================================

def fill_slice(img):

    return binary_fill_holes(
        img
    )


def parallel_fill_holes(mask):

    with ProcessPoolExecutor(
        max_workers=FILLHOLES_WORKERS
    ) as pool:

        filled = list(

            pool.map(
                fill_slice,
                mask,
                chunksize=4
            )

        )

    return np.stack(
        filled,
        axis=0
    )

# ============================================================
# GPU WORKER
# ============================================================

# every worker process owns exactly one GPU for its whole lifetime
WORKER_GPU = None


def init_worker(gpu_queue):

    global WORKER_GPU

    WORKER_GPU = gpu_queue.get()

    import cupy as cp

    cp.cuda.Device(WORKER_GPU).use()


def save_tif(path, data):

    # write under a temp name first, so a killed job never leaves
    # a half-written chunk that the resume check would accept
    tmp = path.with_name(
        path.name + ".part"
    )

    with open(tmp, "wb") as fh:
        tifffile.imwrite(
            fh,
            data
        )

    os.replace(
        tmp,
        path
    )


def chunk_files(out_dir, chunk_id):

    return {
        d: out_dir / d / f"{d.replace('_chunks', '')}_chunk_{chunk_id:03d}.tif"
        for d in CHUNK_SUBDIRS
    }


# ============================================================
# GPU MEMORY: FILTERS IN SLABS
# ============================================================

# a chunk (256 slices + 2 x 24 overlap) is filtered on the GPU in z slabs that fit into this share of the GPU's
# free memory (avoids running out of memory on wide scans / with other jobs on the GPU). The chunk files stay
# 256 slices and the result is exactly the one of the whole block: every slab gets margins wider than the filters
# reach in z, the margins are thrown away.
GPU_MEMORY_SHARE = 0.8

# GPU bytes per voxel of a slab at the peak of each stage (float32 copies alive at once: raw, closing, bottomhat,
# two Gaussians + work array, DoG, opening, tophat), with some headroom
FILTER_BYTES_PER_VOXEL = 36
MASK_BYTES_PER_VOXEL = 6
AMBER_BYTES_PER_VOXEL = 16

# slices of margin: Gaussian sigma 7 reaches 28 slices (truncate 4), the opening of the DoG 6 more, the closing 10;
# the mask clean-up (2 closings + 2 openings, 3x3x3 cross) 8
FILTER_MARGIN = 40
MASK_MARGIN = 10

# the same reach in the slice plane, used when even the thinnest slab does not fit and the slabs are also cut into
# bands of rows (e.g. mfn_002: ~6600 x 6600 slices, 8 + 2 x 40 slices = ~137 GB > the GPU): the
# filters / mask as in z, the amber blur sigma 3 in the plane (truncate 4: 12 pixels)
FILTER_PLANE_MARGIN = 40
MASK_PLANE_MARGIN = 10
AMBER_PLANE_MARGIN = 16

# thinnest slab tried after running out of memory anyway; narrowest band of rows
GPU_MIN_SLAB = 8
GPU_MIN_ROWS = 64

CUPY_NDI = None


def filter_slab(xp, ndi, block):
    """Bottom-hat and top-hat of the DoG of one block (xp/ndi: cupy + cupyx.scipy.ndimage, or numpy + scipy
    for the test)."""

    raw = xp.asarray(block, dtype=xp.float32)

    closed = ndi.grey_closing(raw, size=(11, 11, 11))
    bottomhat = closed - raw
    del closed

    dog_small = ndi.gaussian_filter(raw, sigma=(2.5, 2.5, 2.5))
    dog_large = ndi.gaussian_filter(raw, sigma=(7.0, 7.0, 7.0))
    del raw
    dog = dog_small - dog_large
    del dog_small, dog_large

    opened = ndi.grey_opening(dog, size=(6, 6, 6))
    tophat = dog - opened
    del dog, opened

    return bottomhat, tophat


def mask_slab(xp, ndi, block):
    """Binary close twice, open twice."""

    m = xp.asarray(block)
    m = ndi.binary_closing(m)
    m = ndi.binary_closing(m)
    m = ndi.binary_opening(m)
    m = ndi.binary_opening(m)

    return m


def amber_slab(xp, ndi, block):

    return ndi.gaussian_filter(xp.asarray(block, dtype=xp.float32), sigma=(0, 3, 3))


def block_size(xp, shape, bytes_per_voxel, margin, plane_margin):
    """(slices, rows) per block (without margins) that fit into GPU_MEMORY_SHARE of the free GPU memory. The whole
    block in one piece if it fits, else z slabs of whole slices, else (very wide slices) also bands of rows: slices
    and rows about equal, so the margins cost as little as possible."""

    n, height, width = shape[0], shape[1], int(np.prod(shape[2:]))

    if xp.__name__ == "numpy":
        return n, height

    free_pool(xp)
    free, total = xp.cuda.Device().mem_info

    fit = int(GPU_MEMORY_SHARE * free // bytes_per_voxel)

    if fit >= n * height * width:
        return n, height

    # z slabs of whole slices
    depth = fit // (height * width) - 2 * margin
    if depth >= GPU_MIN_SLAB:
        return min(depth, n), height

    # blocks of slices x rows: (d + 2 m) (r + 2 p) <= fit / width
    area = fit / width
    side = int(area ** 0.5)
    depth = max(GPU_MIN_SLAB, min(n, side - 2 * margin))
    rows = int(area // (depth + 2 * margin)) - 2 * plane_margin

    return depth, max(GPU_MIN_ROWS, min(height, rows))


def in_blocks(xp, fn, src, outs, depth, rows, margin, plane_margin):
    """fn on blocks of src (host array): depth slices x rows rows, with margin slices and plane_margin rows on each
    side; the block cores go into outs (host arrays of src's shape). Also covers whole slices (rows >= height) and
    the whole block in one piece (depth >= len(src))."""

    n, height = src.shape[0], src.shape[1]

    for s0 in range(0, n, depth):

        s1 = min(n, s0 + depth)
        a, b = max(0, s0 - margin), min(n, s1 + margin)

        for r0 in range(0, height, rows):

            r1 = min(height, r0 + rows)
            c, d = (0, height) if rows >= height else (max(0, r0 - plane_margin), min(height, r1 + plane_margin))

            part_in = src[a:b] if rows >= height else np.ascontiguousarray(src[a:b, c:d])
            results = fn(part_in)

            for out, r in zip(outs, results):
                core = r[s0 - a:s1 - a, r0 - c:r1 - c]
                out[s0:s1, r0:r1] = xp.asnumpy(core) if xp.__name__ != "numpy" else core

            del results, part_in


def run_in_slabs(xp, gpu_id, fn, src, outs, bytes_per_voxel, margin, what, plane_margin=0):
    """in_blocks with the size from the free GPU memory; out of memory anyway (other jobs on the GPU): half the
    rows, then half the slab, down to GPU_MIN_ROWS / GPU_MIN_SLAB. Returns (slices, rows) used."""

    n, height = src.shape[0], src.shape[1]
    depth, rows = block_size(xp, src.shape, bytes_per_voxel, margin, plane_margin)

    while True:

        if depth < n or rows < height:
            print(f"[GPU {gpu_id}] {what}: blocks of {depth} slices (+{margin} margin)"
                  + (f" x {rows} rows (+{plane_margin} margin)" if rows < height else "")
                  + f" to stay within {GPU_MEMORY_SHARE:.0%} of the free GPU memory", flush=True)

        try:
            in_blocks(xp, fn, src, outs, depth, rows, margin, plane_margin)
            return depth, rows

        except Exception as e:
            if type(e).__name__ != "OutOfMemoryError" or (depth <= GPU_MIN_SLAB and rows <= GPU_MIN_ROWS):
                raise
            free_pool(xp)
            if rows > GPU_MIN_ROWS and (rows < height or depth <= GPU_MIN_SLAB):
                rows = max(GPU_MIN_ROWS, min(rows, height) // 2)
            else:
                depth = max(GPU_MIN_SLAB, min(depth, n) // 2)
            print(f"[GPU {gpu_id}] {what}: out of GPU memory, retrying with blocks of {depth} slices x "
                  f"{min(rows, height)} rows", flush=True)

        finally:
            free_pool(xp)


def free_pool(xp):
    """Gives CuPy's cached GPU memory back (also after a failed slab)."""

    if xp.__name__ != "numpy":
        xp.get_default_memory_pool().free_all_blocks()


def process_chunk(job):

    import cupy as cp

    global CUPY_NDI

    import cupyx.scipy.ndimage as CUPY_NDI

    (
        scan_name,
        out_dir,
        chunk_id,
        start,
        stop,
        ext_start,
        slice_files
    ) = job

    gpu_id = WORKER_GPU

    out = chunk_files(
        out_dir,
        chunk_id
    )

    # --------------------------------------------------------
    # RESUME
    # --------------------------------------------------------

    if all(f.exists() for f in out.values()):

        return scan_name, chunk_id, gpu_id, None

    cp.cuda.Device(gpu_id).use()

    t0 = time.time()

    # --------------------------------------------------------
    # LOAD (host)
    # --------------------------------------------------------

    stack = np.stack(
        [
            tifffile.imread(f)
            for f in slice_files
        ],
        axis=0
    )

    # --------------------------------------------------------
    # FILTERS ON THE GPU, IN SLABS THAT FIT (whole blocks run out of memory on some scans)
    # --------------------------------------------------------

    # bottomhat, tophat (and their sum) for the whole extended block, exactly as one piece would give them
    bottomhat_cpu = np.empty(stack.shape, np.float32)
    tophat_cpu = np.empty(stack.shape, np.float32)

    run_in_slabs(
        cp, gpu_id, lambda b: filter_slab(cp, CUPY_NDI, b), stack, (bottomhat_cpu, tophat_cpu),
        FILTER_BYTES_PER_VOXEL, FILTER_MARGIN, f"{scan_name} chunk {chunk_id}, filters", FILTER_PLANE_MARGIN
    )

    enhanced_cpu = bottomhat_cpu + tophat_cpu

    # --------------------------------------------------------
    # TRIANGLE
    # --------------------------------------------------------

    thr = threshold_triangle(
        enhanced_cpu[
            ::4,
            ::4,
            ::4
        ]
    )

    mask = (
        enhanced_cpu > thr
    )

    del enhanced_cpu

    # --------------------------------------------------------
    # BINARY CLOSE / OPEN (GPU, slabs)
    # --------------------------------------------------------

    cleaned = np.empty(mask.shape, bool)

    run_in_slabs(
        cp, gpu_id, lambda b: (mask_slab(cp, CUPY_NDI, b),), mask, (cleaned,),
        MASK_BYTES_PER_VOXEL, MASK_MARGIN, f"{scan_name} chunk {chunk_id}, mask", MASK_PLANE_MARGIN
    )

    mask = cleaned
    del cleaned

    # --------------------------------------------------------
    # FILL HOLES
    # --------------------------------------------------------

    mask = parallel_fill_holes(
        mask
    )

    inverse_mask = np.logical_not(
        mask
    )

    # --------------------------------------------------------
    # INCLUSE
    # --------------------------------------------------------

    incluse = (
        bottomhat_cpu
        * mask
    ).astype(np.float32, copy=False)

    # --------------------------------------------------------
    # AMBER (blur in the slice plane only: slabs need no margin)
    # --------------------------------------------------------

    amber_blur = np.empty(stack.shape, np.float32)

    run_in_slabs(
        cp, gpu_id, lambda b: (amber_slab(cp, CUPY_NDI, b),), stack, (amber_blur,),
        AMBER_BYTES_PER_VOXEL, 0, f"{scan_name} chunk {chunk_id}, amber", AMBER_PLANE_MARGIN
    )

    del stack

    amber = (
        amber_blur
        * inverse_mask
    ).astype(np.float32, copy=False)

    # --------------------------------------------------------
    # REMOVE OVERLAP
    # --------------------------------------------------------

    core = slice(
        start - ext_start,
        start - ext_start + stop - start
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_tif(out["incluse_chunks"], incluse[core])
    save_tif(out["amber_chunks"], amber[core])
    save_tif(out["tophat_chunks"], tophat_cpu[core])
    save_tif(out["bottomhat_chunks"], bottomhat_cpu[core])
    save_tif(out["mask_chunks"], mask[core].astype(np.uint8) * 255)
    save_tif(out["inverse_mask_chunks"], inverse_mask[core].astype(np.uint8) * 255)

    cp.get_default_memory_pool().free_all_blocks()

    return scan_name, chunk_id, gpu_id, (time.time() - t0, thr)

# ============================================================
# QUEUE / JOBS
# ============================================================

def available_ram():
    """Free host RAM in bytes (MemAvailable), None if unknown."""

    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass

    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def worker_count(jobs, n_gpus):
    """GPU workers that fit into HOST_MEMORY_SHARE of the free RAM with the biggest slices of the queue (at least 1)."""

    slice_voxels = 0

    for files in {job[6][0] for job in jobs}:
        with tifffile.TiffFile(files) as tif:
            shape = tif.pages[0].shape
        slice_voxels = max(slice_voxels, int(np.prod(shape[-2:])))

    per_chunk = (CHUNK_DEPTH + 2 * OVERLAP) * slice_voxels * HOST_BYTES_PER_VOXEL
    free = available_ram()

    if free is None:
        return n_gpus, per_chunk, free

    return max(1, min(n_gpus, int(HOST_MEMORY_SHARE * free // per_chunk))), per_chunk, free

def read_queue(path):

    base = BASE_PATH
    names = []

    for line in Path(path).read_text().splitlines():

        line = line.strip()

        if line.startswith("# beamtime:"):
            base = Path(line.split(":", 1)[1].strip())
            continue

        if line and not line.startswith("#"):
            names.append(line)

    return base, names


def build_jobs(base, scan_name):

    # reco/float_rawBin2, reco_phase/*/float_rawBin2 or the beamtime's setting (mesh_status.find_reco)
    import mesh_status

    # height steps (_a, _b, _step00, ...) wait for stitching, unless their scan was split into steps
    if mesh_status.height_step_to_skip(base, scan_name):

        log(f"[SKIP] {scan_name}: height step, stitch first (or 'Split into steps' in the launcher)")
        return []

    reco = mesh_status.find_reco(base, scan_name)
    input_folder = reco["path"]

    if reco["n_slices"]:
        log(f"[MAIN] {scan_name}: slices from {input_folder}"
            + (f" (also tifs in: {', '.join(str(p) for p in reco['others'])})" if reco["others"] else ""))

    files = sorted(
        input_folder.glob("*.tif")
    )

    if not files:

        log(f"[SKIP] {scan_name}: no tifs in {input_folder}")
        return []

    out_dir = (
        base
        / "scratch_cc"
        / scan_name
    )

    for d in CHUNK_SUBDIRS:
        (out_dir / d).mkdir(
            parents=True,
            exist_ok=True
        )

    n_slices = len(files)

    jobs = []

    for chunk_id, start in enumerate(
        range(0, n_slices, CHUNK_DEPTH)
    ):

        stop = min(
            n_slices,
            start + CHUNK_DEPTH
        )

        ext_start = max(
            0,
            start - OVERLAP
        )

        ext_stop = min(
            n_slices,
            stop + OVERLAP
        )

        jobs.append(
            (
                scan_name,
                out_dir,
                chunk_id,
                start,
                stop,
                ext_start,
                files[ext_start:ext_stop]
            )
        )

    if TEST_MODE:
        jobs = jobs[:TEST_CHUNKS]

    return jobs

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    mp.set_start_method(
        "spawn",
        force=True
    )

    queue_file = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else QUEUE_FILE
    )

    base, scan_names = read_queue(
        queue_file
    )

    LOG_FILE = queue_file.with_suffix(".log")

    import cupy as cp

    N_GPUS = cp.cuda.runtime.getDeviceCount()

    del cp

    log("=====================================")
    log(f"BATCH SEGMENTATION (DoG)")
    log(f"Queue:    {queue_file}")
    log(f"Beamtime: {base}")
    log(f"Scans:    {len(scan_names)}")
    log(f"GPUs:     {N_GPUS}")
    log(f"Log:      {LOG_FILE}")
    log("=====================================")

    # --------------------------------------------------------
    # JOB LIST
    # --------------------------------------------------------

    jobs = []
    scan_total = {}

    for name in scan_names:

        scan_jobs = build_jobs(
            base,
            name
        )

        if scan_jobs:

            scan_total[name] = len(scan_jobs)
            jobs.extend(scan_jobs)

            log(f"[QUEUE] {name}: {len(scan_jobs)} chunks")

    if not jobs:

        log("Nothing to do.")
        sys.exit(0)

    log(f"[QUEUE] total: {len(jobs)} chunks in {len(scan_total)} scans")

    n_workers, per_chunk, free = worker_count(jobs, N_GPUS)

    log(f"[MAIN] host RAM: ~{per_chunk / 1e9:.0f} GB per chunk, "
        + (f"{free / 1e9:.0f} GB free" if free is not None else "free RAM unknown")
        + f" -> {n_workers} of {N_GPUS} GPUs at a time"
        + ("" if n_workers == N_GPUS else " (the slices are big: fewer chunks at once so the RAM is enough)"))

    if free is not None and per_chunk > HOST_MEMORY_SHARE * free:
        log(f"[WARN] one chunk needs ~{per_chunk / 1e9:.0f} GB, more than {100 * HOST_MEMORY_SHARE:.0f} % of the free "
            "RAM: it may be killed (out of memory)")

    log("")

    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    scan_done = {name: 0 for name in scan_total}
    scan_failed = {name: 0 for name in scan_total}

    completed = 0
    computed = 0
    compute_time = 0.0

    t0 = time.time()

    ctx = mp.get_context("spawn")

    gpu_queue = ctx.Queue()

    for g in range(N_GPUS):
        gpu_queue.put(g)

    try:

        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=init_worker,
            initargs=(gpu_queue,)
        ) as pool:

            futures = {}

            for job in jobs:

                fut = pool.submit(
                    process_chunk,
                    job
                )

                futures[fut] = job

            for fut in as_completed(futures):

                scan_name, _, chunk_id = futures[fut][:3]

                completed += 1

                try:

                    _, _, gpu_id, info = fut.result()

                except BrokenProcessPool:
                    raise

                except Exception as e:

                    scan_failed[scan_name] += 1

                    log(
                        f"[ERROR] {scan_name} "
                        f"chunk {chunk_id:03d}: "
                        f"{type(e).__name__}: {e}"
                    )

                else:

                    scan_done[scan_name] += 1

                    if info is None:

                        status = "skipped (exists)"

                    else:

                        dt, thr = info

                        computed += 1
                        compute_time += dt

                        status = f"{dt:.1f} s, triangle={thr:.4g}, GPU {gpu_id}"

                    log(
                        f"[CHUNK] {scan_name} "
                        f"{chunk_id:03d} "
                        f"({scan_done[scan_name]}/{scan_total[scan_name]}) "
                        f"{status}"
                    )

                # ------------------------------------------------
                # SCAN FINISHED
                # ------------------------------------------------

                if scan_done[scan_name] + scan_failed[scan_name] == scan_total[scan_name]:

                    result = (
                        "OK"
                        if scan_failed[scan_name] == 0
                        else f"{scan_failed[scan_name]} CHUNKS FAILED"
                    )

                    log(
                        f"[SCAN] {scan_name} finished: {result}"
                    )

                # ------------------------------------------------
                # OVERALL PROGRESS
                # ------------------------------------------------

                elapsed = time.time() - t0
                remaining = len(jobs) - completed

                # wall time per computed chunk, skipped chunks don't count
                eta = (
                    fmt_time(elapsed / computed * remaining)
                    if computed
                    else "?"
                )

                scans_finished = sum(
                    1 for n in scan_total
                    if scan_done[n] + scan_failed[n] == scan_total[n]
                )

                log(
                    f"[MAIN] "
                    f"{completed}/{len(jobs)} chunks "
                    f"({100.0 * completed / len(jobs):.1f}%), "
                    f"{scans_finished}/{len(scan_total)} scans, "
                    f"elapsed {fmt_time(elapsed)}, "
                    f"ETA {eta}"
                )

    except BrokenProcessPool:

        log("[ERROR] A worker process died (out of memory?). Start the script again, it resumes.")

    except KeyboardInterrupt:

        log("[ABORT] Interrupted. Start the script again, it resumes.")
        raise

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    log("")
    log("=====================================")
    log("SUMMARY")

    for name in scan_total:

        if scan_failed[name]:
            state = f"FAILED ({scan_failed[name]} chunks)"
        elif scan_done[name] == scan_total[name]:
            state = "done"
        else:
            state = f"incomplete ({scan_done[name]}/{scan_total[name]})"

        log(f"   {state:<20} {name}")

    log(f"Walltime: {fmt_time(time.time() - t0)}")
    log("=====================================")
