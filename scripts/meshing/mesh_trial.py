"""
Headless mesh trials (no napari, no graphics card): for one scan and one or more settings,
mesh the kept objects and write a contact sheet + numbers, optionally the final PLY.
Meant for trying settings in a loop (by hand or by an agent) and for batch runs.

    python mesh_trial.py <scan> [key=value ...]

    volume=tophat        incluse_mask | amber_mask | tophat | bottomhat
    binning=4            one value or a list: binning=4,2
    iso=60               one value or a list: iso=40,50,60
    keep=1               one value or a list
    smooth=0             smoothing iterations (one value or a list; default for write=1: PLY_SMOOTHING)
    write=0              1 = also write the PLY (only with a single setting)
    save_as=             incluse | amber (default from the volume, like the GUI)
    note=                free text saved with the PLY settings (e.g. why these settings)
    beamtime=            other beamtime folder (default BASE_PATH of make_meshes.py)

Per setting, in processed/<scan>/segmentation/mesh_trials/:
    <volume>_bin<b>_iso<iso>_keep<k>.png    contact sheet 4 x 3: 8 side views every 45 degrees,
                                            top, bottom (full resolution mesh), then two cuts
                                            through the biggest object (z and y): grey = data,
                                            orange = kept, blue = above iso but discarded
    <volume>_bin<b>_iso<iso>_keep<k>.json   numbers (object sizes, triangles, surface, ...)

The painted remove area of the scan (make_meshes GUI) is applied. Loading the float chunks
takes minutes; the window and the binned volumes (bin >= 2) are cached in
scratch_cc/<scan>/mesh_cache/, so later calls on the same scan start in seconds.
The last line printed is a JSON summary of all settings of this call.
"""

from pathlib import Path

import sys
import json
import time
import itertools

import numpy as np

import make_meshes as mm

# ============================================================
# CONFIG
# ============================================================

# pixels per panel of the contact sheet (4 x 3 panels)
PANEL = 500

# side views around the slice axis (degrees), then top, bottom and the two cuts
SIDE_ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)

SHEET_COLUMNS = 4

# side views look slightly from above (0 = horizontal)
SIDE_ELEVATION = 0.35

# colours of the cuts (RGB 0..1)
KEPT_COLOUR = (1.0, 0.62, 0.1)
DISCARDED_COLOUR = (0.25, 0.5, 1.0)

TRIAL_DIR_NAME = "mesh_trials"

# ============================================================
# ARGUMENTS
# ============================================================

def parse_args(argv):

    if not argv or "=" in argv[0]:
        print(__doc__)
        sys.exit(1)

    args = dict(
        scan=argv[0].strip("/").split("/")[-1],
        volume=mm.DEFAULT_VOLUME,
        binning="4",
        iso=str(mm.DEFAULTS["iso"]),
        keep="1",
        smooth="",
        write="0",
        save_as="",
        note="",
        beamtime="",
    )

    for a in argv[1:]:

        k, _, v = a.partition("=")

        if k not in args:
            print(f"[ERROR] unknown option {k} (see the top of {Path(__file__).name})")
            sys.exit(1)

        args[k] = v

    def ints(text):
        return [int(v) for v in text.split(",") if v]

    args["binning"] = ints(args["binning"])
    args["iso"] = ints(args["iso"])
    args["keep"] = ints(args["keep"])
    args["smooth"] = ints(args["smooth"]) or [None]
    args["write"] = args["write"] == "1"

    return args

# ============================================================
# BINNED VOLUMES (cache in make_meshes: scratch_cc/<scan>/mesh_cache)
# ============================================================

def binned_volumes(volume_name, binnings, limits, mapped=False):
    """{b: binned volume}; full-resolution data only loaded if a binning is not cached. mapped: bin 1 may stay
    memory-mapped (the crop then reads only its part)."""

    out = {}

    for b in binnings:

        binned = mm.load_binned_cache(volume_name, b, limits)

        if binned is not None:
            out[b] = binned

    missing = [b for b in binnings if b not in out]

    # too big for the full volume in memory (e.g. mfn_002): coarse binnings chunk by chunk, fine ones only
    # as a stand-in that reads a crop box from the chunks (cropped_selection)
    if missing and mm.is_big(volume_name) and not mm.binned_cache_path(volume_name, 1, limits).exists():

        coarse = [b for b in missing if b >= mm.CACHE_MIN_BINNING]

        if coarse:
            out.update(mm.bin_from_chunks(volume_name, limits, coarse))

        nz, ny, nx = mm.volume_shape(volume_name)

        for b in missing:
            if b < mm.CACHE_MIN_BINNING:
                out[b] = dict(on_demand=volume_name, b=b, limits=limits, shape=(nz // b, ny // b, nx // b))

        return out

    if missing:

        # the full-resolution cache if there is one (much faster than the float chunks); made here only with
        # SAVE_FULL_CACHE (the batch: a bin-1 check keeps it for the PLY, which deletes it)
        full = mm.load_full_8bit(volume_name, limits,
                                 save=SAVE_FULL_CACHE and any(b < mm.CACHE_MIN_BINNING for b in missing))

        if isinstance(full, np.memmap) and not mapped:
            full = np.array(full)

        for b in missing:
            out[b] = mm.bin_volume(full, b)
            mm.save_binned_cache(volume_name, b, limits, out[b])

        del full

    return out

# views of a contact sheet drawn at the same time (threads)
RENDER_THREADS = 10

# bin 1 / 2 trials and PLYs of the inclusion volumes work on the box around the objects kept at bin 4 (grown until
# nothing kept touches it: same result as the whole volume), like "crop to inclusion" in the mesh GUI
CROP_FINE = True

# make the full-resolution cache when bin 1 / 2 is needed (mesh_batch sets it: bin-1 check, then PLY)
SAVE_FULL_CACHE = False

# a panel draws at most this many triangles per pixel (an even sample of a bigger mesh: same picture, outline within
# 0.1 %; a full bin-1 mesh of 84 M triangles takes 47 s per view)
SHEET_TRIANGLES_PER_PIXEL = 8

# ============================================================
# CONTACT SHEET
# ============================================================

def unit(v):

    v = np.asarray(v, np.float64)

    return v / np.linalg.norm(v)


def views():
    """(name, view direction, up direction) in napari world order z, y, x (z = slice axis)."""

    z = np.array([1.0, 0.0, 0.0])

    out = []

    for angle in SIDE_ANGLES:
        a = np.radians(angle)
        side = np.array([0.0, np.sin(a), np.cos(a)])
        out.append((f"side {angle}", unit(side + SIDE_ELEVATION * z), z))

    out.append(("top", -z, np.array([0.0, 1.0, 0.0])))
    out.append(("bottom", z, np.array([0.0, 1.0, 0.0])))

    return out


def fit_camera(verts_zyx, view, up, size):
    """Centre and zoom so the whole mesh fills the panel."""

    view = unit(view)
    up = unit(up - up.dot(view) * view)
    right = np.cross(view, up)

    sample = verts_zyx[::max(1, len(verts_zyx) // 200_000)]

    centre = 0.5 * (sample.min(axis=0) + sample.max(axis=0))

    rel = sample - centre

    half_x = np.abs(rel @ right).max()
    half_y = np.abs(rel @ up).max()

    zoom = 0.92 * min(size[1] / (2 * half_x + 1e-6), size[0] / (2 * half_y + 1e-6))

    return centre, zoom


def cut_panel(volume, kept, discarded, axis, index):
    """Grey slice with kept (orange) and discarded-above-iso (blue) on top, fitted into a panel."""

    take = lambda a: np.take(a, index, axis=axis)

    grey = take(volume).astype(np.float32) / 255.0

    rgb = np.repeat(grey[..., None], 3, axis=2)

    k = take(kept) > 0
    d = take(discarded)

    rgb[k] = 0.5 * rgb[k] + 0.5 * np.array(KEPT_COLOUR)
    rgb[d] = 0.5 * rgb[d] + 0.5 * np.array(DISCARDED_COLOUR)

    # nearest-neighbour scaling into the panel, aspect kept
    h, w = rgb.shape[:2]

    s = PANEL / max(h, w)

    ys = np.minimum((np.arange(int(h * s)) / s).astype(int), h - 1)
    xs = np.minimum((np.arange(int(w * s)) / s).astype(int), w - 1)

    panel = np.zeros((PANEL, PANEL, 3), np.float32)

    small = rgb[ys][:, xs]

    panel[:small.shape[0], :small.shape[1]] = small

    return (panel * 255).astype(np.uint8)


def panel_names():

    return [name for name, _, _ in views()] + ["cut z", "cut y"]


def contact_sheet(verts, faces, volume, kept, discarded):

    verts_zyx = verts[:, ::-1]

    step = int(np.ceil(len(faces) / (SHEET_TRIANGLES_PER_PIXEL * PANEL * PANEL)))

    if step > 1:
        print(f"[RENDER] contact sheet: every {step}th of {len(faces):,} triangles (enough for {PANEL} px panels)")
        faces = faces[::step]

    def panel(view_up):

        _, view, up = view_up

        if not len(faces):
            return np.zeros((PANEL, PANEL, 3), np.uint8)

        centre, zoom = fit_camera(verts_zyx, view, up, (PANEL, PANEL))

        return mm.render_view(verts_zyx, faces, centre, view, up, zoom, (PANEL, PANEL))

    # the views are drawn at the same time: numpy does most of the work outside the GIL (drawn one view after the
    # other, the sheets took ~70 % of a sweep's time)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=RENDER_THREADS) as pool:
        panels = list(pool.map(panel, views()))

    # cuts through the centre of the biggest kept object (or the volume centre)
    if kept.max() > 0:
        centre = [int(np.mean(c)) for c in np.nonzero(kept == 1)]
    else:
        centre = [n // 2 for n in kept.shape]

    panels.append(cut_panel(volume, kept, discarded, 0, centre[0]))
    panels.append(cut_panel(volume, kept, discarded, 1, centre[1]))

    while len(panels) % SHEET_COLUMNS:
        panels.append(np.zeros((PANEL, PANEL, 3), np.uint8))

    rows = [
        np.concatenate(panels[i:i + SHEET_COLUMNS], axis=1)
        for i in range(0, len(panels), SHEET_COLUMNS)
    ]

    sheet = np.concatenate(rows, axis=0)

    # thin separators between the panels
    for i in range(1, len(rows)):
        sheet[i * PANEL - 1:i * PANEL + 1, :] = 60
    for i in range(1, SHEET_COLUMNS):
        sheet[:, i * PANEL - 1:i * PANEL + 1] = 60

    return sheet

# ============================================================
# NUMBERS
# ============================================================

def surface_area(verts, faces):

    if not len(faces):
        return 0.0

    v = verts[faces].astype(np.float64)

    return float(0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum())


def numbers(scan, volume_name, b, iso, keep, limits, kept, discarded, sizes, verts, faces, area, seconds):

    kept_voxels = int((kept > 0).sum())

    above_iso = kept_voxels + int(discarded.sum())

    surface = surface_area(verts, faces)

    # unbinned voxel units
    kept_volume = kept_voxels * b**3

    return dict(
        scan=scan,
        volume=volume_name,
        binning=b,
        iso=iso,
        keep=keep,
        window=[float(v) for v in limits],
        remove_area_painted=area is not None,
        objects=int(len(sizes)),
        biggest_objects_voxels=[int(s) for s in sizes[:mm.PRINT_OBJECTS]],
        second_to_first=float(sizes[1] / sizes[0]) if len(sizes) > 1 else 0.0,
        kept_fraction_of_above_iso=kept_voxels / above_iso if above_iso else 0.0,
        kept_volume_voxels=kept_volume,
        discarded_volume_voxels=int(discarded.sum()) * b**3,
        surface_area_voxels2=surface,
        # surface / volume^(2/3): grows with fuzz and noise on the surface (sphere = 4.84)
        roughness=surface / kept_volume ** (2 / 3) if kept_volume else 0.0,
        vertices=int(len(verts)),
        triangles=int(len(faces)),
        seconds=round(seconds, 1),
    )

# ============================================================
# TRIALS (also called by mesh_batch.py)
# ============================================================

def cropped_selection(volumes, b, iso, keep, area, protect=None):
    """Object selection at a fine binning on the box around the objects kept at bin REMOVE_BINNING; the box grows
    to the volume edge on every side a kept object touches (then nothing kept is cut off). Returns (cropped
    volume, offset, box in unbinned voxels, kept, discarded, sizes)."""

    t0 = time.time()

    vol = volumes[b]

    # big volumes: a stand-in that reads the box from the chunks (binned_volumes)
    on_demand = isinstance(vol, dict)
    shape = vol["shape"] if on_demand else vol.shape

    def part(index):
        return mm.read_box_binned(vol["on_demand"], vol["limits"], b, index) if on_demand else np.array(vol[index])

    # the binned volume ends where the last whole bin ends
    full = tuple(n * b for n in shape)

    kept4, _, _ = mm.select_objects(volumes[mm.REMOVE_BINNING], iso, keep, mm.REMOVE_BINNING, area, protect=protect)
    box = mm.focus_box(kept4, mm.REMOVE_BINNING, full)
    del kept4

    if box is None:
        box = (0, full[0], 0, full[1], 0, full[2])

    while True:

        index = tuple(slice(box[2 * i] // b, -(-box[2 * i + 1] // b)) for i in range(3))
        offset = tuple(s.start * b for s in index)
        sub = part(index)

        kept, discarded, sizes = mm.select_objects(sub, iso, keep, b, area, offset, protect)

        used = (offset[0], offset[0] + sub.shape[0] * b, offset[1], offset[1] + sub.shape[1] * b,
                offset[2], offset[2] + sub.shape[2] * b)
        sides = mm.touching_sides(kept, used, b, full)

        if not sides:
            share = sub.size / np.prod(shape, dtype=np.float64)
            print(f"[CROP] bin {b}: box {used} = {100 * share:.0f} % of the volume ({time.time() - t0:.1f} s)")
            return sub, offset, used, kept, discarded, sizes

        box = mm.grow_box(used, sides, full)
        print(f"[CROP] kept object reaches the box: grown to {box}")


def run_trials(volume_name, binnings, isos, keeps, write=False, save_as=None, note="",
               use_area=True, source="mesh_trial", smoothings=(None,)):
    """All combinations for the scan set with mm.set_scan. Returns one result dict per setting.
    The painted remove area: the inclusion's for mm.PAINT_VOLUMES, the amber's own for mm.AMBER_PAINT_VOLUMES;
    objects touching the protected paint are always kept; use_area=False ignores both.
    smoothings: iterations; None = PLY_SMOOTHING of the output for write, else 0."""

    settings = list(itertools.product(binnings, isos, keeps, smoothings))

    if write and len(settings) > 1:
        raise ValueError("write needs a single binning, iso and keep")

    area = None

    # sheet filter per iso (launcher setting "remove flat sheets in the previews"), unless chosen in the mesh GUI
    auto_sheets = None
    sheet_areas = {}

    if use_area and volume_name in mm.PAINT_VOLUMES:

        mode = mm.sheet_mode()

        if mode == "auto":
            auto_sheets = mm.auto_scale()
            # the big flat sheets saved in the mesh GUI (experimental filter) apply in every mode
            area = mm.combine_areas(mm.painted_area(), mm.load_big_sheets(), mm.load_rims())
        else:
            # painted slices and the sheet area saved in the mesh GUI
            area = mm.saved_area()

        print(f"[REMOVE] {mm.SCAN_NAME}: painted {mm.REMOVE_FILE.exists()}, sheet filter "
              + {"auto": f"per iso (scale {auto_sheets})", "manual": "as saved in the mesh GUI",
                 "off": "off for this scan", None: "off"}[mode]
              + (", big flat sheets as saved in the mesh GUI" if mm.BIG_SHEETS_FILE.exists() else "")
              + (", thin rims next to removed parts" if mm.RIMS_FILE.exists() else ""))

    elif use_area and volume_name in mm.AMBER_PAINT_VOLUMES:

        area = mm.amber_painted_area()

        if mm.AMBER_REMOVE_FILE.exists():
            print(f"[REMOVE] {mm.SCAN_NAME}: amber paint {mm.AMBER_REMOVE_FILE.name}")

    # protected parts (green paint) are never removed, also not by the sheets found per iso, and always kept
    protect = mm.protect_area(mm.paint_kind(volume_name)) if use_area and mm.paint_kind(volume_name) else None

    limits, auto_info = mm.cached_window(volume_name)

    crop = CROP_FINE and volume_name in mm.PAINT_VOLUMES and any(b < mm.CACHE_MIN_BINNING for b in binnings)

    volumes = binned_volumes(volume_name, sorted(set(binnings) | ({mm.REMOVE_BINNING} if auto_sheets or crop
                                                                    else set())), limits, mapped=crop)

    def area_at(iso):
        """Remove area for this iso: painted + (with the automatic filter) the sheets at this iso."""

        if not auto_sheets:
            return area

        if iso not in sheet_areas:
            sheet_areas[iso] = mm.find_sheets(volumes[mm.REMOVE_BINNING], iso, auto_sheets,
                                              shape=mm.remove_shape_of(volume_name))

        return mm.without(mm.combine_areas(area, sheet_areas[iso]), protect)

    out_dir = mm.SEGMENTATION_DIR / TRIAL_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    import imageio.v3 as iio

    summary = []

    save_as = save_as or mm.MESH_NAME_OF[volume_name]

    for b, iso, keep, smoothing in settings:

        if smoothing is None:
            smoothing = mm.PLY_SMOOTHING.get(save_as, 0) if write else 0

        t0 = time.time()

        print(f"\n[TRIAL] {mm.SCAN_NAME} {volume_name} bin {b} iso {iso} keep {keep} smoothing {smoothing}")

        vol = volumes[b]

        iso_area = area_at(iso)

        if crop and b < mm.CACHE_MIN_BINNING:
            vol, offset, crop_box, kept, discarded, sizes = cropped_selection(volumes, b, iso, keep, iso_area,
                                                                              protect)
        else:
            offset, crop_box = (0, 0, 0), None
            if isinstance(vol, dict):
                raise MemoryError(f"{volume_name} is too big for bin {b} as a whole (only with the crop to the "
                                  "inclusion, inclusion volumes)")
            kept, discarded, sizes = mm.select_objects(vol, iso, keep, b, iso_area, protect=protect)

        verts, faces = mm.make_mesh(vol, discarded, iso, b, mm.MIN_CAVITY_VOXELS.get(save_as),
                                    mm.OPENING_VOXELS.get(save_as), offset, protect)

        full_triangles = len(faces)

        # the sheet of a written PLY shows the mesh as written (smoothed, amber decimated)
        if write:
            verts, faces = mm.prepare_for_ply(verts, faces, save_as, smoothing, protect)
        else:
            verts, faces = mm.smooth_mesh(verts, faces, smoothing)

        stem = f"{volume_name}_bin{b}_iso{iso}_keep{keep}" + (f"_smooth{smoothing}" if smoothing else "")

        iio.imwrite(out_dir / f"{stem}.png", contact_sheet(verts, faces, vol, kept, discarded))

        result = numbers(mm.SCAN_NAME, volume_name, b, iso, keep, limits,
                         kept, discarded, sizes, verts, faces, iso_area, time.time() - t0)

        result["sheet_filter"] = (f"auto, scale {auto_sheets}" if auto_sheets
                                  else "mesh GUI" if mm.sheet_mode() == "manual" and area is not None else None)

        result["triangles_before_decimation"] = full_triangles
        result["smoothing"] = smoothing
        result["crop_box"] = list(crop_box) if crop_box else None
        result["sheet"] = str(out_dir / f"{stem}.png")
        result["panels"] = panel_names()
        result["panel_pixels"] = PANEL
        result["sheet_columns"] = SHEET_COLUMNS

        if write:

            # the automatic sheet area of the written iso is kept with the scan (mesh GUI, PLY record)
            if auto_sheets:
                mm.save_sheets(sheet_areas[iso], dict(
                    auto=True, volume=volume_name, iso=iso, scale=auto_sheets, flatness=mm.SHEET_FLATNESS,
                    not_line=mm.SHEET_NOT_LINE, down=mm.SHEET_DOWN, grow=mm.SHEET_GROW, grid=mm.REMOVE_BINNING,
                ))

            path = mm.mesh_to_ply(
                volume_name, b, iso, keep,
                volume=vol,
                window=(limits, auto_info),
                area=iso_area if iso_area is not None else False,
                protect=protect,
                save_as=save_as,
                selection=(discarded, sizes),
                extra=dict(source=source, note=note, triangles_before_decimation=full_triangles,
                           crop_box=list(crop_box) if crop_box else None),
                mesh=(verts, faces),
                smoothing=smoothing,
            )

            result["ply"] = str(path)

        (out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2))

        print(f"[TRIAL] {result['sheet']}")

        summary.append(result)

        del kept, discarded, verts, faces

    return summary

# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args(sys.argv[1:])

    if args["beamtime"]:
        mm.BASE_PATH = Path(args["beamtime"])

    if not (mm.BASE_PATH / "scratch_cc" / args["scan"]).is_dir():
        print(f"[ERROR] {args['scan']} not found in {mm.BASE_PATH / 'scratch_cc'}")
        sys.exit(1)

    mm.set_scan(args["scan"])

    # shared defaults of the beamtime (launcher Settings)
    mm.apply_settings(mm.mesh_status.read_settings(mm.BASE_PATH))

    if args["volume"] not in mm.VOLUMES:
        print(f"[ERROR] volume must be one of {', '.join(mm.VOLUMES)}")
        sys.exit(1)

    if args["write"] and len(args["binning"]) * len(args["iso"]) * len(args["keep"]) * len(args["smooth"]) > 1:
        print("[ERROR] write=1 needs a single binning, iso and keep")
        sys.exit(1)

    summary = run_trials(
        args["volume"], args["binning"], args["iso"], args["keep"],
        write=args["write"], save_as=args["save_as"], note=args["note"], smoothings=args["smooth"],
    )

    print()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
