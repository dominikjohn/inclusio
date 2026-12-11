"""
Meshes from the segmentation (replaces the Houdini step).

Same three settings as in Houdini:
    binning   average b x b x b voxels (5 = quick look, then less)
    iso       grey value (0..255) where the surface is placed
    keep      keep only the N biggest connected objects

The float chunks from scratch_cc are converted to 8-bit while loading (uint8 = 1/4 of the
memory), with the auto window from the histogram (viewer rule with more room at the top).
No 8-bit tif export is needed (that was only for Houdini).

Run in a desktop session on Maxwell (napari window):

    python make_meshes.py               scan SCAN_NAME from the CONFIG below
    python make_meshes.py <scan>        this scan of the beamtime BASE_PATH
    python make_meshes.py --pick        window to choose from the segmented scans
    python make_meshes.py --paint       the scans marked "needs paint" in mesh_review.py, one
                                        after the other ("Painting done" opens the next one)
    python make_meshes.py --paint a,b   only these of them, in this order (launcher: the selected ones)
    python make_meshes.py <scan> --review   from the review gallery: opens with the review's settings,
                                        "Use this iso" accepts the iso set here (state ok) and closes

"Update preview" thresholds and labels the binned volume (kept objects in colour,
discarded ones grey; sizes are printed in the terminal), "Show mesh" adds the surface
in 3D, "Write PLY" writes the mesh at the chosen final binning for the Blender import.
The settings are saved per scan in segmentation/export_settings.json.
"""

from pathlib import Path

import os
import json
import time
import hashlib
import datetime

import numpy as np
import tifffile

from concurrent.futures import ThreadPoolExecutor

import mesh_status
import gpu_arrays

from ambcat_window import (
    HIST_STEP,
    AMBER_TARGET,
    AIR_NOISE_SIGMAS,
    SUGGEST,
    suggest_high_limits,
    to_uint8,
    format_info,
    load_settings,
    update_settings,
)

# ============================================================
# CONFIG
# ============================================================

BASE_PATH = Path(
    "/asap3/petra3/gpfs/p05/2023/data/11016663"
)

# default scan (command line: python make_meshes.py <scan> or --pick)
SCAN_NAME = (
    "cenak_095_AKBS_1218_Spider"
)

# volume name (as in the viewer export) -> float chunk folder in CHUNK_DIR
VOLUMES = {
    "incluse_mask": "incluse_chunks",
    "amber_mask": "amber_chunks",
    "tophat": "tophat_chunks",
    "bottomhat": "bottomhat_chunks",
}

# float chunks converted at the same time (each ~7 GB in RAM while converting)
CHUNK_WORKERS = 4

# fixed names expected by the rest of the pipeline:
# segmentation/mesh/<scan>_amber.ply and <scan>_incluse.ply (writing again overwrites)
MESH_NAMES = ("incluse", "amber")

# amber as a plain box instead of the scan's amber (for region-of-interest scans, where the amber
# surface is too noisy to use): per scan in segmentation/<scan>_amber.json ({"mode": "box", "bigger": 0.3}), chosen in
# the review. The box is the bounding box of the written inclusion PLY, each side AMBER_BOX_BIGGER longer, same centre.
AMBER_BOX_BIGGER = 0.3

# amber iso: the beamtime's (Settings -> Amber, else this), or per scan from the review (the fixed
# iso rarely fits; the batch renders three amber previews around it and the review chooses): {"mode": "scan", "iso": N}
AMBER_DEFAULT_ISO = 32

# amber that is just the reconstructed cylinder (region-of-interest scan: the amber fills the whole field of view)
# -> box preselected when the amber preview is made (only if nothing was chosen for the scan yet). Measured on the
# amber above iso (holes filled per slice): footprint = union over the slices, round = footprint area / area of a
# circle through its 99th-percentile radius (disc ~1, square 0.64), straight = median slice area / footprint area
# (prism ~1). The thresholds were set on synthetic shapes and are not yet validated on real ROI scans.
CYLINDER_ROUND = 0.85
CYLINDER_STRAIGHT = 0.75

# mesh GUI Write PLY of the inclusion also writes the amber PLY with the batch's amber settings:
# first choice = default
GUI_AMBER_CHOICES = ("if missing", "always", "no")

# default "save as" per volume (the tophat / bottomhat mesh is the inclusion)
MESH_NAME_OF = {
    "incluse_mask": "incluse",
    "amber_mask": "amber",
    "tophat": "incluse",
    "bottomhat": "incluse",
}

# PLY units per unbinned voxel, applied only when the PLY is written (inside, everything is in
# voxel units). 0.001 = Houdini's scale (1 unit = 1000 voxels, e.g. amber of cenak_094 2.56 wide):
# Blender materials (subsurface, absorption, bump, lights) depend on the scene scale
VOXEL_SIZE = 0.001

# triangle winding in the PLY like Houdini (reference cenak_094 files): triangles wound inwards, stored
# normals outwards. Outward-wound PLYs appear inside out in the reference Blender setup.
# Inside, meshes are wound outwards; only write_ply flips.
PLY_INWARD_WINDING = True

# versions of the written PLYs (results may be published and replaced later): every write gets an
# entry in segmentation/mesh/versions.json (settings, paint fingerprint, time, source) and
# "comment AMBCAT version N" in the PLY header; the replaced PLY is moved to
# mesh/versions/<scan>_<save_as>_v<N>.ply (False = only the log, the old file is overwritten)
ARCHIVE_OLD_PLYS = True
VERSIONS_NAME = "versions.json"

# 26 = objects touching only at edges/corners count as one object
CONNECTIVITY = 26

# white (255) for incluse / tophat / bottomhat = this percentile of the non-zero voxels.
# Much higher than the viewer's 99.5: the inclusion itself is often more than 0.5 % of the
# voxels, everything above "high" becomes the same 255 and the iso has no room left
MESH_HIGH_PERCENTILE = 99.99

# threads for binning
LOAD_WORKERS = 32

# objects listed in the terminal after each preview
PRINT_OBJECTS = 15

# "Show mesh": bigger meshes are simplified for the screen only (the graphics card of the
# display node ran out of memory at a 5 GB buffer, ~400 M triangles); the PLY always gets the full mesh
DISPLAY_TRIANGLES = 10_000_000

# triangles of the written PLY per output name: a number = that many triangles, a fraction (< 1) =
# that share of the full mesh, None = full mesh. Quadric decimation (pyfqmr): flat parts get few
# big triangles, edges, hairs, bubbles and the inclusion cavity keep fine ones. Like the reference Houdini
# Convert VDB with adaptivity 0.65 (used for both): the reference amber of cenak_094 had ~420 k triangles,
# the reference inclusion a median edge of 1.4 voxels (ours 1.0). Inclusion 0.35 = the reference pymeshlab
# setting (meshing_decimation_quadric_edge_collapse, targetperc=0.35).
# The full amber at bin 2 (7 GB) is too big for Blender.
PLY_TRIANGLES = {
    "amber": 500_000,
    "incluse": 0.35,
}

# closed cavities (below iso, enclosed by the object) smaller than this many unbinned voxels are
# filled before meshing, per output name, None = keep all. The amber volume is zero wherever the
# segmentation mask flagged something (noise blobs, specks, bubbles), so these holes exist at any iso:
# cenak_095 amber had ~300 k under 1000 voxels and ~24 k above (21-490 M triangles).
# 20000 voxels ~ a bubble of radius 17 voxels; the inclusion cavity is far bigger.
MIN_CAVITY_VOXELS = {
    "amber": 20_000,
    "incluse": None,
}

# morphological opening of the solid before meshing, per output name (unbinned voxels, None = off):
# removes everything thinner than about 2 x this (spikes, flakes, fins sticking out of the amber block,
# artifacts); the solid block comes back with slightly rounded edges, cavities stay. Not for the
# inclusion: legs and hairs are thin.
OPENING_VOXELS = {
    "amber": 8,
    "incluse": None,
}

# smoothing/decimation fail at ~468 M triangles: bigger meshes than MAX_TRIANGLES are first reduced by vertex
# clustering (vertices on a grid of ~1.5-2 voxels merged, on the GPU) to about REDUCE_TO, then smoothed and decimated
# as usual (e.g. bin 1 at iso 25 gave 270-450 M triangles; a higher iso loses the spider)
MAX_TRIANGLES = 250_000_000
REDUCE_TO = 150_000_000

# optional mesh smoothing before writing (windowed sinc = Taubin-like, keeps the volume, removes
# the remaining voxel ripple; thin hairs can lose a little): iterations per output name, 0 = off.
# The GUI has its own field ("smoothing"), these are the defaults for trials and batch.
PLY_SMOOTHING = {
    "amber": 20,
    "incluse": 0,
}

# pass band of the smoothing filter: lower = smoother (VTK default 0.1)
SMOOTH_PASS_BAND = 0.1

# every closed surface (outer amber, inclusion cavity, each bubble) is decimated on its own with the
# same ratio, but never below this many triangles; smaller surfaces stay as they are. A single
# decimation of everything crushed small bubbles to 2 triangles (27x) or removed them (68x).
MIN_SURFACE_TRIANGLES = 100

# drop separate outward-facing pieces with fewer than this share of the biggest piece's triangles,
# per output name (None = keep all). In the amber these are air specks touching the block only at a
# corner (cenak_095 amber: ~95 k tiny surfaces, 3.5 M of 4.4 M triangles). Not for the inclusion:
# there a hair tip can hang on by a corner too.
DROP_LOOSE_PIECES = {
    "amber": 0.001,
    "incluse": None,
}

# drop inward-facing surfaces (cavities) with fewer triangles than this, per output name (None = keep):
# tiny air pockets pinched off at the noisy amber surface. A real cavity above MIN_CAVITY_VOXELS has
# hundreds of triangles even at bin 4.
DROP_TINY_CAVITIES = {
    "amber": 50,
    "incluse": None,
}

# "Render full resolution": still image of the current 3D view, drawn on the CPU from the full
# mesh (no graphics card memory needed). Pixels per screen pixel, and where the PNGs go
RENDER_SCALE = 2

# below processed/<scan>/segmentation (not in the home directory: the home quota is usually small)
RENDER_DIR_NAME = "renders"

# triangles processed at once by the renderer (memory ~ 1 GB per 5 M)
RENDER_CHUNK = 5_000_000

# painted "remove" area: grid of the paint layer (unbinned voxels per pixel); one file per
# scan (segmentation/<scan>_remove.tif), used for the PAINT_VOLUMES; slices between painted
# slices are interpolated
REMOVE_BINNING = 4

# volumes the remove area is applied to (not amber_mask: the paint would cut a cavity into the amber)
PAINT_VOLUMES = ("incluse_mask", "tophat", "bottomhat")

# sheet filter (for flat sheets of the amber, e.g. flow lines, stuck to the inclusion): finds structures
# that stay FLAT over a large area and adds them to the remove area, so they come off the inclusion and "keep" drops
# them. Thinness alone does not work: in the bottomhat the animal itself is a thin shell (cenak_100: a
# thin + flat filter cuts the spider to pieces). Here: local second moments of the voxels above iso in a Gaussian
# window of SHEET_SCALE (unbinned voxels, sigma) -> eigenvalues l0 <= l1 <= l2 of the spread; plate = l0 <
# SHEET_FLATNESS * l1 (flat) and l1 > SHEET_NOT_LINE * l2 (not a leg / hair). The animal's shell curves around within
# the window (spread in all directions), a sheet does not. Computed on the remove grid binned once more
# (SHEET_DOWN, it is a big-scale property), grown by SHEET_GROW cells. cenak_100 (bin 4, iso 55): scale 80 / 0.1
# took the large sheet off, spider whole (kept 395 k -> 221 k voxels); 0.05 too weak.
# Saved per scan as segmentation/<scan>_sheets.tif (+ .json with the settings) next to the paint file;
# GUI, trials, batch and Write PLY apply it like the paint. Wings are flat too: check the "sheet area" layer.
SHEET_SCALE = 80
SHEET_FLATNESS = 0.1
SHEET_NOT_LINE = 0.25
SHEET_DOWN = 2
SHEET_GROW = 1

# big flat sheets (EXPERIMENTAL, for a huge sheet across the whole volume that no setting of the sheet
# filter above removes reliably, and that filter tends to cut leg ends): finds sheets as big FLAT PATCHES instead
# of flat windows. 1) local orientation of the voxels above iso in a small window (BIG_SHEET_WINDOW unbinned voxels,
# on the remove grid binned by SHEET_DOWN): plate-like = thin in one direction (smallest spread < BIG_SHEET_FLAT x
# the middle one) and not a line (middle > BIG_SHEET_NOT_LINE x the largest); legs and hairs are lines and never
# count. 2) the plate cells are grouped by their normal: for directions BIG_SHEET_STEP degrees apart, the cells whose
# normal lies within BIG_SHEET_CONE degrees form connected patches (26-connected). 3) a patch is a sheet when BOTH of
# its sizes in the plane are at least BIG_SHEET_MIN_SIZE unbinned voxels (size = sqrt(12) x spread, the length of
# an even strip). The animal's shell is thin too, but it curves: its patches of one normal direction stay small
# (<= ~210 on cenak_082, which has no sheet). Real data, bottomhat bin 4 iso 55, keep 1: cenak_100's big sheet
# (patches ~2000 x 600) gone with all legs (kept 255 k; the sheet filter 80 / 0.1 cut several legs: 221 k), cenak_095's
# sheet attached at the abdomen (~700 x 350) gone (311 k -> 260 k; the sheet filter cut a leg and left the sheet),
# cenak_082 untouched (the sheet filter took 12 k). 300 and 250 gave the same. Wings and other big flat body parts
# count as sheets: protect them with the green brush. Saved as segmentation/<scan>_big_sheets.tif (+ .json).
BIG_SHEET_MIN_SIZE = 300
BIG_SHEET_WINDOW = 12
BIG_SHEET_FLAT = 0.25
BIG_SHEET_NOT_LINE = 0.3
BIG_SHEET_STEP = 12
BIG_SHEET_CONE = 20
# patches with fewer cells are not measured (noise)
BIG_SHEET_MIN_CELLS = 50
BIG_SHEET_GROW = 1
# rims stuck to the animal (after removing a sheet that sticks to a leg, a wobbly piece of it stays
# on the leg): from the sheets found, also cells above iso up to BIG_SHEET_REACH unbinned voxels away that lie in the
# plane of the nearest sheet cell (within BIG_SHEET_PLANE voxels of it) are removed, unless they are line-like (legs,
# hairs: middle spread < BIG_SHEET_NOT_LINE x the largest, in a window BIG_SHEET_LINE_WINDOW). 0 = off.
BIG_SHEET_REACH = 96
BIG_SHEET_PLANE = 12
BIG_SHEET_LINE_WINDOW = 24
# ... and never anything thick: a leg in the bottomhat is a hollow tube, and legs lying IN the sheet's plane would be
# removed by the rim step (cenak_100, cross-sections: blue rings). Enclosed holes are filled slice by slice along z, y
# and x (fills the tube; a closing fills it too, but also merges the sheet strips next to the legs, so they stay)
# and the result opened with a ball of BIG_SHEET_THICK (diameter, unbinned voxels): what survives (legs, body,
# palps), grown by one cell, is never a rim.
BIG_SHEET_THICK = 24
BIG_SHEET_RIM_KEEPS_LINES = True
# Limitation (cenak_100, 095, 082): legs and body untouched, but only the strips right next to the found sheet go
# (cenak_100: 1 k cells); the wobbly strips running ALONG the legs between them stay (2-3 cells thick at this grid:
# what protects the legs protects them too). Tried without effect: reach 200, plane tolerance off, no line test,
# tube filling limited to leg-sized holes. They still need the remove brush.

# sheet rims (e.g. mfn_017_BUB_3797, where thin line-like strips remained): the
# sheet filters stop a little short of a sheet's edge, and where the edge touches the animal a thin strip stays
# (mfn_017: 10 such lines next to the removed sheets). With the GUI box "remove thin rims next to removed parts":
# the inclusion is selected with and without the whole removal (paint, bubbles, cylinder, sheet filter, big sheets;
# not only the sheet areas: where the paint already covers a sheet, those alone find nothing) on the
# remove grid; the kept cells within SHEET_RIM_REACH unbinned voxels of what was taken away are removed unless thick
# (enclosed holes filled slice by slice along z / y / x, so hollow legs count as solid, then an opening with a ball
# of SHEET_RIM_THICK voxels diameter, grown by one cell). Tested at bin 4: mfn_017 (its sheets + paint) ~1,250 cells,
# only the lines, body untouched; cenak_100 after big sheets ~1,250 cells, all legs intact (cross-sections: rings
# kept, two legs lie in the sheet's plane); cenak_095 151 cells. Strips running along legs between them stay (thick
# enough). A size-free sheet detector ("a sheet encloses nothing") does not work: on mfn_017 it took
# thin outer layers of the body surface everywhere. Saved as segmentation/<scan>_sheet_rims.tif (+ .json).
SHEET_RIM_REACH = 24
SHEET_RIM_THICK = 12
# guard (e.g. cenak_119: the rims cut a whole body part off, 'keep' then dropped it): a piece that 'keep'
# drops only because of the rims, of at least this many unbinned voxels, gets the rim cells touching it back
SHEET_RIM_GUARD_VOXELS = 20000
SHEET_RIM_GUARD_ROUNDS = 4

# cylinder cut (for a region-of-interest scan with an almost perfect cylinder around the inclusion that
# no sheet filter catches: curved, often a double ring): everything outside a radius around the scan axis (the
# middle of the slices, where the reconstruction's rotation axis is) is removed like paint, for the inclusion volumes.
# Radius and centre in unbinned voxels, per scan in segmentation/<scan>_cylinder.json, set in the mesh GUI (centre by
# a click; automatic detection is not reliable on real scans).

# slab cut (for noise in the first / last slices of a scan): whole slices are removed like paint, as
# slabs "z 0-20" (start included, end not; unbinned voxels; also y / x when picked in a rolled view), inclusion
# volumes only. Per scan in segmentation/<scan>_slabs.json. On the remove grid (REMOVE_BINNING 4) a cell goes when its
# centre lies in the slab, so slab edges snap to 4 voxels. SLAB_HEIGHT: default height of "Remove slab here".
SLAB_HEIGHT = 20
SLAB_AXES = "zyx"

# GPU object selection: memory per voxel for labelling the whole volume at once (uint8 volume, binary, int32
# labels and cupyx's work arrays, measured to fail at ~11 G voxels on a 96 GB GPU); bigger volumes are labelled in
# slabs of slices that use at most GPU_MEMORY_SHARE of the free memory. GPU_SLAB_SLICES: force a slab size (tests).
GPU_BYTES_PER_VOXEL = 14
GPU_MEMORY_SHARE = 0.7
GPU_SLAB_SLICES = 0
GPU_MIN_SLAB = 8

# air bubbles stuck to the animal: a click into a bubble in the mesh GUI -> the part of the object
# around the click that is cut off from the rest by a waist (watershed on the distance map, remove grid) goes into
# the remove area; saved as labels (one per bubble) in segmentation/<scan>_bubbles.tif, used like the paint.
# BUBBLE_BOX: cells of the remove grid searched around the click (each way); BUBBLE_H_SHARE: how deep a waist must
# be (share of the bubble's depth) to split there; BUBBLE_MAX_SHARE: a "bubble" holding more of the object near the
# click is refused (no waist: it would be the animal). Squashed bubbles with a wide contact cannot be split: paint.
BUBBLE_BOX = 96

# paint layer labels (protect allows painting back e.g. a leg cut by the sheet filter): 1 = remove,
# 2 = protect (never removed: wins over paint, bubbles and sheets), both interpolated between painted slices
PAINT_REMOVE = 1
PAINT_PROTECT = 2

# painting axis of cells painted in the 3D clean-up window (sculpt3d.py): taken as painted, never
# filled in between (z / y / x paint is interpolated between painted slices along that axis; two separate 3D strokes
# would be joined that way)
PAINT_AS_IS = 3

# 3D clean-up window: the model is drawn with at most this many triangles (simplified copy above; strokes still
# go onto the remove grid exactly), brush radius at the start (unbinned voxels)
SCULPT_TRIANGLES = 3_000_000
SCULPT_BRUSH = 40

# a separate piece touching the green paint is kept in addition to the 'keep' biggest only from this size on
# (unbinned voxels; 1000 = a 10 x 10 x 10 cube). Example: at bin 1 a green ball can also touch hundreds of
# noise specks (cnk_127: 'keeping 1 + 1594 protected'), all kept as debris. Shared setting protect_min_voxels.
PROTECT_MIN_VOXELS = 1000
# how many protected pieces the last selection left out as too small (printed by select_objects)
PROTECT_STATS = dict(small=0)

# the amber has a paint of its own: segmentation/<scan>_amber_remove.tif (+ _axes), remove /
# protect like the inclusion's, applied only to AMBER_PAINT_VOLUMES (bubbles, sheets, cylinder stay inclusion-only).
# A painted remove area inside the block becomes a cavity (unless smaller than the cavity filling limit): paint
# only over the connection to cut. The inclusion paint is never applied to the amber, nor the other way round.
AMBER_PAINT_VOLUMES = ("amber_mask",)

# "keep N" keeps the N biggest objects AND every object that touches the protected (green) paint, however small
# (isolated parts marked with the protect brush must stay)

# the brush is a ball through the neighbouring slices (napari n_edit_dimensions 3): one click paints as many slices
# as the brush is wide (fewer clicks); 2 = flat, one slice ("n edit dim" in napari)
BRUSH_DIMENSIONS = 3
BUBBLE_H_SHARE = 0.25
BUBBLE_MAX_SHARE = 0.5
# a click in 3D starts this many unbinned voxels behind the surface it hits
BUBBLE_CLICK_DEPTH = 12
# while picking the cylinder centre a crosshair across the whole slice follows the mouse, with the cut circle around
# it when a radius is set; line width as a share of the slice width, CROSSHAIR_COLOUR
CROSSHAIR_WIDTH_SHARE = 0.002
CROSSHAIR_COLOUR = "cyan"
# the wide window runs on a grid this many cells per sigma (0 = on the cells themselves, slow)
SHEET_COARSE_SIGMA = 3

# sheet filter in the previews and the batch (launcher Settings -> Inclusion, shared "preview_sheets"): sheet
# scale, 0 = off. Then every preview iso gets its own sheet area, and the PLY the one of the accepted iso.
# A choice made in the mesh GUI for a scan (on with its scale, or off) wins over this. Off by default:
# switch it on per scan in the review or the mesh GUI.
AUTO_SHEETS = 0

# window and binned volumes (bin >= 2) per scan in scratch_cc/<scan>/<CACHE_DIR_NAME>
CACHE_DIR_NAME = "mesh_cache"

# only binnings from this value up are cached (bin 2 of a big scan would be ~4 GB as uint16 sums)
CACHE_MIN_BINNING = 4

# the full-resolution 8-bit volume is also cached (mesh_cache/<volume>_bin1_<window>.npy, ~1 byte per voxel, e.g.
# 15 GB) when the mesh GUI first needs bin 1 or 2: later it opens memory-mapped in seconds and a crop only reads its
# part. Deleted with the binned caches (batch after the PLYs, Clean up finished). Without it bin 1 is too slow.
FULL_CACHE = True

# mesh GUI at bin 1 / 2 ("crop to inclusion"): only the box around the objects kept at bin REMOVE_BINNING (same iso,
# keep, painted area, sheets) plus this margin (unbinned voxels, at least; or this share of the box) is loaded and
# processed. Objects entirely outside cannot be among the kept ones at bin 4 either.
CROP_MARGIN = 48
CROP_MARGIN_SHARE = 0.05
# box corners on multiples of this (so all binnings and the remove grid line up)
CROP_ALIGN = 8

# volume selected on start (preview at bin 4: bin 2 is too slow)
DEFAULT_VOLUME = "bottomhat"

# "final binning" of Write PLY per output name (switches with "save as"). Amber at 4, not 2 as in the reference setup:
# bin 2 gave 490 M triangles (cenak_095), and after decimation to 500 k bin 4 looks the same
FINAL_BINNING = {
    "incluse": 1,
    "amber": 4,
}

DEFAULTS = dict(
    binning=4,
    iso=60,
    keep=1,
    smoothing=0,
)

# ============================================================
# SETTINGS OF THE USER AND THE BEAMTIME (launcher: Settings)
# ============================================================

# the beamtime this user chose in the launcher (personal file ~/.ambcat_user.json)
if mesh_status.user_beamtime():
    BASE_PATH = Path(mesh_status.user_beamtime())


def apply_settings(values):
    """Shared defaults of the beamtime (processed/ambcat_mesh_settings.json, launcher Settings);
    only the keys given change the CONFIG values above."""

    global DEFAULT_VOLUME, AUTO_SHEETS, PROTECT_MIN_VOXELS

    if "protect_min_voxels" in values:
        PROTECT_MIN_VOXELS = int(values["protect_min_voxels"] or 0)

    if "preview_sheets" in values:
        AUTO_SHEETS = int(values["preview_sheets"] or 0)

    if "preview_volume" in values:
        DEFAULT_VOLUME = values["preview_volume"]

    if "preview_binning" in values:
        DEFAULTS["binning"] = int(values["preview_binning"])

    tables = {
        "incluse_binning": (FINAL_BINNING, "incluse"),
        "incluse_triangles": (PLY_TRIANGLES, "incluse"),
        "incluse_smoothing": (PLY_SMOOTHING, "incluse"),
        "amber_binning": (FINAL_BINNING, "amber"),
        "amber_triangles": (PLY_TRIANGLES, "amber"),
        "amber_smoothing": (PLY_SMOOTHING, "amber"),
        "amber_cavity_voxels": (MIN_CAVITY_VOXELS, "amber"),
        "amber_opening_voxels": (OPENING_VOXELS, "amber"),
    }

    for key, (table, name) in tables.items():
        if key in values:
            table[name] = values[key]

# ============================================================
# SCAN (paths of the selected scan)
# ============================================================

def set_scan(scan_name):

    global SCAN_NAME, SEGMENTATION_DIR, CHUNK_DIR, MESH_DIR, SETTINGS_FILE, REMOVE_FILE, SHEETS_FILE, BUBBLES_FILE
    global REMOVE_AXES_FILE, CYLINDER_FILE, AMBER_REMOVE_FILE, AMBER_REMOVE_AXES_FILE, BIG_SHEETS_FILE, RIMS_FILE
    global SLABS_FILE

    SCAN_NAME = scan_name

    SEGMENTATION_DIR = BASE_PATH / "processed" / SCAN_NAME / "segmentation"

    CHUNK_DIR = BASE_PATH / "scratch_cc" / SCAN_NAME

    MESH_DIR = SEGMENTATION_DIR / "mesh"

    SETTINGS_FILE = SEGMENTATION_DIR / "export_settings.json"

    REMOVE_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_remove.tif"

    # per painted voxel the axis it was painted across (0 = z, 1 = y, 2 = x: the view's slicing axis)
    REMOVE_AXES_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_remove_axes.tif"

    # the amber's own paint (remove / protect), see AMBER_PAINT_VOLUMES
    AMBER_REMOVE_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_amber_remove.tif"
    AMBER_REMOVE_AXES_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_amber_remove_axes.tif"

    SHEETS_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_sheets.tif"

    # big flat sheets (experimental filter, BIG_SHEET_*), with its settings in the .json of the same name
    BIG_SHEETS_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_big_sheets.tif"

    # thin rims left next to the removed sheets (SHEET_RIM_*), with its settings in the .json of the same name
    RIMS_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_sheet_rims.tif"

    BUBBLES_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_bubbles.tif"

    # region-of-interest scans: everything outside a cylinder around the scan axis is cut off (CYLINDER_*)
    CYLINDER_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_cylinder.json"

    # whole slices removed (noisy first / last slices, SLAB_*)
    SLABS_FILE = SEGMENTATION_DIR / f"{SCAN_NAME}_slabs.json"


set_scan(SCAN_NAME)


def segmented_scans():
    """Scans of the beamtime with float chunks in scratch_cc: (name, meshes already written)."""

    scans = []

    for d in sorted((BASE_PATH / "scratch_cc").iterdir()):

        if not any(
            next((d / folder).glob("*_chunk_*.tif"), None)
            for folder in VOLUMES.values()
            if (d / folder).is_dir()
        ):
            continue

        mesh_dir = BASE_PATH / "processed" / d.name / "segmentation" / "mesh"

        meshes = [
            name
            for name in MESH_NAMES
            if (mesh_dir / f"{d.name}_{name}.ply").exists()
        ]

        scans.append((d.name, meshes))

    return scans

# ============================================================
# LOAD FLOAT CHUNKS AS 8-BIT
# ============================================================

def chunk_files(volume_name):

    folder = CHUNK_DIR / VOLUMES[volume_name]

    files = sorted(
        folder.glob("*_chunk_*.tif")
    )

    if not files:
        raise FileNotFoundError(
            f"no chunks in {folder}. Run the segmentation first."
        )

    return files


def auto_window(volume_name):
    """Window from every HIST_STEP-th voxel of the float chunks (viewer rule, more room at the top)."""

    t0 = time.time()

    samples = []

    # every HIST_STEP-th voxel in each direction; huge volumes (mfn_002, 5k x 5k x 20k) a wider step, so the samples
    # stay below WINDOW_MAX_SAMPLES (normal scans: unchanged)
    nz, ny, nx = volume_shape(volume_name)
    step = HIST_STEP
    while (nz // step) * (ny // step) * (nx // step) > WINDOW_MAX_SAMPLES:
        step *= 2

    for f in chunk_files(volume_name):

        with tifffile.TiffFile(f) as tif:

            pages = tif.asarray(
                key=range(0, len(tif.pages), step)
            )

        # one page (a last chunk of 1..HIST_STEP slices) comes back 2-D (otherwise an IndexError, e.g. cenak_127)
        pages = pages.reshape((-1,) + pages.shape[-2:])

        s = pages[:, ::step, ::step].ravel()

        samples.append(s[s != 0])

    s = np.concatenate(samples).astype(np.float32)

    if SUGGEST[volume_name] is suggest_high_limits:
        limits, info = suggest_high_limits(s, MESH_HIGH_PERCENTILE)
    else:
        limits, info = SUGGEST[volume_name](s)

    print(
        f"[AUTO] {volume_name} "
        + format_info(limits, info)
        + f" ({time.time() - t0:.1f} s)"
    )

    return limits, info


def load_chunks_8bit(volume_name, low, high):
    """Full-resolution uint8 volume from the float chunks, converted chunk by chunk."""

    t0 = time.time()

    files = chunk_files(volume_name)

    depths = []

    for f in files:
        with tifffile.TiffFile(f) as tif:
            depths.append(len(tif.pages))
            shape = tif.pages[0].shape

    starts = np.concatenate([[0], np.cumsum(depths)])

    volume = np.empty(
        (starts[-1], *shape),
        dtype=np.uint8
    )

    def convert(i):

        volume[starts[i]:starts[i + 1]] = to_uint8(
            tifffile.imread(files[i]),
            low,
            high
        )

    with ThreadPoolExecutor(
        max_workers=CHUNK_WORKERS
    ) as pool:

        list(pool.map(convert, range(len(files))))

    print(
        f"[LOAD] {volume_name} from {len(files)} float chunks, window {low:.5g} .. {high:.5g}: "
        f"{volume.shape} uint8, {volume.nbytes / 1e9:.2f} GB, "
        f"{time.time() - t0:.1f} s"
    )

    # share of the data clipped to white: if this is large, iso values near 255 stop working
    s = volume[::HIST_STEP, ::HIST_STEP, ::HIST_STEP]
    s = s[s > 0]

    if s.size:
        print(f"[LOAD] {100.0 * np.mean(s == 255):.3f} % of the non-zero voxels are white (>= high)")

    return volume


def bin_volume(volume, b):

    if b == 1:
        return volume

    t0 = time.time()

    nz = volume.shape[0] // b
    ny = volume.shape[1] // b
    nx = volume.shape[2] // b

    binned = np.empty(
        (nz, ny, nx),
        dtype=np.float32
    )

    def on_gpu(B):
        """Slabs of whole bins to the GPU, sums / b^3 back (the same float32 values as the CPU mean)."""

        xp = B.xp
        step = max(1, int(2e9 // (b ** 3 * ny * nx)))
        for i in range(0, nz, step):
            k = min(step, nz - i)
            g = xp.asarray(volume[i * b:(i + k) * b, :ny * b, :nx * b])
            binned[i:i + k] = B.host(g.reshape(k, b, ny, b, nx, b).sum(axis=(1, 3, 5), dtype=xp.float32)
                                     / xp.float32(b ** 3))
        B.free()
        return B.name

    where = gpu_arrays.run("binning", on_gpu, lambda: None)

    if where:
        print(f"[BIN] bin {b}: {binned.shape} ({time.time() - t0:.1f} s, {where})")
        return binned

    def bin_group(i):

        binned[i] = volume[
            i * b:(i + 1) * b,
            :ny * b,
            :nx * b
        ].reshape(
            b, ny, b, nx, b
        ).mean(
            axis=(0, 2, 4),
            dtype=np.float32
        )

    with ThreadPoolExecutor(
        max_workers=LOAD_WORKERS
    ) as pool:

        list(pool.map(bin_group, range(nz)))

    print(f"[BIN] bin {b}: {binned.shape} ({time.time() - t0:.1f} s)")

    return binned

# ============================================================
# CACHE (scratch_cc/<scan>/mesh_cache: window and binned volumes)
# ============================================================

def cache_dir():

    return CHUNK_DIR / CACHE_DIR_NAME


def window_rule():
    """Parameters of the auto window rule: a cached window made with other ones is recomputed."""

    return dict(
        amber_target=AMBER_TARGET,
        air_noise_sigmas=AIR_NOISE_SIGMAS,
        high_percentile=MESH_HIGH_PERCENTILE,
    )


def chunks_newer(volume_name, path):
    """True if a chunk of the volume was written after the cache file (e.g. an amber binned
    while the segmentation still runs: the empty cache would make every later amber preview fail). False if
    there are no chunks (deleted from scratch_cc) or no file."""

    try:
        made = path.stat().st_mtime
        return max(f.stat().st_mtime for f in chunk_files(volume_name)) > made
    except (OSError, FileNotFoundError, ValueError):
        return False


def cached_window(volume_name):
    """auto_window, computed once per scan and volume (GUI, trials and batch use the same window); again when the
    chunks are newer than it."""

    path = cache_dir() / f"window_{volume_name}.json"

    if path.exists() and chunks_newer(volume_name, path):
        print(f"[CACHE] window of {volume_name} is older than its chunks (segmentation ran again / went on), "
              "recomputing; its binned caches are deleted too")
        path.unlink(missing_ok=True)
        for f in cache_dir().glob(f"{volume_name}_bin*_*.npy"):
            f.unlink(missing_ok=True)

    if path.exists():

        entry = json.loads(path.read_text())

        if entry.get("rule") == window_rule():
            print(f"[CACHE] window of {volume_name} from {path}")
            return tuple(entry["limits"]), entry["info"]

        print(f"[CACHE] window of {volume_name} was made with another rule, recomputing")

    limits, info = auto_window(volume_name)

    if not np.all(np.isfinite(limits)):
        raise ValueError(
            f"window of {volume_name} is {limits}. The float chunks contain NaN or inf, "
            f"maybe a broken reconstruction."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(limits=list(limits), info=info, rule=window_rule()), indent=2))

    return limits, info


# ============================================================
# BIG VOLUMES (never the whole volume in memory)
# ============================================================

# above this size (bytes of the full volume at 8 bit) the full-resolution volume is never built (e.g.
# a 5k x 5k x 20k scan = 500 GB at 8 bit): binnings from 2 up are made chunk by chunk,
# bin 1 / 2 only for the crop box (read from the chunks). Normal scans (10-20 GB) build the full volume.
BIG_VOLUME_BYTES = float(os.environ.get("AMBCAT_BIG_VOLUME_BYTES", 64e9))

# slices read from a chunk at a time (big volumes: 16 slices of 5k x 5k float = 1.6 GB)
READ_BLOCK_SLICES = 16

# the auto window samples at most this many voxels (wider step for huge volumes)
WINDOW_MAX_SAMPLES = 1e9


BIG = {}


def is_big(volume_name):
    """True if the full volume at 8 bit is bigger than BIG_VOLUME_BYTES (remembered per chunk folder)."""

    key = str(CHUNK_DIR / VOLUMES[volume_name])

    if key not in BIG:
        BIG[key] = float(np.prod(volume_shape(volume_name), dtype=np.float64)) > BIG_VOLUME_BYTES

    return BIG[key]


def chunk_blocks(volume_name, z0=0, z1=None):
    """(file, first page, end page, unbinned z of the first page) for the blocks of at most READ_BLOCK_SLICES slices
    that cover z0 .. z1."""

    blocks = []
    z = 0

    for f in chunk_files(volume_name):

        with tifffile.TiffFile(f) as tif:
            n = len(tif.pages)

        lo, hi = max(z0, z), min(z + n, z1 if z1 is not None else z + n)

        for a in range(lo, hi, READ_BLOCK_SLICES):
            blocks.append((f, a - z, min(hi, a + READ_BLOCK_SLICES) - z, a))

        z += n

    return blocks


def read_block(f, p0, p1):
    """Pages p0 .. p1 of a chunk file as a 3-D float array."""

    with tifffile.TiffFile(f) as tif:
        pages = tif.asarray(key=range(p0, p1))

    return pages.reshape((-1,) + pages.shape[-2:])


def read_box_8bit(volume_name, limits, box):
    """uint8 of the unbinned box (z0, z1, y0, y1, x0, x1), read from the float chunks block by block."""

    t0 = time.time()

    z0, z1, y0, y1, x0, x1 = box

    out = np.empty((z1 - z0, y1 - y0, x1 - x0), np.uint8)

    def one(block):
        f, p0, p1, z = block
        out[z - z0:z - z0 + p1 - p0] = to_uint8(read_block(f, p0, p1)[:, y0:y1, x0:x1], *limits)

    with ThreadPoolExecutor(max_workers=CHUNK_WORKERS) as pool:
        list(pool.map(one, chunk_blocks(volume_name, z0, z1)))

    print(f"[LOAD] {volume_name} box {tuple(box)} from the float chunks: {out.shape} uint8, "
          f"{out.nbytes / 1e9:.1f} GB ({time.time() - t0:.1f} s)")

    return out


def read_box_binned(volume_name, limits, b, index):
    """The part index (slices in units of bin b) of the volume binned by b, read from the float chunks: same values
    as bin_volume of the full volume (only whole bins inside the volume)."""

    box = []
    for s in index:
        box += [s.start * b, s.stop * b]

    part = read_box_8bit(volume_name, limits, box)

    return part if b == 1 else bin_volume(part, b)


def bin_from_chunks(volume_name, limits, binnings):
    """{b: binned float32} made block by block from the float chunks, without the full volume; the exact integer sums
    / b^3 (bit-identical to bin_volume of the full uint8 volume, which drops the rest of a bin at the edges).
    Saved to the binned cache (b >= CACHE_MIN_BINNING)."""

    import threading

    t0 = time.time()

    nz, ny, nx = volume_shape(volume_name)

    shapes = {b: (nz // b, ny // b, nx // b) for b in binnings}
    sums = {b: np.zeros(shapes[b], np.uint16 if 255 * b**3 < 65536 else np.uint32) for b in binnings}
    lock = threading.Lock()

    def one(block):

        f, p0, p1, z = block

        u8 = to_uint8(read_block(f, p0, p1), *limits)

        for b in binnings:

            bz, by, bx = shapes[b]
            zi = (z + np.arange(len(u8))) // b
            use = zi < bz

            if not use.any():
                continue

            plane = u8[use][:, :by * b, :bx * b].reshape(int(use.sum()), by, b, bx, b).sum(
                axis=(2, 4), dtype=sums[b].dtype)

            with lock:
                np.add.at(sums[b], zi[use], plane)

    blocks = chunk_blocks(volume_name)

    with ThreadPoolExecutor(max_workers=CHUNK_WORKERS) as pool:
        list(pool.map(one, blocks))

    out = {}

    for b in binnings:

        path = binned_cache_path(volume_name, b, limits)

        if b >= CACHE_MIN_BINNING:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part.npy")
            np.save(tmp, sums[b])
            tmp.replace(path)

        out[b] = sums[b].astype(np.float32)
        out[b] /= np.float32(b**3)
        del sums[b]

    print(f"[BIN] {volume_name} bins {', '.join(map(str, binnings))} chunk by chunk ({len(blocks)} blocks of up to "
          f"{READ_BLOCK_SLICES} slices, no full volume; {time.time() - t0:.1f} s)")

    return out


def binned_cache_path(volume_name, b, limits):

    # the window is part of the name: another window gives another 8-bit volume
    tag = hashlib.md5(f"{limits[0]:.9g} {limits[1]:.9g}".encode()).hexdigest()[:8]

    return cache_dir() / f"{volume_name}_bin{b}_{tag}.npy"


def load_full_8bit(volume_name, limits, save=FULL_CACHE):
    """Full-resolution uint8 volume: memory-mapped from the cache file if there is one (opens at once, slicing
    reads only that part), else from the float chunks (and then saved as the cache file if save)."""

    path = binned_cache_path(volume_name, 1, limits)

    if path.exists() and stale_cache(volume_name, 1, path):
        path.unlink(missing_ok=True)

    if not path.exists() and is_big(volume_name):
        nz, ny, nx = volume_shape(volume_name)
        raise MemoryError(f"{volume_name} is too big for the full resolution in memory ({nz} x {ny} x {nx} = "
                          f"{nz * ny * nx / 1e9:.0f} GB at 8 bit). Use bin {CACHE_MIN_BINNING} or coarser, or bin 1 or "
                          "2 with 'crop to inclusion'.")

    if path.exists():
        volume = np.load(path, mmap_mode="r")
        print(f"[CACHE] {volume_name} full resolution from {path} (memory-mapped, {volume.nbytes / 1e9:.1f} GB)")
        return volume

    volume = load_chunks_8bit(volume_name, *limits)

    if save:
        t0 = time.time()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part.npy")
        np.save(tmp, volume)
        tmp.replace(path)
        print(f"[CACHE] {volume_name} full resolution saved to {path} ({volume.nbytes / 1e9:.1f} GB, "
              f"{time.time() - t0:.0f} s): next time it opens in seconds")

    return volume


def focus_box(kept, b, full_shape):
    """Box (z0, z1, y0, y1, x0, x1, unbinned voxels) around the kept objects of a volume binned by b, with
    CROP_MARGIN / CROP_MARGIN_SHARE, corners on multiples of CROP_ALIGN, inside full_shape. None: nothing kept."""

    nonzero = [np.flatnonzero(kept.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]

    if any(len(n) == 0 for n in nonzero):
        return None

    box = []

    for n, size in zip(nonzero, full_shape):
        lo, hi = n[0] * b, (n[-1] + 1) * b
        margin = max(CROP_MARGIN, CROP_MARGIN_SHARE * (hi - lo))
        lo = max(0, int(lo - margin) // CROP_ALIGN * CROP_ALIGN)
        hi = min(size, -(-int(hi + margin) // CROP_ALIGN) * CROP_ALIGN)
        box += [lo, hi]

    return tuple(box)


def touching_sides(kept, box, b, full_shape):
    """Sides of a crop box (0..5 = z0, z1, y0, y1, x0, x1) where kept objects reach the box face although the box
    does not end at the volume edge there: the object goes on outside, the crop would cut it."""

    sides = []

    for axis in range(3):
        for end, k in ((0, 2 * axis), (-1, 2 * axis + 1)):
            at_volume_edge = box[k] == (0 if end == 0 else full_shape[axis])
            if not at_volume_edge and np.take(kept, end, axis=axis).any():
                sides.append(k)

    return sides


def grow_box(box, sides, full_shape):
    """Box with these sides moved to the volume edge (whatever reaches a side usually goes on far: growing in
    steps costs several rounds of labelling on cenak_100, one round is cheaper)."""

    box = list(box)

    for k in sides:
        box[k] = 0 if k % 2 == 0 else full_shape[k // 2]

    return tuple(box)


def stale_cache(volume_name, b, path):
    """True (with a message) if a binned cache file no longer fits the chunks: older than them, or of another
    shape than the chunks binned by b. Such files are deleted by the callers (they are made again)."""

    if chunks_newer(volume_name, path):
        print(f"[CACHE] {path.name} is older than the {volume_name} chunks (segmentation ran again / went on): "
              "deleted, made again")
        return True

    try:
        shape = np.load(path, mmap_mode="r").shape
        expected = tuple(n // b for n in volume_shape(volume_name))
    except (OSError, ValueError, FileNotFoundError):
        return False

    if shape != expected:
        print(f"[CACHE] {path.name} has the shape {shape}, the chunks binned by {b} give {expected}: deleted, "
              "made again")
        return True

    return False


def load_binned_cache(volume_name, b, limits):
    """Cached binned volume or None (also None for a cache that no longer fits the chunks: it is deleted)."""

    path = binned_cache_path(volume_name, b, limits)

    if b < CACHE_MIN_BINNING or not path.exists():
        return None

    if stale_cache(volume_name, b, path):
        path.unlink(missing_ok=True)
        return None

    print(f"[CACHE] {volume_name} bin {b} from {path}")

    binned = np.load(path)

    # stored as the exact sum of the b^3 uint8 values (half the size of float32)
    if binned.dtype in (np.uint16, np.uint32):
        binned = binned.astype(np.float32) / np.float32(b**3)

    return binned


def save_binned_cache(volume_name, b, limits, binned):

    if b < CACHE_MIN_BINNING:
        return

    path = binned_cache_path(volume_name, b, limits)

    path.parent.mkdir(parents=True, exist_ok=True)

    # mean * b^3 is an integer sum; fits uint16 up to b = 6, gives the same float32 mean back
    if 255 * b**3 < 65536:
        binned = np.rint(binned * np.float32(b**3)).astype(np.uint16)

    tmp = path.with_suffix(".part.npy")
    np.save(tmp, binned)
    tmp.replace(path)


# ============================================================
# REMOVE AREA (PAINTED IN NAPARI)
# ============================================================

def volume_shape(volume_name):
    """Unbinned (z, y, x) shape from the chunk headers, without loading the data."""

    nz = 0

    for f in chunk_files(volume_name):
        with tifffile.TiffFile(f) as tif:
            nz += len(tif.pages)
            shape = tif.pages[0].shape

    return (nz, *shape)


def paint_kind(volume_name):
    """Which paint a volume uses: "amber" (AMBER_PAINT_VOLUMES), "inclusion" (PAINT_VOLUMES) or None."""

    return "amber" if volume_name in AMBER_PAINT_VOLUMES else "inclusion" if volume_name in PAINT_VOLUMES else None


def paint_files(kind="inclusion"):
    """(labels file, axes file) of the inclusion's or the amber's paint."""

    return (AMBER_REMOVE_FILE, AMBER_REMOVE_AXES_FILE) if kind == "amber" else (REMOVE_FILE, REMOVE_AXES_FILE)


# content of the hand-work files as last written or compared here: path -> (mtime_ns, size, digest)
FILE_CONTENT = {}


def content_digest(arr):

    arr = np.ascontiguousarray(arr)
    h = hashlib.blake2b(digest_size=16)
    h.update(str((arr.shape, arr.dtype.str)).encode())
    h.update(memoryview(arr).cast("B"))

    return h.hexdigest()


def write_tif_if_changed(path, arr, **kwargs):
    """Writes arr to path (via .part) unless the file holds this content already. An unchanged file keeps its time:
    the review takes the newest hand-work file time as the time of the last hand work (otherwise the paint,
    re-saved unchanged on every preview and on closing the mesh GUI, would make the MANUAL preview look older than
    the hand work, so it would lose its MANUAL mark and a new one would be made at the sweep binning). True if written."""

    arr = np.ascontiguousarray(arr)
    digest = content_digest(arr)

    if path.exists():
        st = path.stat()
        known = FILE_CONTENT.get(str(path))
        if known and known[:2] == (st.st_mtime_ns, st.st_size):
            same = known[2] == digest
        else:
            try:
                same = content_digest(tifffile.imread(path)) == digest
            except Exception:
                same = False
        if same:
            FILE_CONTENT[str(path)] = (st.st_mtime_ns, st.st_size, digest)
            return False

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tifffile.imwrite(tmp, arr, **kwargs)
    tmp.replace(path)

    st = path.stat()
    FILE_CONTENT[str(path)] = (st.st_mtime_ns, st.st_size, digest)

    return True


def load_remove(kind="inclusion"):

    path = paint_files(kind)[0]

    if path.exists():
        return tifffile.imread(path)

    return None


def save_remove(painted, axes=None, kind="inclusion"):

    path, axes_path = paint_files(kind)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # labels: PAINT_REMOVE (1) = remove, PAINT_PROTECT (2) = protect; unchanged paint is not rewritten
    written = write_tif_if_changed(path, np.asarray(painted).astype(np.uint8))

    if axes is not None:
        written |= write_tif_if_changed(axes_path, np.asarray(axes).astype(np.uint8), compression="zlib")

    return written


def sheets_settings_file():

    return SHEETS_FILE.with_suffix(".json")


def load_sheets():
    """Saved sheet area (remove grid) or None."""

    if SHEETS_FILE.exists():
        return tifffile.imread(SHEETS_FILE) > 0

    return None


def sheet_settings():
    """Settings the saved sheet area was made with, None without one."""

    if SHEETS_FILE.exists() and sheets_settings_file().exists():
        return json.loads(sheets_settings_file().read_text())

    return None


def read_sheet_choice():
    """The scan's sheet settings file ({} without one)."""

    path = sheets_settings_file()

    return json.loads(path.read_text()) if path.exists() else {}


def sheet_mode():
    """How the sheet filter applies to this scan: "manual" (area saved in the mesh GUI), "off" (switched off for
    this scan in the mesh GUI or the review), "auto" (computed per iso: this scan's choice in the review, or
    AUTO_SHEETS for all) or None (no filter)."""

    settings = read_sheet_choice()

    if settings.get("off"):
        return "off"

    if SHEETS_FILE.exists() and not settings.get("auto"):
        return "manual"

    return "auto" if settings.get("auto_scale") or AUTO_SHEETS else None


def auto_scale():
    """Scale of the automatic sheet filter for this scan (its own choice, else AUTO_SHEETS)."""

    return read_sheet_choice().get("auto_scale") or AUTO_SHEETS


def choose_sheets(scale):
    """Sheet filter of this scan from the review: automatic at this scale (per iso, like AUTO_SHEETS), or off
    (scale None / 0). An area saved before is dropped (it belonged to the old choice)."""

    if SHEETS_FILE.exists():
        SHEETS_FILE.unlink()

    sheets_settings_file().parent.mkdir(parents=True, exist_ok=True)

    sheets_settings_file().write_text(json.dumps(
        dict(auto_scale=int(scale), auto=True, at=datetime.datetime.now().isoformat(timespec="seconds"))
        if scale else dict(off=True, at=datetime.datetime.now().isoformat(timespec="seconds")),
        indent=2,
    ))

    print(f"[SHEETS] {SCAN_NAME}: sheet filter " + (f"on, scale {scale}" if scale else "off"))


def save_sheets(area, settings=None):
    """Saves the sheet area of the scan (None: the filter is off for it; with AUTO_SHEETS on that is
    recorded, so the batch does not switch it on again)."""

    if area is None:

        if SHEETS_FILE.exists():
            SHEETS_FILE.unlink()
            print(f"[SHEETS] filter off, removed {SHEETS_FILE.name}")

        if AUTO_SHEETS or sheet_mode() == "auto":
            sheets_settings_file().parent.mkdir(parents=True, exist_ok=True)
            sheets_settings_file().write_text(json.dumps(dict(
                off=True, at=datetime.datetime.now().isoformat(timespec="seconds")), indent=2))
        elif sheets_settings_file().exists():
            sheets_settings_file().unlink()

        return

    SHEETS_FILE.parent.mkdir(parents=True, exist_ok=True)

    # an automatic area keeps the scan's own scale choice (review)
    settings = dict(settings or {})
    if settings.get("auto") and read_sheet_choice().get("auto_scale"):
        settings["auto_scale"] = read_sheet_choice()["auto_scale"]

    write_tif_if_changed(SHEETS_FILE, area.astype(np.uint8))

    sheets_settings_file().write_text(json.dumps(settings or {}, indent=2))


def load_big_sheets():
    """Saved area of the big flat sheet filter (remove grid) or None."""

    return tifffile.imread(BIG_SHEETS_FILE) > 0 if BIG_SHEETS_FILE.exists() else None


def big_sheet_settings():
    """Settings the saved big sheet area was made with, None without one."""

    path = BIG_SHEETS_FILE.with_suffix(".json")

    if not BIG_SHEETS_FILE.exists():
        return None

    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save_big_sheets(area, settings=None):
    """Saves the big sheet area of the scan; None: filter off (files deleted)."""

    json_path = BIG_SHEETS_FILE.with_suffix(".json")

    if area is None:
        if BIG_SHEETS_FILE.exists():
            print(f"[BIG SHEETS] filter off, removed {BIG_SHEETS_FILE.name}")
        BIG_SHEETS_FILE.unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)
        return

    BIG_SHEETS_FILE.parent.mkdir(parents=True, exist_ok=True)

    write_tif_if_changed(BIG_SHEETS_FILE, area.astype(np.uint8))

    json_path.write_text(json.dumps(settings or {}, indent=2))


def load_rims():
    """Saved sheet-rim area (remove grid) or None."""

    return tifffile.imread(RIMS_FILE) > 0 if RIMS_FILE.exists() else None


def rim_settings():
    """Settings the saved rim area was made with, None without one."""

    if not RIMS_FILE.exists():
        return None

    try:
        return json.loads(RIMS_FILE.with_suffix(".json").read_text())
    except (OSError, ValueError):
        return {}


def save_rims(area, settings=None):
    """Saves the sheet-rim area of the scan; None: off (files deleted)."""

    json_path = RIMS_FILE.with_suffix(".json")

    if area is None:
        if RIMS_FILE.exists():
            print(f"[RIMS] off, removed {RIMS_FILE.name}")
        RIMS_FILE.unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)
        return

    write_tif_if_changed(RIMS_FILE, area.astype(np.uint8))
    json_path.write_text(json.dumps(settings or {}, indent=2))


def combine_areas(*areas):
    """Union of remove areas on the remove grid (None = nothing); None if all are empty."""

    areas = [a for a in areas if a is not None and a.any()]

    if not areas:
        return None

    out = areas[0].copy()

    for a in areas[1:]:
        if a.shape != out.shape:
            print(f"[REMOVE] areas of different shape ({a.shape} vs {out.shape}), one left out")
            continue
        out |= a

    return out


def painted_area():
    """Hand-made remove area of the scan: painted slices (interpolated) plus the clicked bubbles (remove grid),
    None if there is none."""

    painted = load_remove()
    axes = load_remove_axes(painted)

    bubbles = load_bubbles()

    cylinder = cylinder_area(scan_remove_shape()) if CYLINDER_FILE.exists() else None

    slabs = slab_area(scan_remove_shape()) if SLABS_FILE.exists() else None

    area = combine_areas(paint_area(painted, axes, PAINT_REMOVE), bubbles > 0 if bubbles is not None else None,
                         cylinder, slabs)

    return without(area, protect_of(painted, axes))


def load_remove_axes(painted, kind="inclusion"):
    """Painting axis per voxel (see REMOVE_AXES_FILE); zeros (= z) if not saved."""

    if painted is None:
        return None

    axes_path = paint_files(kind)[1]

    if axes_path.exists():
        axes = tifffile.imread(axes_path)
        if axes.shape == painted.shape:
            return axes

    return np.zeros(painted.shape, np.uint8)


def paint_area(painted, axes, label):
    """Area of one paint label, every part interpolated along the axis it was painted across (z, y or x: the
    slicing axis of the view while painting, so rotated views work). None if nothing."""

    if painted is None:
        return None

    mask = painted == label

    if not mask.any():
        return None

    if axes is None:
        axes = np.zeros(painted.shape, np.uint8)

    area = np.zeros(mask.shape, bool)

    for axis in range(3):
        part = mask & (axes == axis)
        if part.any():
            area |= np.moveaxis(interpolate_slices(np.moveaxis(part, axis, 0)), 0, axis)

    # 3D strokes (sculpt window): as painted
    area |= mask & (axes == PAINT_AS_IS)

    return area


def protect_of(painted, axes=None):
    """Protected area (interpolated label PAINT_PROTECT) of paint labels, None if nothing is protected."""

    return paint_area(painted, axes, PAINT_PROTECT)


def protect_area(kind="inclusion"):
    """Protected area of the scan as saved (remove grid), None if none. kind: "inclusion" or "amber" paint."""

    painted = load_remove(kind)

    return protect_of(painted, load_remove_axes(painted, kind))


def amber_painted_area():
    """Remove area of the amber's own paint (interpolated, minus its protected area), None if none."""

    painted = load_remove("amber")
    axes = load_remove_axes(painted, "amber")

    return without(paint_area(painted, axes, PAINT_REMOVE), protect_of(painted, axes))


def saved_area_of(volume_name):
    """Remove area as saved for a volume: saved_area() for the inclusion volumes, the amber's paint for the amber,
    None for others."""

    kind = paint_kind(volume_name)

    return saved_area() if kind == "inclusion" else amber_painted_area() if kind == "amber" else None


def without(area, protect):
    """Remove area minus the protected area (None if nothing is left)."""

    if area is None or protect is None:
        return area

    if protect.shape != area.shape:
        print(f"[REMOVE] protected area of another shape ({protect.shape} vs {area.shape}), not applied")
        return area

    out = area & ~protect

    return out if out.any() else None


def hand_removed():
    """True if the scan has painting, clicked bubbles, a cylinder cut or removed slices (status "painted")."""

    return REMOVE_FILE.exists() or BUBBLES_FILE.exists() or CYLINDER_FILE.exists() or SLABS_FILE.exists()


def hand_work_time():
    """When the hand work of the scan (paint, bubbles, cylinder cut, sheet area saved in the GUI) was last changed
    (file time), None without any. The review shows previews older than that as made before it."""

    times = []

    for f in (REMOVE_FILE, REMOVE_AXES_FILE, BUBBLES_FILE, CYLINDER_FILE, SLABS_FILE, SHEETS_FILE, BIG_SHEETS_FILE,
              RIMS_FILE):
        try:
            times.append(f.stat().st_mtime)
        except OSError:
            pass

    return max(times) if times else None


def load_cylinder():
    """{"radius", "centre": [y, x]} (unbinned voxels) of the scan's cylinder cut, None if there is none."""

    try:
        cut = json.loads(CYLINDER_FILE.read_text())
    except (OSError, ValueError):
        return None

    return cut if cut.get("radius") else None


def save_cylinder(radius, centre=None, by="mesh GUI"):
    """Saves the cylinder cut (radius 0 / None deletes it). centre: [y, x] unbinned, default the slice middle."""

    if not radius:
        CYLINDER_FILE.unlink(missing_ok=True)
        return

    if centre is None:
        _, ny, nx = volume_shape(inclusion_volume())
        centre = [(ny - 1) / 2.0, (nx - 1) / 2.0]

    CYLINDER_FILE.parent.mkdir(parents=True, exist_ok=True)
    CYLINDER_FILE.write_text(json.dumps(dict(
        radius=float(radius), centre=[float(c) for c in centre], by=by,
        at=datetime.datetime.now().isoformat(timespec="seconds")), indent=2))


def cylinder_area(shape, cut=None):
    """Remove-grid cells outside the cylinder (bool, shape of the remove grid), None without a cut."""

    cut = load_cylinder() if cut is None else cut

    if not cut:
        return None

    # centre of each grid cell in unbinned voxels
    y = np.arange(shape[1]) * REMOVE_BINNING + (REMOVE_BINNING - 1) / 2.0 - cut["centre"][0]
    x = np.arange(shape[2]) * REMOVE_BINNING + (REMOVE_BINNING - 1) / 2.0 - cut["centre"][1]
    outside = (y[:, None] ** 2 + x[None, :] ** 2) > cut["radius"] ** 2

    return np.repeat(outside[None], shape[0], axis=0)


def parse_slabs(text):
    """'z 0-20, 1980-2000, y 100-140' -> [[axis, start, end]] (unbinned, end not included, z if no axis given).
    ValueError for a part that is not like that."""

    import re

    slabs = []

    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip().lower()
        if not part:
            continue
        m = re.fullmatch(r"([zyx])?\s*(\d+)\s*(?:-|\.\.|to)\s*(\d+)", part)
        if not m:
            raise ValueError(f"'{part}' is not like 'z 0-20'")
        start, end = sorted((int(m.group(2)), int(m.group(3))))
        if end > start:
            slabs.append([SLAB_AXES.index(m.group(1) or "z"), start, end])

    return slabs


def format_slabs(slabs):
    """[[0, 0, 20], [0, 1980, 2000]] -> 'z 0-20, z 1980-2000'."""

    return ", ".join(f"{SLAB_AXES[a]} {s}-{e}" for a, s, e in slabs or [])


def load_slabs():
    """The scan's removed slabs [[axis, start, end]] (unbinned), [] if none."""

    try:
        return [[int(a), int(s), int(e)] for a, s, e in json.loads(SLABS_FILE.read_text()).get("slabs", [])]
    except (OSError, ValueError, TypeError):
        return []


def save_slabs(slabs, by="mesh GUI"):
    """Saves the removed slabs (empty deletes the file); unchanged = not written (file time = hand work time)."""

    slabs = [[int(a), int(s), int(e)] for a, s, e in slabs or []]

    if slabs == load_slabs():
        return False

    if not slabs:
        SLABS_FILE.unlink(missing_ok=True)
        return True

    SLABS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SLABS_FILE.write_text(json.dumps(dict(
        slabs=slabs, text=format_slabs(slabs), by=by,
        at=datetime.datetime.now().isoformat(timespec="seconds")), indent=2))

    return True


def slab_area(shape, slabs=None):
    """Remove-grid cells whose centre lies in one of the slabs (bool, shape of the remove grid), None without."""

    slabs = load_slabs() if slabs is None else slabs

    if not slabs:
        return None

    out = np.zeros(shape, bool)

    for axis, start, end in slabs:
        centres = np.arange(shape[axis]) * REMOVE_BINNING + (REMOVE_BINNING - 1) / 2.0
        cells = np.flatnonzero((centres >= start) & (centres < end))
        index = [slice(None)] * 3
        index[axis] = cells
        out[tuple(index)] = True

    return out if out.any() else None


def scan_remove_shape():
    """Remove grid shape of the scan (from the first inclusion volume with chunks)."""

    return remove_shape_of(inclusion_volume())


def inclusion_volume():
    """The first inclusion volume (PAINT_VOLUMES) of the scan that has chunks."""

    for v in PAINT_VOLUMES:
        try:
            if chunk_files(v):
                return v
        except FileNotFoundError:
            continue

    raise FileNotFoundError(f"no inclusion chunks for {SCAN_NAME}")


def load_bubbles():
    """Bubble labels (1, 2, ... in the order clicked) on the remove grid, None if there are none."""

    return tifffile.imread(BUBBLES_FILE) if BUBBLES_FILE.exists() else None


def save_bubbles(labels):
    """Saves the bubble labels (deletes the file when none are left)."""

    if labels is None or not labels.any():
        BUBBLES_FILE.unlink(missing_ok=True)
        return

    BUBBLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    write_tif_if_changed(BUBBLES_FILE, labels.astype(np.uint16), compression="zlib")


def find_bubble(grid, iso, seed, exclude=None):
    """Bubble around a clicked cell of the remove grid: (box slices, bool region in the box).
    grid: volume binned by REMOVE_BINNING; seed: (z, y, x) cell; exclude: remove area already there.
    Raises ValueError with a reason the user can read (click not on the object, no waist, ...)."""

    from scipy import ndimage as ndi
    from skimage.segmentation import watershed
    from skimage.morphology import h_maxima

    t0 = time.time()

    box = tuple(slice(max(0, s - BUBBLE_BOX), min(n, s + BUBBLE_BOX + 1)) for s, n in zip(seed, grid.shape))
    local = tuple(s - b.start for s, b in zip(seed, box))

    mask = grid[box] > iso

    if exclude is not None:
        mask &= ~exclude[box]

    # bubbles may come out as a shell: solid for the distance map
    filled = ndi.binary_fill_holes(mask)

    if not filled[local]:
        raise ValueError("The click is not on the object above iso. Click into the bubble on a slice.")

    # only the object the click is on
    labels, _ = ndi.label(filled, structure=np.ones((3, 3, 3)))
    filled = labels == labels[local]
    del labels

    dist = ndi.distance_transform_edt(filled).astype(np.float32)

    # depth of the bubble near the click decides how deep a waist must be to split there
    near = tuple(slice(max(0, l - 20), l + 21) for l in local)
    h = max(1.5, BUBBLE_H_SHARE * float(dist[near].max()))

    markers, n_parts = ndi.label(h_maxima(dist, h))
    parts = watershed(-dist, markers, mask=filled)
    region = parts == parts[local]

    share = region.sum() / filled.sum()

    # a part reaching the edge of the searched box (where the volume goes on) is no bubble of a sensible size
    touches = any(
        (np.take(region, 0, axis=a).any() and box[a].start > 0)
        or (np.take(region, -1, axis=a).any() and box[a].stop < grid.shape[a])
        for a in range(3)
    )

    print(f"[BUBBLE] click {seed}: part of {int(region.sum()):,} cells ({100 * share:.0f} % of the object near "
          f"the click, {n_parts} parts, waist depth {h:.1f}), {time.time() - t0:.1f} s")

    if touches or share > BUBBLE_MAX_SHARE:
        raise ValueError("No waist between bubble and animal here. The part found is "
                         f"{100 * share:.0f} % of the object, so paint this one instead.")

    return box, region


def saved_area():
    """Remove area of the scan as saved: painted slices (interpolated) plus the saved sheet area."""

    return without(combine_areas(painted_area(), load_sheets() if sheet_mode() in ("manual", "auto") else None,
                                 load_big_sheets(), load_rims()),
                   protect_area())


def remove_shape_of(volume_name):
    """Shape of the remove grid of the scan."""

    return tuple(-(-n // REMOVE_BINNING) for n in volume_shape(volume_name))


def interpolate_slices(painted):
    """Painted z slices -> 3D area: between two painted slices the shape morphs linearly."""

    from scipy.ndimage import distance_transform_edt

    painted = painted > 0

    keys = np.flatnonzero(painted.any(axis=(1, 2)))

    area = painted.copy()

    def signed_distance(m):
        return distance_transform_edt(m) - distance_transform_edt(~m)

    for z0, z1 in zip(keys[:-1], keys[1:]):

        if z1 - z0 < 2:
            continue

        d0 = signed_distance(painted[z0])
        d1 = signed_distance(painted[z1])

        for z in range(z0 + 1, z1):

            t = (z - z0) / (z1 - z0)

            area[z] = (1 - t) * d0 + t * d1 > 0

    return area


def remove_from(binary, area, b, offset=(0, 0, 0)):
    """Clears the remove area (REMOVE_BINNING grid) in a binary volume at binning b, slice by slice.
    offset: unbinned voxel (z, y, x) of the volume's first voxel (cropped volume)."""

    # centre of binned voxel i in unbinned voxels -> pixel of the remove grid
    def index(n, n_area, off):
        return np.minimum(
            ((np.arange(n) * b + (b - 1) / 2.0 + off) // REMOVE_BINNING).astype(int),
            n_area - 1
        )

    iz = index(binary.shape[0], area.shape[0], offset[0])
    iy = index(binary.shape[1], area.shape[1], offset[1])
    ix = index(binary.shape[2], area.shape[2], offset[2])

    painted_z = area.any(axis=(1, 2))

    for z in np.flatnonzero(painted_z[iz]):
        binary[z] &= ~area[iz[z]][np.ix_(iy, ix)]

# ============================================================
# SHEET FILTER (thin flat structures -> remove area)
# ============================================================

def find_sheets(vol, iso, scale=SHEET_SCALE, flatness=SHEET_FLATNESS, shape=None):
    """Structures above iso that are flat over a large area, in a volume binned by REMOVE_BINNING -> bool area on
    the remove grid (padded to shape). scale: size of the window in unbinned voxels (Gaussian sigma)."""

    from scipy import ndimage as ndi

    t0 = time.time()

    mask = vol > iso

    area = np.zeros(shape or mask.shape, dtype=bool)

    nonzero = [np.flatnonzero(mask.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]

    if any(len(n) == 0 for n in nonzero):
        return area

    # coarser grid (cells of SHEET_DOWN remove-grid voxels: share above iso), around the structures
    d = SHEET_DOWN
    sigma = scale / REMOVE_BINNING / d
    margin = int(3 * sigma) * d + d

    box = tuple(slice(max(n[0] - margin, 0) // d * d, min(n[-1] + margin + 1, size) // d * d)
                for n, size in zip(nonzero, mask.shape))
    m = mask[box]
    del mask

    cells = tuple(n // d for n in m.shape)
    m = m.reshape(cells[0], d, cells[1], d, cells[2], d).mean(axis=(1, 3, 5), dtype=np.float32)

    # the wide window is computed on a k times coarser grid (block sums of the moments, Gaussian with the remaining
    # width) and read back at the cells above iso by linear interpolation: same result, ~k^3 x less work
    # (14 s -> ~1 s per iso on cenak_100's bin-4 grid). k = 1: directly on the cells.
    k = max(1, int(sigma / SHEET_COARSE_SIGMA)) if SHEET_COARSE_SIGMA else 1
    coarse_sigma = float(np.sqrt(max(sigma ** 2 - (k ** 2 - 1) / 12.0, 0.25)) / k)

    pad = [(0, -n % k) for n in cells]
    shape_k = tuple((n + p[1]) // k for n, p in zip(cells, pad))

    def flat_cells(xp, xndi, host):
        """The cells above iso that lie in a plate (bool, in the order of xp.nonzero(m > 0)); xp / xndi = cupy /
        cupyx.scipy.ndimage on the GPU, numpy / scipy.ndimage on the CPU."""

        mx = xp.asarray(m)
        idx = xp.nonzero(mx > 0)

        def window(a):
            if k > 1:
                a = xp.pad(a, pad).reshape(shape_k[0], k, shape_k[1], k, shape_k[2], k).sum(axis=(1, 3, 5),
                                                                                            dtype=xp.float32)
            a = xndi.gaussian_filter(a, coarse_sigma, mode="constant")
            if k == 1:
                return a[idx]
            # centre of fine cell i in coarse cell units
            points = xp.stack([(i.astype(xp.float32) + 0.5) / k - 0.5 for i in idx])
            return xndi.map_coordinates(a, points, order=1, mode="nearest")

        # local mean and spread (covariance) of the positions above iso, coordinates around the box centre
        coords = [xp.arange(n, dtype=xp.float32) - xp.float32(n / 2.0) for n in cells]
        pos = [coords[0][:, None, None], coords[1][None, :, None], coords[2][None, None, :]]

        weight = window(mx) + xp.float32(1e-9)
        mean = [window(mx * pos[i]) / weight for i in range(3)]

        spread = xp.empty((len(weight), 3, 3), dtype=xp.float32)

        for i in range(3):
            for j in range(i, 3):
                v = window(mx * pos[i] * pos[j]) / weight - mean[i] * mean[j]
                spread[:, i, j] = v
                spread[:, j, i] = v

        del mean, weight

        plate = xp.zeros(len(idx[0]), dtype=bool)

        for start in range(0, len(plate), 2_000_000):
            ev = xp.clip(xp.linalg.eigvalsh(spread[start:start + 2_000_000]), 0, None)
            plate[start:start + 2_000_000] = (ev[:, 0] < flatness * ev[:, 1]) & (ev[:, 1] > SHEET_NOT_LINE * ev[:, 2])

        return tuple(host(i) for i in idx), host(plate)

    idx, plate = gpu_arrays.run("sheet filter", lambda B: flat_cells(B.xp, B.ndi, B.host),
                                lambda: flat_cells(np, ndi, np.asarray))

    sheets = np.zeros(cells, dtype=bool)
    sheets[idx] = plate

    if SHEET_GROW:
        sheets = ndi.binary_dilation(sheets, iterations=SHEET_GROW)

    n_cells = int(sheets.sum())

    # back to the remove grid
    sheets = sheets.repeat(d, 0).repeat(d, 1).repeat(d, 2)
    area[box] = sheets

    print(f"[SHEETS] iso {iso}, scale {scale}: {n_cells:,} cells of {d * REMOVE_BINNING} voxels flat "
          f"({time.time() - t0:.1f} s)")

    return area


def sheet_directions(step_deg):
    """Directions (z, y, x) on the upper half sphere, about step_deg apart (Fibonacci spiral)."""

    n = max(1, int(round(2 * np.pi / np.radians(step_deg) ** 2)))
    i = np.arange(n) + 0.5
    z = 1 - i / n
    phi = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)

    return np.stack([z, r * np.sin(phi), r * np.cos(phi)], 1)


def find_big_sheets(vol, iso, min_size=BIG_SHEET_MIN_SIZE, shape=None, reach=None):
    """Big flat sheets above iso (see BIG_SHEET_*) in a volume binned by REMOVE_BINNING -> bool area on the remove
    grid (padded to shape). min_size: both sizes of a patch in its plane, unbinned voxels. reach: rims in the plane
    of the sheets up to this far (unbinned voxels, default BIG_SHEET_REACH, 0 = off)."""

    reach = BIG_SHEET_REACH if reach is None else reach

    from scipy import ndimage as ndi

    t0 = time.time()

    mask = vol > iso

    area = np.zeros(shape or mask.shape, dtype=bool)

    nonzero = [np.flatnonzero(mask.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]

    if any(len(n) == 0 for n in nonzero):
        return area

    # cells of SHEET_DOWN remove-grid voxels (share above iso), in a box around the structures
    d = SHEET_DOWN
    cell = REMOVE_BINNING * d
    sigma = BIG_SHEET_WINDOW / cell
    margin = int(3 * sigma + 1) * d + d

    box = tuple(slice(max(n[0] - margin, 0) // d * d, min(n[-1] + margin + 1, size) // d * d)
                for n, size in zip(nonzero, mask.shape))
    m = mask[box]
    del mask

    cells = tuple(n // d for n in m.shape)
    m = m.reshape(cells[0], d, cells[1], d, cells[2], d).mean(axis=(1, 3, 5), dtype=np.float32)

    def orientation(xp, xndi, host, sigma=sigma, lines_only=False):
        """Cells above iso (index arrays), plate-like (bool) and their normals (n, 3) (z, y, x); lines_only: line-like
        cells (bool) instead."""

        mx = xp.asarray(m)
        idx = xp.nonzero(mx > 0)

        def window(a):
            return xndi.gaussian_filter(a, sigma, mode="constant")[idx]

        coords = [xp.arange(n, dtype=xp.float32) - xp.float32(n / 2.0) for n in cells]
        pos = [coords[0][:, None, None], coords[1][None, :, None], coords[2][None, None, :]]

        weight = window(mx) + xp.float32(1e-9)
        mean = [window(mx * pos[i]) / weight for i in range(3)]

        spread = xp.empty((len(weight), 3, 3), dtype=xp.float32)

        for i in range(3):
            for j in range(i, 3):
                v = window(mx * pos[i] * pos[j]) / weight - mean[i] * mean[j]
                spread[:, i, j] = v
                spread[:, j, i] = v

        del mean, weight

        plate = xp.zeros(len(idx[0]), dtype=bool)
        normal = xp.zeros((len(idx[0]), 3), dtype=xp.float32)

        for start in range(0, len(plate), 2_000_000):
            ev, vec = xp.linalg.eigh(spread[start:start + 2_000_000])
            ev = xp.clip(ev, 0, None)
            if lines_only:
                plate[start:start + 2_000_000] = ev[:, 1] < BIG_SHEET_NOT_LINE * ev[:, 2]
                continue
            plate[start:start + 2_000_000] = (ev[:, 0] < BIG_SHEET_FLAT * ev[:, 1]) & \
                                             (ev[:, 1] > BIG_SHEET_NOT_LINE * ev[:, 2])
            normal[start:start + 2_000_000] = vec[:, :, 0]

        if lines_only:
            return host(plate)

        return tuple(host(i) for i in idx), host(plate), host(normal)

    idx, plate, normal = gpu_arrays.run("big sheet filter", lambda B: orientation(B.xp, B.ndi, B.host),
                                        lambda: orientation(np, ndi, np.asarray))

    t1 = time.time()

    all_points = np.stack(idx, 1).astype(np.int32)
    plate_normal = normal[plate]
    points = all_points[plate]
    normal = plate_normal

    sheets = np.zeros(cells, dtype=bool)
    min_cells = min_size / cell
    n_patches = 0
    cos_cone = np.cos(np.radians(BIG_SHEET_CONE))

    for direction in sheet_directions(BIG_SHEET_STEP):

        chosen = np.abs(normal @ direction) > cos_cone

        if chosen.sum() < BIG_SHEET_MIN_CELLS:
            continue

        p = points[chosen]
        lo = p.min(axis=0)
        q = p - lo

        grid = np.zeros(tuple(q.max(axis=0) + 1), dtype=np.uint8)
        grid[tuple(q.T)] = 1

        labels, _, _ = label_objects(grid)
        lab = labels[tuple(q.T)]
        del grid, labels

        # sizes of each patch in the plane across this direction (sums per label: no loop over the patches)
        u = np.cross(direction, [1.0, 0.0, 0.0] if abs(direction[0]) < 0.9 else [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(direction, u)

        a = q @ u
        b = q @ v

        count = np.bincount(lab).astype(np.float64)
        sums = [np.bincount(lab, w) for w in (a, b, a * a, b * b, a * b)]

        with np.errstate(invalid="ignore", divide="ignore"):
            ma, mb = sums[0] / count, sums[1] / count
            caa = sums[2] / count - ma * ma
            cbb = sums[3] / count - mb * mb
            cab = sums[4] / count - ma * mb

        # smaller eigenvalue of the 2 x 2 spread -> the smaller size in the plane
        small = (caa + cbb) / 2 - np.sqrt(((caa - cbb) / 2) ** 2 + cab ** 2)
        size = np.sqrt(12 * np.clip(np.nan_to_num(small), 0, None))

        big = (count >= BIG_SHEET_MIN_CELLS) & (size >= min_cells)
        big[0] = False

        if big.any():
            n_patches += int(big.sum())
            hit = big[lab]
            sheets[tuple(p[hit].T)] = True

    t2 = time.time()
    n_rim = 0

    if reach and sheets.any():
        rim = sheet_rims(sheets, m, all_points, plate, plate_normal, reach / cell, BIG_SHEET_PLANE / cell,
                         lambda: gpu_arrays.run(
                             "big sheet filter", lambda B: orientation(B.xp, B.ndi, B.host, BIG_SHEET_LINE_WINDOW / cell,
                                                                       True),
                             lambda: orientation(np, ndi, np.asarray, BIG_SHEET_LINE_WINDOW / cell, True)))
        n_rim = int(rim.sum())
        sheets |= rim

    if BIG_SHEET_GROW and sheets.any():
        sheets = ndi.binary_dilation(sheets, iterations=BIG_SHEET_GROW)

    n_cells = int(sheets.sum())

    # back to the remove grid
    area[box] = sheets.repeat(d, 0).repeat(d, 1).repeat(d, 2)

    print(f"[BIG SHEETS] iso {iso}, min size {min_size}, reach {reach}: {n_patches} flat patches, {n_cells:,} cells "
          f"of {cell} voxels, {n_rim:,} of them rims (orientation {t1 - t0:.1f} s, patches {t2 - t1:.1f} s, rims "
          f"{time.time() - t2:.1f} s)")

    return area


def sheet_rims(sheets, m, points, plate, plate_normal, reach, plane, line_cells):
    """Cells above iso near the sheets (<= reach cells) that lie in the plane of their nearest sheet cell (within plane
    cells along its normal) and are not line-like (legs). points: all cells above iso, plate / plate_normal: which of
    them are plate-like and their normals, line_cells(): line-likeness of all points (computed only when needed)."""

    from scipy import ndimage as ndi

    r = int(np.ceil(reach))

    # only the box around the sheets (the nearest-cell map is 3 int32 per cell)
    nz = np.nonzero(sheets)
    lo = [max(int(a.min()) - r, 0) for a in nz]
    hi = [min(int(a.max()) + r + 1, n) for a, n in zip(nz, sheets.shape)]
    box = tuple(slice(a, b) for a, b in zip(lo, hi))

    dist, nearest = ndi.distance_transform_edt(~sheets[box], return_indices=True)

    # thick parts (legs as filled tubes, body): never a rim
    cell = REMOVE_BINNING * SHEET_DOWN
    ball = ndi.generate_binary_structure(3, 1)
    solid = fill_holes_per_slice(m[box] > 0)
    open_ = max(1, int(round((BIG_SHEET_THICK / cell - 1) / 2)))
    thick = ndi.binary_opening(solid, ball, iterations=open_)
    thick = ndi.binary_dilation(thick, ndi.generate_binary_structure(3, 3))
    del solid

    inside = np.all((points >= lo) & (points < hi), axis=1)
    q = points[inside] - lo
    near = (dist[tuple(q.T)] <= reach) & ~sheets[box][tuple(q.T)] & ~thick[tuple(q.T)]

    if not near.any():
        return np.zeros(sheets.shape, bool)

    # normal of every plate cell, looked up at the nearest sheet cell
    normals = np.zeros(sheets[box].shape + (3,), np.float32)
    in_plate = inside & plate
    normals[tuple((points[in_plate] - lo).T)] = plate_normal[inside[plate]]

    q = q[near]
    s = np.stack([nearest[i][tuple(q.T)] for i in range(3)], 1)
    n = normals[tuple(s.T)]
    off = np.abs(np.einsum("ij,ij->i", (q - s).astype(np.float32), n))

    in_plane = off <= plane

    # hairs (line-like at the wider window) stay; legs are protected as thick parts above
    line = line_cells()[np.flatnonzero(inside)[near]] if BIG_SHEET_RIM_KEEPS_LINES else np.zeros(len(q), bool)

    rim = np.zeros(sheets.shape, bool)
    take = q[in_plane & ~line] + lo
    rim[tuple(take.T)] = True

    return rim


def fill_holes_per_slice(mask):
    """mask with the holes enclosed in its slices along z, y and x filled (a hollow tube becomes a rod in the slices
    across it, even when its wall has gaps in other directions)."""

    from scipy import ndimage as ndi

    filled = mask.copy()

    for axis in range(3):
        # holes per slice across this axis (structure without neighbours along it)
        in_plane = np.ones((3, 3, 3), bool)
        in_plane[tuple(slice(0, 1) if a == axis else slice(None) for a in range(3))] = False
        in_plane[tuple(slice(2, 3) if a == axis else slice(None) for a in range(3))] = False
        filled |= ndi.binary_fill_holes(mask, in_plane)

    return filled


def find_sheet_rims(vol, iso, keep, area, protect=None, reach=SHEET_RIM_REACH, shape=None):
    """Thin rims the removal leaves on the inclusion (see SHEET_RIM_*). vol: the volume binned by REMOVE_BINNING;
    area: the whole removal (paint, bubbles, cylinder, sheet areas; remove grid), protect: the green paint. Returns a
    bool area on the remove grid (shape), empty if the removal takes nothing away."""

    from scipy import ndimage as ndi

    t0 = time.time()

    shape = shape or vol.shape
    out = np.zeros(shape, bool)

    area = without(area, protect)

    if area is None or not area.any():
        return out

    b = REMOVE_BINNING
    k0 = select_objects(vol, iso, keep, b, None, protect=protect)[0] > 0
    k1 = select_objects(vol, iso, keep, b, area, protect=protect)[0] > 0

    # what the removal took away (also the parts "keep" then dropped)
    removed = k0 & ~k1
    del k0

    if not removed.any():
        return out

    r = max(1, int(round(reach / b)))

    # only around it: the box of the removed cells + reach + a margin for the filling
    margin = r + 4
    nz = [np.flatnonzero(removed.any(axis=a)) for a in ((1, 2), (0, 2), (0, 1))]
    box = tuple(slice(max(int(n[0]) - margin, 0), min(int(n[-1]) + margin + 1, size))
                for n, size in zip(nz, removed.shape))

    kept = k1[box]
    del k1

    open_r = max(1, int(round((SHEET_RIM_THICK / b - 1) / 2)))
    zz, yy, xx = np.mgrid[-open_r:open_r + 1, -open_r:open_r + 1, -open_r:open_r + 1]
    ball = zz ** 2 + yy ** 2 + xx ** 2 <= open_r ** 2

    thick = ndi.binary_opening(fill_holes_per_slice(kept), ball)
    thick = ndi.binary_dilation(thick)

    rim = kept & ndi.binary_dilation(removed[box], iterations=r) & ~thick
    found = ndi.binary_dilation(rim, iterations=1) & ~thick

    # onto the remove grid (vol may be one slice / row smaller)
    full = np.zeros(vol.shape, bool)
    full[box] = found
    n = [min(a, c) for a, c in zip(shape, vol.shape)]
    out[:n[0], :n[1], :n[2]] = full[:n[0], :n[1], :n[2]]

    given_back = guard_rims(vol, iso, keep, area, protect, out, n)

    print(f"[RIMS] iso {iso}, reach {reach}: {int(out.sum()):,} rim cells next to what is removed "
          f"({int(removed.sum()):,} removed"
          + (f"; {given_back} cut-off pieces kept, their rim cells given back" if given_back else "")
          + f"; {time.time() - t0:.1f} s)")

    return out


def guard_rims(vol, iso, keep, area, protect, out, n):
    """Changes out (rim cells, remove grid) in place: a piece that 'keep' would drop only because the rims cut it off
    (>= SHEET_RIM_GUARD_VOXELS unbinned) gets the rim cells next to it back, until none is left. Returns the number
    of such pieces."""

    from scipy import ndimage as ndi

    b = REMOVE_BINNING
    before = select_objects(vol, iso, keep, b, area, protect=protect)[0] > 0
    min_cells = SHEET_RIM_GUARD_VOXELS / b ** 3
    pieces = 0

    for _ in range(SHEET_RIM_GUARD_ROUNDS):

        if not out.any():
            break

        after = select_objects(vol, iso, keep, b, combine_areas(area, out), protect=protect)[0] > 0

        rims_v = np.zeros(vol.shape, bool)
        rims_v[:n[0], :n[1], :n[2]] = out[:n[0], :n[1], :n[2]]

        dropped = before & ~after & ~rims_v

        if not dropped.any():
            break

        labels, count, sizes = label_objects(dropped)
        big = np.flatnonzero(sizes[1:] >= min_cells) + 1

        if not len(big):
            break

        pieces += len(big)
        keep_back = np.isin(labels, big)
        # the whole rim strips touching such a piece (they hold its connection to the body), not only the cells
        # next to it (those alone come back ~2 cells per round and the piece stays cut off)
        strips, _, _ = label_objects((rims_v & before) | keep_back)
        touching = np.unique(strips[keep_back])
        near = np.isin(strips, touching[touching > 0]) & rims_v

        out[:n[0], :n[1], :n[2]] &= ~near[:n[0], :n[1], :n[2]]

        print(f"[RIMS] guard: {len(big)} piece(s) of {', '.join(f'{int(sizes[i]):,}' for i in big)} cells would be "
              f"cut off; {int(near.sum()):,} rim cells next to them given back")

    return pieces


# ============================================================
# OBJECTS (CONNECTED COMPONENTS)
# ============================================================

def label_objects(binary):

    try:

        import cc3d

        labels, n = cc3d.connected_components(
            binary,
            connectivity=CONNECTIVITY,
            return_N=True
        )

        sizes = cc3d.statistics(labels)["voxel_counts"]

    except ImportError:

        from scipy.ndimage import label

        structure = np.ones((3, 3, 3)) if CONNECTIVITY == 26 else None

        labels, n = label(
            binary,
            structure=structure
        )

        sizes = np.bincount(labels.ravel())

    return labels, n, np.asarray(sizes)


def cell_index(n, n_area, b, off, first=0):
    """Remove grid cell of binned voxels first .. first + n - 1 along one axis (centre of the binned voxel)."""

    return np.minimum(((np.arange(first, first + n) * b + (b - 1) / 2.0 + off) // REMOVE_BINNING)
                      .astype(np.int64), n_area - 1)


def touched_labels(rows_of, shape, protect, b, offset, xp=np, z_first=0):
    """Labels (> 0) of the voxels inside the protected area. rows_of(rows) gives the labels of those z rows (local
    to z_first) as an array of xp; shape = (nz, ny, nx) of the labelled part. Numpy array of label numbers."""

    if protect is None:
        return np.zeros(0, np.int64)

    iz = cell_index(shape[0], protect.shape[0], b, offset[0], z_first)
    iy = cell_index(shape[1], protect.shape[1], b, offset[1])
    ix = cell_index(shape[2], protect.shape[2], b, offset[2])

    rows = np.flatnonzero(protect.any(axis=(1, 2))[iz])

    found = []

    # a few rows at a time (a row of the gather is one binned slice)
    for k in range(0, len(rows), 32):
        part = rows[k:k + 32]
        cells = xp.asarray(protect[iz[part]][:, iy][:, :, ix])
        labels = rows_of(part)[cells]
        labels = labels[labels > 0]
        if labels.size:
            found.append(xp.asnumpy(xp.unique(labels)) if hasattr(xp, "asnumpy") else np.unique(np.asarray(labels)))

    return np.unique(np.concatenate(found)).astype(np.int64) if found else np.zeros(0, np.int64)


def kept_order(order, keep, protected, sizes=None, b=1):
    """Kept object ids: the keep biggest (order = ids biggest first), then the protected ones that are not among
    them (biggest first) and have at least PROTECT_MIN_VOXELS unbinned voxels (sizes[id] = binned voxels at
    binning b). Returns (ids, number added by the protect paint)."""

    biggest = order[:keep]

    extra = np.setdiff1d(np.asarray(protected, np.int64), biggest)

    PROTECT_STATS["small"] = 0

    if extra.size and sizes is not None and PROTECT_MIN_VOXELS > 0:
        big = np.asarray(sizes)[extra].astype(np.float64) * b ** 3 >= PROTECT_MIN_VOXELS
        PROTECT_STATS["small"] = int((~big).sum())
        extra = extra[big]

    if not extra.size:
        return biggest, 0

    rank = np.empty(int(order.max()) + 1 if order.size else 1, np.int64)
    rank[order] = np.arange(len(order))
    extra = extra[np.argsort(rank[extra])]

    return np.concatenate([biggest, extra]), len(extra)


def select_objects(volume, iso, keep, b=1, area=None, offset=(0, 0, 0), protect=None):
    """Kept labels (1..keep, biggest first, then the protected ones), discarded mask (incl. the remove area) and
    object sizes. On the GPU if there is one (gpu_arrays), else on the CPU; same result.

    area: remove area on the REMOVE_BINNING grid (see interpolate_slices), volume binned by b.
    offset: unbinned voxel (z, y, x) of the volume's first voxel (cropped volume).
    protect: protected area (same grid): objects touching it are kept as well, however small.
    """

    t0 = time.time()

    if protect is not None and not protect.any():
        protect = None

    kept, discarded, obj_sizes, n, where, extra = gpu_arrays.run(
        "object selection",
        lambda B: select_objects_gpu(B, volume, iso, keep, b, area, offset, protect),
        lambda: select_objects_cpu(volume, iso, keep, b, area, offset, protect),
    )

    print(
        f"[OBJECTS] iso {iso}: {n} objects, keeping {min(keep, n)}"
        + (f" + {len(extra)} protected (green paint)" if len(extra) else "")
        + (f", {PROTECT_STATS['small']} tiny pieces in the green paint left out (< {PROTECT_MIN_VOXELS} voxels)"
           if protect is not None and PROTECT_STATS["small"] else "")
        + f" ({time.time() - t0:.1f} s, {where})"
    )

    extra = set(int(i) for i in extra)

    for i, s in enumerate(obj_sizes[:PRINT_OBJECTS]):

        print(
            f"   {'KEEP' if i < keep or i in extra else '    '} #{i + 1:<4} "
            f"{int(s):>12} voxels  "
            f"{100.0 * s / obj_sizes[0]:7.2f} % of largest"
            + ("  (protected)" if i in extra else "")
        )

    if n > PRINT_OBJECTS:
        print(f"   ... {n - PRINT_OBJECTS} smaller objects"
              + (f" ({len([i for i in extra if i >= PRINT_OBJECTS])} of them kept: protected)"
                 if any(i >= PRINT_OBJECTS for i in extra) else ""))

    return kept, discarded, obj_sizes


def kept_dtype(keep):
    """uint8 labels as long as they fit (a quarter of the memory of uint32)."""

    return np.uint8 if keep < 256 else np.uint16 if keep < 65535 else np.uint32


def select_objects_cpu(volume, iso, keep, b, area, offset, protect=None):

    binary = volume > iso

    if area is not None:
        remove_from(binary, area, b, offset)

    labels, n, sizes = label_objects(binary)

    del binary

    # label 0 is the background
    order = np.argsort(sizes[1:])[::-1] + 1

    kept_ids, n_extra = kept_order(order, keep, touched_labels(lambda r: labels[r], labels.shape, protect, b, offset),
                                   sizes, b)

    dtype = kept_dtype(len(kept_ids))

    # a few kept objects: one comparison each (0.4 s per 2.3 G voxels) instead of a lookup table (3.3 s)
    if len(kept_ids) <= 8:
        kept = np.zeros(labels.shape, dtype)
        for i, k in enumerate(kept_ids):
            kept[labels == k] = i + 1
    else:
        lut = np.zeros(n + 1, dtype=dtype)
        lut[kept_ids] = np.arange(1, len(kept_ids) + 1)
        kept = lut[labels]

    del labels

    # everything above iso that is not kept (incl. the removed parts) is left out of the mesh
    discarded = (volume > iso) & (kept == 0)

    return kept, discarded, sizes[order], n, "CPU", positions_of(order, kept_ids[len(kept_ids) - n_extra:])


def positions_of(order, ids):
    """Positions of ids in order (indices into the sorted sizes)."""

    if not len(ids):
        return []

    rank = np.empty(int(order.max()) + 1, np.int64)
    rank[order] = np.arange(len(order))

    return [int(rank[i]) for i in ids]


def select_objects_gpu(B, volume, iso, keep, b, area, offset, protect=None):
    """select_objects_cpu with B.xp / B.ndi (CuPy on the GPU): threshold, remove area, connected components
    (CONNECTIVITY), sizes, the keep biggest, discarded; results back as numpy arrays. Volumes too big for the GPU
    are labelled in slabs of slices (joined across the slab boundaries on the CPU), see GPU_BYTES_PER_VOXEL."""

    xp = B.xp

    # memory held by earlier steps (binning, meshes for the screen) first
    B.free()

    free = B.free_memory()
    slab = volume.shape[0] if free is None else max(
        8, int(GPU_MEMORY_SHARE * free / (GPU_BYTES_PER_VOXEL * volume.shape[1] * volume.shape[2])))

    if GPU_SLAB_SLICES:
        slab = min(slab, GPU_SLAB_SLICES)

    # out of GPU memory (other processes on the same GPU, a second mesh GUI, Blender): half the slab and again,
    # the CPU only below GPU_MIN_SLAB slices (the CPU fallback is very slow)
    while True:
        try:
            if slab >= volume.shape[0]:
                return select_whole_gpu(B, volume, iso, keep, b, area, offset, protect)
            return select_slabs_gpu(B, volume, iso, keep, b, area, offset, slab, protect)
        except B.oom as e:
            B.free()
            smaller = min(slab, volume.shape[0]) // 2
            if smaller < GPU_MIN_SLAB:
                raise
            print(f"[GPU] object selection: out of GPU memory with slabs of {min(slab, volume.shape[0])} slices "
                  f"({type(e).__name__}), again with {smaller}", flush=True)
            slab = smaller


def above_iso_gpu(B, volume, iso, b, area, offset, z0, z1):
    """Binary (above iso, remove area cleared) of slices z0..z1 of the volume, on the GPU."""

    xp = B.xp

    binary = xp.asarray(volume[z0:z1]) > iso

    if area is not None:

        # remove grid cell of every binned voxel (as remove_from), only the slices with a painted area
        iz = cell_index(z1 - z0, area.shape[0], b, offset[0], z0)
        iy = cell_index(binary.shape[1], area.shape[1], b, offset[1])
        ix = cell_index(binary.shape[2], area.shape[2], b, offset[2])

        rows = np.flatnonzero(area.any(axis=(1, 2))[iz])

        if rows.size:
            cells = np.unique(iz[rows])
            a = xp.asarray(area[cells])
            local = np.searchsorted(cells, iz[rows])
            cut = a[xp.asarray(local)][:, xp.asarray(iy)][:, :, xp.asarray(ix)]
            binary[xp.asarray(rows)] &= ~cut
            del a, cut

    return binary


def select_whole_gpu(B, volume, iso, keep, b, area, offset, protect=None):
    """The whole volume on the GPU at once."""

    xp = B.xp

    binary = above_iso_gpu(B, volume, iso, b, area, offset, 0, volume.shape[0])

    structure = xp.ones((3, 3, 3), dtype=bool) if CONNECTIVITY == 26 else None

    labels, n = B.ndi.label(binary, structure=structure)
    n = int(n)

    del binary

    sizes = B.host(xp.bincount(labels.ravel(), minlength=n + 1))

    # label 0 is the background
    order = np.argsort(sizes[1:])[::-1] + 1

    kept_ids, n_extra = kept_order(order, keep, touched_labels(
        lambda r: labels[xp.asarray(r)], labels.shape, protect, b, offset, xp=xp), sizes, b)

    dtype = kept_dtype(len(kept_ids))

    lut = xp.zeros(n + 1, dtype=dtype)
    lut[xp.asarray(kept_ids)] = xp.arange(1, len(kept_ids) + 1, dtype=dtype)

    kept = lut[labels]

    del labels, lut

    discarded = (xp.asarray(volume) > iso) & (kept == 0)

    kept_h, discarded_h = B.host(kept), B.host(discarded)

    del kept, discarded
    B.free()

    return kept_h, discarded_h, sizes[order], n, B.name, positions_of(order, kept_ids[len(kept_ids) - n_extra:])


def select_slabs_gpu(B, volume, iso, keep, b, area, offset, slab, protect=None):
    """Labels slab by slab on the GPU (global label numbers, host copy), joins labels that touch across the slab
    boundaries (union on the CPU: only the boundary planes are compared), then keep / discarded slab by slab."""

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    xp = B.xp
    t0 = time.time()

    nz = volume.shape[0]
    structure = xp.ones((3, 3, 3), dtype=bool) if CONNECTIVITY == 26 else None

    labels_h = np.zeros(volume.shape, np.int32)
    sizes = [np.zeros(1, np.int64)]
    base = 0

    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        binary = above_iso_gpu(B, volume, iso, b, area, offset, z0, z1)
        labels, n = B.ndi.label(binary, structure=structure)
        n = int(n)
        del binary
        sizes.append(B.host(xp.bincount(labels.ravel(), minlength=n + 1))[1:])
        # global numbers in place (a where / astype would make three more slab-sized arrays: out of memory)
        if labels.dtype != xp.int32:
            labels = labels.astype(xp.int32)
        labels[labels > 0] += base
        labels_h[z0:z1] = B.host(labels)
        del labels
        B.free()
        base += n

    sizes = np.concatenate(sizes)

    # labels that touch across a slab boundary belong together (26-connected: also the diagonal neighbours)
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)] if CONNECTIVITY == 26 else [(0, 0)]
    pairs = []

    for z1 in range(slab, nz, slab):
        upper, lower = labels_h[z1 - 1], labels_h[z1]
        ny, nx = upper.shape
        for dy, dx in shifts:
            a = upper[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)]
            c = lower[max(0, dy):ny - max(0, -dy), max(0, dx):nx - max(0, -dx)]
            both = (a > 0) & (c > 0)
            if both.any():
                pairs.append(np.unique(np.stack([a[both], c[both]], axis=1), axis=0))

    if pairs:
        pairs = np.unique(np.concatenate(pairs), axis=0)
        graph = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(base + 1, base + 1))
        _, component = connected_components(graph, directed=False)
    else:
        component = np.arange(base + 1)

    # objects = components (0 stays the background's own component)
    component = component.astype(np.int64)
    object_sizes = np.bincount(component, weights=sizes, minlength=component.max() + 1).astype(np.int64)
    object_sizes[component[0]] = 0

    objects = np.flatnonzero(object_sizes > 0)
    n = len(objects)

    order = objects[np.argsort(object_sizes[objects])[::-1]]

    kept_objects, n_extra = kept_order(order, keep, touched_labels(
        lambda r: component[labels_h[r]], labels_h.shape, protect, b, offset), object_sizes, b)

    dtype = kept_dtype(len(kept_objects))

    rank = np.zeros(len(object_sizes), dtype)
    rank[kept_objects] = np.arange(1, len(kept_objects) + 1)

    lut = xp.asarray(rank[component])

    kept_h = np.empty(volume.shape, dtype)
    discarded_h = np.empty(volume.shape, bool)

    for z0 in range(0, nz, slab):
        z1 = min(nz, z0 + slab)
        kept = lut[xp.asarray(labels_h[z0:z1])]
        kept_h[z0:z1] = B.host(kept)
        discarded_h[z0:z1] = B.host((xp.asarray(volume[z0:z1]) > iso) & (kept == 0))
        del kept

    del labels_h
    B.free()

    print(f"[GPU] labelled in slabs of {slab} slices ({-(-nz // slab)} slabs, {len(pairs) if len(pairs) else 0} "
          f"joins across them, {time.time() - t0:.1f} s)")

    return (kept_h, discarded_h, object_sizes[order], n, f"{B.name}, slabs",
            positions_of(order, kept_objects[len(kept_objects) - n_extra:]))

# ============================================================
# MESH
# ============================================================

def small_cavities(vol, iso, b, min_voxels):
    """Closed regions below iso (not connected to the volume edge) smaller than min_voxels unbinned voxels."""

    t0 = time.time()

    below = vol <= iso

    # 6-connected background is the counterpart of the 26-connected objects
    try:
        import cc3d
        labels, n = cc3d.connected_components(below, connectivity=6, return_N=True)
    except ImportError:
        from scipy.ndimage import label
        labels, n = label(below)

    del below

    sizes = np.bincount(labels.ravel(), minlength=n + 1)

    small = sizes * b**3 < min_voxels
    small[0] = False

    # regions touching the edge are outside, not cavities
    for axis in range(3):
        for index in (0, -1):
            small[np.unique(np.take(labels, index, axis=axis))] = False

    filled = small[labels]

    del labels

    print(
        f"[CAVITIES] {int(small.sum())} cavities < {min_voxels} voxels filled "
        f"({int(filled.sum()) * b**3} voxels), {int(n - small.sum())} other regions below iso kept "
        f"({time.time() - t0:.1f} s)"
    )

    return filled


def open_solid(vol, iso, b, voxels, protected=None):
    """Opening of the part above iso (radius voxels / b binned voxels), then the biggest piece:
    returns the voxels above iso that do not survive (thin parts sticking out). protected: bool mask on vol's grid
    (green paint, also for the amber): never removed, and every piece touching it is
    kept as well as the biggest."""

    from scipy.ndimage import binary_opening

    t0 = time.time()

    r = max(1, int(round(voxels / b)))

    zz, yy, xx = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1]
    ball = zz**2 + yy**2 + xx**2 <= r * r

    solid = vol > iso

    opened = binary_opening(solid, structure=ball)

    # cut-off spikes can leave small separate pieces: keep the biggest
    labels, n, sizes = label_objects(opened)

    if n:
        keep = np.zeros(n + 1, bool)
        keep[np.argmax(sizes[1:]) + 1] = True
        if protected is not None:
            keep[np.unique(labels[protected])] = True
            keep[0] = False
        opened = keep[labels]

    del labels

    removed = solid & ~opened

    if protected is not None:
        removed &= ~protected

    print(
        f"[OPENING] radius {r} binned voxels ({r * b} voxels): {int(removed.sum()) * b**3} voxels of thin "
        f"parts removed ({time.time() - t0:.1f} s)"
    )

    return removed


def protected_on(shape, protect, b, offset=(0, 0, 0)):
    """The protected area (remove grid) on a binned volume's grid (bool, shape), None without one."""

    if protect is None or not protect.any():
        return None

    off = offset or (0, 0, 0)
    iz, iy, ix = (cell_index(n, protect.shape[i], b, off[i]) for i, n in enumerate(shape))

    return protect[np.ix_(iz, iy, ix)]


def make_mesh(volume, discarded, iso, b, min_cavity=None, opening=None, offset=None, protect=None):
    """Surface at iso of the kept objects (make_mesh_here). offset: unbinned voxel (z, y, x) of a cropped volume's
    first voxel, added to the vertices. protect: protected area (remove grid), kept by the opening."""

    verts, faces = make_mesh_here(volume, discarded, iso, b, min_cavity, opening,
                                  protected_on(volume.shape, protect, b, offset) if opening else None)

    if offset is not None and any(offset):
        verts = verts + np.array(offset[::-1], dtype=verts.dtype)

    return verts, faces


def make_mesh_here(volume, discarded, iso, b, min_cavity=None, opening=None, protected=None):
    """Surface at iso of the kept objects. Vertices x, y, z in unbinned voxels (VOXEL_SIZE only in write_ply).
    min_cavity: fill closed cavities smaller than this many unbinned voxels first (MIN_CAVITY_VOXELS).
    opening: remove parts thinner than about 2 x this many unbinned voxels (OPENING_VOXELS)."""

    t0 = time.time()

    vol = np.where(
        discarded,
        0,
        volume
    )

    if opening:
        vol[open_solid(vol, iso, b, opening, protected)] = 0

    if min_cavity:
        vol[small_cavities(vol, iso, b, min_cavity)] = 255

    # zero border, so objects touching the volume edge get closed surfaces
    vol = np.pad(vol, 1)

    # centre of binned voxel i = i*b + (b-1)/2 in unbinned voxels, minus the pad
    origin = -b + (b - 1) / 2.0

    # binned grey values are multiples of 1/b^3: half a step above iso never hits a
    # voxel exactly (exact hits give zero-area triangles and holes) and matches "> iso"
    level = iso + 0.5 / b**3

    try:

        import vtk
        from vtk.util import numpy_support

        data = np.ascontiguousarray(vol)

        img = vtk.vtkImageData()
        img.SetDimensions(data.shape[2], data.shape[1], data.shape[0])
        img.SetSpacing(b, b, b)
        img.SetOrigin(origin, origin, origin)

        scalars = numpy_support.numpy_to_vtk(
            data.ravel(),
            deep=False
        )

        img.GetPointData().SetScalars(scalars)

        fe = vtk.vtkFlyingEdges3D()
        fe.SetInputData(img)
        fe.SetValue(0, level)
        fe.ComputeNormalsOff()
        fe.ComputeGradientsOff()
        fe.ComputeScalarsOff()
        fe.Update()

        poly = fe.GetOutput()

        if poly.GetNumberOfPoints() == 0:
            verts = np.zeros((0, 3), np.float32)
            faces = np.zeros((0, 3), np.int32)
        else:
            verts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32)
            faces = numpy_support.vtk_to_numpy(
                poly.GetPolys().GetConnectivityArray()
            ).reshape(-1, 3).astype(np.int32)

        backend = "vtk flying edges"

    except ImportError:

        from skimage.measure import marching_cubes

        verts_zyx, faces, _, _ = marching_cubes(
            vol.astype(np.float32),
            level=level
        )

        verts = (verts_zyx[:, ::-1] * b + origin).astype(np.float32)
        faces = faces.astype(np.int32)

        backend = "skimage marching cubes"

    # normals outwards: the signed volume of a closed mesh is positive
    if len(faces):

        v0, v1, v2 = (verts[faces[:, k]].astype(np.float64) for k in range(3))

        if np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() < 0:
            faces = faces[:, [0, 2, 1]]

    print(
        f"[MESH] {len(verts)} vertices, {len(faces)} triangles "
        f"({backend}, {time.time() - t0:.1f} s)"
    )

    if len(faces) > MAX_TRIANGLES:
        verts, faces = reduce_mesh(verts, faces, b)

    return verts, faces


def reduce_mesh(verts, faces, b):
    """Vertex clustering down to about REDUCE_TO triangles (meshes bigger than MAX_TRIANGLES crash smoothing and
    decimation). GPU, CPU if it does not fit."""

    import scipy.ndimage

    t0 = time.time()
    n = len(faces)

    def cpu():
        B = gpu_arrays.Backend(np, scipy.ndimage, "CPU", None, (MemoryError,))
        return cluster_vertices(B, verts, faces, b, REDUCE_TO)

    verts_r, faces_r, where = gpu_arrays.run("mesh reduction", lambda B: cluster_vertices(B, verts, faces, b, REDUCE_TO),
                                             cpu)

    print(f"[MESH] {n:,} triangles, more than MAX_TRIANGLES {MAX_TRIANGLES:,}: vertices merged on a "
          f"{CLUSTER_CELL[0]:.2f} voxel grid -> {len(faces_r):,} triangles ({time.time() - t0:.1f} s, {where})")

    return verts_r, faces_r


def mesh_surfaces(n_verts, faces):
    """Connected surface of every face (0..k-1) and k."""

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = coo_matrix(
        (np.ones(faces.size, np.int8), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
        shape=(n_verts, n_verts)
    )

    k, vertex_label = connected_components(edges, directed=False)

    return vertex_label[faces[:, 0]], k


def decimate(verts, faces, target):
    """Quadric decimation to about target triangles (shape kept, flat parts get big triangles).
    Every closed surface separately, small ones (bubbles) kept (MIN_SURFACE_TRIANGLES).
    target None or a smaller mesh: unchanged. Needs pyfqmr (in ambcat-pylibs)."""

    n = len(faces)

    if target is None or n <= target:
        return verts, faces

    try:
        import pyfqmr
    except ImportError:
        raise ImportError(
            "decimation needs pyfqmr: python -m pip install --no-deps --target "
            "/asap3/petra3/gpfs/common/p05/micro_phase/ambcat-pylibs pyfqmr"
        )

    t0 = time.time()

    surface, k = mesh_surfaces(len(verts), faces)

    sizes = np.bincount(surface, minlength=k)

    ratio = target / n

    order = np.argsort(surface, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(sizes)])

    out_verts = []
    out_faces = []
    offset = 0

    kept = []

    for i in range(k):

        goal = max(int(sizes[i] * ratio), min(int(sizes[i]), MIN_SURFACE_TRIANGLES))

        if goal >= sizes[i]:
            kept.append(order[bounds[i]:bounds[i + 1]])
            continue

        f = faces[order[bounds[i]:bounds[i + 1]]]

        used, f = np.unique(f, return_inverse=True)
        f = f.reshape(-1, 3).astype(np.int32)

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(verts[used], f)
        simplifier.simplify_mesh(target_count=goal, aggressiveness=7, preserve_border=True, verbose=False)

        v, f, _ = simplifier.getMesh()

        out_verts.append(v.astype(np.float32))
        out_faces.append(f.astype(np.int32) + offset)
        offset += len(v)

    # small surfaces as they are
    n_small = 0

    if kept:

        f = faces[np.concatenate(kept)]
        n_small = len(f)

        used, f = np.unique(f, return_inverse=True)

        out_verts.append(verts[used].astype(np.float32))
        out_faces.append(f.reshape(-1, 3).astype(np.int32) + offset)

    verts = np.concatenate(out_verts)
    faces = np.concatenate(out_faces)

    # keep the normals outwards (closed mesh: positive signed volume)
    v0, v1, v2 = (verts[faces[:, j]].astype(np.float64) for j in range(3))

    if np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() < 0:
        faces = faces[:, [0, 2, 1]]

    print(
        f"[DECIMATE] {n} -> {len(faces)} triangles, {len(verts)} vertices, {k} surfaces "
        f"({len(kept)} small ones kept as they are: {n_small} triangles) ({time.time() - t0:.1f} s)"
    )

    return verts, faces


def to_polydata(verts, faces):

    import vtk
    from vtk.util import numpy_support

    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(verts, np.float32), deep=True))

    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_support.numpy_to_vtk(np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64), deep=True),
        numpy_support.numpy_to_vtk(faces.astype(np.int64).ravel(), deep=True),
    )

    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)

    return poly


def smooth_mesh(verts, faces, iterations):
    """Windowed sinc smoothing (keeps the volume, no shrinking like plain Laplace). 0 = unchanged."""

    if not iterations or not len(faces):
        return verts, faces

    import vtk
    from vtk.util import numpy_support

    t0 = time.time()

    smoother = vtk.vtkWindowedSincPolyDataFilter()
    smoother.SetInputData(to_polydata(verts, faces))
    smoother.SetNumberOfIterations(int(iterations))
    smoother.SetPassBand(SMOOTH_PASS_BAND)
    smoother.NormalizeCoordinatesOn()
    smoother.FeatureEdgeSmoothingOff()
    smoother.BoundarySmoothingOff()
    smoother.NonManifoldSmoothingOn()
    smoother.Update()

    # same points and triangles, only moved
    verts = numpy_support.vtk_to_numpy(smoother.GetOutput().GetPoints().GetData()).astype(np.float32)

    print(f"[SMOOTH] {iterations} iterations, pass band {SMOOTH_PASS_BAND} ({time.time() - t0:.1f} s)")

    return verts, faces


def drop_loose_pieces(verts, faces, share, cavity_triangles=None, protect=None):
    """Removes separate outward-facing surfaces smaller than share x the biggest one (triangles)
    and inward-facing ones (cavities) with fewer than cavity_triangles triangles. protect: protected area (remove
    grid): a surface with a vertex in it is never dropped."""

    if (share is None and cavity_triangles is None) or not len(faces):
        return verts, faces

    t0 = time.time()

    surface, k = mesh_surfaces(len(verts), faces)

    v = verts.astype(np.float64)

    # signed volume per surface: > 0 = a solid piece (outward), < 0 = a cavity (inward)
    volume = np.bincount(
        surface,
        weights=np.einsum("ij,ij->i", v[faces[:, 0]], np.cross(v[faces[:, 1]], v[faces[:, 2]])),
        minlength=k
    )

    triangles = np.bincount(surface, minlength=k)

    drop = np.zeros(k, bool)

    if share is not None:
        drop |= (volume > 0) & (triangles < share * triangles[volume > 0].max())

    tiny = np.zeros(k, bool)

    if cavity_triangles is not None:
        tiny = (volume < 0) & (triangles < cavity_triangles)
        drop |= tiny

    if protect is not None and protect.any() and drop.any():
        # vertices are x, y, z in unbinned voxels
        cell = np.clip((verts[:, ::-1] // REMOVE_BINNING).astype(np.int64), 0, np.array(protect.shape) - 1)
        on = protect[tuple(cell.T)]
        held = np.zeros(k, bool)
        held[surface[on[faces].any(axis=1)]] = True
        if (drop & held).any():
            print(f"[LOOSE] {int((drop & held).sum())} pieces kept: protected (green paint)")
        drop &= ~held

    if not drop.any():
        return verts, faces

    faces = faces[~drop[surface]]

    used, faces = np.unique(faces, return_inverse=True)

    print(
        f"[LOOSE] dropped {int((drop & ~tiny).sum())} loose pieces and {int(tiny.sum())} tiny cavities "
        f"({int(triangles[drop].sum())} triangles), {int(((volume < 0) & ~tiny).sum())} cavities kept "
        f"({time.time() - t0:.1f} s)"
    )

    return verts[used], faces.reshape(-1, 3).astype(np.int32)


def prepare_for_ply(verts, faces, save_as, smoothing, protect=None):
    """Mesh as it goes into the PLY: smoothing, loose pieces (amber; protected ones stay), then decimation
    (PLY_TRIANGLES)."""

    verts, faces = smooth_mesh(verts, faces, smoothing)

    verts, faces = drop_loose_pieces(verts, faces, DROP_LOOSE_PIECES.get(save_as), DROP_TINY_CAVITIES.get(save_as),
                                     protect)

    target = PLY_TRIANGLES.get(save_as)

    # a fraction of the full mesh
    if target is not None and target < 1:
        target = int(target * len(faces))

    return decimate(verts, faces, target)


def vertex_normals(verts, faces):
    """Area-weighted vertex normals (outwards like the faces), for smooth shading in Blender."""

    v = verts.astype(np.float64)

    # cross product = face normal * 2 * area
    a = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])

    normals = np.zeros((len(verts), 3), np.float64)

    for k in range(3):
        for c in range(3):
            normals[:, c] += np.bincount(faces[:, k], weights=a[:, c], minlength=len(verts))

    del a

    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-30

    return normals.astype(np.float32)


def simplify_for_display(verts, faces, b, target=None):
    """Vertex clustering down to about target (default DISPLAY_TRIANGLES; fast, coarse, only for looking at it)."""

    target = target or DISPLAY_TRIANGLES

    n = len(faces)

    if n <= target:
        return verts, faces

    t0 = time.time()

    out = gpu_arrays.run("display simplification", lambda B: cluster_vertices(B, verts, faces, b, target),
                         lambda: None)

    if out is not None:
        verts_s, faces_s, where = out
        print(f"[DISPLAY] {n} triangles too many for the screen, showing a simplified copy with "
              f"{len(faces_s)} triangles ({time.time() - t0:.1f} s, {where}; the PLY keeps the full mesh)")
        return verts_s, faces_s

    import vtk
    from vtk.util import numpy_support

    poly = to_polydata(verts, faces)

    extent = verts.max(axis=0) - verts.min(axis=0)

    def cluster(cell):

        qc = vtk.vtkQuadricClustering()
        qc.SetInputData(poly)
        qc.SetNumberOfDivisions(*[max(2, int(e / cell) + 1) for e in extent])
        qc.Update()

        return qc.GetOutput()

    # triangles scale roughly with 1 / cell size^2; first guess, then one correction
    cell = b * np.sqrt(n / target)

    out = cluster(cell)

    # second pass only if the first is far off (each pass ~15 s at 84 M triangles)
    ratio = out.GetNumberOfPolys() / target

    if not 0.4 < ratio < 1.6:
        cell *= np.sqrt(ratio)
        out = cluster(cell)

    verts_s = numpy_support.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float32)
    faces_s = numpy_support.vtk_to_numpy(
        out.GetPolys().GetConnectivityArray()
    ).reshape(-1, 3).astype(np.int32)

    print(
        f"[DISPLAY] {n} triangles too many for the screen, showing a simplified copy with "
        f"{len(faces_s)} triangles ({time.time() - t0:.1f} s; the PLY keeps the full mesh)"
    )

    return verts_s, faces_s


# cell size of the last clustering (voxels), for the message
CLUSTER_CELL = [0.0]


def cluster_vertices(B, verts, faces, b, target=None):
    """Vertex clustering on the GPU (B.xp): all vertices in a grid cell become their mean, collapsed triangles go;
    cell size chosen for about target triangles (default DISPLAY_TRIANGLES; one correction if far off). For the
    screen (VTK's quadric clustering took 8.5 s for 44 M triangles on the CPU) and for meshes over
    MAX_TRIANGLES (reduce_mesh). Returns (verts, faces, where)."""

    target = target or DISPLAY_TRIANGLES

    xp = B.xp

    v = xp.asarray(verts, dtype=xp.float32)
    f = xp.asarray(faces, dtype=xp.int64)

    lo = v.min(axis=0)
    extent = B.host(v.max(axis=0) - lo)

    def cluster(cell):

        dims = [int(e / cell) + 1 for e in extent]
        q = ((v - lo) / cell).astype(xp.int64)
        key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
        del q

        cells, inverse = xp.unique(key, return_inverse=True)
        inverse = inverse.ravel()
        del key

        count = xp.bincount(inverse, minlength=len(cells)).astype(xp.float32)
        new_v = xp.stack([xp.bincount(inverse, weights=v[:, i], minlength=len(cells)) for i in range(3)], axis=1)
        new_v = (new_v / count[:, None]).astype(xp.float32)

        g = inverse[f]
        keep = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])

        return new_v, g[keep]

    # triangles scale roughly with 1 / cell size^2; first guess, then one correction
    cell = b * float(np.sqrt(len(faces) / target))

    new_v, new_f = cluster(cell)

    ratio = len(new_f) / target

    if not 0.4 < ratio < 1.6:
        cell *= float(np.sqrt(ratio))
        new_v, new_f = cluster(cell)

    CLUSTER_CELL[0] = cell / b

    out = B.host(new_v), B.host(new_f).astype(np.int32)

    del v, f, new_v, new_f
    B.free()

    return out[0], out[1], B.name


def write_ply(path, verts, faces, version=None):
    """Binary PLY: vertices * VOXEL_SIZE (Houdini scale), vertex normals (outwards), triangles
    (wound inwards like Houdini if PLY_INWARD_WINDING). version: written into the header."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"comment AMBCAT {SCAN_NAME}\n"
        + (f"comment AMBCAT version {version}\n" if version is not None else "") +
        f"element vertex {len(verts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )

    face_data = np.empty(
        len(faces),
        dtype=[("n", "u1"), ("idx", "<i4", (3,))]
    )

    face_data["n"] = 3
    face_data["idx"] = faces[:, [0, 2, 1]] if PLY_INWARD_WINDING else faces

    tmp = path.with_name(path.name + ".part")

    with open(tmp, "wb") as fh:
        fh.write(header.encode("ascii"))
        vertex_data = np.empty((len(verts), 6), dtype="<f4")
        vertex_data[:, :3] = verts * VOXEL_SIZE
        # normals from the outward-wound faces: they point outwards in any case
        vertex_data[:, 3:] = vertex_normals(verts, faces)
        fh.write(vertex_data.tobytes())
        del vertex_data
        fh.write(face_data.tobytes())

    tmp.replace(path)

    print(f"[PLY] {path} ({path.stat().st_size / 1e6:.1f} MB)")

def read_ply(path):
    """(verts, faces, comments) of a binary PLY (ours, Houdini's, older ones without normals).
    Vertices as stored (x, y, z), faces as triangles (quads etc. split)."""

    with open(path, "rb") as fh:

        header = b""

        while not header.endswith(b"end_header\n"):
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: no PLY header")
            header += line

        data = fh.read()

    text = header.decode("ascii", errors="replace")
    endian = ">" if "binary_big_endian" in text else "<"

    n_verts = n_faces = 0
    props = []
    comments = []
    element = None

    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "comment":
            comments.append(line[8:])
        elif p[:2] == ["element", "vertex"]:
            n_verts, element = int(p[2]), "vertex"
        elif p[:2] == ["element", "face"]:
            n_faces, element = int(p[2]), "face"
        elif p[0] == "property" and element == "vertex":
            props.append(p[1])

    sizes = {"float": 4, "float32": 4, "double": 8, "float64": 8, "uchar": 1, "uint8": 1, "int": 4, "int32": 4}
    kinds = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
             "int": "i4", "int32": "i4"}

    vertex_dtype = np.dtype([(f"p{i}", endian + kinds[t]) for i, t in enumerate(props)])
    vertex_bytes = n_verts * vertex_dtype.itemsize

    v = np.frombuffer(data[:vertex_bytes], dtype=vertex_dtype, count=n_verts)
    verts = np.stack([v["p0"], v["p1"], v["p2"]], axis=1).astype(np.float32)

    fb = np.frombuffer(data[vertex_bytes:], dtype=np.uint8)

    # all faces with the same corner count (ours: triangles) -> one reshape
    first = int(fb[0]) if len(fb) else 3
    stride = 1 + 4 * first

    if len(fb) == n_faces * stride and np.all(fb[::stride] == first):
        idx = fb.reshape(n_faces, stride)[:, 1:].copy().view(endian + "i4").reshape(n_faces, first)
        polys = {first: idx}
    else:
        # mixed (Houdini: quads and triangles): walk the counts
        counts = np.empty(n_faces, np.int64)
        offsets = np.empty(n_faces, np.int64)
        pos = 0
        for i in range(n_faces):
            n = int(fb[pos])
            counts[i] = n
            offsets[i] = pos
            pos += 1 + 4 * n
        polys = {}
        for n in np.unique(counts):
            n = int(n)
            sel = offsets[counts == n] + 1
            cols = [fb[(sel + 4 * j)[:, None] + np.arange(4)].copy().view(endian + "i4")[:, 0] for j in range(n)]
            polys[n] = np.stack(cols, axis=1)

    tris = [p[:, [0, k, k + 1]] for n, p in polys.items() if n >= 3 for k in range(1, n - 1)]
    faces = np.concatenate(tris).astype(np.int32) if tris else np.zeros((0, 3), np.int32)

    return verts, faces, comments


# ============================================================
# RENDER (CPU, full resolution)
# ============================================================

def render_view(verts_zyx, faces, center, view_direction, up_direction, zoom, size):
    """Still image of a mesh as napari shows it (orthographic camera), drawn on the CPU.

    verts_zyx: vertices in napari world coordinates (z, y, x). center, view_direction,
    up_direction, zoom: from viewer.camera. size: (height, width) in pixels.
    Every triangle is splatted as sample points (more for triangles bigger than a pixel)
    into a depth buffer; shading = headlight.
    """

    return gpu_arrays.run(
        "image",
        lambda B: render_core(B.xp, B.scatter_min, B.host, B.name, verts_zyx, faces, center, view_direction,
                              up_direction, zoom, size),
        lambda: render_core(np, np.minimum.at, np.asarray, "CPU", verts_zyx, faces, center, view_direction,
                            up_direction, zoom, size),
    )


def render_core(xp, scatter_min, host, where, verts_zyx, faces, center, view_direction, up_direction, zoom, size):
    """render_view with xp = cupy (GPU) or numpy (CPU)."""

    verts_zyx = xp.asarray(verts_zyx)
    faces = xp.asarray(faces)

    t0 = time.time()

    h, w = size

    # copies: the caller's arrays must stay as they are (the contact sheets share one "up" array between views:
    # changing it in place would tilt every later view a bit)
    view = xp.array(view_direction, xp.float64)
    view /= xp.linalg.norm(view)

    up = xp.array(up_direction, xp.float64)
    up -= up.dot(view) * view
    up /= xp.linalg.norm(up)

    # screen x as napari draws it (checked against napari screenshots)
    right = xp.cross(view, up)

    rel = verts_zyx - xp.asarray(center, xp.float32)

    px = (rel @ right.astype(xp.float32)) * zoom + w / 2.0
    py = -(rel @ up.astype(xp.float32)) * zoom + h / 2.0
    depth = rel @ view.astype(xp.float32)

    zbuf = xp.full(h * w, xp.inf, xp.float32)
    shade = xp.zeros(h * w, xp.float32)

    def splat(sx, sy, sd, ss):

        ix = xp.floor(sx).astype(xp.int64)
        iy = xp.floor(sy).astype(xp.int64)

        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)

        pix = iy[ok] * w + ix[ok]
        sd = sd[ok]
        ss = ss[ok]

        # nearest sample per pixel: depth buffer first, then the shade of the samples that won
        scatter_min(zbuf, pix, sd)

        won = sd == zbuf[pix]

        shade[pix[won]] = ss[won]

    for start in range(0, len(faces), RENDER_CHUNK):

        f = faces[start:start + RENDER_CHUNK]

        x, y, d = px[f], py[f], depth[f]

        # triangles completely outside the image
        inside = (
            (x.max(1) >= 0) & (x.min(1) < w)
            & (y.max(1) >= 0) & (y.min(1) < h)
        )

        f, x, y, d = f[inside], x[inside], y[inside], d[inside]

        v = verts_zyx[f]

        normal = xp.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        normal /= xp.linalg.norm(normal, axis=1, keepdims=True) + 1e-12

        s = xp.abs(normal @ view.astype(xp.float32))

        # samples per edge: 1 = centroid only (triangle smaller than a pixel)
        k = xp.clip(
            xp.ceil(xp.maximum(xp.ptp(x, axis=1), xp.ptp(y, axis=1))),
            1,
            32
        ).astype(xp.int64)

        for kk in [int(x) for x in host(xp.unique(k))]:

            sel = k == kk

            if kk == 1:
                bary = xp.full((1, 3), 1 / 3.0, xp.float32)
            else:
                ij = [(i, j) for i in range(kk + 1) for j in range(kk + 1 - i)]
                bary = xp.array([(i / kk, j / kk, 1 - (i + j) / kk) for i, j in ij], xp.float32)

            splat(
                (x[sel] @ bary.T).ravel(),
                (y[sel] @ bary.T).ravel(),
                (d[sel] @ bary.T).ravel(),
                xp.repeat(s[sel], len(bary)),
            )

    hit = xp.isfinite(zbuf).reshape(h, w)
    shade = shade.reshape(h, w)

    # single-pixel holes between samples: mean of the hit neighbours
    pad_hit = xp.pad(hit, 1)
    pad_shade = xp.pad(shade, 1)

    n_hit = sum(pad_hit[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx] for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)))
    s_sum = sum(pad_shade[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx] for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)))

    hole = ~hit & (n_hit >= 3)

    shade[hole] = s_sum[hole] / n_hit[hole]
    hit |= hole

    # orange like "bop orange", a bit of ambient light
    colour = xp.array([1.0, 0.62, 0.1], xp.float32)

    rgb = (0.25 + 0.75 * shade)[..., None] * colour * 255

    rgb[~hit] = 0

    print(f"[RENDER] {len(faces)} triangles, {w} x {h} pixels ({time.time() - t0:.1f} s, {where})")

    return host(rgb.astype(xp.uint8))

# ============================================================
# SETTINGS
# ============================================================

def saved_mesh_settings(volume_name):

    return load_settings(SETTINGS_FILE).get("meshes", {}).get(volume_name, {})


# the mesh GUI opens with its first preview at this binning or coarser (bin 1 previews take minutes)
START_MAX_DETAIL_BINNING = 4


def last_gui_settings(volume_name):
    """binning / iso / keep / smoothing of the last preview made in the mesh GUI for this scan and volume ({} = none)."""

    return load_settings(SETTINGS_FILE).get("gui_last", {}).get(volume_name, {})


def save_last_gui_settings(volume_name, entry):

    update_settings(SETTINGS_FILE, SCAN_NAME, BASE_PATH, "gui_last", volume_name,
                    {**entry, "at": datetime.datetime.now().isoformat(timespec="seconds")})


def save_mesh_settings(volume_name, entry):

    update_settings(
        SETTINGS_FILE,
        SCAN_NAME,
        BASE_PATH,
        "meshes",
        volume_name,
        entry
    )

    print(f"[SETTINGS] {volume_name} mesh settings saved to {SETTINGS_FILE}")

# ============================================================
# VERSIONS OF THE WRITTEN PLYS
# ============================================================

def versions_file():

    return MESH_DIR / VERSIONS_NAME


def read_versions():
    """All version entries of the scan (oldest first)."""

    if not versions_file().exists():
        return []

    return json.loads(versions_file().read_text())


def write_versions(entries):

    versions_file().parent.mkdir(parents=True, exist_ok=True)

    tmp = versions_file().with_name(VERSIONS_NAME + ".part")
    tmp.write_text(json.dumps(entries, indent=2))
    tmp.replace(versions_file())


def file_fingerprint(path):

    if path is None or not Path(path).exists():
        return None

    h = hashlib.blake2b(digest_size=12)

    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)

    return h.hexdigest()


def next_version(path, save_as):
    """Archives the current PLY (if there is one) and returns the number of the new version.
    A PLY from before the versioning is recorded as version 0."""

    entries = read_versions()

    mine = [e for e in entries if e["save_as"] == save_as]

    if path.exists():

        if not mine:
            entries.append(dict(
                version=0,
                save_as=save_as,
                file=str(path),
                written_at=datetime.datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                size_bytes=path.stat().st_size,
                note="written before the versioning started (settings unknown, see export_settings.json history)",
            ))
            mine = [entries[-1]]

        current = mine[-1]

        if ARCHIVE_OLD_PLYS:
            archived = MESH_DIR / "versions" / f"{SCAN_NAME}_{save_as}_v{current['version']}.ply"
            archived.parent.mkdir(parents=True, exist_ok=True)
            path.replace(archived)
            current["archived_as"] = str(archived)
            print(f"[VERSION] {save_as} v{current['version']} kept as {archived}")

        current["replaced_at"] = datetime.datetime.now().isoformat(timespec="seconds")

        write_versions(entries)

    return max((e["version"] for e in mine), default=0) + 1


def add_version(entry):
    """Appends a versions.json entry; records who wrote the PLY and where (only for recovery,
    not shown anywhere)."""

    import getpass
    import socket

    try:
        user = getpass.getuser()
    except Exception:
        user = None

    entry = {**entry, "written_by": user, "written_on": socket.gethostname().split(".")[0],
             "written_pid": os.getpid()}

    entries = read_versions()
    entries.append(entry)
    write_versions(entries)

# ============================================================
# ONE COMPLETE RUN (also usable without napari)
# ============================================================

def amber_choice_file():

    return SEGMENTATION_DIR / f"{SCAN_NAME}_amber.json"


def amber_choice():
    """{"mode": "scan"} (amber mesh from the scan, default; "iso" if the review chose one),
    {"mode": "box", "bigger": share} or {"mode": "none"} (scan not in amber: no amber PLY) for this scan."""

    try:
        choice = json.loads(amber_choice_file().read_text())
    except (OSError, ValueError):
        return dict(mode="scan")

    if choice.get("mode") == "box":
        choice["bigger"] = float(choice.get("bigger", AMBER_BOX_BIGGER))

    return choice


def in_amber():
    """False if the scan is marked "not in amber": then only the inclusion is meshed."""

    return amber_choice()["mode"] != "none"


def needed_meshes():
    """PLYs a finished scan has: inclusion and amber, or the inclusion only for a scan not in amber."""

    return [n for n in MESH_NAMES if n != "amber" or in_amber()]


def default_amber_iso():
    """Amber iso of the beamtime (Settings -> Amber)."""

    return int(mesh_status.read_settings(BASE_PATH).get("amber_iso", AMBER_DEFAULT_ISO))


def amber_iso():
    """Amber iso of this scan: the review's choice, else the beamtime's."""

    iso = amber_choice().get("iso")

    return int(iso) if iso is not None else default_amber_iso()


# amber settings the mesh GUI can save per scan ("Save amber"), so that the amber tuned in the mesh GUI is used
# instead of the review's iso and the batch's binning / keep / smoothing for every amber PLY
AMBER_GUI_KEYS = ("binning", "keep", "smoothing")


def amber_settings():
    """binning / iso / keep / smoothing of this scan's amber PLY from the scan: those saved in the mesh GUI, else the
    review's iso and the batch's amber settings (smoothing None = PLY_SMOOTHING)."""

    choice = amber_choice()

    return dict(
        binning=int(choice.get("binning", FINAL_BINNING["amber"])),
        iso=amber_iso(),
        keep=int(choice.get("keep", 1)),
        smoothing=int(choice["smoothing"]) if choice.get("smoothing") is not None else None,
    )


def set_amber_choice(mode, bigger=None, by="", iso=None, gui=None):
    """mode "scan" (iso: the scan's amber iso, None = the beamtime's), "box" with bigger = share (0.3 = each side
    30 % longer) or "none" (not in amber). The iso is kept in the file, so switching back keeps it; so are the
    binning / keep / smoothing saved in the mesh GUI (gui: a dict of them, saved now)."""

    old = amber_choice()

    if iso is None:
        iso = old.get("iso")

    saved = {k: old[k] for k in AMBER_GUI_KEYS + ("saved_in_gui_at",) if k in old}
    if gui:
        saved.update({k: int(gui[k]) for k in AMBER_GUI_KEYS if gui.get(k) is not None},
                     saved_in_gui_at=datetime.datetime.now().isoformat(timespec="seconds"))

    # an explicit "scan" is stored too, so the automatic box (cylindrical amber) does not come back
    amber_choice_file().parent.mkdir(parents=True, exist_ok=True)
    amber_choice_file().write_text(json.dumps(dict(
        mode=mode if mode in ("box", "none") else "scan",
        **(dict(bigger=float(AMBER_BOX_BIGGER if bigger is None else bigger)) if mode == "box" else {}),
        **(dict(iso=int(iso)) if iso is not None else {}),
        **saved,
        by=by,
        at=datetime.datetime.now().isoformat(timespec="seconds"),
    ), indent=2))


def amber_shape(mask):
    """How cylindrical the amber is: dict(round, straight, cylindrical). mask: amber above iso (z, y, x)."""

    from scipy import ndimage as ndi

    filled = np.zeros_like(mask, dtype=bool)
    for z in range(mask.shape[0]):
        if mask[z].any():
            filled[z] = ndi.binary_fill_holes(mask[z])

    areas = filled.sum(axis=(1, 2))
    footprint = filled.any(axis=0)

    if not footprint.any():
        return dict(round=0.0, straight=0.0, cylindrical=False)

    yy, xx = np.nonzero(footprint)
    r = np.percentile(np.hypot(yy - yy.mean(), xx - xx.mean()), 99) + 0.5
    round_ = float(footprint.sum() / (np.pi * r * r))
    straight = float(np.median(areas[areas > 0]) / footprint.sum())

    return dict(round=round(round_, 3), straight=round(straight, 3),
                cylindrical=bool(round_ > CYLINDER_ROUND and straight > CYLINDER_STRAIGHT))


def box_mesh(lo, hi):
    """Closed box from corner lo to hi (voxel units): 4 own vertices per side so every side keeps a flat normal,
    triangles wound outwards (write_ply turns them like everything else)."""

    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)

    verts, faces = [], []

    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for side, sign in ((lo[axis], -1), (hi[axis], 1)):
            corners = []
            for cu, cv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                c = np.empty(3)
                c[axis] = side
                c[u] = (lo[u], hi[u])[cu]
                c[v] = (lo[v], hi[v])[cv]
                corners.append(c)
            n = len(verts)
            verts += corners
            # (u, v, axis) is right-handed for axis 0 and 2, left-handed for 1; outward = sign
            outward = sign * (1 if axis != 1 else -1) > 0
            quad = [(n, n + 1, n + 2), (n, n + 2, n + 3)]
            faces += quad if outward else [(a, c, b) for a, b, c in quad]

    return np.array(verts, np.float32), np.array(faces, np.int32)


def write_box_amber(bigger=None, source="", note=""):
    """Amber PLY as a box around the written inclusion PLY (each side `bigger` longer). Returns the path."""

    bigger = amber_choice().get("bigger", AMBER_BOX_BIGGER) if bigger is None else bigger

    incluse = MESH_DIR / f"{SCAN_NAME}_incluse.ply"

    if not incluse.exists():
        raise FileNotFoundError(f"box amber needs the inclusion PLY first ({incluse.name})")

    verts, _, _ = read_ply(incluse)

    # PLY units -> voxels
    lo, hi = verts.min(axis=0) / VOXEL_SIZE, verts.max(axis=0) / VOXEL_SIZE
    centre, half = (lo + hi) / 2, (hi - lo) / 2 * (1 + bigger)

    box_v, box_f = box_mesh(centre - half, centre + half)

    path = MESH_DIR / f"{SCAN_NAME}_amber.ply"

    version = next_version(path, "amber")

    write_ply(path, box_v, box_f, version)

    add_version(dict(
        version=version,
        save_as="amber",
        volume="box",
        size_bytes=path.stat().st_size,
        amber="box",
        bigger=float(bigger),
        box_voxels=[[float(x) for x in centre - half], [float(x) for x in centre + half]],
        inclusion_ply=str(incluse),
        voxel_size=VOXEL_SIZE,
        file=str(path),
        vertices=len(box_v),
        triangles=len(box_f),
        written_at=datetime.datetime.now().isoformat(timespec="seconds"),
        source=source,
        note=note,
    ))

    print(f"[PLY] amber = box around the inclusion, each side {bigger:.0%} longer "
          f"({' x '.join(f'{x:.0f}' for x in 2 * half)} voxels), version {version}")

    return path


def amber_out_of_date():
    """Why the written amber PLY does not fit the scan's amber choice (review), or None.

    A box amber is always out of date after a new inclusion PLY: the box is drawn around the inclusion."""

    if not in_amber():
        return None

    written = mesh_status.current_plys(BASE_PATH, SCAN_NAME).get("amber")

    if not (MESH_DIR / f"{SCAN_NAME}_amber.ply").exists():
        return "missing"

    choice = amber_choice()
    written_box = bool(written) and written.get("volume") == "box"

    if choice["mode"] == "box":
        return "box around the new inclusion" if written_box else "box chosen, the written amber is from the scan"

    if written_box:
        return "amber from the scan chosen, the written amber is a box"

    if written and written.get("iso") is not None and int(written["iso"]) != amber_iso():
        return f"amber iso {amber_iso()} chosen, the written amber has iso {written['iso']}"

    # binning / keep / smoothing saved in the mesh GUI
    for k in AMBER_GUI_KEYS:
        if written and k in choice and written.get(k) is not None and int(written[k]) != int(choice[k]):
            return f"amber {k} {choice[k]} saved in the mesh GUI, the written amber has {k} {written[k]}"

    return None


def write_default_amber(source="mesh GUI"):
    """Amber PLY of the current scan exactly as mesh_batch writes it (shared settings, no paint, no sheets; or the
    box if the review chose one)."""

    if not in_amber():
        print(f"[PLY] {SCAN_NAME} is marked 'not in amber': no amber PLY")
        return None

    # this file usually runs as __main__: mesh_batch / mesh_trial import their own copy of make_meshes, so point
    # that copy at this scan first
    if amber_choice()["mode"] == "box":
        return dict(ply=str(write_box_amber(source=source, note="box chosen in the review")))

    import mesh_batch
    import mesh_trial

    mesh_batch.mm.BASE_PATH = BASE_PATH
    mesh_batch.mm.set_scan(SCAN_NAME)
    mesh_batch.apply_settings()

    a = mesh_batch.AMBER
    s = mesh_batch.mm.amber_settings()

    print(f"[PLY] amber settings: bin {s['binning']}, iso {s['iso']}, keep {s['keep']}, smoothing "
          f"{s['smoothing'] if s['smoothing'] is not None else 'default'}"
          + (" (saved in the mesh GUI)" if "saved_in_gui_at" in mesh_batch.mm.amber_choice() else ""))

    result = mesh_trial.run_trials(
        a["volume"], [s["binning"]], [s["iso"]], [s["keep"]], smoothings=(s["smoothing"],),
        write=True, save_as="amber", note=f"{source}, the scan's amber settings",
        use_area=False, source=source,
    )[0]

    print(f"[PLY] amber written: {result['ply']}")

    return result


def mesh_to_ply(volume_name, binning, iso, keep, volume=None, window=None, area=None, save_as=None,
                selection=None, extra=None, mesh=None, smoothing=None, offset=(0, 0, 0), protect=None):
    """volume: binned 8-bit volume if already loaded. window: (limits, info) from auto_window.
    area: remove area (default: the painted one saved in REMOVE_FILE, False = none).
    save_as: "incluse" or "amber" (default from MESH_NAME_OF).
    selection: (discarded, sizes) from select_objects with the same settings, if already done.
    extra: more entries for the saved settings (e.g. source, note), they override the computed ones.
    mesh: (verts, faces) if already made with the same settings, used as it is (already smoothed/decimated).
    smoothing: iterations (default PLY_SMOOTHING[save_as]); the PLY is decimated to PLY_TRIANGLES[save_as]."""

    if save_as is None:
        save_as = MESH_NAME_OF[volume_name]

    kind = paint_kind(volume_name)

    if kind is None:
        area = False

    if area is None:
        area = saved_area_of(volume_name)

    elif area is False:
        area = None

    # objects touching the protected paint are kept too (default: as saved for the volume's paint)
    if protect is None and kind is not None:
        protect = protect_area(kind)

    if window is None:
        window = cached_window(volume_name)

    limits, auto_info = window

    if volume is None:
        volume = load_binned_cache(volume_name, binning, limits)
    if volume is None:
        volume = (bin_from_chunks(volume_name, limits, [binning])[binning] if is_big(volume_name) and binning > 1
                  else bin_volume(load_full_8bit(volume_name, limits, save=False), binning))

    if selection is None:
        kept, discarded, sizes = select_objects(volume, iso, keep, binning, area, offset, protect)
        del kept
    else:
        discarded, sizes = selection

    if smoothing is None:
        smoothing = PLY_SMOOTHING.get(save_as, 0)

    if mesh is None:
        verts, faces = make_mesh(volume, discarded, iso, binning, MIN_CAVITY_VOXELS.get(save_as),
                                 OPENING_VOXELS.get(save_as), offset, protect)
        full_triangles = len(faces)
        verts, faces = prepare_for_ply(verts, faces, save_as, smoothing, protect)
    else:
        verts, faces = mesh
        full_triangles = len(faces)

    path = (
        MESH_DIR
        / f"{SCAN_NAME}_{save_as}.ply"
    )

    version = next_version(path, save_as)

    write_ply(path, verts, faces, version)

    settings = {**dict(
            save_as=save_as,
            binning=binning,
            iso=iso,
            keep=keep,
            window=[float(v) for v in limits],
            auto_window=auto_info,
            connectivity=CONNECTIVITY,
            voxel_size=VOXEL_SIZE,
            smoothing=smoothing,
            min_cavity_voxels=MIN_CAVITY_VOXELS.get(save_as),
            opening_voxels=OPENING_VOXELS.get(save_as),
            smooth_pass_band=SMOOTH_PASS_BAND if smoothing else None,
            file=str(path),
            vertices=len(verts),
            triangles=len(faces),
            triangles_before_decimation=full_triangles,
            kept_object_voxels=[int(s) for s in sizes[:keep]],
            remove_area=str(paint_files(kind)[0]) if area is not None and paint_files(kind)[0].exists() else None,
            cylinder_cut=load_cylinder() if area is not None and kind == "inclusion" else None,
            slab_cut=(load_slabs() or None) if area is not None and kind == "inclusion" else None,
            sheet_filter=sheet_settings() if area is not None and kind == "inclusion" else None,
            big_sheet_filter=big_sheet_settings() if area is not None and kind == "inclusion" else None,
            sheet_rims=rim_settings() if area is not None and kind == "inclusion" else None,
            written_at=datetime.datetime.now().isoformat(timespec="seconds"),
            version=version,
        ), **(extra or {})}

    save_mesh_settings(volume_name, settings)

    add_version(dict(
        version=version,
        save_as=save_as,
        volume=volume_name,
        size_bytes=path.stat().st_size,
        remove_area_fingerprint=file_fingerprint(paint_files(kind)[0]) if paint_files(kind)[0].exists() else None,
        sheet_area_fingerprint=file_fingerprint(SHEETS_FILE) if area is not None and kind == "inclusion"
        and SHEETS_FILE.exists() else None,
        bubble_area_fingerprint=file_fingerprint(BUBBLES_FILE) if area is not None and kind == "inclusion"
        and BUBBLES_FILE.exists() else None,
        big_sheet_area_fingerprint=file_fingerprint(BIG_SHEETS_FILE) if area is not None and kind == "inclusion"
        and BIG_SHEETS_FILE.exists() else None,
        rim_area_fingerprint=file_fingerprint(RIMS_FILE) if area is not None and kind == "inclusion"
        and RIMS_FILE.exists() else None,
        **{k: v for k, v in settings.items() if k not in ("version", "save_as")},
    ))

    print(f"[VERSION] {path.name} is version {version} (log: {versions_file()})")

    return path

# ============================================================
# SCAN SELECTION WINDOW (--pick)
# ============================================================

def pick_scan():
    """Small Qt window: segmented scans of the beamtime with a filter field. Returns a name or None."""

    try:
        from napari.qt import get_qapp
    except ImportError:
        # older napari
        from napari.qt import get_app as get_qapp

    from qtpy.QtWidgets import (
        QDialog, QVBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QDialogButtonBox, QLabel
    )

    get_qapp()

    scans = segmented_scans()

    dialog = QDialog()
    dialog.setWindowTitle(f"inclusio – Scan of {BASE_PATH.name}")
    dialog.resize(520, 600)

    layout = QVBoxLayout(dialog)

    info = QLabel(f"{len(scans)} segmented scans in {BASE_PATH}")
    info.setWordWrap(True)
    layout.addWidget(info)

    search = QLineEdit()
    search.setPlaceholderText("filter, such as spider or cenak_1")
    layout.addWidget(search)

    scan_list = QListWidget()
    layout.addWidget(scan_list)

    for name, meshes in scans:

        item = QListWidgetItem(
            name + (f"   (mesh: {', '.join(meshes)})" if meshes else "")
        )
        item.setData(256, name)

        scan_list.addItem(item)

        if name == SCAN_NAME:
            scan_list.setCurrentItem(item)

    def filter_list(text):
        for i in range(scan_list.count()):
            item = scan_list.item(i)
            item.setHidden(text.lower() not in item.text().lower())

    search.textChanged.connect(filter_list)

    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)

    scan_list.itemDoubleClicked.connect(lambda item: dialog.accept())

    search.setFocus()

    if not dialog.exec_() or scan_list.currentItem() is None:
        return None

    return scan_list.currentItem().data(256)

# ============================================================
# NAPARI
# ============================================================

if __name__ == "__main__":

    import os
    import sys

    import mesh_status

    # napari's 3D drawing on the GPU (VirtualGL) instead of software rendering through FastX
    gpu_arrays.draw_on_gpu()

    # shared defaults of the beamtime (launcher Settings)
    apply_settings(mesh_status.read_settings(BASE_PATH))

    args = sys.argv[1:]

    PAINT_MODE = bool(args) and args[0] == "--paint"

    # paint mode for chosen scans only (launcher: the selected ones), in this order
    PAINT_ONLY = args[1].split(",") if PAINT_MODE and len(args) > 1 and not args[1].startswith("-") else None

    # opened from the review gallery: choose the iso here
    REVIEW_MODE = len(args) > 1 and args[1] == "--review"

    # the iso the review had selected (make_meshes.py <scan> --review iso=47 binning=4): start there unless the GUI
    # was used for this scan before
    REVIEW_SHOWN = {k: int(v) for k, _, v in (a.partition("=") for a in args[2:]) if k in ("iso", "binning", "keep")} \
        if REVIEW_MODE else {}

    if PAINT_MODE:

        to_paint = mesh_status.scans_in_state(
            BASE_PATH,
            sorted(p.parent.parent.name for p in (BASE_PATH / "processed").glob(f"*/segmentation/{mesh_status.STATUS_NAME}")),
            "paint"
        )

        if PAINT_ONLY:
            to_paint = [s for s in PAINT_ONLY if s in to_paint]

        # hidden scans and scans on hold (launcher) are left out
        hidden = mesh_status.left_out(BASE_PATH)
        to_paint = [s for s in to_paint if s not in hidden]

        if not to_paint:
            print("No scans marked 'needs paint' (mark them in mesh_review.py)"
                  + (" among " + ", ".join(PAINT_ONLY) if PAINT_ONLY else "") + ".")
            sys.exit(0)

        print(f"[PAINT] {len(to_paint)} scans to paint: {', '.join(to_paint)}")

        set_scan(to_paint[0])

        PAINT_STATUS = mesh_status.read_status(BASE_PATH, SCAN_NAME)

        # open with the settings of the review (binned volume from the batch cache: seconds)
        DEFAULT_VOLUME = PAINT_STATUS.get("volume", DEFAULT_VOLUME)

    elif args and args[0] not in ("--pick", "-p"):

        scan = args[0].strip("/").split("/")[-1]

        if not (BASE_PATH / "scratch_cc" / scan).is_dir():

            close = [n for n, _ in segmented_scans() if scan.lower() in n.lower()]

            print(f"[ERROR] {scan} not found in {BASE_PATH / 'scratch_cc'}")

            if close:
                print("Did you mean: " + ", ".join(close[:10]))

            sys.exit(1)

        set_scan(scan)

        if REVIEW_MODE:
            # open with the settings of the review (binned volume from the batch cache: seconds)
            PAINT_STATUS = mesh_status.read_status(BASE_PATH, SCAN_NAME)
            DEFAULT_VOLUME = PAINT_STATUS.get("volume", DEFAULT_VOLUME)
            # a tophat preview shown in the review opens the tophat (volume=tophat)
            shown_volume = [a.partition("=")[2] for a in args[2:] if a.startswith("volume=")]
            if shown_volume and shown_volume[0] in VOLUMES:
                DEFAULT_VOLUME = shown_volume[0]

    print("Loading napari (can take a minute on the first start) ...", flush=True)

    import napari

    if args and args[0] in ("--pick", "-p"):

        scan = pick_scan()

        if scan is None:
            print("No scan selected.")
            sys.exit(0)

        set_scan(scan)

    print(f"Scan: {SCAN_NAME}")

    # "being edited by ..." in the others' review (not a lock: they can still open it). Stays
    # after closing; released in the review ("Release") or when both PLYs are written here
    try:
        mesh_status.mark_editing(BASE_PATH, SCAN_NAME)
    except OSError as e:
        print(f"[WARN] editing tag not written: {e}")

    from magicgui import magicgui
    from magicgui.widgets import Container
    from napari.utils.notifications import show_info
    from scipy.ndimage import center_of_mass

    print("Opening napari window ...", flush=True)

    viewer = napari.Viewer(
        title=f"inclusio – Mesh – {SCAN_NAME}"
    )

    # auto window per volume: (limits, info)
    WINDOWS = {}

    # one full-resolution 8-bit volume and one binned volume are kept in memory
    CACHE_8BIT = {}
    CACHE = {}

    # zoom to the data only the first time something is shown, later keep the user's view
    VIEW_RESET = []
    PAINT_LAYER = dict(name="remove")   # current name of the paint layer (kept on top)

    # full (not simplified) mesh of the last "Show mesh", for "Render full resolution"
    FULL_MESH = {}

    # last object selection (see objects())
    OBJECTS = {}

    # render windows stay open until closed
    RENDER_WINDOWS = []

    def get_window(volume_name):

        if volume_name not in WINDOWS:
            WINDOWS[volume_name] = cached_window(volume_name)

        return WINDOWS[volume_name]

    def get_volume(volume_name, b, box=None):
        """Binned 8-bit-scale volume (of the crop box, unbinned z0, z1, y0, y1, x0, x1, if given: bin 1 / 2 only).
        Binnings from CACHE_MIN_BINNING up stay in memory while the volume stays (switching 4 -> 2 -> 4 is instant)
        and come from the batch's file cache when there is one; finer ones need the full data: memory-mapped from
        the full-resolution cache file (FULL_CACHE, made the first time: minutes), a crop reads only its part."""

        if b >= CACHE_MIN_BINNING:
            box = None

        key = (volume_name, b, box)

        if key in CACHE:
            print(f"[CACHE] {volume_name} bin {b} in memory" + (f" (crop {box})" if box else ""))
            return CACHE[key]

        limits = get_window(volume_name)[0]

        # binned volumes from a batch or trial run open in seconds, without the float chunks
        binned = load_binned_cache(volume_name, b, limits) if box is None else None

        if binned is None and is_big(volume_name):

            # never the whole volume (huge scans, e.g. 500 GB at 8 bit): bins made chunk by chunk, bin 1 / 2
            # only for the crop box
            if box is not None:
                binned = read_box_binned(volume_name, limits, b, [slice(box[2 * i] // b, box[2 * i + 1] // b)
                                                                  for i in range(3)])
            elif b >= 2:
                show_info(f"Binning the {volume_name} data chunk by chunk. This takes minutes the first time.")
                binned = bin_from_chunks(volume_name, limits, [b])[b]
            else:
                raise MemoryError(f"{volume_name} is too big for bin 1 as a whole. Tick 'crop to inclusion'.")

        if binned is None:

            if volume_name not in CACHE_8BIT:
                CACHE_8BIT.clear()
                CACHE.clear()
                if not binned_cache_path(volume_name, 1, limits).exists():
                    show_info(f"Reading the full {volume_name} data for bin {b}. This takes minutes the first time.")
                CACHE_8BIT[volume_name] = load_full_8bit(volume_name, limits)

            t0 = time.time()
            full = CACHE_8BIT[volume_name]
            if box is not None:
                full = full[box[0]:box[1], box[2]:box[3], box[4]:box[5]]
            # bin 1: a copy in memory (the cache file is only mapped)
            binned = np.array(full) if b == 1 else bin_volume(full, b)
            print(f"[CACHE] {volume_name} at bin {b}" + (f", crop {box} ({100 * full.size / CACHE_8BIT[volume_name].size:.0f} % of the volume)" if box else "")
                  + f" ({time.time() - t0:.1f} s)")
            if box is None:
                save_binned_cache(volume_name, b, limits, binned)

        # other volumes go; of this volume the coarse binnings stay, a fine one (big) replaces the other fine ones
        for k in list(CACHE):
            if k[0] != volume_name or (b < CACHE_MIN_BINNING and k[1] < CACHE_MIN_BINNING):
                del CACHE[k]

        CACHE[key] = binned

        return binned

    def checked(load, *args):
        """Runs a loader; a missing chunk folder gives a message instead of a traceback."""

        try:
            return load(*args)

        except FileNotFoundError as e:
            print(f"[MISSING] {e}")
            show_info(str(e))
            return None

        except MemoryError as e:
            print(f"[TOO BIG] {e}")
            show_info(str(e))
            return None

    def show_layer(name, data, kind, b, offset=(0, 0, 0), **kwargs):

        # all layers in unbinned voxel coordinates, so different binnings (and crops) overlay
        place = dict(
            scale=(b, b, b),
            translate=tuple((b - 1) / 2.0 + o for o in offset),
        )

        if name in viewer.layers:
            viewer.layers.remove(name)

        if kind == "labels":
            layer = viewer.add_labels(data, name=name, **place, **kwargs)
        else:
            layer = viewer.add_image(data, name=name, **place, **kwargs)

        if not VIEW_RESET:
            viewer.reset_view()
            VIEW_RESET.append(True)

        # the remove area and the paint layer stay on top
        # (the paint layer by its current name: "remove (amber)" would stay under the amber image and paint
        # invisibly)
        for top in ("sheet area", "remove area", "protect area", PAINT_LAYER.get("name", "remove")):
            if top in viewer.layers:
                viewer.layers.move(viewer.layers.index(top), len(viewer.layers))

        return layer

    # ========================================================
    # REMOVE AREA (paint layer)
    # ========================================================

    remove_shape = tuple(
        -(-n // REMOVE_BINNING)
        for n in volume_shape(DEFAULT_VOLUME)
    )

    # the layer holds the paint of the shown volume: the inclusion's or the amber's own (PAINT["kind"]); switching
    # the volume saves one and loads the other
    PAINT = dict(kind=paint_kind(DEFAULT_VOLUME) or "inclusion")

    def layer_name(kind):
        return "remove (amber)" if kind == "amber" else "remove"

    def loaded_paint(kind):
        """(labels, axes) of a paint as saved, zeros if none (or of another shape)."""

        labels = load_remove(kind)

        if labels is None or labels.shape != remove_shape:
            return np.zeros(remove_shape, dtype=np.uint8), np.zeros(remove_shape, np.uint8)

        print(f"[REMOVE] {kind} paint loaded from {paint_files(kind)[0].name}")

        return labels, load_remove_axes(labels, kind)

    painted, loaded_axes = loaded_paint(PAINT["kind"])

    # painting axis per voxel (the view's slicing axis while painting, so rotated views interpolate right)
    paint_axes = np.array(loaded_axes, np.uint8)

    remove_layer = viewer.add_labels(
        painted,
        name=layer_name(PAINT["kind"]),
        scale=(REMOVE_BINNING,) * 3,
        translate=((REMOVE_BINNING - 1) / 2.0,) * 3,
        opacity=0.6,
    )

    # magenta, so it differs from the colours of the kept objects
    try:
        from napari.utils.colormaps import DirectLabelColormap
        remove_layer.colormap = DirectLabelColormap(
            color_dict={None: "transparent", 0: "transparent", PAINT_REMOVE: "magenta", PAINT_PROTECT: "lime"}
        )
    except ImportError:
        remove_layer.color = {PAINT_REMOVE: "magenta", PAINT_PROTECT: "lime"}

    PAINT_LAYER["name"] = remove_layer.name

    remove_layer.brush_size = 30
    remove_layer.n_edit_dimensions = BRUSH_DIMENSIONS

    def remember_axis(event):
        """Every stroke: its voxels remember the axis the view slices along (interpolated along it later)."""

        axis = viewer.dims.not_displayed[0] if viewer.dims.ndisplay == 2 and viewer.dims.not_displayed else 0

        for atom in event.value:
            try:
                if hasattr(atom, "new_value"):
                    # napari 0.5+: (slice_key, mask, old_values, new_value)
                    if not atom.new_value:
                        continue
                    region = paint_axes[atom.slice_key]
                    if atom.mask is None:
                        region[...] = axis
                    else:
                        region[atom.mask] = axis
                else:
                    # older napari (Maxwell): (voxel indices, old values, new value)
                    indices, _, new_value = atom
                    if new_value:
                        paint_axes[indices] = axis
            except Exception as e:
                # never in the way of painting: the stroke then counts as painted along z
                print(f"[REMOVE] slice direction of a stroke not recorded ({type(e).__name__}: {e})")

    remove_layer.events.paint.connect(remember_axis)

    # clicked bubbles (labels on the remove grid, see find_bubble)
    BUB = dict(labels=None, pick=False, centre=False)
    CROSS = dict(layer=None)   # the crosshair layer while picking the cylinder centre

    def bubble_labels():

        if BUB["labels"] is None:
            loaded = load_bubbles()
            BUB["labels"] = loaded if loaded is not None and loaded.shape == remove_shape \
                else np.zeros(remove_shape, np.uint16)

        return BUB["labels"]

    def show_bubbles():

        labels = bubble_labels()

        if "bubbles" in viewer.layers:
            viewer.layers.remove("bubbles")

        if labels.any():
            layer = viewer.add_labels(labels, name="bubbles", scale=(REMOVE_BINNING,) * 3,
                                      translate=((REMOVE_BINNING - 1) / 2.0,) * 3, opacity=0.5)
            layer.editable = False

    PROTECT = {}

    def current_protect():
        """Interpolated protected area of the paint layer (label PAINT_PROTECT), None if nothing is protected."""

        import hashlib

        key = hashlib.blake2b(remove_layer.data.tobytes(), digest_size=16).hexdigest()

        if PROTECT.get("key") != key:
            PROTECT.update(key=key, area=protect_of(remove_layer.data, paint_axes))

        return PROTECT["area"]

    def current_cylinder():
        """Cells outside the GUI's cylinder radius (saved for trials, batch and PLY), None if off."""

        radius = float(mesh_gui.cylinder.value or 0)
        centre = [float(mesh_gui.cylinder_y.value), float(mesh_gui.cylinder_x.value)]
        saved = load_cylinder() or {}

        if saved.get("radius", 0) != radius or (radius and saved.get("centre") != centre):
            save_cylinder(radius, centre)
            print(f"[CYLINDER] cut outside r = {radius:g} voxels around y {centre[0]:g}, x {centre[1]:g}"
                  if radius else "[CYLINDER] cut off")

        return cylinder_area(remove_shape, dict(radius=radius, centre=centre)) if radius else None

    def gui_slabs():
        """The slabs typed in 'remove slices' ([[axis, start, end]]); the saved ones if the text cannot be read."""

        try:
            return parse_slabs(mesh_gui.slabs.value)
        except ValueError as e:
            show_info(f"remove slices: {e}. Using the saved slabs: {format_slabs(load_slabs()) or 'none'}")
            print(f"[SLABS] {e}: using the saved slabs")
            return load_slabs()

    def current_slabs():
        """Cells of the slabs in 'remove slices' (saved for trials, batch and PLY), None if there are none."""

        slabs = gui_slabs()

        if save_slabs(slabs):
            print(f"[SLABS] slices removed: {format_slabs(slabs)}" if slabs else "[SLABS] no slices removed")

        return slab_area(remove_shape, slabs) if slabs else None

    def save_paint():
        """The layer's paint into the file of its kind (inclusion or amber)."""

        labels = remove_layer.data

        if labels.any() or paint_files(PAINT["kind"])[0].exists():
            save_remove(labels, paint_axes, PAINT["kind"])

    def switch_paint(kind):
        """Shows the paint of another kind in the layer (the current one is saved first)."""

        if kind == PAINT["kind"]:
            return

        save_paint()

        labels, axes = loaded_paint(kind)

        paint_axes[...] = axes
        remove_layer.data = labels
        remove_layer.name = layer_name(kind)
        PAINT_LAYER["name"] = remove_layer.name
        PAINT["kind"] = kind
        viewer.layers.move(viewer.layers.index(remove_layer), len(viewer.layers))

        for name in ("remove area", "protect area"):
            if name in viewer.layers:
                viewer.layers.remove(name)

        print(f"[REMOVE] layer '{remove_layer.name}': the {kind} paint "
              + ("(only for amber_mask)" if kind == "amber" else "(for the inclusion volumes)"))

    def current_area():
        """Painted slices -> interpolated remove area (saved on every use) plus the clicked bubbles; None if
        there is neither. The amber's paint: its painted area only (no bubbles / cylinder)."""

        labels = remove_layer.data

        save_paint()

        if PAINT["kind"] == "amber":
            return without(paint_area(labels, paint_axes, PAINT_REMOVE), current_protect())

        painted = labels == PAINT_REMOVE

        bubbles = bubble_labels() > 0

        cylinder = current_cylinder()

        if cylinder is not None:
            bubbles = bubbles | cylinder

        slabs = current_slabs()

        if slabs is not None:
            bubbles = bubbles | slabs

        if not painted.any():
            return without(bubbles, current_protect()) if bubbles.any() else None

        area = without(paint_area(labels, paint_axes, PAINT_REMOVE) | bubbles, current_protect())

        if area is None:
            return None

        n_slices = int(painted.any(axis=(1, 2)).sum())

        print(
            f"[REMOVE] {n_slices} painted slices, area over "
            f"{int(area.any(axis=(1, 2)).sum())} slices (grid {REMOVE_BINNING})"
        )

        return area

    # last sheet filter result: (volume, iso, scale) -> area
    SHEETS = {}

    def sheet_filters():
        """((scale, flatness), ...) of the GUI: the main filter, then the ones in "more sheet filters"."""

        flatness = round(float(mesh_gui.sheet_flatness.value), 3)
        filters = [(int(mesh_gui.sheet_scale.value), flatness)]

        for part in str(mesh_gui.sheet_more.value).replace(";", ",").split(","):
            part = part.strip()
            if not part:
                continue
            try:
                scale, _, flat = part.partition("/")
                filters.append((int(float(scale)), round(float(flat), 3) if flat.strip() else flatness))
            except ValueError:
                show_info(f"'more sheet filters': '{part}' is not scale/flatness, such as 40/0.2. Left out.")

        # each filter once, in the order given
        return tuple(dict.fromkeys(filters))

    def current_sheets(vol, b):
        """Sheet area for the current volume / iso / scale (remove grid), computed on the volume binned by
        REMOVE_BINNING (cached result if only binning or keep changed), saved with its settings."""

        volume, iso = mesh_gui.volume.value, mesh_gui.iso.value
        filters = sheet_filters()
        key = (volume, iso, filters)

        if SHEETS.get("key") != key:

            # always the whole volume at the remove grid (vol may be a crop)
            grid = vol if b == REMOVE_BINNING else get_volume(volume, REMOVE_BINNING)

            # several filters (e.g. a big flat one far from the animal + a small, looser one for wavy parts near
            # it): their areas together
            area = None
            for scale, flatness in filters:
                one = find_sheets(grid, iso, scale, flatness, shape=remove_shape)
                area = one if area is None else area | one

            SHEETS.clear()
            SHEETS.update(key=key, area=area)
            del grid

        area = SHEETS["area"]

        scale, flatness = filters[0]

        save_sheets(area, dict(
            volume=volume, iso=iso, scale=scale, flatness=flatness, filters=[list(f) for f in filters],
            not_line=SHEET_NOT_LINE, down=SHEET_DOWN, grow=SHEET_GROW, grid=REMOVE_BINNING,
            grid_voxels=int(area.sum()), at=datetime.datetime.now().isoformat(timespec="seconds"),
        ))

        return area

    # last big sheet filter result: (volume, iso, min size) -> area
    BIG = {}

    def big_sheet_key():
        """What the big sheet area depends on in the GUI (False when the filter is off)."""
        return mesh_gui.big_sheets.value and (mesh_gui.big_sheet_size.value, BIG_SHEET_REACH)

    def current_big_sheets(vol, b):
        """Big flat sheets for the current volume / iso / min size (remove grid), computed on the volume binned by
        REMOVE_BINNING (cached while those stay), saved with its settings for trials, batch and PLY."""

        volume, iso, size = mesh_gui.volume.value, mesh_gui.iso.value, int(mesh_gui.big_sheet_size.value)
        key = (volume, iso, size, BIG_SHEET_REACH)

        if BIG.get("key") != key:
            grid = vol if b == REMOVE_BINNING else get_volume(volume, REMOVE_BINNING)
            area = find_big_sheets(grid, iso, size, shape=remove_shape)
            BIG.clear()
            BIG.update(key=key, area=area)
            del grid

        area = BIG["area"]

        save_big_sheets(area, dict(
            volume=volume, iso=iso, min_size=size, reach=BIG_SHEET_REACH, window=BIG_SHEET_WINDOW,
            flat=BIG_SHEET_FLAT, not_line=BIG_SHEET_NOT_LINE, step=BIG_SHEET_STEP, cone=BIG_SHEET_CONE,
            plane=BIG_SHEET_PLANE, thick=BIG_SHEET_THICK, grid=REMOVE_BINNING, grid_voxels=int(area.sum()),
            at=datetime.datetime.now().isoformat(timespec="seconds"),
        ))

        return area

    # last rim result: key -> area
    RIMS = {}

    def rim_key():
        """What the rim area depends on in the GUI (False when it is off)."""
        return mesh_gui.sheet_rims.value and (mesh_gui.sheet_rim_reach.value, mesh_gui.keep.value)

    def current_rims(vol, b, removal, protect):
        """Thin rims next to what the removal (paint, bubbles, cylinder, sheet areas) takes away (remove grid),
        computed on the volume binned by REMOVE_BINNING (cached while the inputs stay), saved with its settings for
        trials, batch and PLY. None (and the file deleted) when nothing is removed."""

        import hashlib

        if removal is None:
            save_rims(None)
            return None

        volume, iso, keep, reach = (mesh_gui.volume.value, mesh_gui.iso.value, mesh_gui.keep.value,
                                    int(mesh_gui.sheet_rim_reach.value))
        digest = lambda a: None if a is None else hashlib.blake2b(np.packbits(a).tobytes(), digest_size=12).hexdigest()
        key = (volume, iso, keep, reach, digest(removal), digest(protect))

        if RIMS.get("key") != key:
            grid = vol if b == REMOVE_BINNING else get_volume(volume, REMOVE_BINNING)
            area = find_sheet_rims(grid, iso, keep, removal, protect, reach, shape=remove_shape)
            RIMS.clear()
            RIMS.update(key=key, area=area)
            del grid

        area = RIMS["area"]

        save_rims(area, dict(
            volume=volume, iso=iso, keep=keep, reach=reach, thick=SHEET_RIM_THICK, grid=REMOVE_BINNING,
            grid_voxels=int(area.sum()), at=datetime.datetime.now().isoformat(timespec="seconds"),
        ))

        return area

    # last crop box: key (volume, binning, iso, keep, paint, sheets) -> box
    FOCUS = {}

    def offset_of(box):

        return (box[0], box[2], box[4]) if box else (0, 0, 0)

    def crop_box(volume, b):
        """Box around the inclusion for bin 1 / 2 ("crop to inclusion"): the objects kept at REMOVE_BINNING with the
        current iso, keep, painted area and sheets (a few seconds, from the cached bin-4 volume). None = whole."""

        if not mesh_gui.crop.value or b >= CACHE_MIN_BINNING or volume not in PAINT_VOLUMES:
            return None

        import hashlib

        painted_hash = hashlib.blake2b(remove_layer.data.tobytes(), digest_size=16).hexdigest()
        use_sheets = mesh_gui.sheets.value

        key = (volume, mesh_gui.iso.value, mesh_gui.keep.value, painted_hash, use_sheets and sheet_filters(),
               mesh_gui.cylinder.value, mesh_gui.cylinder_y.value, mesh_gui.cylinder_x.value, mesh_gui.slabs.value,
               big_sheet_key(), rim_key())

        if FOCUS.get("key") == key:
            return FOCUS["box"]

        t0 = time.time()

        grid = get_volume(volume, REMOVE_BINNING)

        sheet_areas = combine_areas(current_sheets(grid, REMOVE_BINNING) if use_sheets else None,
                                    current_big_sheets(grid, REMOVE_BINNING) if mesh_gui.big_sheets.value else None)
        base = current_area()
        rims = current_rims(grid, REMOVE_BINNING, combine_areas(base, sheet_areas), current_protect()) \
            if mesh_gui.sheet_rims.value else None
        area = without(combine_areas(base, sheet_areas, rims), current_protect())

        kept, _, _ = select_objects(grid, mesh_gui.iso.value, mesh_gui.keep.value, REMOVE_BINNING, area,
                                    protect=current_protect())

        full_shape = full_shape_of(volume)

        box = focus_box(kept, REMOVE_BINNING, full_shape)

        del kept

        FOCUS.update(key=key, box=box)

        if box:
            share = np.prod([(box[2 * i + 1] - box[2 * i]) / full_shape[i] for i in range(3)])
            print(f"[CROP] bin {b}: box z {box[0]}-{box[1]}, y {box[2]}-{box[3]}, x {box[4]}-{box[5]} around the "
                  f"objects kept at bin {REMOVE_BINNING} = {100 * share:.0f} % of the volume ({time.time() - t0:.1f} s)")

        return box

    def full_shape_of(volume):
        """Unbinned shape of the whole volume (from the chunk headers if it is not in memory)."""
        return CACHE_8BIT[volume].shape if volume in CACHE_8BIT else volume_shape(volume)

    def selection(volume, b):
        """(volume, offset, kept, discarded) at binning b for the current settings. With "crop to inclusion" the box
        grows until no kept object touches a box face inside the volume: then nothing kept is cut off and the
        result is the same as without the crop."""

        box = checked(crop_box, volume, b)

        while True:

            vol = checked(get_volume, volume, b, box)

            if vol is None:
                return None

            off = offset_of(box)

            kept, discarded = objects(vol, b, off)

            if box is None:
                return vol, off, kept, discarded

            full_shape = full_shape_of(volume)
            sides = touching_sides(kept, box, b, full_shape)

            if not sides:
                return vol, off, kept, discarded

            names = ["z start", "z end", "y start", "y end", "x start", "x end"]
            box = grow_box(box, sides, full_shape)
            FOCUS["box"] = box
            print(f"[CROP] kept object reaches the box at {', '.join(names[k] for k in sides)}: box grown to {box}")

            # the whole volume: no crop needed any more
            if box == (0, full_shape[0], 0, full_shape[1], 0, full_shape[2]):
                box = None
                FOCUS["box"] = None

    def objects(vol, b, offset=(0, 0, 0)):
        """Object selection for the current settings; reused while volume, binning, iso, keep, crop
        and the painted area stay the same (at bin 1 one selection takes about a minute)."""

        import hashlib

        painted_hash = hashlib.blake2b(
            remove_layer.data.tobytes(),
            digest_size=16
        ).hexdigest()

        use_sheets = mesh_gui.sheets.value and mesh_gui.volume.value in PAINT_VOLUMES

        key = (mesh_gui.volume.value, b, mesh_gui.iso.value, mesh_gui.keep.value, painted_hash,
               (mesh_gui.cylinder.value, mesh_gui.cylinder_y.value, mesh_gui.cylinder_x.value), mesh_gui.slabs.value,
               use_sheets and sheet_filters(), big_sheet_key(), rim_key(), tuple(offset), vol.shape)

        if OBJECTS.get("key") == key:
            print("[OBJECTS] settings unchanged, using the last result")
            return OBJECTS["kept"], OBJECTS["discarded"]

        # free the old result before computing the new one (memory at bin 1)
        OBJECTS.clear()

        # the paint of the volume's kind (inclusion volumes / amber), saved on every use
        kind = paint_kind(mesh_gui.volume.value)

        if kind:
            switch_paint(kind)
            area = current_area()
        else:
            save_paint()
            area = None

        # sheet filter (inclusion volumes only): computed on the remove grid, saved for trials, batch and PLY
        sheets = None

        if mesh_gui.volume.value in PAINT_VOLUMES:

            if use_sheets:
                sheets = current_sheets(vol, b)
            else:
                save_sheets(None)

        if sheets is not None:
            show_layer("sheet area", sheets.astype(np.uint8), "image", REMOVE_BINNING,
                       colormap="cyan", contrast_limits=(0, 1), blending="additive", opacity=0.5)
        elif "sheet area" in viewer.layers:
            viewer.layers.remove("sheet area")

        # big flat sheets (experimental filter, inclusion volumes only), saved like the sheet area
        big = None

        if mesh_gui.volume.value in PAINT_VOLUMES:

            if mesh_gui.big_sheets.value:
                big = current_big_sheets(vol, b)
            else:
                save_big_sheets(None)

        if big is not None:
            show_layer("big sheet area", big.astype(np.uint8), "image", REMOVE_BINNING,
                       colormap="bop orange", contrast_limits=(0, 1), blending="additive", opacity=0.5)
        elif "big sheet area" in viewer.layers:
            viewer.layers.remove("big sheet area")

        # protected parts are never removed (paint label PAINT_PROTECT) and always kept
        protect = current_protect() if kind else None

        # thin rims the sheets leave on the animal (inclusion volumes only), saved like the sheet areas
        rims = None

        if mesh_gui.volume.value in PAINT_VOLUMES:

            if mesh_gui.sheet_rims.value:
                rims = current_rims(vol, b, combine_areas(area, sheets, big), protect)
            else:
                save_rims(None)

        if rims is not None and rims.any():
            show_layer("sheet rim area", rims.astype(np.uint8), "image", REMOVE_BINNING,
                       colormap="cyan", contrast_limits=(0, 1), blending="additive", opacity=0.7)
        elif "sheet rim area" in viewer.layers:
            viewer.layers.remove("sheet rim area")

        area = without(combine_areas(area, sheets, big, rims), protect)

        if protect is not None:
            show_layer("protect area", protect.astype(np.uint8), "image", REMOVE_BINNING,
                       colormap="green", contrast_limits=(0, 1), blending="additive", opacity=0.4)
        elif "protect area" in viewer.layers:
            viewer.layers.remove("protect area")

        kept, discarded, sizes = select_objects(
            vol, mesh_gui.iso.value, mesh_gui.keep.value, b, area, offset, protect
        )

        OBJECTS.update(
            key=key,
            kept=kept,
            discarded=discarded,
            sizes=sizes,
            area=area,
            protect=protect,
            binning=b,
            offset=tuple(offset),
        )

        # the whole interpolated area, so the slices between the painted ones are visible too
        if area is not None:
            show_layer("remove area", area.astype(np.uint8), "image", REMOVE_BINNING,
                       colormap="magenta", contrast_limits=(0, 1), blending="additive", opacity=0.4)
        elif "remove area" in viewer.layers:
            viewer.layers.remove("remove area")

        return kept, discarded

    start = {**DEFAULTS, **saved_mesh_settings(DEFAULT_VOLUME)}

    # default centre of the cylinder cut: the middle of the slices (unbinned y, x)
    SLICE_MIDDLE = [(remove_shape[1] * REMOVE_BINNING - 1) / 2.0, (remove_shape[2] * REMOVE_BINNING - 1) / 2.0]
    try:
        _, _ny, _nx = volume_shape(inclusion_volume())
        SLICE_MIDDLE = [(_ny - 1) / 2.0, (_nx - 1) / 2.0]
    except FileNotFoundError:
        pass

    # sheet filter on if the scan has a saved sheet area, or the previews use it (launcher Settings)
    start_sheets = sheet_settings() if sheet_mode() == "manual" else (
        dict(scale=auto_scale()) if sheet_mode() == "auto" else None)

    # start settings: paint mode = the review's; otherwise the last preview made in this GUI for the
    # scan, else the iso selected in the review (G), else the scan's proposed / accepted iso
    last_gui = last_gui_settings(DEFAULT_VOLUME)

    if PAINT_MODE:
        start.update({k: PAINT_STATUS[k] for k in ("binning", "iso", "keep") if PAINT_STATUS.get(k) is not None})
        how = "the review's"
    elif last_gui:
        start.update({k: last_gui[k] for k in ("binning", "iso", "keep", "smoothing") if k in last_gui})
        how = f"last used here ({last_gui.get('at', '')})"
    elif REVIEW_SHOWN:
        start.update(REVIEW_SHOWN)
        how = "selected in the review"
    else:
        status = PAINT_STATUS if REVIEW_MODE else mesh_status.read_status(BASE_PATH, SCAN_NAME)
        if DEFAULT_VOLUME == status.get("volume", DEFAULT_VOLUME):
            start.update({k: status[k] for k in ("binning", "iso", "keep") if status.get(k) is not None})
        how = "the scan's proposed / accepted" if status.get("iso") is not None else "defaults"

    # the automatic first preview never finer than START_MAX_DETAIL_BINNING (otherwise reopening at the
    # last used bin 1 can take minutes before anything is shown); bin 1 / 2: set the binning, Update preview
    if start["binning"] < START_MAX_DETAIL_BINNING:
        how += f"; was bin {start['binning']}, opened at bin {START_MAX_DETAIL_BINNING}"
        start["binning"] = START_MAX_DETAIL_BINNING

    print(f"[START] {DEFAULT_VOLUME}: bin {start['binning']}, iso {start['iso']}, keep {start['keep']} ({how})")

    # volume of the last preview: its slice is kept while the volume stays (VIEW["volume"])
    VIEW = {}

    @magicgui(
        call_button="Update preview",
        volume={"choices": list(VOLUMES)},
        binning={"min": 1, "max": 16},
        iso={"min": 0, "max": 255},
        keep={"min": 1, "max": 10000},
        smoothing={"min": 0, "max": 200, "tooltip": "Smoothing iterations for Show mesh and Write PLY. 0 = off."},
        sheets={"label": "remove flat sheets",
                "tooltip": "Cuts large flat structures, such as amber sheets and flow lines, off the inclusion. "
                           "Shown in cyan. Wings are flat too, so check them. Inclusion volumes only."},
        cylinder={"label": "cut outside radius (0 = off)", "min": 0, "max": 100000, "step": 8,
                  "tooltip": "For region-of-interest scans: removes everything farther than this from the centre "
                             "below, in unbinned voxels. Shown in magenta. Inclusion volumes only."},
        cylinder_y={"label": "cylinder centre y", "min": -100000, "max": 100000, "step": 4,
                    "tooltip": "Slice row of the cylinder centre, in unbinned voxels. 'Set cylinder centre' takes "
                               "it from a click."},
        cylinder_x={"label": "cylinder centre x", "min": -100000, "max": 100000, "step": 4,
                    "tooltip": "Slice column of the cylinder centre, in unbinned voxels."},
        slabs={"label": "remove slices",
               "tooltip": "Whole slices to remove, in unbinned voxels, such as 'z 0-20, z 1980-2000'. The end "
                          "slice is not included. Edges snap to 4 voxels. Delete the text to put the slices back."},
        slab_height={"label": "slab height", "min": 1, "max": 100000, "step": 4,
                     "tooltip": "Height in slices of the slab that 'Remove slab at the shown slice' adds."},
        crop={"label": "crop to inclusion (bin 1-2)",
              "tooltip": "At bin 1 and 2, loads only a box around the objects kept at bin 4. Much faster and "
                         "lighter on memory. Objects that reach beyond the box look cut off at its edge."},
        sheet_scale={"label": "sheet scale", "min": 1, "max": 400, "step": 8,
                     "tooltip": "Size of the window in which a sheet must be flat, in unbinned voxels. Smaller "
                                "values also find small sheets, but curved body parts may count as flat."},
        sheet_flatness={"label": "sheet flatness", "min": 0.0, "max": 0.5, "step": 0.01,
                        "tooltip": "Maximum thickness of a sheet relative to its width, 0.10 = 10 %. Higher values "
                                   "also catch wavy sheets, but more of the animal too."},
        sheet_rims={"label": "remove thin rims next to removed parts",
                    "tooltip": "Also removes thin strips within 'rim reach' of removed parts, such as the lines a "
                               "removed sheet leaves on the animal. Thick parts are never touched."},
        sheet_rim_reach={"label": "rim reach", "min": 1, "max": 200, "step": 4,
                         "tooltip": "How far from removed parts thin strips are taken, in unbinned voxels."},
        big_sheets={"label": "remove big flat sheets",
                    "tooltip": "Experimental. Removes flat patches at least 'min sheet size' wide, shown in orange. "
                               "Wings count as sheets too, so protect them with the green brush."},
        big_sheet_size={"label": "min sheet size", "min": 1, "max": 5000, "step": 25,
                        "tooltip": "Smallest width of a flat patch that counts as a sheet, in unbinned voxels. "
                                   "300 kept the animals whole in tests, 150 took parts of a beetle."},
        sheet_more={"label": "more sheet filters",
                    "tooltip": "Extra sheet filters as scale/flatness pairs, such as '40/0.2, 24/0.15'. "
                               "A scale alone uses the flatness above."},
    )
    def mesh_gui(
        volume=DEFAULT_VOLUME,
        binning=start["binning"],
        iso=start["iso"],
        keep=start["keep"],
        smoothing=start["smoothing"],
        sheets=start_sheets is not None,
        sheet_scale=(start_sheets or {}).get("scale", SHEET_SCALE),
        sheet_flatness=float((start_sheets or {}).get("flatness", SHEET_FLATNESS)),
        sheet_more=", ".join(f"{int(sc)}/{fl:g}" for sc, fl in ((start_sheets or {}).get("filters") or [])[1:]),
        big_sheets=BIG_SHEETS_FILE.exists(),
        sheet_rims=RIMS_FILE.exists(),
        sheet_rim_reach=int((rim_settings() or {}).get("reach", SHEET_RIM_REACH)),
        big_sheet_size=int((big_sheet_settings() or {}).get("min_size", BIG_SHEET_MIN_SIZE)),
        cylinder=round((load_cylinder() or {}).get("radius", 0)),
        cylinder_y=round((load_cylinder() or {}).get("centre", SLICE_MIDDLE)[0]),
        cylinder_x=round((load_cylinder() or {}).get("centre", SLICE_MIDDLE)[1]),
        slabs=format_slabs(load_slabs()),
        slab_height=SLAB_HEIGHT,
        crop=True,
    ):

        t0 = time.time()

        save_last_gui_settings(volume, dict(binning=binning, iso=iso, keep=keep, smoothing=smoothing))

        t1 = time.time()

        selected = selection(volume, binning)

        if selected is None:
            return

        vol, off, kept, discarded = selected

        t2 = time.time()

        # the preview is checked slice by slice
        viewer.dims.ndisplay = 2

        # the slice shown now (so applying a sheet filter does not jump to the centre slice): kept for every
        # further preview of the same volume
        point = tuple(viewer.dims.point)

        for layer in viewer.layers:
            layer.visible = not layer.name.startswith("mesh")

        # crops of an earlier preview would stay where they were: the volume layers go first
        for name in ("binned", "discarded", "kept"):
            if name in viewer.layers:
                viewer.layers.remove(name)

        show_layer("binned", vol, "image", binning, off, contrast_limits=(0, 255))
        # a view, not a copy (a full copy is 15 GB at bin 1)
        show_layer("discarded", discarded.view(np.uint8), "image", binning, off,
                   colormap="gray", contrast_limits=(0, 2), blending="additive", opacity=0.5)
        show_layer("kept", kept, "labels", binning, off)

        # show the slice through the centre of the biggest kept object (from the voxel count per slice: ~10x faster
        # than center_of_mass, same value)
        per_slice = np.count_nonzero(kept == 1, axis=(1, 2))

        same_volume = VIEW.get("volume") == volume
        VIEW["volume"] = volume

        if same_volume:
            viewer.dims.set_point(list(range(len(point))), point)
            print(f"[VIEW] slice kept (z = {point[0]:.0f})")

        elif per_slice.any():

            z_centre = (per_slice * np.arange(len(per_slice))).sum() / per_slice.sum() * binning \
                + (binning - 1) / 2.0 + off[0]

            viewer.dims.set_point(0, z_centre)

            print(f"[VIEW] slice z = {z_centre:.0f} (centre of the biggest object)")

        show_info(f"{int(kept.max())} objects kept (sizes in the terminal)")

        print(f"[TIME] preview bin {binning}: volume + objects (paint, sheets, labelling, crop) {t2 - t1:.1f} s, "
              f"display {time.time() - t2:.1f} s")

    # panel values of each volume as they were when another volume was chosen (otherwise, back from amber to
    # the inclusion, it could come back at bin 4: the stored "last preview" can be the automatic first preview, which
    # never starts finer than START_MAX_DETAIL_BINNING); these win over the stored ones while the window is open
    PANEL = {"volume": mesh_gui.volume.value, "values": {}}

    @mesh_gui.volume.changed.connect
    def _volume_changed(volume_name):

        # what the panel showed for the volume we leave
        left = PANEL["volume"]
        if left != volume_name:
            PANEL["values"][left] = {k: getattr(mesh_gui, k).value for k in ("binning", "iso", "keep", "smoothing")}
        PANEL["volume"] = volume_name

        # the paint layer shows the paint of this volume (amber or inclusion)
        if paint_kind(volume_name):
            switch_paint(paint_kind(volume_name))

        saved = saved_mesh_settings(volume_name)

        # amber: preview and mesh at its final binning unless saved otherwise
        if MESH_NAME_OF[volume_name] == "amber":
            mesh_gui.binning.value = FINAL_BINNING["amber"]

        mesh_gui.smoothing.value = PLY_SMOOTHING.get(MESH_NAME_OF[volume_name], 0)

        # the last preview made here for this volume wins over the settings of the last written PLY, and what the
        # panel showed for it in this window wins over both
        # the amber's own settings first (scan's amber iso, keep 1, ...), so nothing is carried over from the inclusion
        base = {}
        if MESH_NAME_OF[volume_name] == "amber":
            base = {k: v for k, v in amber_settings().items() if v is not None}
        used = {**base, **saved, **last_gui_settings(volume_name), **PANEL["values"].get(volume_name, {})}

        for k in ("binning", "iso", "keep", "smoothing"):
            if k in used:
                getattr(mesh_gui, k).value = used[k]

        print(f"[GUI] {volume_name}: bin {mesh_gui.binning.value}, iso {mesh_gui.iso.value}, keep "
              f"{mesh_gui.keep.value} (" + ("as left in this window" if volume_name in PANEL["values"]
                                            else "last preview / PLY") + ")")

        write_mesh.save_as.value = saved.get("save_as", MESH_NAME_OF[volume_name])

    @magicgui(
        call_button="Show mesh",
        removed={"label": "also show what is removed (paint, sheets)",
                 "tooltip": "Shows the parts above iso that the paint and sheet filters cut away, in magenta."},
        others={"label": "also show the discarded objects",
                "tooltip": "Shows everything else above iso that is not kept, in grey. Slow at bin 1."},
    )
    def show_mesh(removed=True, others=False):

        name = mesh_gui.volume.value
        b = mesh_gui.binning.value

        selected = selection(name, b)

        if selected is None:
            return

        vol, off, _, discarded = selected

        verts, faces = make_mesh(vol, discarded, mesh_gui.iso.value, b,
                                 MIN_CAVITY_VOXELS.get(write_mesh.save_as.value),
                                 OPENING_VOXELS.get(write_mesh.save_as.value), off, OBJECTS.get("protect"))

        # nothing kept (iso above everything, or no data, e.g. bin 1 / 2 of a local copy with only the bin-4 cache)
        if not len(faces):
            show_info(f"No surface. Nothing above iso {mesh_gui.iso.value} is kept at bin {b}.")
            print(f"[MESH] nothing to show at bin {b}, iso {mesh_gui.iso.value}")
            return

        # the full mesh is smoothed only when it is needed (Render full resolution; Write PLY makes its own):
        # the screen gets a smoothed simplified copy (40 iterations on 84 M triangles take ~87 s)
        FULL_MESH.clear()
        FULL_MESH.update(
            key=mesh_key(),
            verts=verts,
            faces=faces,
            smoothed=0,
        )

        verts, faces = simplify_for_display(verts, faces, b)

        verts, faces = smooth_mesh(verts, faces, mesh_gui.smoothing.value)

        show_surface("mesh", verts, faces)

        # what is left out, as surfaces of their own (to see the removed regions in 3D)
        iso = mesh_gui.iso.value
        area = OBJECTS.get("area")
        cut = np.zeros(vol.shape, bool)

        if area is not None:
            above = vol > iso
            kept_after = above.copy()
            remove_from(kept_after, area, b, off)
            cut = above & ~kept_after
            del above, kept_after

        extras = (("removed", cut, "magenta", removed), ("discarded objects", discarded & ~cut, "gray", others))

        for layer_name, mask, colour, wanted in extras:

            if layer_name in viewer.layers:
                viewer.layers.remove(layer_name)

            if not wanted or not mask.any():
                if wanted:
                    print(f"[MESH] nothing {layer_name}")
                continue

            v, f = make_mesh(vol, ~mask, iso, b, offset=off)
            v, f = simplify_for_display(v, f, b)

            viewer.add_surface((v[:, ::-1], f), name=layer_name, colormap=colour, opacity=0.45, blending="translucent")
            print(f"[MESH] {layer_name}: {len(f)} triangles shown ({colour})")

    # the 3D clean-up window (sculpt3d.py): one at a time
    SCULPT = dict(window=None)

    @magicgui(call_button="Clean up in 3D")
    def sculpt():
        """Opens the kept objects at bin REMOVE_BINNING in a VTK window of its own: turn them around, take stray
        parts off with a brush (or protect parts), strokes go into the paint like painting in the slices."""

        if SCULPT["window"] is not None:
            SCULPT["window"].raise_()
            SCULPT["window"].activateWindow()
            show_info("The 3D clean-up window is already open")
            return

        volume = mesh_gui.volume.value
        kind = paint_kind(volume)

        if not kind:
            show_info(f"{volume} has no paint. Choose an inclusion volume or amber_mask.")
            return

        def build():
            if mesh_gui.volume.value != volume:
                show_info(f"Choose {volume} again in the panel. The 3D window works on it.")
                return None
            selected = selection(volume, REMOVE_BINNING)
            if selected is None:
                return None
            vol, off, kept, discarded = selected
            save_as = MESH_NAME_OF[volume]
            verts, faces = make_mesh(vol, discarded, mesh_gui.iso.value, REMOVE_BINNING,
                                     MIN_CAVITY_VOXELS.get(save_as), OPENING_VOXELS.get(save_as), off,
                                     OBJECTS.get("protect"))
            verts, faces = simplify_for_display(verts, faces, REMOVE_BINNING, SCULPT_TRIANGLES)
            return dict(verts=verts, faces=faces, kept=kept, offset=off)

        def labels():
            if PAINT["kind"] != kind:
                raise RuntimeError(f"the paint layer holds the {PAINT['kind']} paint now")
            return remove_layer.data

        def done(saved, changed):
            SCULPT["window"] = None
            remove_layer.refresh()
            if not changed:
                print("[3D] closed, paint unchanged" + ("" if saved else " (strokes discarded)"))
                return
            save_paint()
            print(f"[3D] strokes saved into the {kind} paint ({paint_files(kind)[0].name})")
            if mesh_gui.binning.value >= REMOVE_BINNING:
                from qtpy.QtCore import QTimer
                QTimer.singleShot(0, mesh_gui)
            else:
                show_info("3D strokes saved. Press Update preview to see them at this binning.")

        import sculpt3d

        print(f"[3D] opening {volume} at bin {REMOVE_BINNING}, iso {mesh_gui.iso.value}, keep {mesh_gui.keep.value}")

        SCULPT["window"] = sculpt3d.open_window(
            build, labels, paint_axes, done, REMOVE_BINNING, PAINT_REMOVE, PAINT_PROTECT, PAINT_AS_IS,
            SCULPT_BRUSH, title=f"inclusio – Clean up in 3D – {SCAN_NAME} ({volume}, iso {mesh_gui.iso.value}, "
                                f"bin {REMOVE_BINNING}) – {mesh_status.this_host()}")

    def mesh_key():

        return (
            mesh_gui.volume.value,
            mesh_gui.binning.value,
            mesh_gui.iso.value,
            mesh_gui.keep.value,
            mesh_gui.smoothing.value,
            mesh_gui.crop.value,
        )

    def show_surface(name, verts, faces):

        if name in viewer.layers:
            viewer.layers.remove(name)

        # in 3D the volume layers would be rendered around the mesh and hide it
        for layer in viewer.layers:
            layer.visible = False

        # napari wants z, y, x in voxel units
        layer = viewer.add_surface(
            (verts[:, ::-1], faces),
            name=name,
            colormap="bop orange",
        )

        # a paint layer left in brush mode takes the mouse in 3D: dragging painted (hidden) instead of turning the
        # view
        remove_layer.mode = "pan_zoom"
        viewer.layers.selection.active = layer

        viewer.dims.ndisplay = 3

    @magicgui(
        call_button="Render full resolution",
    )
    def render_button():
        """Still image of the current 3D view from the full mesh (CPU, no graphics card memory)."""

        if "mesh" not in viewer.layers or viewer.dims.ndisplay != 3:
            show_info("Press 'Show mesh' first and turn the 3D view as you want it.")
            return

        if FULL_MESH.get("key") != mesh_key():
            show_info("Settings changed since 'Show mesh'. Press 'Show mesh' again first.")
            return

        from qtpy.QtGui import QImage, QPixmap
        from qtpy.QtWidgets import QLabel

        # smoothing of the full mesh, once (Show mesh only smoothed the screen copy)
        if FULL_MESH.get("smoothed") != mesh_gui.smoothing.value:
            FULL_MESH["verts"], FULL_MESH["faces"] = smooth_mesh(FULL_MESH["verts"], FULL_MESH["faces"],
                                                                 mesh_gui.smoothing.value)
            FULL_MESH["smoothed"] = mesh_gui.smoothing.value

        cam = viewer.camera

        # canvas size in screen pixels (same framing as the 3D view)
        try:
            native = viewer.window._qt_viewer.canvas.native
            cw, ch = native.width(), native.height()
        except AttributeError:
            ch, cw = viewer.screenshot(canvas_only=True, scale=1).shape[:2]

        rgb = render_view(
            FULL_MESH["verts"][:, ::-1],
            FULL_MESH["faces"],
            cam.center,
            cam.view_direction,
            cam.up_direction,
            cam.zoom * RENDER_SCALE,
            (ch * RENDER_SCALE, cw * RENDER_SCALE),
        )

        name, b, iso, keep, smoothing = mesh_key()[:5]

        render_dir = SEGMENTATION_DIR / RENDER_DIR_NAME
        render_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        path = render_dir / (
            f"{SCAN_NAME}_{name}_bin{b}_iso{iso}_keep{keep}_smooth{smoothing}_"
            f"{datetime.datetime.now():%H%M%S}.png"
        )

        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888)

        image.save(str(path))

        print(f"[RENDER] saved {path}")

        label = QLabel()
        label.setWindowTitle(f"{SCAN_NAME} {name} bin {b} iso {iso} keep {keep} smoothing {smoothing} (full resolution)")
        label.setPixmap(QPixmap.fromImage(image.copy()).scaled(cw, ch))
        label.show()

        RENDER_WINDOWS.append(label)

    # Save and exit writes BOTH PLYs whatever volume is shown (not only the amber when amber_mask
    # is selected); "Save amber" sets amber_only
    WRITE = dict(amber_only=False)

    def inclusion_volume():
        """The inclusion volume to write: the one last previewed here, else the review's, else DEFAULT_VOLUME."""

        used = [(str(last_gui_settings(v).get("at", "")), v) for v in PAINT_VOLUMES if last_gui_settings(v)]

        if used:
            return max(used)[1]

        volume = mesh_status.read_status(BASE_PATH, SCAN_NAME).get("volume")

        return volume if volume in PAINT_VOLUMES else DEFAULT_VOLUME

    def inclusion_current(volume):
        """(True, why) if the inclusion PLY on disk matches the inclusion settings and hand work of now, else
        (False, why)."""

        ply = MESH_DIR / f"{SCAN_NAME}_incluse.ply"
        entries = [e for e in read_versions() if e.get("save_as") == "incluse"]

        if not ply.exists() or not entries:
            return False, "no inclusion PLY yet"

        e = entries[-1]
        last = last_gui_settings(volume)
        changed = []

        if e.get("volume") != volume:
            changed.append(f"volume {e.get('volume')} -> {volume}")

        for k in ("iso", "keep"):
            if k in last and e.get(k) is not None and int(last[k]) != int(e[k]):
                changed.append(f"{k} {e[k]} -> {last[k]}")

        if file_fingerprint(REMOVE_FILE) != e.get("remove_area_fingerprint"):
            changed.append("paint")

        if file_fingerprint(BUBBLES_FILE) != e.get("bubble_area_fingerprint"):
            changed.append("bubbles")

        if (load_cylinder() or {}).get("radius", 0) != ((e.get("cylinder_cut") or {}).get("radius", 0)):
            changed.append("cylinder cut")

        if load_slabs() != (e.get("slab_cut") or []):
            changed.append("removed slices")

        if SHEETS_FILE.exists() and file_fingerprint(SHEETS_FILE) != e.get("sheet_area_fingerprint"):
            changed.append("sheet area")

        if file_fingerprint(BIG_SHEETS_FILE) != e.get("big_sheet_area_fingerprint"):
            changed.append("big sheet area")

        if file_fingerprint(RIMS_FILE) != e.get("rim_area_fingerprint"):
            changed.append("sheet rims")

        if changed:
            return False, "inclusion changed since its PLY (" + ", ".join(changed) + ")"

        return True, f"inclusion PLY v{e.get('version')} matches (iso {e.get('iso')}, {volume})"

    @magicgui(
        call_button="Save and exit",
        final_binning={"min": 1, "max": 16},
        save_as={"choices": list(MESH_NAMES)},
        amber={"label": "with it, amber PLY", "choices": list(GUI_AMBER_CHOICES),
               "tooltip": "After the inclusion, also writes the amber PLY as chosen in the review. "
                          "'if missing' also rewrites an amber PLY that no longer matches that choice."},
        no_amber={"label": "scan not in amber (inclusion only)",
                  "tooltip": "No amber PLY, previews or splat for this scan. Same as 'no amber' in the review, "
                             "saved at once."},
        close_after={"label": "exit when both PLYs are written",
                     "tooltip": "Closes the window after saving once both PLYs exist. Paint and settings are "
                                "saved."},
    )
    def write_mesh(final_binning=FINAL_BINNING[MESH_NAME_OF[DEFAULT_VOLUME]], save_as=MESH_NAME_OF[DEFAULT_VOLUME],
                   amber=GUI_AMBER_CHOICES[0], no_amber=not in_amber(), close_after=not PAINT_MODE):

        name = mesh_gui.volume.value

        # the amber made here from the scan: its settings become the scan's amber settings, so every later amber
        # write (Save and exit of the inclusion, the review, the batch) uses them
        if save_as == "amber" and MESH_NAME_OF.get(name) == "amber":
            remember_gui_amber(final_binning)

        show_info(f"Meshing {name} at bin {final_binning}. See the terminal.")

        selected = selection(name, final_binning)

        if selected is None:
            return

        vol, off, _, discarded = selected

        # the crop box used (recorded with the PLY)
        box = FOCUS.get("box") if mesh_gui.crop.value and final_binning < CACHE_MIN_BINNING \
            and name in PAINT_VOLUMES else None

        path = mesh_to_ply(
            name,
            final_binning,
            mesh_gui.iso.value,
            mesh_gui.keep.value,
            volume=vol,
            window=get_window(name),
            area=OBJECTS["area"],
            save_as=save_as,
            selection=(discarded, OBJECTS["sizes"]),
            smoothing=mesh_gui.smoothing.value,
            offset=off,
            protect=OBJECTS.get("protect"),
            extra=dict(crop_box=list(box) if box else None, source="mesh GUI"),
        )

        show_info(f"Written {path.name}")

        amber_ply = MESH_DIR / f"{SCAN_NAME}_amber.ply"

        why = amber_out_of_date() if save_as == "incluse" else None

        if save_as == "incluse" and not in_amber():
            print(f"[PLY] {SCAN_NAME} is not in amber: no amber PLY")
        elif save_as == "incluse" and (amber == "always" or (amber == "if missing" and why)):
            print(f"[PLY] amber: " + ("box" if amber_choice()["mode"] == "box" else f"from the scan, iso {amber_iso()}")
                  + f" ({why or 'always'})")
            show_info("Writing the amber PLY as chosen in the review. See the terminal.")
            try:
                write_default_amber()
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"[PLY] amber FAILED ({e}). The inclusion PLY is written. Try saving the amber by hand.")
                show_info(f"Amber PLY failed: {e}")
                close_after = False
        elif save_as == "incluse" and amber == "if missing":
            print(f"[PLY] amber kept: {amber_ply.name} exists and matches the choice (choose 'always' to rewrite it)")

        # Save and exit with the amber shown: the inclusion is written too (with its own last settings here)
        if save_as == "amber" and not WRITE["amber_only"]:
            ok, why = inclusion_current(inclusion_volume())
            if ok:
                print(f"[PLY] {why}: kept")
            else:
                volume = inclusion_volume()
                print(f"[PLY] {why}: writing the inclusion too ({volume}, settings last used here)")
                show_info(f"Amber written. Now writing the inclusion ({volume}), see the terminal.")
                # switching the volume restores its iso / keep / binning / paint (as when chosen by hand)
                mesh_gui.volume.value = volume
                return write_mesh(final_binning=FINAL_BINNING["incluse"], save_as="incluse", amber="no",
                                  no_amber=False, close_after=close_after)

        # both PLYs (or the inclusion of a scan not in amber) written by hand: the round trip counts the scan as
        # done (the batch then leaves it alone)
        missing = [n for n in needed_meshes() if not (MESH_DIR / f"{SCAN_NAME}_{n}.ply").exists()]
        if missing and not WRITE["amber_only"]:
            print(f"[GUI] window stays open: no {' / '.join(missing)} PLY yet")

        if not missing:

            status = mesh_status.read_status(BASE_PATH, SCAN_NAME)

            if status.get("state") != "done":
                mesh_status.update_status(BASE_PATH, SCAN_NAME, state="done",
                                          note="both PLYs written in the mesh GUI")
                print(f"[STATUS] {SCAN_NAME}: done (both PLYs written in the mesh GUI)")

            # finished: nobody is editing it any more
            if status.get("editing"):
                mesh_status.release_editing(BASE_PATH, SCAN_NAME)

            # the window closes itself (after this button's work; paint is saved after napari.run)
            if close_after:
                print(f"[GUI] {SCAN_NAME}: both PLYs written, closing the window")
                from qtpy.QtCore import QTimer
                QTimer.singleShot(1500, viewer.close)

    def remember_gui_amber(final_binning):
        """The GUI's amber iso / keep / smoothing (and the PLY binning) as the scan's amber settings."""

        gui = dict(binning=int(final_binning), keep=int(mesh_gui.keep.value),
                   smoothing=int(mesh_gui.smoothing.value))
        set_amber_choice("scan", by="mesh GUI", iso=int(mesh_gui.iso.value), gui=gui)
        print(f"[AMBER] {SCAN_NAME}: amber settings saved: iso {mesh_gui.iso.value}, bin {final_binning}, keep "
              f"{gui['keep']}, smoothing {gui['smoothing']} (used for every amber PLY of this scan from now on)")

    # save the amber without closing the window (Save and exit closes it once both PLYs exist)
    @magicgui(
        call_button="Save amber",
    )
    def save_amber():

        name = mesh_gui.volume.value

        if MESH_NAME_OF.get(name) != "amber":
            show_info("Choose amber_mask first and set its iso with Update preview. Then save the amber.")
            return

        if not in_amber():
            show_info("This scan is marked 'not in amber'. Untick 'scan not in amber' first.")
            return

        WRITE["amber_only"] = True
        try:
            write_mesh(final_binning=FINAL_BINNING["amber"] if write_mesh.save_as.value != "amber"
                       else write_mesh.final_binning.value,
                       save_as="amber", amber=write_mesh.amber.value, no_amber=False, close_after=False)
        finally:
            WRITE["amber_only"] = False

    @write_mesh.no_amber.changed.connect
    def _no_amber_changed(value):
        if value:
            set_amber_choice("none", by="mesh GUI")
            print(f"[AMBER] {SCAN_NAME}: not in amber, only the inclusion PLY")
        else:
            set_amber_choice("scan", by="mesh GUI")
            print(f"[AMBER] {SCAN_NAME}: in amber again (amber from the scan, iso {amber_iso()})")

    @write_mesh.save_as.changed.connect
    def _save_as_changed(save_as):
        write_mesh.final_binning.value = FINAL_BINNING.get(save_as, 2)

    # paint mode: "Painting done" marks the scan and opens the next one (after napari.run)
    NEXT_SCAN = []

    @magicgui(
        call_button="Painting done, next scan",
    )
    def painting_done():

        if not (remove_layer.data > 0).any() and sheet_mode() not in ("manual", "auto") and not BUBBLES_FILE.exists():
            show_info("Nothing painted yet. Paint the connection in the 'remove' layer, "
                      "or tick 'remove flat sheets' and press Update preview.")
            return

        current_area()

        mesh_status.update_status(BASE_PATH, SCAN_NAME, state="painted", note="painted in make_meshes")

        print(f"[PAINT] {SCAN_NAME} marked as painted, the next mesh_batch.py run redoes its sweep")

        NEXT_SCAN.append(True)

        viewer.close()

    # paint mode: this scan needs more than painting (or is empty): flagged (red in the launcher), on to the next one
    @magicgui(
        call_button="Flag this scan, next scan",
        reason={"label": "reason"},
    )
    def put_on_hold(reason="needs extra work"):

        # a painted area so far is kept for later
        if (remove_layer.data > 0).any():
            current_area()

        mesh_status.set_on_hold(BASE_PATH, [SCAN_NAME], reason.strip() or "flagged")

        print(f"[PAINT] {SCAN_NAME} flagged ({reason.strip()}). Unflag it in the launcher "
              "with Flag / Unflag.")

        NEXT_SCAN.append(True)

        viewer.close()

    # review mode: the iso set here becomes the accepted one
    @magicgui(
        call_button="Use this iso and return to the review",
    )
    def use_iso():

        volume = mesh_gui.volume.value

        if volume not in PAINT_VOLUMES:
            show_info(f"{volume} is not an inclusion volume. Choose one of {', '.join(PAINT_VOLUMES)}.")
            return

        # a painted remove area is saved and used for the PLY
        current_area()

        iso, binning, keep = mesh_gui.iso.value, mesh_gui.binning.value, mesh_gui.keep.value

        mesh_status.update_status(
            BASE_PATH, SCAN_NAME, state="ok", note=f"iso {iso} chosen in the mesh GUI",
            iso=iso, binning=binning, keep=keep, volume=volume, proposed_by="mesh GUI",
            painted=hand_removed(),
            sheets=sheet_mode() in ("manual", "auto"),
        )

        print(f"[REVIEW] {SCAN_NAME}: iso {iso} ({volume}, bin {binning}, keep {keep}) accepted, "
              "the next mesh_batch.py run writes the PLYs")

        viewer.close()

    @magicgui(
        call_button="Clear painted area",
    )
    def clear_paint():
        """Removes all painting of this scan (layer 'remove', the interpolated 'remove area' and the saved file)."""

        from qtpy.QtWidgets import QMessageBox

        labels_file, axes_file = paint_files(PAINT["kind"])

        if not (remove_layer.data > 0).any() and not labels_file.exists():
            show_info("Nothing painted")
            return

        answer = QMessageBox.question(
            None, "inclusio – clear painted area",
            f"Remove all {PAINT['kind']} painting of {SCAN_NAME}? This also deletes {labels_file.name}. "
            f"The {'inclusion' if PAINT['kind'] == 'amber' else 'amber'} paint stays.\n"
            "The sheet filter is separate. Untick 'remove flat sheets' to turn it off.")

        if answer != QMessageBox.Yes:
            return

        remove_layer.data = np.zeros_like(remove_layer.data)
        paint_axes[...] = 0
        labels_file.unlink(missing_ok=True)
        axes_file.unlink(missing_ok=True)

        if "remove area" in viewer.layers:
            viewer.layers.remove("remove area")

        # the next preview selects again (and the crop box is made without the paint)
        OBJECTS.clear()
        FOCUS.clear()

        print(f"[REMOVE] painted area of {SCAN_NAME} cleared")
        show_info("Painted area cleared. Press Update preview to see the result.")

    def slices_view():
        """Back to the 2D slices: Show mesh hid the slice layers (they would cover the mesh in 3D), so a switch
        to 2D alone would show a black view. Surfaces hidden, slice layers shown."""

        viewer.dims.ndisplay = 2

        for layer in viewer.layers:
            layer.visible = type(layer).__name__ != "Surface"

        if "binned" not in viewer.layers:
            show_info("No slices yet. Press Update preview first.")

    def brush(label):

        slices_view()
        viewer.layers.selection.active = remove_layer
        remove_layer.visible = True
        remove_layer.selected_label = label
        remove_layer.n_edit_dimensions = BRUSH_DIMENSIONS
        remove_layer.mode = "paint"
        show_info(("AMBER paint. " if PAINT["kind"] == "amber" else "")
                  + "Paint " + ("REMOVE (magenta) over the connection to cut." if label == PAINT_REMOVE
                              else "PROTECT (green) over parts that must stay. Nothing removes them, and "
                                   "pieces touching them are always kept.")
                  + f" Each click paints a ball through {remove_layer.brush_size} slices. Slices in between "
                    "are filled. Then press Update preview.")

    @magicgui(call_button="Brush: remove (magenta)")
    def brush_remove():
        brush(PAINT_REMOVE)

    @magicgui(call_button="Brush: protect (green)")
    def brush_protect():
        brush(PAINT_PROTECT)

    @magicgui(call_button="Remove a bubble")
    def pick_bubble():
        """The next click picks an air bubble stuck to the animal: on the mesh in 3D (after Show mesh), or into its
        cut on a slice in 2D."""

        if mesh_gui.volume.value not in PAINT_VOLUMES:
            show_info("Bubbles can only be removed from the inclusion volumes: bottomhat, tophat, incluse_mask.")
            return

        BUB["pick"] = True
        BUB["centre"] = False
        hide_crosshair()
        remove_layer.mode = "pan_zoom"

        if viewer.dims.ndisplay == 3 and "mesh" in viewer.layers:
            show_info("Click on the bubble in the 3D view")
            print("[BUBBLE] waiting for a click on a bubble (3D)")
        else:
            slices_view()
            show_info("Click into the bubble on a slice, not on the animal. Or press Show mesh first "
                      "and click it in 3D.")
            print("[BUBBLE] waiting for a click into a bubble (slice)")

    def seed_on_mesh(position, direction):
        """Remove-grid cell just inside the kept object (the mesh shown is made from it) where the line of sight
        through a 3D click first enters it. None if it misses."""

        kept = OBJECTS.get("kept")

        if kept is None:
            return None

        b, off = OBJECTS["binning"], np.asarray(OBJECTS["offset"], np.float64)

        d = np.asarray(direction, np.float64)
        d /= np.linalg.norm(d)

        reach = float(np.linalg.norm(np.asarray(kept.shape) * b)) + float(np.linalg.norm(position))
        t = np.arange(-reach, reach, 0.5 * b)
        points = np.asarray(position, np.float64)[None, :] + t[:, None] * d[None, :]

        idx = np.round((points - off - (b - 1) / 2.0) / b).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < np.asarray(kept.shape)), axis=1)

        hit = np.zeros(len(t), bool)
        hit[inside] = kept[tuple(idx[inside].T)] > 0

        first = np.flatnonzero(hit)

        if not len(first):
            return None

        start = first[0]
        stop = start + (np.flatnonzero(~hit[start:])[0] if (~hit[start:]).any() else len(hit) - start)

        # just behind the surface where the line enters (bubble and animal are one object: the middle of the
        # stretch inside would lie in the animal): BUBBLE_CLICK_DEPTH unbinned voxels in, at most half the stretch
        steps = min(int(BUBBLE_CLICK_DEPTH / (0.5 * b)) + 1, max(0, (stop - start - 1) // 2))
        centre = idx[start + steps] * b + (b - 1) / 2.0 + off

        return tuple(int(np.clip(c // REMOVE_BINNING, 0, n - 1)) for c, n in zip(centre, remove_shape))

    @magicgui(call_button="Remove slab at the shown slice")
    def remove_slab():
        """Adds a slab of 'slab height' slices centred on the slice shown (along the axis being sliced) to 'remove
        slices' and updates the preview (e.g. for noise in the bottom slices)."""

        if mesh_gui.volume.value not in PAINT_VOLUMES:
            show_info("Slices can only be removed from the inclusion volumes: " + ", ".join(PAINT_VOLUMES) + ".")
            return

        if viewer.dims.ndisplay != 2 or not viewer.dims.not_displayed:
            show_info("Go to a 2D slice first. The slab is centred on the shown slice.")
            return

        axis = int(viewer.dims.not_displayed[0])
        n = volume_shape(mesh_gui.volume.value)[axis]
        height = int(mesh_gui.slab_height.value)
        start = int(round(viewer.dims.point[axis] - height / 2.0))
        start, end = max(0, start), min(n, start + height)

        if end <= start:
            show_info("The shown slice is outside the volume")
            return

        slabs = gui_slabs() + [[axis, start, end]]
        mesh_gui.slabs.value = format_slabs(slabs)
        print(f"[SLABS] slab {SLAB_AXES[axis]} {start}-{end} added (shown slice {viewer.dims.point[axis]:.0f})")
        show_info(f"Slices {SLAB_AXES[axis]} {start}-{end} removed. Updating the preview.")
        mesh_gui()

    @magicgui(call_button="Undo last bubble")
    def undo_bubble():

        labels = bubble_labels()

        if not labels.any():
            show_info("No bubbles removed")
            return

        last = int(labels.max())
        labels[labels == last] = 0
        save_bubbles(labels)
        show_bubbles()
        OBJECTS.clear()
        FOCUS.clear()
        print(f"[BUBBLE] bubble {last} put back")
        if viewer.dims.ndisplay == 3 and "mesh" in viewer.layers:
            show_mesh()
        else:
            mesh_gui()

    @magicgui(call_button="Set cylinder centre")
    def pick_centre():
        """The next click on a z slice sets the cylinder centre fields."""

        BUB["centre"] = True
        BUB["pick"] = False
        remove_layer.mode = "pan_zoom"
        slices_view()
        viewer.dims.order = tuple(range(viewer.dims.ndim))   # slicing along z: the click gives y and x
        y, x = (float(c) for c in viewer.cursor.position[-2:])
        draw_crosshair(y, x)
        show_info("Click on the cylinder's centre on a slice")
        print("[CYLINDER] waiting for a click on the centre (slice)")

    def crosshair_shapes(y, x):
        """Lines through (y, x) across the whole slice, plus the cut circle if a radius is set."""

        # the slice's extent from the data layers (not the crosshair itself: it would grow with every move)
        boxes = [l.extent.world[:, -2:] for l in viewer.layers if l is not CROSS.get("layer")]
        if boxes:
            y0, x0 = np.min([b[0] for b in boxes], axis=0)
            y1, x1 = np.max([b[1] for b in boxes], axis=0)
        else:
            y0, x0, y1, x1 = y - 1, x - 1, y + 1, x + 1
        shapes = [np.array([[y, x0], [y, x1]]), np.array([[y0, x], [y1, x]])]
        types = ["line", "line"]
        radius = mesh_gui.cylinder.value
        if radius:
            angles = np.linspace(0, 2 * np.pi, 181)[:-1]
            shapes.append(np.stack([y + radius * np.sin(angles), x + radius * np.cos(angles)], axis=1))
            types.append("polygon")
        return shapes, types, max(y1 - y0, x1 - x0)

    def draw_crosshair(y, x):
        """Show the crosshair at (y, x) (a 2D shapes layer: shown on every slice)."""

        shapes, types, width = crosshair_shapes(y, x)
        layer = CROSS.get("layer")
        if layer is None or layer not in viewer.layers:
            active = viewer.layers.selection.active
            layer = viewer.add_shapes(shapes, shape_type=types, name="centre crosshair", ndim=2,
                                      edge_color=CROSSHAIR_COLOUR, face_color="transparent",
                                      edge_width=width * CROSSHAIR_WIDTH_SHARE, opacity=0.9)
            CROSS["layer"] = layer
            if active is not None:
                viewer.layers.selection.active = active      # keep the paint layer selected
            return
        layer.data = []
        layer.add(shapes, shape_type=types, edge_color=CROSSHAIR_COLOUR, face_color="transparent",
                  edge_width=width * CROSSHAIR_WIDTH_SHARE)
        layer.visible = True

    def hide_crosshair():
        layer = CROSS.get("layer")
        if layer is not None and layer in viewer.layers:
            viewer.layers.remove(layer)
        CROSS["layer"] = None

    def crosshair_move(viewer_, event):
        """Mouse move while picking the centre: the crosshair follows."""

        if not BUB.get("centre"):
            if CROSS.get("layer") is not None:
                hide_crosshair()
            return
        if viewer.dims.ndisplay != 2:
            return
        y, x = (float(p) for p in event.position[-2:])
        draw_crosshair(y, x)

    def centre_click(viewer_, event):
        """Mouse press while picking the centre: its y, x go into the cylinder centre fields."""

        if not BUB.get("centre") or event.type != "mouse_press":
            return

        BUB["centre"] = False
        hide_crosshair()

        if viewer.dims.ndisplay != 2:
            show_info("Click on a 2D slice. Press 'Set cylinder centre' again.")
            return

        y, x = (float(p) for p in event.position[-2:])
        mesh_gui.cylinder_y.value, mesh_gui.cylinder_x.value = round(y), round(x)
        print(f"[CYLINDER] centre set by click: y {round(y)}, x {round(x)}")

        if not mesh_gui.cylinder.value:
            show_info(f"Centre set to y {round(y)}, x {round(x)}. Now set 'cut outside radius' and press "
                      "Update preview.")
            return

        show_info(f"Centre set to y {round(y)}, x {round(x)}. Updating the preview.")

        # after napari has handled this click (see bubble_click)
        from qtpy.QtCore import QTimer
        QTimer.singleShot(0, mesh_gui)

    def bubble_click(viewer_, event):
        """Mouse press while picking: the bubble around that point goes into the remove area."""

        if not BUB["pick"] or event.type != "mouse_press":
            return

        BUB["pick"] = False

        position = np.asarray(event.position[-3:], np.float64)
        in_3d = viewer.dims.ndisplay == 3

        if in_3d:
            seed = seed_on_mesh(position, np.asarray(event.view_direction[-3:], np.float64))
            if seed is None:
                show_info("The click missed the object. Press 'Remove a bubble' again and click on the mesh.")
                print("[BUBBLE] 3D click missed the object")
                return
        else:
            seed = tuple(int(np.clip(p // REMOVE_BINNING, 0, n - 1)) for p, n in zip(position, remove_shape))

        # the work runs after napari has handled this click: done inside the mouse event, napari misses the
        # release of the button and the 3D view can no longer be turned
        from qtpy.QtCore import QTimer
        QTimer.singleShot(0, lambda: remove_bubble_at(seed, in_3d))

    def remove_bubble_at(seed, in_3d):

        volume = mesh_gui.volume.value
        grid = get_volume(volume, REMOVE_BINNING)

        # what is removed already (paint, earlier bubbles, sheets) does not count as object
        sheets = current_sheets(grid, REMOVE_BINNING) if mesh_gui.sheets.value else None
        big = current_big_sheets(grid, REMOVE_BINNING) if mesh_gui.big_sheets.value else None
        exclude = combine_areas(current_area(), sheets, big, load_rims() if mesh_gui.sheet_rims.value else None)

        try:
            box, region = find_bubble(grid, mesh_gui.iso.value, seed, exclude)
        except ValueError as e:
            show_info(str(e))
            print(f"[BUBBLE] {e}")
            return

        labels = bubble_labels()
        label = int(labels.max()) + 1
        labels[box][region] = label
        save_bubbles(labels)
        show_bubbles()

        OBJECTS.clear()
        FOCUS.clear()

        print(f"[BUBBLE] bubble {label} removed ({int(region.sum()):,} cells of {REMOVE_BINNING}^3 voxels); "
              "'Undo last bubble' puts it back")
        if in_3d:
            # stay in 3D: the mesh again without the bubble
            show_info(f"Bubble {label} removed. Updating the mesh.")
            show_mesh()
        else:
            show_info(f"Bubble {label} removed. Updating the preview.")
            mesh_gui()

    viewer.mouse_drag_callbacks.append(bubble_click)
    viewer.mouse_drag_callbacks.append(centre_click)
    viewer.mouse_move_callbacks.append(crosshair_move)

    show_bubbles()

    # the panel: the settings that matter on top (volume, binning, iso, keep, smoothing, final
    # binning, save as, Save and exit), the clean-up tools and the sheet filter in groups that fold away. The
    # magicgui widgets stay in their functions (their values are read there); only their rows move in Qt
    from qtpy.QtWidgets import QScrollArea, QFrame, QWidget, QVBoxLayout, QToolButton, QLabel, QSizePolicy
    from qtpy.QtCore import Qt as QtCore_Qt

    def row_of(w):
        """The Qt row of a magicgui parameter (label + field)."""
        ref = getattr(w, "_labeled_widget_ref", None)
        labeled = ref() if ref else None
        return (labeled or w).native

    def compact(w):
        layout = w.native.layout()
        if layout is not None:
            layout.setContentsMargins(4, 2, 4, 2)
            layout.setSpacing(3)

    @magicgui(call_button="Update preview")
    def apply_cleanup():
        mesh_gui()

    @magicgui(call_button="Update preview")
    def apply_sheets():
        mesh_gui()

    @magicgui(call_button="Update preview")
    def apply_big_sheets():
        mesh_gui()

    @magicgui(call_button="Update preview")
    def apply_paint():
        mesh_gui()

    def group(title, rows, widgets, open_, note=None):
        """A titled group that folds away: rows = parameter rows taken out of their function, widgets = whole
        magicgui functions (buttons), note = a hint line on top."""

        box = QWidget()
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(0, 6, 0, 0)
        box_layout.setSpacing(2)

        header = QToolButton()
        header.setText(title)
        header.setCheckable(True)
        header.setChecked(open_)
        header.setArrowType(QtCore_Qt.DownArrow if open_ else QtCore_Qt.RightArrow)
        header.setToolButtonStyle(QtCore_Qt.ToolButtonTextBesideIcon)
        header.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        box_layout.addWidget(header)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(10, 0, 0, 0)
        body_layout.setSpacing(3)
        if note:
            hint = QLabel(note)
            hint.setWordWrap(True)
            hint.setStyleSheet("color: #E3B23C; padding: 2px 4px;")
            body_layout.addWidget(hint)
        for r in rows:
            body_layout.addWidget(row_of(r))
        for w in widgets:
            compact(w)
            body_layout.addWidget(w.native)
        body.setVisible(open_)
        box_layout.addWidget(body)

        def toggle(checked):
            body.setVisible(checked)
            header.setArrowType(QtCore_Qt.DownArrow if checked else QtCore_Qt.RightArrow)

        header.toggled.connect(toggle)

        return box

    # main: volume, binning, iso, keep, smoothing, crop + Update preview; then final binning, save as + Save and exit
    main = [mesh_gui, write_mesh, save_amber, show_mesh, sculpt, render_button]

    if PAINT_MODE:
        main += [painting_done, put_on_hold]

    if REVIEW_MODE:
        main.insert(1, use_iso)

    for w in main:
        compact(w)

    # brushes in their own group, with the reminder that napari paints into the selected layer
    paint_group = group(
        "Paint",
        [],
        [brush_remove, brush_protect, clear_paint, apply_paint],
        open_=REMOVE_FILE.exists() or AMBER_REMOVE_FILE.exists(),
        note="Paint goes into the layer 'remove', or 'remove (amber)' for amber_mask. The brush buttons select "
             "it. Green protects: it is never removed, and pieces touching it are always kept.",
    )

    cleanup = group(
        "Bubbles, cylinder cut, slices",
        [mesh_gui.cylinder, mesh_gui.cylinder_y, mesh_gui.cylinder_x, mesh_gui.slabs, mesh_gui.slab_height],
        [pick_centre, pick_bubble, undo_bubble, remove_slab, apply_cleanup],
        open_=bool(mesh_gui.cylinder.value) or BUBBLES_FILE.exists() or SLABS_FILE.exists(),
    )

    sheet_group = group(
        "Sheet filter",
        [mesh_gui.sheets, mesh_gui.sheet_scale, mesh_gui.sheet_flatness, mesh_gui.sheet_more,
         mesh_gui.sheet_rims, mesh_gui.sheet_rim_reach],
        [apply_sheets],
        open_=bool(mesh_gui.sheets.value) or bool(mesh_gui.sheet_rims.value),
    )

    big_sheet_group = group(
        "Big flat sheets (experimental)",
        [mesh_gui.big_sheets, mesh_gui.big_sheet_size],
        [apply_big_sheets],
        open_=bool(mesh_gui.big_sheets.value),
        note="Finds big flat sheets without painting and takes them off the animal. Removed parts are orange. "
             "Strips left along legs need the remove brush. Works with or instead of the sheet filter above.",
    )

    inner_widget = QWidget()
    inner_layout = QVBoxLayout(inner_widget)
    inner_layout.setContentsMargins(0, 0, 0, 0)
    inner_layout.setSpacing(6)

    for w in main:
        inner_layout.addWidget(w.native)

    inner_layout.addWidget(paint_group)
    inner_layout.addWidget(cleanup)
    inner_layout.addWidget(sheet_group)
    inner_layout.addWidget(big_sheet_group)
    inner_layout.addStretch(1)

    # compact and scrollable: with all the buttons the panel is taller than a laptop screen and napari cannot
    # make the window smaller; magicgui's own scrollable= is lost when napari docks it
    # number fields (a minimum above the first digit, e.g. 50 for "300" in "min sheet size", makes Qt correct
    # the "3" while typing, so the minimums of the sheet fields are 1 / 0): "." as the
    # decimal point whatever the session's language (a German locale would show and expect "0,10")
    from qtpy.QtWidgets import QAbstractSpinBox
    from qtpy.QtCore import QLocale
    for spin in inner_widget.findChildren(QAbstractSpinBox):
        spin.setLocale(QLocale.c())

    panel = QScrollArea()
    panel.setWidget(inner_widget)
    panel.setWidgetResizable(True)
    panel.setFrameShape(QFrame.NoFrame)
    panel.setMinimumWidth(inner_widget.sizeHint().width() + 20)

    viewer.window.add_dock_widget(
        panel,
        area="right",
        name="Mesh"
    )

    if PAINT_MODE or REVIEW_MODE:
        # straight to the preview with the iso of the review
        mesh_gui()

    print()
    print("==================================================")
    print(f"MESHES {SCAN_NAME}")
    print("'Update preview' loads the volume. The first time per volume takes a while.")
    print("Start at bin 5 and tune iso and keep. 'Show mesh' shows it in 3D.")
    print("'Render full resolution' saves a still image of that view from the full mesh.")
    print("'Save and exit' writes the PLY at the final binning.")
    print("Remove debris: select the 'remove' layer and paint over the connection")
    print("in a few slices. Slices in between are interpolated.")
    if PAINT_MODE:
        print("PAINT MODE: check with 'Update preview' that the debris is grey,")
        print("then press 'Painting done, next scan'.")
    if REVIEW_MODE:
        print("REVIEW: try isos with 'Update preview', then press 'Use this iso'. Closing the window decides nothing.")
    print("==================================================")
    print()

    napari.run()

    # strokes painted after the last preview were only in the window: saved now
    try:
        labels = remove_layer.data
        if labels.any() or paint_files(PAINT["kind"])[0].exists():
            if save_remove(labels, paint_axes, PAINT["kind"]):
                print(f"[REMOVE] painted area saved on closing ({paint_files(PAINT['kind'])[0].name})")
            else:
                print("[REMOVE] painted area unchanged since the last save")
    except Exception as e:
        print(f"[REMOVE] could not save the painted area on closing: {type(e).__name__}: {e}")

    if NEXT_SCAN:
        # a fresh process for the next scan (frees the memory of this one)
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), "--paint"]
                 + ([",".join(PAINT_ONLY)] if PAINT_ONLY else []))
