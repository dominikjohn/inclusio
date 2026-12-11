"""
inclusio steps 3-5 (look previews, renders, splats) for several scans (started by the launcher, or by hand on max-hzgg014):

    python splat_batch.py step=look scans=a,b        look previews of the inclusion (look_preview.py); then the
                                                     look is chosen in look_review.py
    python splat_batch.py step=render scans=a,b      renders the saved PLYs (Blender, render_views.py); scans
                                                     without a chosen look are left out
    python splat_batch.py step=splat scans=a,b       trains the splats (Spirula, train_splats.py, both GPUs)
    python splat_batch.py step=both scans=a,b        render, then splats (per scan)

Comparison renders (other settings, own folder, the normal renders and splats are not touched):

    python splat_batch.py step=both scans=a test=3072px_2048s size=3072 samples=2048 [views= format= variants=]
        -> processed/<scan>/segmentation/splat_tests/<test>/ (render, then splats; View splats offers them)

The scans are done one after the other. Settings come from the shared settings of the beamtime
(launcher Settings, processed/ambcat_mesh_settings.json), defaults below. Per scan in
processed/<scan>/segmentation/splat/: one folder per variant (images, transforms.json, points3D.ply),
runs/ (Spirula), and the splats <scan>_inclusion.ply and <scan>_amber_with_inclusion.ply.
The inclusion's subsurface value (its look: dark .. waxy) is chosen per scan in processed/<scan>/segmentation/look/
(look.json: previews, proposal, choice).
"""

from pathlib import Path

import os
import sys
import json
import time
import subprocess

import mesh_status as ms
import blender_shader
import look_rule

# ============================================================
# CONFIG
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

TOOLS_DIR = Path("/asap3/petra3/gpfs/common/p05/micro_phase/ambcat-tools")

# comparison renders with other settings, one folder per test name
TESTS_DIR_NAME = "splat_tests"

# look previews and the chosen subsurface value of a scan (segmentation/look/look.json)
LOOK_DIR_NAME = "look"

# settings a comparison render may change (argument -> shared setting)
TEST_OVERRIDES = {"views": "render_views", "size": "render_size", "samples": "render_samples", "format": "render_format",
                  "geometry": "render_geometry", "transparent_glass": "render_transparent_glass",
                  "profile": "render_profile"}

# defaults of the shared settings (launcher Settings: RENDERING, SPLATS)
DEFAULTS = dict(
    render_views=200,
    # 3072 px = about 1 voxel per pixel for the inclusion (quality clearly better than 1024 px in a comparison
    # render); 512 samples with adaptive sampling 0.04
    render_size=3072,
    render_samples=512,
    # exr: linear light, Spirula turns it into screen colours with its ACES curve, like Blender's ACES view
    # (png only suits looks Spirula can reproduce; it has no AgX)
    render_format="exr",
    # depth and normal maps of both variants (render_views geometry=1,
    # blender_shader.GEOMETRY_MAPS) for Spirula's depth / normal loss; on by default for testing: only scans
    # rendered with the setting on get them, scans already rendered without maps stay as they are
    # (geometry_for; Render again gives them maps)
    render_geometry=True,
    # render / splat setup (render_views.PROFILES, train_splats.PROFILES; "" = the normal one); used for
    # comparison renders: v2 = render setup v2 (a test on top of rendered and unrendered scans)
    render_profile="",
    # Blender's transparent glass on the amber variant: the background seen through the amber becomes transparency
    # (off: the refracted environment shows, amber-coloured; on makes the look-through grey, over Spirula's black
    # even darker); changing it renders the amber again
    render_transparent_glass=False,
    # look previews (look_preview.py): subsurface values (reference-scene units; typically 0.001 .. 0.003),
    # cameras per value, image size, samples; 0.005 .. 0.02 widen the range
    look_values=[0.001, 0.0015, 0.002, 0.0025, 0.003, 0.005, 0.01, 0.015, 0.02],
    look_views=3,
    look_size=512,
    look_samples=64,
    splat_preset="synthetic",
    splat_quality="high",
    splat_iterations=0,
    # with depth / normal maps: Spirula's weights (its default when depth maps are switched on: 0.05; normals 0.01)
    splat_depth_weight=0.05,
    splat_normal_weight=0.01,
    blender_path=str(TOOLS_DIR / "blender-5.2.2-linux-x64" / "blender"),
    # on the GPU cluster (launcher checkbox "on the GPU cluster", cluster.py): partition, GPU type
    # (Maxwell: node features, as for mobato), time limit and memory per scan, scans at the same time
    cluster_partition="allgpu",
    cluster_constraint="A100|H100",
    cluster_time="1-00:00:00",
    cluster_memory="128G",
    cluster_parallel=8,
)

# variant -> meshes it needs (amber_with_inclusion only if there is an amber PLY)
VARIANTS = {
    "inclusion": ("incluse",),
    "amber_with_inclusion": ("incluse", "amber"),
}

# ============================================================
# STAGE OF A SCAN (after its PLYs are written)
# ============================================================

def settings(base_path):

    shared = ms.read_settings(base_path)

    return {k: shared.get(k, v) for k, v in DEFAULTS.items()}


def mesh_dir(base_path, scan):

    return Path(base_path) / "processed" / scan / "segmentation" / "mesh"


def splat_dir(base_path, scan, test=None):
    """splat/ (normal), or splat_tests/<test>/ for a comparison render."""

    segmentation = Path(base_path) / "processed" / scan / "segmentation"

    return segmentation / TESTS_DIR_NAME / test if test else segmentation / "splat"


def tests_of(base_path, scan):
    """Names of the comparison renders of this scan that have splats, oldest first."""

    folder = Path(base_path) / "processed" / scan / "segmentation" / TESTS_DIR_NAME

    if not folder.is_dir():
        return []

    tests = [d for d in folder.iterdir() if d.is_dir() and any(d.glob(f"{scan}_*.ply"))]

    return [d.name for d in sorted(tests, key=lambda d: d.stat().st_mtime)]


def look_dir(base_path, scan):

    return Path(base_path) / "processed" / scan / "segmentation" / LOOK_DIR_NAME


def read_look(base_path, scan):
    """look.json of the scan ({} without previews)."""

    try:
        return json.loads((look_dir(base_path, scan) / "look.json").read_text())
    except (OSError, ValueError):
        return {}


def write_look(base_path, scan, look):

    path = look_dir(base_path, scan) / "look.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(look, indent=1))
    os.replace(tmp, path)


def chosen_subsurface(base_path, scan):
    """The scan's chosen subsurface value, None if not chosen yet."""

    value = read_look(base_path, scan).get("chosen")

    return None if value is None else float(value)


def choose_look(base_path, scan, value, how="look review"):
    """Saves the chosen subsurface value (renders made with another one are redone)."""

    look = read_look(base_path, scan)
    look.update(chosen=float(value), chosen_by=os.environ.get("USER", "?"), chosen_how=how,
                chosen_at=time.strftime("%Y-%m-%d %H:%M"), proposed_then=look_rule.propose(look))
    write_look(base_path, scan, look)


def mesh_signature(ply):
    """[size, modification time] of a PLY: changes whenever the PLY is written again."""

    try:
        st = Path(ply).stat()
    except OSError:
        return None

    return [st.st_size, int(st.st_mtime)]


def look_previews_current(base_path, scan):
    """Look previews exist and were made with the current inclusion shader and the current inclusion PLY
    (previews without a recorded PLY count as current)."""

    look = read_look(base_path, scan)
    shader = json.loads(json.dumps(blender_shader.fingerprint(("incluse",))))

    if "mesh" in look and look["mesh"] != mesh_signature(mesh_dir(base_path, scan) / f"{scan}_incluse.ply"):
        return False

    return bool(look.get("luma")) and look.get("shader") == shader


def forget_look(base_path, scan, why="reset"):
    """Deletes the scan's look (preview images and look.json with the choice). The next render makes new previews
    from the current meshes and the scan waits for 'Choose look' again (resetting a scan deletes its looks).
    True if there was one."""

    folder = look_dir(base_path, scan)

    images = list(folder.glob("look_*.png"))
    for f in images:
        f.unlink()

    path = folder / "look.json"

    # regenerable (the next render makes new previews, the look is chosen anew): deleted, no backup copies piling
    # up
    if path.exists():
        path.unlink()
        return True

    return bool(images)


PREVIOUS_DIR_NAME = "splat_previous"


def has_renders(base_path, scan):
    """splat/ holds anything (renders, photos or splats)."""

    folder = splat_dir(base_path, scan)

    return folder.is_dir() and any(folder.iterdir())


def render_again(base_path, scan, choose_look=True):
    """Start the scan's renders and splats over (e.g. to render an already rendered / splatted scan with
    another setting): splat/ moves to splat_previous/<time>/ (kept, not deleted: splats may be published), and with
    choose_look the look choice is dropped (previews kept), so the scan waits for 'Choose look' again, then 4 Render
    and 5 Splat. Returns (folder it moved to or None, the dropped look value or None)."""

    folder = splat_dir(base_path, scan)
    moved = None

    if has_renders(base_path, scan):
        moved = folder.parent / PREVIOUS_DIR_NAME / time.strftime("%Y-%m-%d_%H%M%S")
        moved.parent.mkdir(parents=True, exist_ok=True)
        os.replace(folder, moved)

    dropped = None

    if choose_look:
        look = read_look(base_path, scan)
        if look.get("chosen") is not None:
            dropped = float(look.pop("chosen"))
            look["previous_choice"] = dropped
            for key in ("chosen_by", "chosen_how", "chosen_at"):
                look.pop(key, None)
            write_look(base_path, scan, look)

    return moved, dropped


def variants_of(base_path, scan):
    """Variants this scan can have (amber_with_inclusion needs the amber PLY)."""

    meshes = mesh_dir(base_path, scan)

    # scan not in amber: no amber variant, even if an old amber PLY exists
    no_amber = ms.no_amber(base_path, scan)

    return [v for v, kinds in VARIANTS.items()
            if all((meshes / f"{scan}_{k}.ply").exists() for k in kinds)
            and not (no_amber and "amber" in kinds)]


def geometry_for(base_path, scan, s):
    """Depth / normal maps for this scan's renders: the setting, except that a scan already rendered without maps
    keeps its renders without them (maps are on by default for testing, rendered scans must not count
    as "to render" again; Render again moves the old renders aside and renders with maps)."""

    if not as_bool(s["render_geometry"]):
        return False

    for v in variants_of(base_path, scan):
        folder = splat_dir(base_path, scan) / v
        try:
            made_with = json.loads((folder / "render_settings.json").read_text())
        except (OSError, ValueError):
            continue
        if not made_with.get("geometry", False) and (folder / "images").is_dir() and any(
                e.name.startswith("view_") for e in os.scandir(folder / "images")):
            return False

    return True


def current_renders(base_path, scan, variant, views):
    """Images of this variant made with the current cameras and shader (render_views deletes the others)."""

    folder = splat_dir(base_path, scan) / variant

    try:
        made_with = json.loads((folder / "render_settings.json").read_text())
    except (OSError, ValueError):
        return 0

    # samples from the shared settings; renders without a recorded value count as made with them
    s = settings(base_path)

    # json round trip: the file holds lists where the fingerprint has tuples
    shader = json.loads(json.dumps(blender_shader.fingerprint(
        VARIANTS[variant], transparent_glass=as_bool(s["render_transparent_glass"]))))

    # renders without the environment photo (missing on that machine) are redone once it is there; only the amber
    # variant uses it
    photo = blender_shader.find_hdri() is not None if "amber" in VARIANTS[variant] else None

    samples = int(s["render_samples"])

    # renders without a recorded format are PNG; the inclusion's look as chosen for this scan
    if (made_with.get("views") != views or made_with.get("shader") != shader
            or made_with.get("subsurface") != chosen_subsurface(base_path, scan)
            or made_with.get("light_photo") != photo or made_with.get("samples", samples) != samples
            or made_with.get("format", "png") != s["render_format"]
            or made_with.get("geometry", False) != blender_shader.geometry_record(
                blender_shader.geometry_maps(variant, geometry_for(base_path, scan, s)))
            or not (folder / "images").is_dir()):
        return 0

    return sum(1 for e in os.scandir(folder / "images") if e.name.startswith("view_"))


def photos_done(base_path, scan, variant):
    """Preview photos of this variant there (render_views writes photos/photo_settings.json once all are made).
    Scans rendered without photos count as 'to render': 4 Render then makes only the photos
    (images complete, render_settings.json unchanged, so the splats stay current)."""

    try:
        made = json.loads((splat_dir(base_path, scan) / "photos" / "photo_settings.json").read_text())
    except (OSError, ValueError):
        return False

    return variant in made


def render_progress(base_path, scan, views):
    """(images done, images needed) over all variants, with the current cameras and shader."""

    variants = variants_of(base_path, scan)

    return sum(current_renders(base_path, scan, v, views) for v in variants), views * len(variants)


def stage(base_path, scan, views=None):
    """'previews' (no look chosen and no current look previews), 'look' (previews ready, the subsurface value is
    to be chosen), 'render' (renders missing or made with other cameras / shader / look), 'splat' (renders
    complete, splats missing or older than the renders) or 'splatted'. Previews and renders are separate
    steps."""

    variants = variants_of(base_path, scan)

    if not variants:
        return "render"

    if chosen_subsurface(base_path, scan) is None:
        return "look" if look_previews_current(base_path, scan) else "previews"

    if views is None:
        views = int(settings(base_path)["render_views"])

    if any(current_renders(base_path, scan, v, views) < views for v in variants):
        return "render"

    if not all(photos_done(base_path, scan, v) for v in variants):
        return "render"

    folder = splat_dir(base_path, scan)

    for v in variants:
        splat, renders = folder / f"{scan}_{v}.ply", folder / v / "render_settings.json"
        if not splat.exists() or splat.stat().st_mtime < renders.stat().st_mtime:
            return "splat"

    return "splatted"

# ============================================================
# RUNS
# ============================================================

def as_bool(value):
    """Settings and command line values: True, "1", "true", "yes" (comparison renders pass geometry=0/1)."""

    return value is True or str(value).lower() in ("1", "true", "yes")


def run(cmd):
    """Runs a command, its output goes straight through (launcher log pane). Returns the exit code."""

    print(f"[STEP] {' '.join(str(c) for c in cmd)}", flush=True)

    return subprocess.call([str(c) for c in cmd])


def look_preview(base_path, scan, s):
    """Previews of the inclusion at the look_values (look_preview.py): look.json with the proposal."""

    return run([
        s["blender_path"], "-b", "--python", SCRIPT_DIR.parent / "rendering" / "look_preview.py", "--",
        mesh_dir(base_path, scan),
        "values=" + ",".join(f"{float(v):g}" for v in s["look_values"]),
        f"views={int(s['look_views'])}", f"size={int(s['look_size'])}", f"samples={int(s['look_samples'])}",
        f"out={look_dir(base_path, scan)}",
    ])


def previews(base_path, scan, s, test=None, variants=None):
    """Look previews of the inclusion (step=look), unless current ones exist."""

    if not variants_of(base_path, scan):
        print(f"[STEP] {scan}: no saved inclusion PLY, no look previews")
        return 1

    if look_previews_current(base_path, scan):
        print(f"[STEP] {scan}: look previews are current already")
    else:
        code = look_preview(base_path, scan, s)
        if code != 0:
            return code

    print(f"[STEP] {scan}: look previews ready (proposed {look_rule.propose(read_look(base_path, scan))}). "
          "Next: Choose look, then 4 Render", flush=True)

    return 0


# render() without a chosen look: nothing done, the scan is left out (not failed; step=both skips its splats)
SKIPPED = "skipped"


def render(base_path, scan, s, test=None, variants=None):

    variants = [v for v in variants_of(base_path, scan) if not variants or v in variants]

    if not variants:
        print(f"[STEP] {scan}: no saved inclusion PLY, nothing to render")
        return 1

    subsurface = chosen_subsurface(base_path, scan)

    if subsurface is None and not test:
        # the look comes first (step=look, then Choose look): nothing rendered without it
        print(f"[STEP] {scan}: no look chosen yet: 3 Render look previews, Choose look, then 4 Render", flush=True)
        return SKIPPED

    if subsurface is None:
        # comparison render without a choice: the proposal, else the default
        subsurface = look_rule.propose(read_look(base_path, scan))

    return run([
        s["blender_path"], "-b", "--python", SCRIPT_DIR.parent / "rendering" / "render_views.py", "--",
        mesh_dir(base_path, scan),
        f"views={int(s['render_views'])}", f"size={int(s['render_size'])}",
        f"samples={int(s['render_samples'])}", f"format={s['render_format']}", f"variants={','.join(variants)}",
        f"out={splat_dir(base_path, scan, test)}", f"geometry={int(as_bool(s['render_geometry']) if test else geometry_for(base_path, scan, s))}",
        f"transparent_glass={int(as_bool(s['render_transparent_glass']))}",
    ] + ([f"subsurface={subsurface:g}"] if subsurface is not None else [])
      + ([f"profile={s['render_profile']}"] if s["render_profile"] else []))


def splat(base_path, scan, s, test=None, variants=None):

    variants = [v for v in variants_of(base_path, scan) if not variants or v in variants]

    cmd = [
        sys.executable, SCRIPT_DIR / "train_splats.py", splat_dir(base_path, scan, test),
        f"variants={','.join(variants)}", f"preset={s['splat_preset']}", f"quality={s['splat_quality']}",
        f"depth_weight={float(s['splat_depth_weight']):g}", f"normal_weight={float(s['splat_normal_weight']):g}",
    ]

    if s["render_profile"]:
        # the profile's own Spirula flags (iterations, quality, ...)
        cmd = cmd[:5] + [f"profile={s['render_profile']}"]
    elif int(s["splat_iterations"]):
        cmd.append(f"iterations={int(s['splat_iterations'])}")

    # cluster jobs: all GPUs of the node (1 to 4), not this machine's 0,1
    if os.environ.get("AMBCAT_SPLAT_GPUS"):
        cmd.append(f"gpus={os.environ['AMBCAT_SPLAT_GPUS']}")

    return run(cmd)

# ============================================================
# MAIN
# ============================================================

def main():

    args = dict(step="", scans="", beamtime="", test="", variants="", **{k: "" for k in TEST_OVERRIDES})

    for a in sys.argv[1:]:
        k, _, v = a.partition("=")
        if k not in args:
            print(__doc__)
            sys.exit(1)
        args[k] = v

    if args["step"] not in ("look", "render", "splat", "both") or not args["scans"]:
        print(__doc__)
        sys.exit(1)

    if any(args[k] for k in TEST_OVERRIDES) and not args["test"]:
        print("[STEP] other settings only with test=<name> (a comparison render, the normal renders stay)")
        sys.exit(1)

    # same beamtime as everything else (the choice in the launcher Settings, else make_meshes' default)
    import make_meshes as mm
    base_path = Path(args["beamtime"]) if args["beamtime"] else mm.BASE_PATH

    s = settings(base_path)
    scans = [x for x in args["scans"].split(",") if x]
    test = args["test"] or None
    variants = [v for v in args["variants"].split(",") if v] or None

    for k, key in TEST_OVERRIDES.items():
        if args[k]:
            s[key] = args[k]

    steps = ["render", "splat"] if args["step"] == "both" else [args["step"]]

    if test:
        print(f"[STEP] comparison render '{test}': "
              + ", ".join(f"{k}={s[key]}" for k, key in TEST_OVERRIDES.items()), flush=True)
        for scan in scans:
            folder = splat_dir(base_path, scan, test)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "test_settings.json").write_text(json.dumps(
                {**{k: s[key] for k, key in TEST_OVERRIDES.items()}, "variants": variants,
                 "started": time.strftime("%Y-%m-%d %H:%M")}, indent=1))

    print(f"[STEP] {args['step']} for {len(scans)} scan(s) of {base_path.name}: "
          + ", ".join(f"{k}={v}" for k, v in s.items() if any(k.startswith(x) for x in steps)), flush=True)

    failed, skipped = [], []
    t_start = time.time()
    run_step = {"look": previews, "render": render, "splat": splat}

    for i, scan in enumerate(scans):

        print(f"\n[STEP] [{i + 1}/{len(scans)}] {scan}: {args['step']}", flush=True)

        t0 = time.time()

        code = 0

        for step in steps:
            code = run_step[step](base_path, scan, s, test, variants)
            if code != 0:
                break

        if code == SKIPPED:
            skipped.append(scan)
        elif code != 0:
            failed.append(scan)
            print(f"[STEP] {scan}: FAILED (exit code {code})", flush=True)
        else:
            print(f"[STEP] {scan}: {args['step']} done in {(time.time() - t0) / 60:.1f} min", flush=True)

    print(f"\n[STEP] {args['step']} finished: {len(scans) - len(failed) - len(skipped)} of {len(scans)} scans in "
          f"{(time.time() - t_start) / 60:.0f} min" + (f", failed: {', '.join(failed)}" if failed else "")
          + (f", left out (no look chosen): {', '.join(skipped)}" if skipped else ""))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
