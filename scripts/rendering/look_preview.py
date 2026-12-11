"""
Look previews of a scan's inclusion: a few subsurface values side by side (reference shader: too small = dark and dull,
too big = pale and waxy, in between vibrant), for choosing its look before the long render (look_review.py).
Runs inside Blender (splat_batch.py step=render starts it for scans without a chosen look):

    blender -b --python look_preview.py -- <processed/<scan>/segmentation/mesh> [key=value ...]

    values=0.001,...,0.005,0.01,0.015,0.02  subsurface values (reference-scene units,
                    blender_shader.SPIDER_SUBSURFACE_VALUE)
    views=3         cameras per value (evenly around the inclusion)
    size=512        image width = height (pixels)
    samples=64      Cycles samples (denoised)
    out=            default: segmentation/look
    add=1           keep the previews there and render only the values not there yet, with their cameras, size
                    and samples (look_review.py "Preview more values"); all again if the shader changed since

Writes out/look_<value>_view<k>.png and out/look.json: values, views, image names, per value and view the
brightness of the inclusion ("luma", look_rule.py), per view the box around the inclusion over all values ("crop":
x0, y0, x1, y1 in pixels from the top left; the gallery shows only that part, the same for every value), the
thickness statistics of the inclusion, the shader fingerprint and the proposal (look_rule.propose). An existing
choice ("chosen") stays.
"""

from pathlib import Path

import sys
import json
import time

import numpy as np

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

sys.stdout.reconfigure(line_buffering=True)

import blender_preview as bp
import blender_shader
import look_rule
import render_views as rv

# ============================================================
# CONFIG
# ============================================================

DEFAULTS = dict(values="0.001,0.0015,0.002,0.0025,0.003,0.005,0.01,0.015,0.02", views=3, size=512, samples=64, out="", add=0)

# percentiles of the thickness kept in look.json (input for refining the proposal rule)
THICKNESS_PERCENTILES = (5, 10, 25, 50, 75, 90, 95)

# ============================================================
# MEASURES
# ============================================================

def measure(path):
    """(mean brightness: Rec. 709 luma of the stored values, 0..1, over the pixels the inclusion covers;
    box around them: x0, y0, x1, y1 from the top left) - (None, None) for an empty image."""

    image = bpy.data.images.load(str(path))
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    bpy.data.images.remove(image)

    px = px.reshape(-1, 4)
    inside = px[:, 3] > 0.5

    if not inside.any():
        return None, None

    # Blender's rows start at the bottom
    rows, cols = np.nonzero(inside.reshape(h, w)[::-1])
    box = [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]

    return float((px[inside, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean()), box


def thickness_stats(obj):
    """Thickness of the inclusion (blender_shader's raycast) in our units: percentiles, share at the ray length
    (no wall within reach), share above SPIDER_THICKNESS_MAX (full scattering)."""

    t = blender_shader.thickness_values(obj)

    return dict(
        percentiles={str(q): float(np.percentile(t, q)) for q in THICKNESS_PERCENTILES},
        mean=float(t.mean()),
        share_no_wall=float((t >= blender_shader.SPIDER_THICKNESS_RAY * 0.999).mean()),
        share_full=float((t >= blender_shader.SPIDER_THICKNESS_MAX).mean()),
        vertices=int(len(t)),
    )

# ============================================================
# MAIN
# ============================================================

def main():

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    if not argv or "=" in argv[0]:
        print(__doc__)
        raise SystemExit(1)

    mesh_dir = Path(argv[0]).resolve()
    args = dict(DEFAULTS)

    for a in argv[1:]:
        k, _, v = a.partition("=")
        if k not in args:
            raise SystemExit(f"[ERROR] unknown option {k}")
        args[k] = v

    values = [float(v) for v in str(args["values"]).split(",") if v]
    views, size, samples = int(args["views"]), int(args["size"]), int(args["samples"])
    out = Path(args["out"]) if args["out"] else mesh_dir.parent / "look"
    out.mkdir(parents=True, exist_ok=True)

    try:
        look = json.loads((out / "look.json").read_text())
    except (OSError, ValueError):
        look = {}

    shader = json.loads(json.dumps(blender_shader.fingerprint(("incluse",))))

    # adding values: the old previews stay (same cameras, size and samples), only new values are rendered
    # the inclusion PLY the previews are made from (previews of an older PLY are outdated)
    ply = next(mesh_dir.glob("*_incluse.ply"))
    st = ply.stat()
    mesh = [st.st_size, int(st.st_mtime)]

    keep = {}
    if int(args["add"]) and look.get("luma") and look.get("shader") == shader and look.get("mesh", mesh) == mesh:
        views, size, samples = int(look["views"]), int(look["size"]), int(look["samples"])
        keep = {float(v): v for v in look["values"]}
    elif int(args["add"]):
        # no previews or other shader: everything again, old and new values
        values += [float(v) for v in look.get("values", [])]

    values = sorted(set(values) | set(keep))
    todo = [v for v in values if v not in keep]

    bp.clear_scene()

    inclusion = rv.load_meshes(mesh_dir, kinds=("incluse",))["incluse"]
    scan = bp.scan_and_kind(next(mesh_dir.glob("*_incluse.ply")))[0]

    rv.setup_render(dict(rv.DEFAULTS, size=size, samples=samples, format="png"))

    centre, radius = rv.bounding_sphere([inclusion])
    poses, _ = rv.camera_poses(centre, radius, views)
    light = blender_shader.set_light(("incluse",), centre, radius)

    cam = rv.new_camera("look camera", size)
    bpy.context.scene.camera = cam

    t0 = time.time()
    stats = thickness_stats(inclusion)
    p = stats["percentiles"]
    print(f"[LOOK] {scan}: thickness median {p['50'] * 1000:.0f} voxels (25 %: {p['25'] * 1000:.0f}, 75 %: "
          f"{p['75'] * 1000:.0f}), {stats['share_full'] * 100:.0f} % full scattering, "
          f"{time.time() - t0:.0f} s; light {light}")

    # old previews (other values / sizes) go, unless they are kept
    for f in out.glob("look_*.png"):
        if not any(f.name.startswith(f"look_{keep[v]}_view") for v in keep):
            f.unlink()

    images = {keep[v]: look["images"][keep[v]] for v in keep}
    lumas = {keep[v]: look["luma"][keep[v]] for v in keep}
    crops = list(look.get("crop") or [None] * views) if keep else [None] * views

    print(f"[LOOK] {scan}: {len(todo)} values ({', '.join(f'{v:g}' for v in todo)}) x {views} views at {size} px"
          + (f", next to the {len(keep)} there" if keep else "")
          + " (the first image also prepares the scene for the GPU: can take a few minutes with a big inclusion)")

    for value in todo:

        blender_shader.set_subsurface(value)
        key = f"{value:g}"
        images[key], lumas[key] = [], []

        for k, (location, rotation) in enumerate(poses):
            name = f"look_{key}_view{k}.png"
            cam.location, cam.rotation_euler = location, rotation
            bpy.context.scene.render.filepath = str(out / name)
            bpy.ops.render.render(write_still=True)
            images[key].append(name)
            l, box = measure(out / name)
            lumas[key].append(l)
            if box is not None:
                c = crops[k]
                crops[k] = box if c is None else [min(c[0], box[0]), min(c[1], box[1]),
                                                  max(c[2], box[2]), max(c[3], box[3])]

        print(f"[LOOK] {scan}: value {key}: brightness "
              + ", ".join("-" if l is None else f"{l:.3f}" for l in lumas[key]))

    look.update(
        scan=scan, values=[f"{v:g}" for v in values], views=views, size=size, samples=samples,
        images=images, luma=lumas, crop=crops, thickness=stats,
        shader=shader,
        mesh=mesh,
        made_at=time.strftime("%Y-%m-%d %H:%M"),
    )
    look["proposed"] = look_rule.propose(look)
    look["proposed_by"] = look_rule.RULE

    tmp = out / "look.json.part"
    tmp.write_text(json.dumps(look, indent=1))
    tmp.replace(out / "look.json")

    print(f"[LOOK] {scan}: proposed {look['proposed']:g} ({look_rule.RULE}); previews in {out}, "
          f"{(time.time() - t0) / 60:.1f} min")


main()
