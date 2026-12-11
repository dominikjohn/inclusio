"""
Loads the AMBCAT PLYs of a folder into Blender for a quick look (runs inside Blender, not on Maxwell).

    blender --python scripts/rendering/blender_preview.py
    blender --python scripts/rendering/blender_preview.py -- some/folder
    ... -- some/folder --render out.png      also render a still image (works with -b, no window)

Default folder: meshes/ in the repository folder (all *.ply below it). Files are grouped by scan
(name before _amber / _incluse), one collection per scan, scans side by side. Amber: semi-transparent
amber colour, inclusion: opaque. Smooth shading uses the normals stored in the PLY.
Also works from Blender's Text editor (Run Script), then with the default folder.
PLYs wound inwards (Houdini convention, also ours) are turned outwards for this preview only.
Shaders: blender_shader.py.
"""

from pathlib import Path

import sys
import time

import bpy

# shaders live in blender_shader.py (also runnable on its own in an open Blender)
sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else "")

import blender_shader

# ============================================================
# CONFIG
# ============================================================

# repository folder (two levels above this file); from Blender's Text editor, where __file__ is not set: the current folder
PROJECT_DIR = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path.cwd()

PLY_DIR = PROJECT_DIR / "meshes"

# gap between scans placed side by side (Blender units; PLYs are 1 unit = 1000 voxels)
SCAN_GAP = 0.3

RENDER_SIZE = (1600, 1000)

# ============================================================
# ARGUMENTS (after "--")
# ============================================================

def parse_args():

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []

    folder, render = PLY_DIR, None

    i = 0
    while i < len(argv):
        if argv[i] == "--render":
            render = Path(argv[i + 1]).resolve()
            i += 2
        else:
            folder = Path(argv[i]).resolve()
            i += 1

    return folder, render

# ============================================================
# SCENE
# ============================================================

def scan_and_kind(path):
    """'cenak_095_..._incluse.ply' -> ('cenak_095_...', 'incluse')."""

    stem = path.stem

    for kind in ("amber", "incluse"):
        if stem.endswith("_" + kind):
            return stem[:-len(kind) - 1], kind

    return stem, "other"


MATERIALS = {}


def material(kind):

    if kind not in MATERIALS:
        MATERIALS[kind] = blender_shader.material_for(kind)

    return MATERIALS[kind]


def signed_volume(mesh):

    import numpy as np

    mesh.calc_loop_triangles()

    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    tris = np.empty(len(mesh.loop_triangles) * 3, np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    t = co[tris.reshape(-1, 3)]

    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def import_ply(path):

    t0 = time.time()

    before = set(bpy.data.objects)

    bpy.ops.wm.ply_import(filepath=str(path))

    obj = (set(bpy.data.objects) - before).pop()

    mesh = obj.data

    # Houdini convention (also used by this pipeline): triangles wound inwards, normals stored outwards.
    # Blender shades such faces as back sides and they look flat, so for this preview only: drop the
    # stored normals and turn the triangles outwards (smooth normals then come from the geometry)
    if signed_volume(mesh) < 0:
        with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        mesh.flip_normals()
        print(f"[BLENDER] {path.name}: wound inwards (Houdini convention), turned outwards for the preview")

    # smooth shading; the custom normals from the PLY (if any) decide the look
    if hasattr(mesh, "shade_smooth"):
        mesh.shade_smooth()
    else:
        for p in mesh.polygons:
            p.use_smooth = True

    print(
        f"[BLENDER] {path.name}: {len(mesh.vertices)} vertices, {len(mesh.polygons)} faces, "
        f"custom normals: {mesh.has_custom_normals} ({time.time() - t0:.1f} s)"
    )

    return obj


def bounds(objs):

    import mathutils

    corners = [obj.matrix_world @ mathutils.Vector(c) for obj in objs for c in obj.bound_box]

    lo = mathutils.Vector([min(c[i] for c in corners) for i in range(3)])
    hi = mathutils.Vector([max(c[i] for c in corners) for i in range(3)])

    return lo, hi


def clear_scene():

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def add_light_and_camera(lo, hi):

    import mathutils

    centre = (lo + hi) / 2
    size = max((hi - lo).length, 1e-3)

    # camera from the front, slightly from above
    direction = mathutils.Vector((1.0, -1.4, 0.9)).normalized()


    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    bpy.context.scene.collection.objects.link(cam)

    cam.location = centre + direction * size * 1.4
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_end = size * 20
    cam.data.clip_start = size / 1000

    bpy.context.scene.camera = cam

    # reference lighting (white + environment photo, no lamps), as in the renders for the splats
    blender_shader.world()


def frame_viewport():
    """Material preview and 'frame all' in every 3D view (only with a window)."""

    if bpy.app.background:
        return None

    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            area.spaces.active.shading.type = "MATERIAL"
            area.spaces.active.clip_end = 1000
            region = next(r for r in area.regions if r.type == "WINDOW")
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.view3d.view_all(center=False)

    return None

# ============================================================
# MAIN
# ============================================================

def main():

    folder, render = parse_args()

    files = sorted(folder.rglob("*.ply"))

    if not files:
        print(f"[BLENDER] no .ply files in {folder}")
        return

    print(f"[BLENDER] {len(files)} PLYs in {folder}")

    clear_scene()

    scans = {}

    for path in files:
        scan, kind = scan_and_kind(path)
        scans.setdefault(scan, []).append((kind, path))

    offset = 0.0
    everything = []

    for scan, items in scans.items():

        collection = bpy.data.collections.new(scan)
        bpy.context.scene.collection.children.link(collection)

        objs = []

        for kind, path in sorted(items, key=lambda item: item[0] != "incluse"):

            obj = import_ply(path)

            for c in obj.users_collection:
                c.objects.unlink(obj)
            collection.objects.link(obj)

            obj.data.materials.clear()
            obj.data.materials.append(material(kind))

            if kind == "amber":
                obj.visible_shadow = blender_shader.AMBER_CASTS_SHADOW

            objs.append(obj)

        # scans side by side along x
        lo, hi = bounds(objs)

        for obj in objs:
            obj.location.x += offset - lo.x

        offset += (hi.x - lo.x) + SCAN_GAP

        everything += objs

    lo, hi = bounds(everything)

    add_light_and_camera(lo, hi)

    bpy.app.timers.register(frame_viewport, first_interval=0.5)

    if render is not None:

        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y = RENDER_SIZE
        scene.render.filepath = str(render)

        engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"

        bpy.ops.render.render(write_still=True)

        print(f"[BLENDER] rendered {render}")


# also imported by render_views.py (import_ply, bounds, clear_scene)
if __name__ == "__main__":
    main()
