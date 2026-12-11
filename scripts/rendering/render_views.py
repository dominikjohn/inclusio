"""
inclusio step 4: renders the saved PLYs of a scan from many cameras for gaussian splatting.
Runs inside Blender, headless on the cluster or with a window to check the setup:

    blender -b --python render_views.py -- <mesh folder> [key=value ...]
    blender    --python render_views.py -- <mesh folder> setup=1      cameras only, to look at

    <mesh folder>   processed/<scan>/segmentation/mesh (holds <scan>_incluse.ply, <scan>_amber.ply)
    views=200       number of cameras, evenly on a sphere around the object
    size=3072       image width = height (pixels)
    samples=512     Cycles samples per pixel (adaptive: pixels stop early once clean)
    variants=inclusion,amber_with_inclusion
    subsurface=     the scan's subsurface value (reference-scene units, look_review.py; default blender_shader's)
    geometry=1      also depth and normal maps of both variants
                    (for Spirula's depth / normal loss; blender_shader.GEOMETRY_MAPS)
    out=            default: processed/<scan>/segmentation/splat
    setup=1         build the scene with all cameras visible, no rendering
    profile=v2      another render setup (PROFILES below; "" = the normal one), used for comparison renders:
                    v2 = render setup v2 (50 mm lens, two camera shells with jitter, dome light, COLMAP
                    layout with masks, RGB EXR); views= is then the total over both shells

Per variant (the website shows both: <id>-0 inclusion only, <id>-1 amber with inclusion):

    <out>/<variant>/images/view_0000.exr    RGBA, transparent background (Spirula: alpha = mask); format=exr
                                            (linear light, half float) or format=png (ACES look)
    <out>/<variant>/previews/PREV_view_0000.png   with format=exr: PREVIEW_IMAGES views also as PNG (ACES look), to
                                            look at without an EXR viewer; not used for training
    <out>/<variant>/transforms.json         camera poses + intrinsics (Nerfstudio format), read by
                                            Spirula Studio (spirula train <folder>) and nerfstudio
    <out>/<variant>/points3D.ply            start point cloud sampled on the mesh surfaces
    <out>/photos/<scan>_<variant>_view1.png   preview photos: PHOTO_VIEWS fixed views defined by
                                            the inclusion's long axis (horizontal), orthographic, PNG with the
                                            look, transparent background; the same for every scan, no choosing
                                            (which end is the head is not known). photos=0 leaves them out
    <out>/photos/<scan>_photos.png          all photos in one image: a row per variant (inclusion on top), the
                                            views side by side, half size, transparent background
    <out>/inclusion/depths/view_0000.png    with geometry=1: depth along the camera axis, 16 bit, 1/1000 Blender
                                            unit (= 1 voxel) per step, 0 = nothing
    <out>/inclusion/normals/view_0000.png   with geometry=1: normals in the camera frame (OpenCV: x right, y down,
                                            z forward), facing the camera, 127.5 + 127.5 n, black = nothing
                                            (Spirula's formats; transforms.json names them per frame)

Images that exist already are not rendered again (resume after an interruption), but only if they were
made with the same settings (render_settings.json: cameras, size, the blender_shader.py values of the
visible meshes and the subsurface value); otherwise the old images are deleted first: with another
number of cameras view_0003 sits somewhere else, and mixed sizes break the training data.
Materials and light: the reference setup (blender_shader.py).
"""

from pathlib import Path

import sys
import json
import math
import time

import numpy as np

import bpy
import mathutils

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Blender buffers Python's output into a pipe (the launcher's log pane): every line straight away
sys.stdout.reconfigure(line_buffering=True)

import blender_preview as bp
import blender_shader

# ============================================================
# CONFIG
# ============================================================

DEFAULTS = dict(
    views=200,
    size=3072,
    samples=512,
    format="png",
    variants="inclusion,amber_with_inclusion",
    subsurface="",
    geometry=0,
    # background seen through the amber as transparency (Blender's transparent glass; shared setting
    # render_transparent_glass)
    transparent_glass=0,
    photos=1,
    out="",
    setup=0,
    profile="",
)

# other render setups (profile=). v2: render setup v2 (the matching Spirula settings are in
# train_splats.PROFILES). Cameras on two shells around the variant's bounding box: distance = factor x its radius
# (half the box diagonal; the reference setup takes the diameter from the box), +- jitter (uniform); never closer than
# the distance that frames the bounding sphere (the object must be in frame on both shells; with 50 mm, 2.5 radii
# would cut it): such a camera goes to the framing distance + its jitter outwards. Read as x the diagonal the objects
# come out tiny (inclusion a third / an eighth of the image). The reference counts are 1800 inner / 1200 outer; half of
# that (views=1500) at 3072 px instead of 4096 is a practical start. Images RGB EXR (premultiplied = over black) +
# masks/ (alpha >= 0.5), depth / normal maps as always (Spirula reads them only as PNG, EXR
# maps are not used), COLMAP model sparse/0 (cameras / images / points3D .txt) next to transforms.json. Shader: amber
# roughness 0.02, inclusion roughness 0.312 + diffuse roughness 0.304; light: a dome of colour temperature 6500 K
# (reference RGB) instead of white + photo. The reference setup also moves amber and inclusion to 0,0,0: not done
# here, the cameras are centred on the object anyway and the splats stay in the coordinates of all other splats.
PROFILES = {
    "v2": dict(
        lens_mm=50.0,
        sensor_mm=36.0,
        # (distance in bounding-box radii, share of the cameras)
        shells=((2.5, 0.6), (4.5, 0.4)),
        jitter=0.10,
        points=250_000,
        colmap=True,
        shader={"AMBER_ROUGHNESS": 0.02, "SPIDER_ROUGHNESS": 0.312, "SPIDER_DIFFUSE_ROUGHNESS": 0.304,
                "dome": (1.0, 0.93, 0.87)},
    ),
}

# mask written from the alpha pass in the COLMAP layout (Spirula's own gate for alpha is 0.5 too)
MASK_MIN_ALPHA = 0.5

# which meshes are visible in which variant
VARIANTS = {
    "inclusion": ("incluse",),
    "amber_with_inclusion": ("incluse", "amber"),
}

# horizontal = vertical field of view of the cameras (degrees) and the free space around the object
FOV_DEGREES = 35.0
MARGIN = 1.15

# start point cloud: points sampled on the visible mesh surfaces, colour per mesh (0..255)
POINTS = 200_000
POINT_COLOURS = {
    "incluse": (90, 55, 25),
    "amber": (230, 140, 40),
}

# light, colour transform, bounces and caustics come from blender_shader.set_light (reference world: white + photo,
# ACES); fixed in the scene while the camera moves, the splats bake the lighting in

# adaptive sampling (reference scene: 0.04; Blender's default 0.01): a pixel stops once its noise is below this, so high
# sample counts (2048) only go where they are needed; at 64 samples it saves a little
ADAPTIVE_THRESHOLD = 0.04

# settings missing from some render_settings.json records: renders without them stay valid
NEW_SETTINGS = ("samples", "adaptive_threshold", "geometry")

# with EXR images: this many views (spread over all cameras) also saved as PNG previews
PREVIEW_IMAGES = 10
PREVIEW_PREFIX = "PREV_"

# which maps each variant gets with geometry=1: blender_shader.GEOMETRY_MAPS (both variants depth + normals)

# pixels covered at least this much count for the maps (edges mix with the background)
GEOMETRY_MIN_ALPHA = 0.999

# preview photos (for the splats / website): per variant views from the inclusion's principal axes
# (long axis = horizontal in every photo). view1/2: looking along the thinnest axis (from both sides: the biggest
# outline, usually top / bottom), view3/4: along the middle axis (from both sides: usually the side views).
# Orthographic, framed on the visible meshes, the same look as the renders, PNG with transparent background.
PHOTO_SIZE = (3072, 2048)
PHOTO_MARGIN = 1.08
PHOTO_VIEWS = 4
# changes when the photo code changes: older photos are made again
PHOTO_VERSION = 1

# all photos in one image: each photo shrunk by this factor; background (0..255) or None = transparent
PHOTO_SHEET_SHRINK = 2
PHOTO_SHEET_BACKGROUND = None

# image formats: EXR keeps the linear light values (no colour transform, highlights above 1), half float with
# lossless ZIP; PNG has the ACES look baked in. A record without "format" means PNG.
FORMATS = {"exr": ".exr", "png": ".png"}

# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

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

    if args["format"] not in FORMATS:
        raise SystemExit(f"[ERROR] format must be one of {', '.join(FORMATS)}")

    for k in ("views", "size", "samples", "setup", "geometry", "photos", "transparent_glass"):
        args[k] = int(args[k])

    if args["profile"] and args["profile"] not in PROFILES:
        raise SystemExit(f"[ERROR] unknown profile {args['profile']} (one of {', '.join(PROFILES)})")

    args["variants"] = [v for v in str(args["variants"]).split(",") if v]
    args["subsurface"] = float(args["subsurface"]) if args["subsurface"] else None

    for v in args["variants"]:
        if v not in VARIANTS:
            raise SystemExit(f"[ERROR] unknown variant {v} (one of {', '.join(VARIANTS)})")

    args["out"] = Path(args["out"]) if args["out"] else mesh_dir.parent / "splat"

    return mesh_dir, args

# ============================================================
# SCENE
# ============================================================

def load_meshes(mesh_dir, kinds=None):
    """{"incluse": obj, "amber": obj} from the saved PLYs (wound outwards for Blender, materials); kinds: only
    these (look_preview.py: the inclusion)."""

    objs = {}

    for path in sorted(mesh_dir.glob("*.ply")):

        scan, kind = bp.scan_and_kind(path)

        if kind not in POINT_COLOURS or (kinds and kind not in kinds):
            continue

        obj = bp.import_ply(path)
        # which file (photos are made again for a new PLY)
        obj["ambcat_source"] = [path.stat().st_size, int(path.stat().st_mtime)]
        obj.data.materials.clear()
        obj.data.materials.append(bp.material(kind))

        if kind == "amber":
            obj.visible_shadow = blender_shader.AMBER_CASTS_SHADOW
        else:
            # the inclusion's local thickness, read by its shader (subsurface depth)
            blender_shader.thickness_modifier(obj)

        objs[kind] = obj

    if "incluse" not in objs:
        raise SystemExit(f"[ERROR] no <scan>_incluse.ply in {mesh_dir}")

    return objs


def setup_render(args):

    scene = bpy.context.scene

    scene.render.engine = "CYCLES"
    scene.cycles.samples = args["samples"]
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = ADAPTIVE_THRESHOLD
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = args["size"]
    # transparent background (alpha = mask); seen THROUGH the amber the refracted world stays colour
    # (blender_shader.WORLD_TRANSPARENT_GLASS, set by set_light)
    scene.render.film_transparent = True

    image = scene.render.image_settings
    if hasattr(image, "media_type"):
        # Blender 5: still image, not multilayer / video
        image.media_type = "IMAGE"
    if args["format"] == "exr":
        image.file_format = "OPEN_EXR"
        image.color_depth = "16"
        image.exr_codec = "ZIP"
    else:
        image.file_format = "PNG"
    # COLMAP layout of a profile: RGB (premultiplied, i.e. over black) + masks/; else RGBA (alpha = mask)
    image.color_mode = "RGB" if PROFILES.get(args["profile"], {}).get("colmap") else "RGBA"

    # GPU if there is one (cluster: CUDA / OptiX), otherwise the CPU
    device = "CPU"

    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == kind]
            if gpus:
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                device = f"{kind} ({len(gpus)})"
                break
    except Exception as e:
        print(f"[RENDER] no GPU setup possible ({e}), CPU")

    print(f"[RENDER] Cycles on {device}, {args['samples']} samples, {args['size']} x {args['size']} pixels")


# ============================================================
# CAMERAS
# ============================================================

def sphere_directions(n):
    """n directions evenly on the unit sphere (Fibonacci lattice)."""

    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    phi = i * math.pi * (3 - math.sqrt(5))

    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def camera_poses(centre, radius, n):
    """(location, rotation) per camera, looking at the centre from distance so the bounding sphere fits."""

    distance = MARGIN * radius / math.sin(math.radians(FOV_DEGREES) / 2)

    poses = []

    for d in sphere_directions(n):
        location = centre + mathutils.Vector(d) * distance
        rotation = (centre - location).to_track_quat("-Z", "Y").to_euler()
        poses.append((location, rotation))

    return poses, distance


def shell_poses(centre, radius, diagonal, n, profile):
    """Cameras of a profile on its shells (PROFILES): Fibonacci directions per shell (each shell turned by a fixed
    random rotation, so the shells do not line up), distance factor x half the box diagonal +- jitter; closer than
    the framing distance: the framing distance + the jitter outwards. Same result on every run (resume)."""

    rng = np.random.default_rng(0)
    framing = MARGIN * radius / math.sin(math.radians(FOV_DEGREES) / 2)
    shells = profile["shells"]
    counts = [int(round(n * share)) for _, share in shells[:-1]]
    counts.append(n - sum(counts))

    poses, distances = [], []

    for (factor, _), count in zip(shells, counts):

        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        turn = q * np.sign(np.diag(r))

        for d in sphere_directions(count) @ turn.T:
            u = rng.uniform(-1, 1)
            distance = factor * 0.5 * diagonal * (1 + profile["jitter"] * u)
            if distance < framing:
                distance = framing * (1 + profile["jitter"] * abs(u))
            location = centre + mathutils.Vector(d) * distance
            rotation = (centre - location).to_track_quat("-Z", "Y").to_euler()
            poses.append((location, rotation))
            distances.append(distance)

    return poses, distances, counts, framing


def box_diagonal(objs):
    """Length of the diagonal of the bounding box of the objects' vertices (world coordinates)."""

    co = world_vertices(objs)

    return float(np.linalg.norm(co.max(axis=0) - co.min(axis=0)))


def new_camera(name, size):

    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    cam.data.lens_unit = "FOV"
    cam.data.angle = math.radians(FOV_DEGREES)
    cam.data.sensor_fit = "HORIZONTAL"
    bpy.context.scene.collection.objects.link(cam)

    return cam


def world_vertices(objs):
    """All vertices of the objects in world coordinates (n x 3)."""

    co = []

    for obj in objs:
        c = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", c)
        c = c.reshape(-1, 3)
        m = np.array(obj.matrix_world)
        co.append(c @ m[:3, :3].T + m[:3, 3])

    return np.concatenate(co)


def principal_axes(co):
    """Long, middle, thin axis (rows) of the points; signs fixed (largest component positive, right-handed), so
    the same mesh always gives the same photos."""

    sample = co[:: max(1, len(co) // 1_000_000)]
    centred = sample - sample.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)

    long, middle = vectors[:, 2], vectors[:, 1]
    long = long * np.sign(long[np.argmax(np.abs(long))])
    middle = middle * np.sign(middle[np.argmax(np.abs(middle))])

    return np.array([long, middle, np.cross(long, middle)])


def photo_poses(axes, co):
    """(name, location, rotation matrix, ortho_scale, clip_end) of the PHOTO_VIEWS photos."""

    long, middle, thin = axes
    centre = 0.5 * (co.min(axis=0) + co.max(axis=0))
    radius = float(np.sqrt(((co - centre) ** 2).sum(axis=1)).max())
    aspect = PHOTO_SIZE[0] / PHOTO_SIZE[1]

    # (viewing direction, up): right = direction x up = +-long
    views = [(thin, middle), (-thin, middle), (middle, -thin), (-middle, -thin)][:PHOTO_VIEWS]

    poses = []

    for k, (direction, up) in enumerate(views):
        right = np.cross(direction, up)
        x, y = co @ right, co @ up
        width, height = x.max() - x.min(), y.max() - y.min()
        mid = centre + right * (0.5 * (x.max() + x.min()) - centre @ right) + up * (0.5 * (y.max() + y.min()) - centre @ up)
        location = mid - direction * 2 * radius
        # camera: x = right, y = up, looking along -z
        rotation = mathutils.Matrix(np.stack([right, up, -direction], axis=1).tolist())
        scale = PHOTO_MARGIN * max(width, height * aspect)
        poses.append((f"view{k + 1}", mathutils.Vector(location), rotation, scale, 4 * radius))

    return poses


def render_photos(objs, variant, kinds, folder, scan, args, subsurface):
    """Preview photos of a variant (PHOTO_VIEWS); skipped if they exist with the same settings."""

    visible = [objs[k] for k in kinds if k in objs]
    axes = principal_axes(world_vertices([objs["incluse"]]))
    co = world_vertices(visible)

    settings = json.loads(json.dumps(dict(
        version=PHOTO_VERSION, size=PHOTO_SIZE, samples=args["samples"], margin=PHOTO_MARGIN, views=PHOTO_VIEWS,
        meshes=sorted(kinds), shader=blender_shader.fingerprint(kinds, transparent_glass=args["transparent_glass"]),
        subsurface=subsurface,
        mesh_files={o.name: list(o.get("ambcat_source", [])) for o in visible},
        light_photo=blender_shader.find_hdri() is not None if "amber" in kinds else None,
    )))

    settings_file = folder / "photo_settings.json"
    made = json.loads(settings_file.read_text()) if settings_file.exists() else {}
    paths = [folder / f"{scan}_{variant}_view{k + 1}.png" for k in range(PHOTO_VIEWS)]

    if made.get(variant) == settings and all(p.exists() for p in paths):
        print(f"[PHOTO] {variant}: photos there already")
        return

    folder.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    render, image = scene.render, scene.render.image_settings
    keep = (render.resolution_x, render.resolution_y, image.file_format, image.color_depth, scene.camera,
            image.color_mode)

    cam = bpy.data.objects.new("photo camera", bpy.data.cameras.new("photo camera"))
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.clip_start = 0.0001
    scene.collection.objects.link(cam)
    scene.camera = cam

    render.resolution_x, render.resolution_y = PHOTO_SIZE
    image.file_format, image.color_depth = "PNG", "8"
    image.color_mode = "RGBA"

    t0 = time.time()

    try:
        for (name, location, rotation, scale, clip_end), path in zip(photo_poses(axes, co), paths):
            cam.matrix_world = mathutils.Matrix.Translation(location) @ rotation.to_4x4()
            cam.data.ortho_scale = scale
            cam.data.clip_end = clip_end
            render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            print(f"[PHOTO] {variant}: {path.name} ({time.time() - t0:.0f} s)")
    finally:
        (render.resolution_x, render.resolution_y, image.file_format, image.color_depth, scene.camera,
         image.color_mode) = keep
        bpy.data.objects.remove(cam)

    made[variant] = settings
    settings_file.write_text(json.dumps(made, indent=1))


def photo_sheet(folder, scan):
    """<scan>_photos.png: the photos of all variants in one image (row per variant, inclusion first). Made again
    when a photo is newer. Returns the path or None."""

    import OpenImageIO as oiio

    rows = [[folder / f"{scan}_{v}_view{k + 1}.png" for k in range(PHOTO_VIEWS)] for v in VARIANTS]
    rows = [r for r in rows if all(p.exists() for p in r)]
    sheet = folder / f"{scan}_photos.png"

    def current(path):
        # newer than its photos, and with the background asked for (sheets on a grey background are RGB)
        if not path.exists() or path.stat().st_mtime < max(p.stat().st_mtime for r in rows for p in r):
            return False
        inp = oiio.ImageInput.open(str(path))
        channels = inp.spec().nchannels if inp else 0
        if inp:
            inp.close()
        return channels == (3 if PHOTO_SHEET_BACKGROUND is not None else 4)

    if not rows or current(sheet):
        return None

    f = PHOTO_SHEET_SHRINK

    def panel(path):
        inp = oiio.ImageInput.open(str(path))
        rgba = np.asarray(inp.read_image("float"))
        inp.close()
        h, w = rgba.shape[0] // f * f, rgba.shape[1] // f * f
        rgba = rgba[:h, :w]
        # mean of f x f blocks with premultiplied colour (no dark fringes at the edges), then over the background
        alpha = rgba[..., 3:4]
        pre = np.concatenate([rgba[..., :3] * alpha, alpha], axis=-1)
        pre = pre.reshape(h // f, f, w // f, f, 4).mean(axis=(1, 3))
        if PHOTO_SHEET_BACKGROUND is not None:
            background = np.array(PHOTO_SHEET_BACKGROUND, np.float32) / 255
            return pre[..., :3] + background * (1 - pre[..., 3:4])
        # transparent: back to straight (not premultiplied) colour, as PNG stores it
        alpha = pre[..., 3:4]
        return np.concatenate([pre[..., :3] / np.maximum(alpha, 1e-6), alpha], axis=-1)

    image = np.concatenate([np.concatenate([panel(p) for p in r], axis=1) for r in rows], axis=0)
    pixels = np.clip(np.round(image * 255), 0, 255).astype(np.uint8)

    output = oiio.ImageOutput.create(str(sheet))
    output.open(str(sheet), oiio.ImageSpec(pixels.shape[1], pixels.shape[0], pixels.shape[2], "uint8"))
    output.write_image(np.ascontiguousarray(pixels))
    output.close()

    print(f"[PHOTO] all photos in one image: {sheet} ({pixels.shape[1]} x {pixels.shape[0]})")

    return sheet


def bounding_sphere(objs):
    """Centre of the bounding box and the largest distance of a vertex from it (the box diagonal
    alone makes the sphere much too big for a long-legged spider: the inclusion comes out tiny in the images)."""

    co = []

    for obj in objs:
        c = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", c)
        c = c.reshape(-1, 3)
        m = np.array(obj.matrix_world)
        co.append(c @ m[:3, :3].T + m[:3, 3])

    co = np.concatenate(co)

    centre = 0.5 * (co.min(axis=0) + co.max(axis=0))
    radius = float(np.sqrt(((co - centre) ** 2).sum(axis=1)).max())

    return mathutils.Vector(centre), radius

# ============================================================
# OUTPUT FOR THE SPLAT TRAINING
# ============================================================

def write_transforms(path, poses, size, ext=".png", maps=()):
    """Nerfstudio transforms.json: camera-to-world matrices in Blender/OpenGL convention (with maps: the depth
    and / or normal map of every frame)."""

    focal = 0.5 * size / math.tan(math.radians(FOV_DEGREES) / 2)

    frames = []

    for i, (location, rotation) in enumerate(poses):
        matrix = mathutils.Matrix.Translation(location) @ rotation.to_matrix().to_4x4()
        frame = dict(
            file_path=f"images/view_{i:04d}{ext}",
            transform_matrix=[list(row) for row in matrix],
        )
        if "depth" in maps:
            frame.update(depth_file_path=f"depths/view_{i:04d}.png")
        if "normal" in maps:
            frame.update(normal_file_path=f"normals/view_{i:04d}.png")
        frames.append(frame)

    path.write_text(json.dumps(dict(
        camera_model="OPENCV",
        fl_x=focal, fl_y=focal, cx=size / 2, cy=size / 2, w=size, h=size,
        k1=0.0, k2=0.0, p1=0.0, p2=0.0,
        ply_file_path="points3D.ply",
        frames=frames,
    ), indent=1))


def sample_points(objs, kinds, n):
    """Points on the visible surfaces (area weighted) with the colour of their mesh."""

    tris, colours = [], []

    for kind in kinds:

        if kind not in objs:
            continue

        mesh = objs[kind].data
        mesh.calc_loop_triangles()

        co = np.empty(len(mesh.vertices) * 3)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)

        idx = np.empty(len(mesh.loop_triangles) * 3, np.int64)
        mesh.loop_triangles.foreach_get("vertices", idx)

        t = co[idx.reshape(-1, 3)]
        tris.append(t)
        colours.append(np.tile(POINT_COLOURS[kind], (len(t), 1)))

    t = np.concatenate(tris)
    c = np.concatenate(colours)

    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)

    rng = np.random.default_rng(0)
    pick = rng.choice(len(t), size=n, p=area / area.sum())

    # uniform point in each picked triangle
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]

    a, b, cc = t[pick, 0], t[pick, 1], t[pick, 2]
    points = a + u[:, None] * (b - a) + v[:, None] * (cc - a)

    return points.astype(np.float32), c[pick].astype(np.uint8)


def write_point_ply(path, points, colours):

    data = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = points.T
    data["red"], data["green"], data["blue"] = colours.T

    with open(path, "wb") as fh:
        fh.write((
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        ).encode("ascii"))
        fh.write(data.tobytes())

def write_colmap(folder, poses, size, ext, points, colours):
    """COLMAP text model (cameras.txt, images.txt, points3D.txt) of the same cameras as transforms.json: one
    PINHOLE camera, world-to-camera poses in COLMAP's (OpenCV) axes, the seed points without tracks."""

    folder.mkdir(parents=True, exist_ok=True)
    focal = 0.5 * size / math.tan(math.radians(FOV_DEGREES) / 2)

    (folder / "cameras.txt").write_text(f"# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n"
                                        f"1 PINHOLE {size} {size} {focal!r} {focal!r} {size / 2!r} {size / 2!r}\n")

    # Blender's camera looks along -z with y up; COLMAP's along +z with y down
    flip = mathutils.Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, then a line of 2D points (none)"]

    for i, (location, rotation) in enumerate(poses):
        c2w = mathutils.Matrix.Translation(location) @ rotation.to_matrix().to_4x4() @ flip
        w2c = c2w.inverted()
        q = w2c.to_quaternion()
        t = w2c.translation
        lines += [f"{i + 1} {q.w!r} {q.x!r} {q.y!r} {q.z!r} {t.x!r} {t.y!r} {t.z!r} 1 view_{i:04d}{ext}", ""]

    (folder / "images.txt").write_text("\n".join(lines) + "\n")

    with open(folder / "points3D.txt", "w") as fh:
        fh.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for i, ((x, y, z), (r, g, b)) in enumerate(zip(points.tolist(), colours.tolist())):
            fh.write(f"{i + 1} {x:.6f} {y:.6f} {z:.6f} {r} {g} {b} 0\n")

# ============================================================
# DEPTH AND NORMAL MAPS
# ============================================================

def setup_geometry(on, folder=None):
    """Position and normal passes written next to every image (compositor, EXR 32 bit into folder), or off."""

    scene = bpy.context.scene
    layer = scene.view_layers[0]
    layer.use_pass_position = layer.use_pass_normal = on

    if not on:
        scene.compositing_node_group = None
        return

    folder.mkdir(parents=True, exist_ok=True)

    tree = bpy.data.node_groups.new("AMBCAT geometry passes", "CompositorNodeTree")
    scene.compositing_node_group = tree

    passes = tree.nodes.new("CompositorNodeRLayers")
    # the image itself goes on unchanged
    out = tree.nodes.new("NodeGroupOutput")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    tree.links.new(passes.outputs["Image"], out.inputs[0])

    files = tree.nodes.new("CompositorNodeOutputFile")
    files.directory = str(folder) + "/"
    files.file_name = "pass_"
    files.format.media_type = "IMAGE"
    files.format.file_format = "OPEN_EXR"
    # 32 bit: half floats would put the depth on a ~4 voxel grid
    files.format.color_depth = "32"

    for name in ("Position", "Normal", "Alpha"):
        files.file_output_items.new("FLOAT" if name == "Alpha" else "VECTOR", name)
        tree.links.new(passes.outputs[name], files.inputs[name])


def save_preview(path):
    """The last render once more as PNG with the scene's colour transform (the EXR itself stays linear)."""

    scene = bpy.context.scene
    image = scene.render.image_settings
    keep = image.file_format, image.color_depth, image.color_mode

    image.file_format, image.color_depth = "PNG", "8"
    image.color_mode = "RGBA"
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.data.images["Render Result"].save_render(str(path), scene=scene)
    image.file_format, image.color_depth, image.color_mode = keep


def write_geometry(folder, cam, depth_path, normal_path, mask_path=None):
    """Turns the passes of the last render (folder/pass_*.exr) into Spirula's depth and normal PNGs (a path None:
    that map is not written)."""

    import OpenImageIO as oiio

    def read(name):
        inp = oiio.ImageInput.open(str(folder / f"pass_{name}.exr"))
        pixels = np.asarray(inp.read_image("float"))
        inp.close()
        return pixels

    position, normal, alpha = read("Position")[..., :3], read("Normal")[..., :3], read("Alpha")[..., 0]

    # camera frame with OpenCV axes (Blender's camera: x right, y up, looking along -z)
    rotation = np.array(cam.matrix_world.to_3x3())
    flip = np.array([1.0, -1.0, -1.0])
    points = ((position - np.array(cam.matrix_world.translation)) @ rotation) * flip
    normals = (normal @ rotation) * flip
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-9)
    # facing the camera (inner walls of cavities seen from inside)
    normals[np.sum(normals * points, axis=-1) > 0] *= -1

    depth = points[..., 2] * 1000.0
    valid = (alpha >= GEOMETRY_MIN_ALPHA) & (depth > 0) & (depth < 65535)

    d = np.where(valid, np.round(depth), 0).astype(np.uint16)
    n = np.where(valid[..., None], np.clip(np.round(127.5 + 127.5 * normals), 0, 255), 0).astype(np.uint8)

    m = np.where(alpha >= MASK_MIN_ALPHA, 255, 0).astype(np.uint8)[..., None]

    for path, pixels, kind in ((depth_path, d[..., None], "uint16"), (normal_path, n, "uint8"),
                               (mask_path, m, "uint8")):
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        output = oiio.ImageOutput.create(str(path))
        output.open(str(path), oiio.ImageSpec(pixels.shape[1], pixels.shape[0], pixels.shape[2], kind))
        output.write_image(np.ascontiguousarray(pixels))
        output.close()

    return float(valid.mean())

# ============================================================
# MAIN
# ============================================================

def main():

    mesh_dir, args = parse_args()

    # a render profile changes lens, seed points and shader / light before anything is built
    profile = PROFILES.get(args["profile"])
    global FOV_DEGREES, POINTS

    if profile:
        FOV_DEGREES = math.degrees(2 * math.atan(0.5 * profile["sensor_mm"] / profile["lens_mm"]))
        POINTS = profile["points"]
        blender_shader.PROFILE.update(profile["shader"])
        print(f"[RENDER] profile {args['profile']}: {profile['lens_mm']:g} mm lens ({FOV_DEGREES:.1f} degrees), "
              f"shells {profile['shells']}, jitter {profile['jitter']:g}, {POINTS:,} seed points, "
              f"shader / light {profile['shader']}")

    bp.clear_scene()

    objs = load_meshes(mesh_dir)

    subsurface = blender_shader.set_subsurface(args["subsurface"])
    print(f"[RENDER] inclusion subsurface value {subsurface:g}"
          + (" (default: none chosen for this scan)" if args["subsurface"] is None else ""))

    def rig(variant):
        """Cameras of a variant, framed on its visible meshes (the inclusion alone fills the images)."""
        visible = [objs[k] for k in VARIANTS[variant] if k in objs]
        centre, radius = bounding_sphere(visible)
        if profile:
            diagonal = box_diagonal(visible)
            poses, distances, counts, framing = shell_poses(centre, radius, diagonal, args["views"], profile)
            print(f"[RENDER] {variant}: bounding sphere radius {radius:.3f}, box diagonal {diagonal:.3f}; cameras "
                  + ", ".join(f"{c} at {f:g} radii" for c, (f, _) in zip(counts, profile["shells"]))
                  + f" (+- {profile['jitter'] * 100:.0f} %, at least {framing:.3f}): distances "
                  f"{min(distances):.3f} .. {max(distances):.3f}, field of view {FOV_DEGREES:.1f} degrees")
        else:
            poses, distance = camera_poses(centre, radius, args["views"])
            print(f"[RENDER] {variant}: bounding sphere radius {radius:.3f}, {args['views']} cameras at distance "
                  f"{distance:.3f}, field of view {FOV_DEGREES} degrees")
        # the variant's light on the same meshes (the inclusion alone has a smaller rig: closer, weaker lamps)
        light = blender_shader.set_light(VARIANTS[variant], centre, radius,
                                         transparent_glass=args["transparent_glass"])
        print(f"[RENDER] {variant}: light {light}")
        return poses, radius


    if args["setup"]:

        poses, radius = rig(args["variants"][0])

        for kind, obj in objs.items():
            obj.hide_render = obj.hide_viewport = kind not in VARIANTS[args["variants"][0]]


        # every camera as an object, to look at the rig in the viewport
        for i, (location, rotation) in enumerate(poses):
            cam = new_camera(f"view_{i:04d}", args["size"])
            cam.location, cam.rotation_euler = location, rotation
            cam.data.display_size = radius * 0.15

        bpy.context.scene.camera = bpy.data.objects["view_0000"]
        setup_render(args)
        bpy.app.timers.register(bp.frame_viewport, first_interval=0.5)
        print("[RENDER] setup only: cameras placed, nothing rendered")
        return

    setup_render(args)

    cam = new_camera("render camera", args["size"])
    bpy.context.scene.camera = cam

    for variant in args["variants"]:

        kinds = VARIANTS[variant]

        for kind, obj in objs.items():
            obj.hide_render = kind not in kinds

        poses, _ = rig(variant)

        out = args["out"] / variant
        (out / "images").mkdir(parents=True, exist_ok=True)

        maps = blender_shader.geometry_maps(variant, bool(args["geometry"]))
        # the COLMAP layout takes its masks from the alpha pass
        colmap = bool(profile and profile["colmap"])
        geometry = bool(maps) or colmap
        setup_geometry(geometry, out / ".passes")

        # resuming is only allowed with exactly the same cameras and image size
        settings = dict(views=args["views"], size=args["size"], format=args["format"], samples=args["samples"],
                        adaptive_threshold=ADAPTIVE_THRESHOLD, fov=FOV_DEGREES, margin=MARGIN,
                        meshes=sorted(kinds), subsurface=subsurface,
                        shader=blender_shader.fingerprint(kinds, transparent_glass=args["transparent_glass"]),
                        geometry=blender_shader.geometry_record(maps),
                        light_photo=blender_shader.find_hdri() is not None if "amber" in kinds else None)
        if profile:
            settings.update(profile=args["profile"], profile_values=profile, fov=FOV_DEGREES)
        # as it reads back from the file (tuples become lists), so equal settings compare equal
        settings = json.loads(json.dumps(settings))
        settings_file = out / "render_settings.json"
        old = json.loads(settings_file.read_text()) if settings_file.exists() else None
        old_images = sorted((out / "images").glob("view_*.*"))
        old_maps = (sorted((out / "depths").glob("view_*.png")) + sorted((out / "normals").glob("view_*.png"))
                    + sorted((out / "masks").glob("view_*.png"))
                    + sorted((out / "previews").glob(f"{PREVIEW_PREFIX}view_*.png")))

        # older files lack the NEW_SETTINGS: they count as made with the current ones (geometry: without maps)
        if old is not None:
            old = {**{k: settings[k] for k in NEW_SETTINGS}, "geometry": False, "format": "png", **old}

        if (old_images or old_maps) and old != settings:
            print(f"[RENDER] {variant}: {len(old_images)} images from other settings ({old}), deleted")
            for f in old_images + old_maps:
                f.unlink()

        # only when changed: splat_batch counts splats older than this file as "to splat"
        if old != settings:
            settings_file.write_text(json.dumps(settings, indent=1))

        write_transforms(out / "transforms.json", poses, args["size"], FORMATS[args["format"]], maps)

        points, colours = sample_points(objs, kinds, POINTS)
        write_point_ply(out / "points3D.ply", points, colours)

        if colmap:
            write_colmap(out / "sparse" / "0", poses, args["size"], FORMATS[args["format"]], points, colours)

        done = 0

        # views that also get a PNG preview (EXR only; PNG renders are previews themselves)
        previews = (set(np.linspace(0, len(poses) - 1, min(PREVIEW_IMAGES, len(poses))).round().astype(int))
                    if args["format"] == "exr" else set())

        for i, (location, rotation) in enumerate(poses):

            image = out / "images" / f"view_{i:04d}{FORMATS[args['format']]}"
            depth_map, normal_map = out / "depths" / f"view_{i:04d}.png", out / "normals" / f"view_{i:04d}.png"
            mask = out / "masks" / f"view_{i:04d}.png" if colmap else None

            if (image.exists() and ("depth" not in maps or depth_map.exists())
                    and ("normal" not in maps or normal_map.exists()) and (mask is None or mask.exists())):
                continue

            # the first image also builds the scene for the GPU (all triangles) and compiles the GPU programs
            if done == 0:
                print(f"[RENDER] {variant}: first image, preparing the scene for the GPU first: this can take "
                      "a few minutes with a big inclusion, the next images are much faster")
                t_first = time.time()

            cam.location, cam.rotation_euler = location, rotation
            bpy.context.scene.render.filepath = str(image)
            bpy.ops.render.render(write_still=True)

            if i in previews:
                save_preview(out / "previews" / f"{PREVIEW_PREFIX}view_{i:04d}.png")

            if geometry:
                covered = write_geometry(out / ".passes", cam, depth_map if "depth" in maps else None,
                                         normal_map if "normal" in maps else None, mask)
                if done == 0 and maps:
                    print(f"[RENDER] {variant}: {' and '.join(maps)} maps on ({covered * 100:.0f} % of the first "
                          "image)")

            done += 1

            if done == 1:
                print(f"[RENDER] {variant}: first image in {time.time() - t_first:.0f} s")
                t0 = time.time()
                continue

            if (done - 1) % 10 == 0 or i == len(poses) - 1:
                each = (time.time() - t0) / (done - 1)
                print(f"[RENDER] {variant}: {i + 1}/{len(poses)} ({each:.1f} s per image, "
                      f"about {each * (len(poses) - i - 1) / 60:.0f} min left)")

        if geometry:
            import shutil
            shutil.rmtree(out / ".passes", ignore_errors=True)
            setup_geometry(False)

        if args["photos"] and "incluse" in objs:
            render_photos(objs, variant, kinds, args["out"] / "photos", mesh_dir.parent.parent.name, args, subsurface)

        print(f"[RENDER] {variant} done: {out}")

    if args["photos"]:
        photo_sheet(args["out"] / "photos", mesh_dir.parent.parent.name)


# importable (look_preview.py uses the scene setup); Blender runs --python scripts as __main__
if __name__ == "__main__":
    main()
