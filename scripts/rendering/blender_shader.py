"""
Shaders and light for the AMBCAT meshes in Blender (reference setups): inclusion waxy (subsurface, its depth following
the local thickness of the inclusion), amber as glass with an absorbing volume; set_light() sets the light, colour
transform and bounces (render_views.py, look_preview.py).

In an open Blender: Scripting tab -> Text -> Open -> blender_shader.py -> Run Script.
Applies to every object whose name ends with _incluse or _amber (as imported by blender_preview.py,
which uses the same functions). Run it again after changing the CONFIG: the materials are rebuilt.
"""

try:
    import bpy
except ImportError:
    # outside Blender only config_values / fingerprint are used (splat_batch.py)
    bpy = None

# ============================================================
# CONFIG (linear RGB, as Blender's node fields show them)
# ============================================================

# Materials from the reference scene Bernstein_RenderTest_01.blend (Mat_Inclusion, Mat_Matrix). The reference scene
# is scaled by 0.01 (objects at scale 0.01, mesh coordinates like ours), so its distances are x100 and its densities
# x0.01 here.

# inclusion (reference shader, cenak_095_AKBS_1218_Spider_lighting.blend; the reference scene is 100x smaller
# than ours: distances x100, SPIDER_JOERG_SCALE). Base colour: an inside occlusion through a colour ramp, turned
# into a grey value and darkened (Math multiply); the look comes from full subsurface scattering ("skin"), whose depth
# follows the local thickness: a geometry node (thickness_modifier) shoots a ray from every vertex inwards and
# stores the distance to the opposite wall as attribute "thickness" (misses: the ray length); the shader maps
# thickness 0 .. SPIDER_THICKNESS_MAX to subsurface scale 0 .. the subsurface value. Thin hairs and leg walls barely
# scatter, thick parts glow; the noisy surface gives the speckles. The subsurface value is per scan (look_preview.py
# proposes one, it is chosen in look_review.py): too small = dark and dull, too big = pale and waxy.
# Values are given in reference-scene units (typically 0.001 .. 0.003), x SPIDER_JOERG_SCALE inside.
SPIDER_JOERG_SCALE = 100.0           # our Blender units per reference-scene unit
SPIDER_AO_DISTANCE = 100.0           # reference scene: 1.0
SPIDER_AO_SAMPLES = 4
SPIDER_RAMP = ((0.185, (1.0, 0.7364, 0.0715)), (0.522, (0.5538, 0.0117, 0.0132)), (0.618, (0.1076, 0.0003, 0.0)))
SPIDER_BASE_FACTOR = 0.05            # Math multiply after the ramp (grey value)
SPIDER_SUBSURFACE_RADIUS = (0.158, 0.092, 0.018)
SPIDER_SUBSURFACE_IOR = 1.45
# default subsurface value (reference-scene units) where a scan has none chosen (the reference value for cenak_095)
SPIDER_SUBSURFACE_VALUE = 0.002
# thickness measurement (our units; reference scene: 0.003, 0.005, 5e-5): thickness mapped to full scattering, ray length,
# start of the ray below the surface (not hitting its own triangle)
SPIDER_THICKNESS_MAX = 0.3
SPIDER_THICKNESS_RAY = 0.5
SPIDER_THICKNESS_OFFSET = 0.005
SPIDER_ROUGHNESS = 0.304
SPIDER_IOR = 1.45
SPIDER_SPECULAR = 0.62               # Specular IOR Level
SPIDER_SPECULAR_TINT = (0.158, 0.0783, 0.005)

# amber: glass surface that lets 91.5 % through (the rest a deep orange surface: slightly milky body), strong warm
# reflections, and an absorbing volume inside (thick amber gets deeper in colour)
# colour and specular from the reference shader file
AMBER_COLOUR = (0.5332, 0.3625, 0.1724)
AMBER_TRANSMISSION = 0.915
AMBER_IOR = 1.54
AMBER_ROUGHNESS = 0.0
AMBER_SPECULAR = 0.5                 # Specular IOR Level
AMBER_SPECULAR_TINT = (1.0, 0.8055, 0.5257)
AMBER_ABSORPTION = (0.593, 0.2576, 0.0605)
# per Blender unit (1 unit = 1000 voxels, cenak_095's block is 1.9 - 2.6 units); reference scene: 30 at scale 0.01
AMBER_DENSITY = 0.3
# the amber casts shadows (light reaches the inclusion through the glass, as in the reference scene); otherwise light
# would reach the inclusion straight, without the amber's colour
AMBER_CASTS_SHADOW = True

# Light: the world light for both variants, as in the reference shader file. Optional lamps go on the light rig
# (empty in the centre of the visible meshes, scaled to their bounding sphere: radius = 1, power per radius^2);
# none by default. Plain literals: fingerprint() reads them without Blender.
LIGHT_LAMPS = ()

# world (reference RenderTest_01 and shader file): no lamps; camera rays see white, reflections
# white + an environment photo (HDRI), light through glass only the photo, everything else white + photo. The photo
# (from the reference .blend, 560 x 280, licence unknown, so not in git) is looked for in WORLD_HDRI_DIRS; without
# it plain white. 64 bounces: every glass wall (amber surface, bubble, crack) costs one, with 12 the block is black.
WORLD_HDRI = "hdri_old_mill_interior.jpg"
WORLD_HDRI_DIRS = (
    "/asap3/petra3/gpfs/common/p05/micro_phase/ambcat-tools/hdri",
    "../../blender-test",   # relative to this file: a local copy in the repository folder
)
WORLD_WHITE = 0.9
WORLD_HDRI_ROTATION = 0.0892         # radians about z, mirrored in x (reference mapping)
WORLD_VIEW = "ACES 1.3"
WORLD_BOUNCES = {"max": 64, "diffuse": 4, "glossy": 4, "transmission": 64, "volume": 4, "transparent": 64}
WORLD_CAUSTICS = True
# background seen through the amber made transparent ("transparent glass", film setting): on, it turns every look
# through the stone grey (the transparency has no amber colour; over Spirula's black background even darker); off,
# the refracted world shows amber-coloured like the reference Karma render
# default only: the shared setting render_transparent_glass (launcher Settings -> Visualization)
# passes the value per render (set_light / fingerprint transparent_glass=; amber variant only)
WORLD_TRANSPARENT_GLASS = False

# depth / normal maps per render variant with render_views geometry=1 (Spirula's depth and normal loss), for
# both variants. Caveat: for the amber both describe the glass skin (first surface hit), not the inclusion seen
# through it; the depth loss may pull the look-through splats onto the skin: compare with a splat without maps.
GEOMETRY_MAPS = {"inclusion": ("depth", "normal"), "amber_with_inclusion": ("depth", "normal")}

# values of a render profile (render_views profile=, e.g. render setup v2: PROFILES there), set by
# render_views before the materials and the light are made: constant name -> value (SPIDER_ROUGHNESS, ...), plus
# "SPIDER_DIFFUSE_ROUGHNESS" (Principled "Diffuse Roughness", not set otherwise) and "dome" (RGB: a uniform dome light
# of that colour, strength 1, no photo, instead of the world above). Empty = the values above. Not part of
# fingerprint(): a profile renders into its own test folder and records itself in render_settings.json.
PROFILE = {}

# ============================================================
# MATERIALS
# ============================================================

def setting(name):
    """A constant of this file, or the render profile's value for it (PROFILE)."""

    return PROFILE.get(name, globals().get(name))


def set_input(node, name, value):
    """Sets a Principled BSDF input if this Blender version has it."""

    if name in node.inputs:
        node.inputs[name].default_value = value


def config_values(path=__file__):
    """The CONFIG constants of this file, read without Blender (splat_batch.py uses them outside Blender)."""

    import ast

    values = {}

    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.isupper():
                try:
                    values[name] = ast.literal_eval(node.value)
                except ValueError:
                    pass

    return values


def geometry_maps(variant, on):
    """Maps ("depth", "normal") rendered for a variant when depth / normal maps are switched on, else ()."""

    return tuple(GEOMETRY_MAPS.get(variant, ())) if on else ()


def geometry_record(maps):
    """As render_settings.json records the maps: False (none), True (depth and normal, the original record, so older
    renders stay current), else the sorted list."""

    if not maps:
        return False

    return True if set(maps) == {"depth", "normal"} else sorted(maps)


def fingerprint(kinds, path=__file__, transparent_glass=None):
    """Shader and light settings of a variant (its mesh kinds): SPIDER_* for "incluse", AMBER_* for "amber", and
    the light LIGHT_* / WORLD_* (not the folders). Renders made with other values are redone
    (render_settings.json; the scan's own subsurface value is recorded there separately)."""

    prefixes = [{"incluse": "SPIDER_", "amber": "AMBER_"}[kind] for kind in kinds] + ["WORLD_", "LIGHT_"]

    values = {k: v for k, v in sorted(config_values(path).items())
              if k.startswith(tuple(prefixes)) and k != "WORLD_HDRI_DIRS"}

        # the setting's value instead of the default; only where there is glass (the inclusion alone keeps its renders)
    if transparent_glass is not None and "amber" in kinds:
        values["WORLD_TRANSPARENT_GLASS"] = bool(transparent_glass)

    return values


def new_material(name):

    if name in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[name])

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True

    return mat


def thickness_modifier(obj):
    """Reference geometry node on the inclusion: per vertex the distance to the opposite wall along the inward normal
    (attribute "thickness", read by the shader; misses give the ray length)."""

    name = "AMBCAT thickness"
    group = bpy.data.node_groups.get(name)

    if group is None:
        group = bpy.data.node_groups.new(name, "GeometryNodeTree")
        group.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        group.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

        nodes, links = group.nodes, group.links
        gin, gout = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")

        inward = nodes.new("ShaderNodeVectorMath")
        inward.operation = "SCALE"
        inward.inputs["Scale"].default_value = -1.0
        links.new(nodes.new("GeometryNodeInputNormal").outputs["Normal"], inward.inputs[0])

        offset = nodes.new("ShaderNodeVectorMath")
        offset.operation = "SCALE"
        offset.inputs["Scale"].default_value = SPIDER_THICKNESS_OFFSET
        links.new(inward.outputs["Vector"], offset.inputs[0])

        start = nodes.new("ShaderNodeVectorMath")
        start.operation = "ADD"
        links.new(nodes.new("GeometryNodeInputPosition").outputs["Position"], start.inputs[0])
        links.new(offset.outputs["Vector"], start.inputs[1])

        ray = nodes.new("GeometryNodeRaycast")
        ray.data_type = "FLOAT"
        ray.inputs["Ray Length"].default_value = SPIDER_THICKNESS_RAY
        links.new(gin.outputs[0], ray.inputs["Target Geometry"])
        links.new(start.outputs["Vector"], ray.inputs["Source Position"])
        links.new(inward.outputs["Vector"], ray.inputs["Ray Direction"])

        store = nodes.new("GeometryNodeStoreNamedAttribute")
        store.data_type, store.domain = "FLOAT", "POINT"
        store.inputs["Name"].default_value = "thickness"
        links.new(gin.outputs[0], store.inputs["Geometry"])
        links.new(ray.outputs["Hit Distance"], store.inputs["Value"])
        links.new(store.outputs["Geometry"], gout.inputs[0])

    if not any(m.type == "NODES" and m.node_group == group for m in obj.modifiers):
        obj.modifiers.new(name, "NODES").node_group = group


def thickness_values(obj):
    """The "thickness" attribute of the evaluated inclusion (numpy array, our units)."""

    import numpy as np

    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    values = np.empty(len(mesh.vertices), np.float32)
    mesh.attributes["thickness"].data.foreach_get("value", values)
    evaluated.to_mesh_clear()

    return values


def set_subsurface(value):
    """Subsurface value (reference-scene units) of the inclusion material; returns the value used."""

    value = SPIDER_SUBSURFACE_VALUE if value is None else float(value)
    mat = bpy.data.materials.get("AMBCAT incluse")

    if mat is not None:
        mat.node_tree.nodes["AMBCAT subsurface value"].outputs[0].default_value = value * SPIDER_JOERG_SCALE

    return value


def spider_material():

    mat = new_material("AMBCAT incluse")

    nodes, links = mat.node_tree.nodes, mat.node_tree.links

    bsdf = nodes["Principled BSDF"]

    # base colour: inside occlusion -> colour ramp -> grey value x SPIDER_BASE_FACTOR (reference node chain)
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples, ao.inside, ao.only_local = SPIDER_AO_SAMPLES, True, True
    ao.inputs["Distance"].default_value = SPIDER_AO_DISTANCE

    ramp = nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    while len(elements) < len(SPIDER_RAMP):
        elements.new(0.5)
    for element, (position, colour) in zip(elements, SPIDER_RAMP):
        element.position, element.color = position, (*colour, 1.0)

    darken = nodes.new("ShaderNodeMath")
    darken.operation, darken.use_clamp = "MULTIPLY", True
    darken.inputs[1].default_value = SPIDER_BASE_FACTOR

    links.new(ao.outputs["AO"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], darken.inputs[0])
    links.new(darken.outputs["Value"], bsdf.inputs["Base Color"])

    # waxy: full subsurface scattering, as deep as the inclusion is thick there (thickness_modifier)
    thickness = nodes.new("ShaderNodeAttribute")
    thickness.attribute_type, thickness.attribute_name = "GEOMETRY", "thickness"

    value = nodes.new("ShaderNodeValue")
    value.name = value.label = "AMBCAT subsurface value"
    value.outputs[0].default_value = SPIDER_SUBSURFACE_VALUE * SPIDER_JOERG_SCALE

    depth = nodes.new("ShaderNodeMapRange")
    depth.data_type, depth.interpolation_type, depth.clamp = "FLOAT", "LINEAR", True
    depth.inputs["From Min"].default_value = 0.0
    depth.inputs["From Max"].default_value = SPIDER_THICKNESS_MAX
    depth.inputs["To Min"].default_value = 0.0
    links.new(thickness.outputs["Fac"], depth.inputs["Value"])
    links.new(value.outputs[0], depth.inputs["To Max"])

    bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    set_input(bsdf, "Subsurface Weight", 1.0)
    set_input(bsdf, "Subsurface Radius", SPIDER_SUBSURFACE_RADIUS)
    links.new(depth.outputs["Result"], bsdf.inputs["Subsurface Scale"])
    set_input(bsdf, "Subsurface IOR", SPIDER_SUBSURFACE_IOR)
    set_input(bsdf, "Roughness", setting("SPIDER_ROUGHNESS"))
    if setting("SPIDER_DIFFUSE_ROUGHNESS") is not None:
        set_input(bsdf, "Diffuse Roughness", setting("SPIDER_DIFFUSE_ROUGHNESS"))
    set_input(bsdf, "IOR", SPIDER_IOR)
    set_input(bsdf, "Specular IOR Level", SPIDER_SPECULAR)
    set_input(bsdf, "Specular Tint", (*SPIDER_SPECULAR_TINT, 1.0))

    for node, x, y in ((ao, -950, 0), (ramp, -700, 0), (darken, -400, 0), (thickness, -700, -400),
                       (value, -700, -600), (depth, -400, -400)):
        node.location = (x, y)

    return mat


def amber_material():

    mat = new_material("AMBCAT amber")

    nodes, links = mat.node_tree.nodes, mat.node_tree.links

    bsdf = nodes["Principled BSDF"]

    # surface: mostly glass, strong warm reflections
    set_input(bsdf, "Base Color", (*AMBER_COLOUR, 1.0))
    set_input(bsdf, "Roughness", setting("AMBER_ROUGHNESS"))
    set_input(bsdf, "IOR", AMBER_IOR)
    set_input(bsdf, "Transmission Weight", AMBER_TRANSMISSION)
    set_input(bsdf, "Specular IOR Level", AMBER_SPECULAR)
    set_input(bsdf, "Specular Tint", (*AMBER_SPECULAR_TINT, 1.0))
    set_input(bsdf, "Alpha", 1.0)

    # inside: absorption, the longer the path the deeper the colour
    absorption = nodes.new("ShaderNodeVolumeAbsorption")
    absorption.inputs["Color"].default_value = (*AMBER_ABSORPTION, 1.0)
    absorption.inputs["Density"].default_value = AMBER_DENSITY

    output = nodes["Material Output"]
    links.new(absorption.outputs["Volume"], output.inputs["Volume"])

    absorption.location = (output.location.x - 300, output.location.y - 250)

    # EEVEE (viewport Material Preview): refraction instead of a blended skin
    if hasattr(mat, "use_raytrace_refraction"):
        mat.use_raytrace_refraction = True

    mat.use_backface_culling = False

    return mat


def find_hdri():

    from pathlib import Path

    if not WORLD_HDRI:
        return None

    here = Path(__file__).resolve().parent

    for folder in WORLD_HDRI_DIRS:
        path = (here / folder / WORLD_HDRI).resolve()
        if path.exists():
            return path

    return None


def dome_world(colour):
    """A uniform dome light (render profile "dome"): the same colour for every ray, strength 1, no photo."""

    w = bpy.data.worlds.new("AMBCAT dome")
    bpy.context.scene.world = w
    w.use_nodes = True

    nodes, links = w.node_tree.nodes, w.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputWorld")
    dome = nodes.new("ShaderNodeBackground")
    dome.inputs["Color"].default_value = (*colour, 1.0)
    dome.inputs["Strength"].default_value = 1.0
    links.new(dome.outputs["Background"], output.inputs["Surface"])


def world():
    """The amber variant's world: the reference RenderTest_01 (white + photo). Returns the HDRI used (None: white)."""

    scene = bpy.context.scene
    w = bpy.data.worlds.new("AMBCAT world")
    scene.world = w
    w.use_nodes = True

    nodes, links = w.node_tree.nodes, w.node_tree.links
    nodes.clear()


    output = nodes.new("ShaderNodeOutputWorld")
    path = nodes.new("ShaderNodeLightPath")

    white = nodes.new("ShaderNodeBackground")
    white.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    white.inputs["Strength"].default_value = WORLD_WHITE

    camera_white = nodes.new("ShaderNodeBackground")
    camera_white.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    photo = nodes.new("ShaderNodeBackground")
    hdri = find_hdri()

    if hdri is not None:
        coords = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, WORLD_HDRI_ROTATION)
        mapping.inputs["Scale"].default_value = (-1.0, 1.0, 1.0)
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri), check_existing=True)
        links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        links.new(env.outputs["Color"], photo.inputs["Color"])
    else:
        print(f"[SHADER] {WORLD_HDRI} not found in {', '.join(WORLD_HDRI_DIRS)}: plain white light")
        photo.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

    both = nodes.new("ShaderNodeAddShader")
    links.new(white.outputs["Background"], both.inputs[0])
    links.new(photo.outputs["Background"], both.inputs[1])

    # through glass: only the photo; reflections: white + photo; camera: white; the rest: white + photo
    transmission = nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Transmission Ray"], transmission.inputs["Fac"])
    links.new(both.outputs["Shader"], transmission.inputs[1])
    links.new(photo.outputs["Background"], transmission.inputs[2])

    glossy = nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Glossy Ray"], glossy.inputs["Fac"])
    links.new(transmission.outputs["Shader"], glossy.inputs[1])
    links.new(both.outputs["Shader"], glossy.inputs[2])

    camera = nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Camera Ray"], camera.inputs["Fac"])
    links.new(glossy.outputs["Shader"], camera.inputs[1])
    links.new(camera_white.outputs["Background"], camera.inputs[2])

    links.new(camera.outputs["Shader"], output.inputs["Surface"])

    return hdri


def light_rig(centre, radius, collection=None):
    """The empty "AMBCAT light rig" at centre, scaled by radius, with the LIGHT_LAMPS (none by default) as
    children; called again with another centre / radius it moves the rig and sets the lamp power for that size."""

    collection = collection or bpy.context.scene.collection
    rig = bpy.data.objects.get("AMBCAT light rig")

    if rig is None:
        rig = bpy.data.objects.new("AMBCAT light rig", None)
        rig.empty_display_type = "SPHERE"
        collection.objects.link(rig)

        for spec in LIGHT_LAMPS:
            lamp = bpy.data.objects.new(spec["name"], bpy.data.lights.new(spec["name"], "AREA"))
            lamp.data.shape = "SQUARE"
            lamp.data.size = spec["size"]
            lamp.parent = rig
            lamp.location = spec["position"]
            lamp.rotation_euler = spec["rotation"]
            # lamps light the scene but are not seen in the images
            lamp.visible_camera = False
            collection.objects.link(lamp)

    rig.location = centre
    rig.scale = (radius, radius, radius)

    for spec in LIGHT_LAMPS:
        bpy.data.objects[spec["name"]].data.energy = spec["energy_per_radius2"] * radius ** 2

    return rig


def set_light(kinds, centre, radius, collection=None, transparent_glass=None):
    """Light, colour transform, bounces and caustics (the same for every variant: the world, WORLD_*; lamps of the
    rig if any). transparent_glass: the background seen through glass as transparency (None: the default
    WORLD_TRANSPARENT_GLASS; only with amber). Returns a line for the log."""

    scene = bpy.context.scene

    dome = setting("dome")

    if dome:
        dome_world(dome)
        hdri = None
    else:
        hdri = world()

    light_rig(centre, radius, collection)
    view = WORLD_VIEW

    try:
        scene.view_settings.view_transform = view
    except TypeError:
        view = "Standard"
        scene.view_settings.view_transform = view

    bounces = WORLD_BOUNCES
    c = scene.cycles
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = bounces["max"], bounces["diffuse"], bounces["glossy"]
    c.transmission_bounces, c.volume_bounces = bounces["transmission"], bounces["volume"]
    c.transparent_max_bounces = bounces["transparent"]
    c.caustics_reflective = c.caustics_refractive = WORLD_CAUSTICS
    glass = (bool(transparent_glass) if transparent_glass is not None and "amber" in kinds
             else WORLD_TRANSPARENT_GLASS)
    c.film_transparent_glass = glass
    c.film_transparent_roughness = 0.1

    lamps = f" + {len(LIGHT_LAMPS)} lamps" if LIGHT_LAMPS else ""

    sky = (f"dome light {tuple(dome)}" if dome
           else f"white + environment photo {hdri if hdri else 'MISSING (plain white)'}")

    return (f"{sky}{lamps}, colour transform "
            f"{view}, {bounces['max']} bounces" + (", transparent glass" if glass and "amber" in kinds else ""))


def material_for(kind):

    return spider_material() if kind == "incluse" else amber_material()


def apply_to_scene():
    """Gives every *_incluse / *_amber object of the open file the matching material."""

    made = {}

    for obj in bpy.data.objects:

        if obj.type != "MESH":
            continue

        kind = next((k for k in ("incluse", "amber") if obj.name.split(".")[0].endswith("_" + k)), None)

        if kind is None:
            continue

        if kind not in made:
            made[kind] = material_for(kind)

        obj.data.materials.clear()
        obj.data.materials.append(made[kind])

        if kind == "amber":
            obj.visible_shadow = AMBER_CASTS_SHADOW
        else:
            thickness_modifier(obj)

        print(f"[SHADER] {obj.name}: {made[kind].name}")


if __name__ == "__main__":
    apply_to_scene()
