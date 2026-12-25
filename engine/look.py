"""The look of every 3D scene: solid shapes, white bone, strong living colours, a dark brown line round each thing.

Runs inside Blender. A scene script uses it in this order:
    look.start(w, h, samples)                 empty scene, render settings
    look.camera(position, target, angle)      a first camera; the film moves it later
    look.lights(towards_sun, sun, fill, sky)  one warm sun, a weak fill light, a pale sky
    ob = look.mesh(name, points, faces, look.bone(), colours)
    look.outline(ob, .012)                    the dark line round it
Directions: x is right, y is away from the viewer, z is up. Behind the shapes the picture is see-through,
so that a painted place can be put there afterwards.
"""
import math

import bpy
import numpy as np
from mathutils import Vector

COLOURS = {
    "bone": "FBF4E4",
    "artery": "F0202A",
    "vein": "2F6BFF",
    "muscle": "BE2A26",
    "skin": "E98B80",        # living, wet tissue: the skin of the bone, organs
    "outline": "3B1512",
    "sun": "FFFAF3",
    "fill": "FFC9A3",
    "sky": "FFF3EA",
}


def linear(colour):
    """A name from COLOURS or a hex colour such as "FBF4E4" -> (r, g, b, 1) the way Blender counts light."""
    text = COLOURS.get(colour, colour)
    c = np.array([int(text[i:i + 2], 16) for i in (0, 2, 4)]) / 255.
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return tuple(c) + (1.,)


# ---------- scene ----------

def use_graphics_card():
    """Render on the graphics card if Blender can use it. Returns the kind that was found, or None for the processor."""
    settings = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            settings.compute_device_type = kind
        except TypeError:                                  # this Blender does not know that kind
            continue
        settings.get_devices()
        for device in settings.devices:
            device.use = device.type == kind
        if any(device.use for device in settings.devices):
            return kind
    return None


def start(w=1920, h=1080, samples=32, noise_limit=.03):
    """Empty scene with the render settings of the film. A smaller noise_limit gives cleaner fine detail and takes longer."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    card = use_graphics_card()

    cycles = scene.cycles
    cycles.device = "GPU" if card else "CPU"
    cycles.samples = samples
    cycles.use_adaptive_sampling = True
    cycles.adaptive_threshold = noise_limit
    cycles.use_denoising = True                            # 16 samples are enough because the noise is cleaned afterwards
    cycles.denoiser = "OPTIX" if card == "OPTIX" else "OPENIMAGEDENOISE"
    cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cycles.max_bounces = 5
    cycles.diffuse_bounces = 2
    cycles.glossy_bounces = 2
    cycles.transmission_bounces = 2
    cycles.transparent_max_bounces = 12                    # the outlines are see-through from the front, and many lie behind each other
    cycles.caustics_reflective = False
    cycles.caustics_refractive = False
    cycles.sample_clamp_indirect = 3

    render = scene.render
    render.resolution_x = w
    render.resolution_y = h
    render.resolution_percentage = 100
    render.use_persistent_data = True                      # keep the scene on the card between frames
    render.film_transparent = True
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"

    view = scene.view_settings                             # true colours: a glowing FF0000 comes out as FF0000
    view.view_transform = "Standard"
    view.look = "None"
    view.exposure = 0
    view.gamma = 1
    return scene


def camera(position, target, angle=15.):
    """angle: how much the picture shows from top to bottom, in degrees."""
    data = bpy.data.cameras.new("camera")
    data.sensor_fit = "VERTICAL"
    data.angle = math.radians(angle)
    data.clip_start = .001
    data.clip_end = 100
    ob = bpy.data.objects.new("camera", data)
    ob.location = position
    ob.rotation_euler = (Vector(target) - Vector(position)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(ob)
    bpy.context.scene.camera = ob
    bpy.context.view_layer.update()
    return ob


def lights(towards_sun, sun=3.45, fill=.34, sky=.27):
    """A warm sun, a faint warm light from the lower right, and a pale sky so that shadows are never black."""
    def lamp(name, towards, energy, colour, softness):
        data = bpy.data.lights.new(name, "SUN")
        data.energy = energy
        data.color = linear(colour)[:3]
        data.angle = math.radians(softness)                # a wide lamp gives soft shadow edges
        ob = bpy.data.objects.new(name, data)
        ob.rotation_euler = Vector(towards).to_track_quat("Z", "Y").to_euler()
        bpy.context.collection.objects.link(ob)
    lamp("sun", towards_sun, sun, "sun", 5)
    lamp("fill", (.75, -.62, .30), fill, "fill", 40)

    world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = linear("sky")
    background.inputs["Strength"].default_value = sky
    bpy.context.scene.world = world


# ---------- materials ----------

def material(name, colour, rough=.5, coat=0., glow_through=0., reach=(1., .45, .30), reach_size=.03, shine=.5,
             painted=True, relief=(), along_fibres=None):
    """One plain solid material.

    painted       use the colours stored in the mesh instead of the one plain colour
    coat          wet, varnished surface
    glow_through  light that enters and comes out again nearby, as in flesh; reach = how far for red, green, blue
    relief        fine bumps: (fineness, strength, detail) for each layer of noise
    along_fibres  (across, along): stretch the relief along the fibres of a muscle; the mesh then needs fibre coordinates
    """
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    surface = nodes["Principled BSDF"].inputs
    surface["Base Color"].default_value = linear(colour)
    surface["Roughness"].default_value = rough
    surface["Coat Weight"].default_value = coat
    surface["Coat Roughness"].default_value = .12
    surface["Specular IOR Level"].default_value = shine
    surface["Subsurface Weight"].default_value = glow_through
    surface["Subsurface Radius"].default_value = reach
    surface["Subsurface Scale"].default_value = reach_size
    if painted:
        paint = nodes.new("ShaderNodeVertexColor")
        paint.layer_name = "Col"
        link(paint.outputs[0], surface["Base Color"])

    previous = None
    for fineness, strength, detail in relief:
        where = nodes.new("ShaderNodeTexCoord")
        size = nodes.new("ShaderNodeMapping")
        noise = nodes.new("ShaderNodeTexNoise")
        bump = nodes.new("ShaderNodeBump")
        if along_fibres:
            across, along = along_fibres
            size.inputs["Scale"].default_value = (across * fineness, along * fineness, 1)
            bump.inputs["Distance"].default_value = .004
        else:
            size.inputs["Scale"].default_value = (fineness, fineness, fineness)
            bump.inputs["Distance"].default_value = .5 / fineness          # Blender's own start value is almost flat
        noise.inputs["Scale"].default_value = 1
        noise.inputs["Detail"].default_value = detail
        bump.inputs["Strength"].default_value = strength
        link(where.outputs["UV" if along_fibres else "Object"], size.inputs[0])
        link(size.outputs[0], noise.inputs[0])
        link(noise.outputs[0], bump.inputs["Height"])
        if previous:
            link(previous.outputs[0], bump.inputs["Normal"])
        previous = bump
    if previous:
        link(previous.outputs[0], surface["Normal"])
    return mat


def bone():
    """White, dry, with a fine sandy grain that holds up close. Needs painted colours."""
    return material("bone", "bone", .55, shine=.35, relief=[(420, .34, 3), (1500, .30, 2)])


def muscle():
    """Wet red fibres. Needs painted colours and fibre coordinates: u across, v along the fibres."""
    return material("muscle", "muscle", .36, .30, .10, relief=[(1, .55, 3)], along_fibres=(420, 7))


def artery():
    return material("artery", "artery", .22, .7, .12, reach_size=.02, painted=False)


def vein():
    return material("vein", "vein", .22, .7, .10, (.3, .45, 1.), .02, painted=False)


def bone_skin():
    """The thin pink living skin round a bone (periosteum)."""
    return material("bone_skin", "skin", .30, .45, .25, reach_size=.02, painted=False, relief=[(70, .10, 2)])


def muscle_sheet():
    """The thin pale see-through sheet round a muscle (fascia). The painted colour is not a colour here but how solid it is, 0 to 1."""
    if "muscle_sheet" in bpy.data.materials:
        return bpy.data.materials["muscle_sheet"]
    mat = material("muscle_sheet", "F9D3C8", .28, .6, painted=False, relief=[(1, .35, 2)], along_fibres=(60, 9))
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    solid = nodes.new("ShaderNodeVertexColor")
    solid.layer_name = "Col"
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    link(solid.outputs[0], mix.inputs[0])
    link(clear.outputs[0], mix.inputs[1])
    link(nodes["Principled BSDF"].outputs[0], mix.inputs[2])
    link(mix.outputs[0], nodes["Material Output"].inputs[0])
    return mat


def glow(colour, strength=1.):
    """A surface that shines by itself and needs no light."""
    mat = bpy.data.materials.new("glow")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    shine = nodes.new("ShaderNodeEmission")
    shine.inputs[0].default_value = linear(colour)
    shine.inputs[1].default_value = strength
    mat.node_tree.links.new(shine.outputs[0], nodes["Material Output"].inputs[0])
    return mat


def _line():
    """Dark brown seen from behind, nothing at all seen from the front."""
    if "outline" in bpy.data.materials:
        return bpy.data.materials["outline"]
    mat = glow("outline")
    mat.name = "outline"
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    side = nodes.new("ShaderNodeNewGeometry")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    link(side.outputs["Backfacing"], mix.inputs[0])
    link(clear.outputs[0], mix.inputs[1])
    link(nodes["Emission"].outputs[0], mix.inputs[2])
    link(mix.outputs[0], nodes["Material Output"].inputs[0])
    return mat


# ---------- shapes ----------

def grid(columns, rows, wrap=False):
    """Faces for points that lie in rows of so many columns. wrap joins the last column to the first (a pipe)."""
    i, j = np.meshgrid(np.arange(columns if wrap else columns - 1), np.arange(rows - 1))
    right = (i + 1) % columns
    return np.stack((j * columns + i, j * columns + right, (j + 1) * columns + right, (j + 1) * columns + i), -1).reshape(-1, 4)


def mesh(name, points, faces, mat=None, colours=None, fibres=None, flip=False):
    """points (n, 3). faces (m, 4) or (m, 3): the numbers of their corner points.
    colours (n, 3) as linear light, fibres (n, 2) = place across and along the fibres. flip turns the faces round."""
    points = np.asarray(points, np.float32)
    faces = np.asarray(faces, np.int32)
    if flip:
        faces = faces[:, ::-1]
    corners = np.ascontiguousarray(faces).ravel()

    data = bpy.data.meshes.new(name)
    data.vertices.add(len(points))
    data.vertices.foreach_set("co", points.ravel())
    data.loops.add(len(corners))
    data.loops.foreach_set("vertex_index", corners)
    data.polygons.add(len(faces))
    data.polygons.foreach_set("loop_start", np.arange(0, len(corners), faces.shape[1], dtype=np.int32))
    data.update(calc_edges=True)
    data.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    if colours is not None:
        rgba = np.c_[np.asarray(colours, np.float32), np.ones(len(points), np.float32)]
        data.color_attributes.new("Col", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.astype(np.float32).ravel())
    if fibres is not None:
        data.uv_layers.new(name="UV").data.foreach_set("uv", np.asarray(fibres, np.float32)[corners].ravel())
    if mat:
        data.materials.append(mat)
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    return ob


def smooth_path(points, steps=8):
    """A soft curve through points. Extra columns, such as the radius, are smoothed along with them."""
    p = np.asarray(points, float)
    q = np.vstack((2 * p[0] - p[1], p, 2 * p[-1] - p[-2]))
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for t in np.linspace(0, 1, steps, endpoint=False):
            out.append(.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
    return np.array(out + [p[-1]])


def tube(points, radius, mat, name="tube", line=.007, sides=28):
    """A round pipe with rounded ends through points (n, 3), with a dark line of the given width round it. radius: one number or one per point."""
    p = np.asarray(points, float)
    radius = np.broadcast_to(np.asarray(radius, float), (len(p),))
    along = np.gradient(p, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None]
    start_side = np.cross(along[0], (.3, .5, .8))
    start_side /= np.linalg.norm(start_side)
    turn = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    cap = np.linspace(0, math.pi / 2, 6)[:-1]

    def ring(centre, direction, side, r):
        return centre + r * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * np.cross(direction, side))

    def shape(extra):
        side = start_side.copy()
        rows = []
        r = radius[0] + extra
        for w in cap:
            rows.append(ring(p[0] - along[0] * r * math.cos(w), along[0], side, r * math.sin(w) + 1e-5))
        for i in range(len(p)):                            # carry the side direction along, so that the pipe does not twist
            side = side - along[i] * (side @ along[i])
            side /= np.linalg.norm(side)
            rows.append(ring(p[i], along[i], side, radius[i] + extra))
        r = radius[-1] + extra
        for w in cap[::-1]:
            rows.append(ring(p[-1] + along[-1] * r * math.cos(w), along[-1], side, r * math.sin(w) + 1e-5))
        return np.concatenate(rows), grid(sides, len(rows), True)

    ob = mesh(name, *shape(0), mat)
    hide(mesh(name + "_line", *shape(line), _line()))
    return ob


def hide(ob):
    """Only the camera sees this object: it throws no shadow and shows in no reflection."""
    ob.visible_shadow = False
    ob.visible_diffuse = False
    ob.visible_glossy = False
    ob.visible_transmission = False
    ob.visible_volume_scatter = False
    return ob


def _turn_outwards(data):
    """Turn a closed shape's faces outwards if they point in."""
    n = len(data.polygons)
    area = np.empty(n, np.float32)
    centre = np.empty(n * 3, np.float32)
    normal = np.empty(n * 3, np.float32)
    data.polygons.foreach_get("area", area)
    data.polygons.foreach_get("center", centre)
    data.polygons.foreach_get("normal", normal)
    centre = centre.reshape(-1, 3)
    if (area[:, None] * normal.reshape(-1, 3) * (centre - centre.mean(0))).sum() < 0:
        data.flip_normals()


def outline(ob, width):
    """The dark line round a shape: a slightly fatter copy of which only the far inside is seen, so it shows just past the edge.
    The shape should be closed. For a shape with very fine relief, give a plain stand-in of the same size, or the line gets ragged."""
    data = ob.data.copy()
    _turn_outwards(data)
    n = len(data.vertices)
    points = np.empty(n * 3, np.float32)
    normals = np.empty(n * 3, np.float32)
    data.vertices.foreach_get("co", points)
    data.vertex_normals.foreach_get("vector", normals)
    data.materials.clear()
    data.materials.append(_line())
    data.vertices.foreach_set("co", points + normals * width)
    data.update()
    line = bpy.data.objects.new(ob.name + "_line", data)
    line.matrix_world = ob.matrix_world
    bpy.context.collection.objects.link(line)
    return hide(line)


def remove(ob):
    """Take a stand-in shape away again once its outline has been made."""
    bpy.data.objects.remove(ob)
