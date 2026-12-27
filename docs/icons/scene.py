"""Blender scene for the page icons: a document in frosted glass with one part lit from inside.

build.py starts a background Blender with this script and passes one settings dict as JSON.
Lengths are in Blender units, and a colour of null marks the part that is lit.
"""

import json
import math
import sys

import bmesh
import bpy
from mathutils import Vector

if bpy.app.version >= (4, 0, 0):
    raise SystemExit("需要 Blender 3.6：4.x 改了材质参数的名称，这个脚本不兼容。")

S = json.loads(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def add(name, data=None):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    return obj


def linear(color):
    """Blender takes linear RGB, while the palettes are written as web hex."""
    channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return (*(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels), 1)


def material(name, **inputs):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = next(node for node in mat.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    for key, value in inputs.items():
        shader.inputs[key.replace("_", " ").title()].default_value = value
    return mat, shader


def glass(color, roughness, transmission):
    """Subsurface scattering carries the light of the lit part into its neighbours."""
    mat, shader = material(
        "glass",
        base_color=linear(color),
        roughness=roughness,
        transmission=transmission,
        subsurface=S["subsurface"],
        subsurface_color=linear(color),
        subsurface_radius=(0.5, 0.35, 0.3),
        clearcoat=0.6,
        clearcoat_roughness=0.12,
    )
    shader.inputs["IOR"].default_value = 1.3
    return mat


def lit_glass():
    """The camera sees a soft gradient, while the other parts receive a far stronger light.

    With one strength for both, either the neighbours stay dark or the lit part burns out.
    """
    mat, shader = material(
        "lit", base_color=linear("#3a1c00"), roughness=0.35, specular=0.35, clearcoat=0.6
    )
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    output = next(node for node in nodes if node.type == "OUTPUT_MATERIAL")

    place = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Location"].default_value = (0.18, 0, 0)
    mapping.inputs["Scale"].default_value = (0.95, 0.6, 1.7)
    gradient = nodes.new("ShaderNodeTexGradient")
    gradient.gradient_type = "SPHERICAL"
    ramp = nodes.new("ShaderNodeValToRGB")
    core, middle, edge = map(linear, S["lit"])
    outer, inner = ramp.color_ramp.elements
    outer.color, outer.position = edge, 0
    inner.color, inner.position = core, 0.95
    ramp.color_ramp.elements.new(0.45).color = middle
    link(place.outputs["Object"], mapping.inputs["Vector"])
    link(mapping.outputs["Vector"], gradient.inputs["Vector"])
    link(gradient.outputs["Color"], ramp.inputs["Fac"])
    link(ramp.outputs["Color"], shader.inputs["Emission"])

    cast = nodes.new("ShaderNodeEmission")
    cast.inputs["Color"].default_value = linear(S["spill"])
    cast.inputs["Strength"].default_value = S["power"]
    rays = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    link(rays.outputs["Is Camera Ray"], mix.inputs["Fac"])
    link(cast.outputs[0], mix.inputs[1])
    link(shader.outputs[0], mix.inputs[2])
    link(mix.outputs[0], output.inputs["Surface"])
    return mat


def arc(x, z, radius, start, end, steps=10):
    angles = [math.radians(start + (end - start) * i / steps) for i in range(steps + 1)]
    return [(x + radius * math.cos(a), z + radius * math.sin(a)) for a in angles]


def panel(top, bottom, upper, lower, fold=0):
    """Front outline of a sheet or slice, given its corner radii. A fold cuts the top right corner."""
    left, right = -S["width"] / 2, S["width"] / 2
    if fold:
        corner = [(right - fold, top), (right, top - fold)]
    else:
        corner = arc(right - upper, top - upper, upper, 90, 0)
    return [
        *arc(left + upper, top - upper, upper, 180, 90),
        *corner,
        *arc(right - lower, bottom + lower, lower, 0, -90),
        *arc(left + lower, bottom + lower, lower, -90, -180),
    ]


def solid(name, outline, front, back, mat, bevel, location=(0, 0, 0)):
    """Extrude an outline from front to back and round its edges."""
    n = len(outline)
    faces = [range(n), range(2 * n - 1, n - 1, -1)]
    faces += [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x, y, z) for y in (front, back) for x, z in outline], [], faces)
    shape = bmesh.new()
    shape.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(shape, faces=shape.faces)
    shape.to_mesh(mesh)
    shape.free()
    mesh.use_auto_smooth = True
    mesh.auto_smooth_angle = math.radians(45)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.materials.append(mat)

    obj = add(name, mesh)
    obj.parent = icon
    obj.location = location
    if bevel:
        rounding = obj.modifiers.new("bevel", "BEVEL")
        rounding.width = bevel
        rounding.segments = 6
        rounding.limit_method = "ANGLE"
        rounding.angle_limit = math.radians(50)
        rounding.harden_normals = True


def write(first, step, front, location):
    """Lines of text as raised bars, the first at height `first`. Without a bevel the ends are square."""
    text = S["text"]
    ink, _ = material("ink", base_color=linear(S["ink"]), roughness=0.5)
    half = text["size"] / 2
    left = text["margin"] - S["width"] / 2
    for i, share in enumerate(text["widths"]):
        z = first - i * step
        right = left + (S["width"] - 2 * text["margin"]) * share
        if text["bevel"]:
            bar = arc(left + half, z, half, 90, 270, 8) + arc(right - half, z, half, -90, 90, 8)
        else:
            bar = [(left, z + half), (left, z - half), (right, z - half), (right, z + half)]
        solid("text", bar, front - 0.012, front + 0.01, ink, text["bevel"], location)


def slices():
    """One page cut into slices from top to bottom, with the lit one pushed out."""
    front, back = -S["depth"] / 2, S["depth"] / 2
    count, fold, right = len(S["heights"]), S["fold"], S["width"] / 2
    room = S["height"] - S["gap"] * (count - 1)
    top = S["height"] / 2
    for i, (share, color) in enumerate(zip(S["heights"], S["colors"])):
        height = share / sum(S["heights"]) * room
        bottom = top - height
        upper = S["radius"] if i == 0 else S["cut_radius"]
        lower = S["radius"] if i == count - 1 else S["cut_radius"]
        outline = panel(top, bottom, upper, lower, 0 if i else fold)
        if color:
            mat = glass(color, S["roughness"], S["transmission"])
            solid("slice", outline, front, back, mat, S["bevel"])
        else:
            # The gradient is centred on the object's origin, so that has to be the slice's centre.
            middle = (top + bottom) / 2
            x, y, z = S["slide"]
            outline = [(px, pz - middle) for px, pz in outline]
            solid("lit slice", outline, front, back, lit, S["bevel"], (x, y, z + middle))
            if S["text"]:
                step = 0.3348 * height
                write(middle + step * (len(S["text"]["widths"]) - 1) / 2, step, front, S["slide"])
        if i == 0:
            inner, crease = right - fold, top - fold
            flap = [
                (inner, top - 0.03),
                (inner, crease + 0.07),
                *arc(inner + 0.07, crease + 0.07, 0.07, 180, 270, 6),
                (right - 0.03, crease),
            ]
            solid("fold", flap, front - 0.05, front + 0.01, glass(S["flap"], 0.35, 0.35), 0.012)
        top = bottom - S["gap"]


def sheets():
    """Whole pages standing one behind another, with the lit one drawn up."""
    front, back, top = -S["depth"] / 2, S["depth"] / 2, S["height"] / 2
    outline = panel(top, -top, S["radius"], S["radius"], S["fold"])
    for position, color in zip(S["positions"], S["colors"]):
        mat = glass(color, S["roughness"], S["transmission"]) if color else lit
        solid("sheet" if color else "lit sheet", outline, front, back, mat, S["bevel"], position)
        if not color:
            write(top - S["text"]["top"], S["text"]["step"], front, position)


icon = add("icon")
lit = lit_glass()
{"slices": slices, "sheets": sheets}[S["shape"]]()
# Turning first and tilting second keeps the upright edges upright in the picture.
icon.rotation_mode = "ZXY"
icon.rotation_euler = [math.radians(angle) for angle in S["rotation"]]

camera = add("camera", bpy.data.cameras.new("camera"))
camera.data.type = "ORTHO"
camera.data.ortho_scale = S["view"]
camera.location = (S["center"][0], -10, S["center"][1])
camera.rotation_euler = (math.pi / 2, 0, 0)
scene.camera = camera

lamps = {
    "key": ((-3.2, -5, 4.2), 4.5, (1, 0.98, 0.95)),
    "fill": ((4.5, -4, 0.5), 3.5, (0.85, 0.88, 1)),
    "back": ((0, 4, 4), S["back_size"], (0.9, 0.92, 1)),
    "front": ((0, -7, -1), 5, (1, 1, 1)),
}
for power, (name, (location, size, color)) in zip(S["lights"], lamps.items()):
    lamp = add(name, bpy.data.lights.new(name, "AREA"))
    lamp.data.shape = "DISK"
    lamp.data.size = size
    lamp.data.energy = power
    lamp.data.color = color
    lamp.location = location
    lamp.rotation_euler = (-Vector(location)).to_track_quat("-Z", "Y").to_euler()

scene.world = bpy.data.worlds.new("world")
scene.world.use_nodes = True
sky = next(node for node in scene.world.node_tree.nodes if node.type == "BACKGROUND")
sky.inputs["Color"].default_value = linear(S["world"])
sky.inputs["Strength"].default_value = S["ambient"]

scene.render.engine = "CYCLES"
scene.cycles.samples = S["samples"]
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 14
scene.cycles.transmission_bounces = 10
scene.cycles.sample_clamp_indirect = 6
scene.render.film_transparent = True
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x = scene.render.resolution_y = S["size"]
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"

if S["blend"]:
    # Blender's own file panel remembers the home folder, which does not belong in a shared file.
    # A short path only overwrites the start of the old one, so the field is filled up first.
    for area in (area for screen in bpy.data.screens for area in screen.areas):
        for space in area.spaces:
            if space.type == "FILE_BROWSER" and space.params:
                room = space.params.bl_rna.properties["directory"].length_max
                space.params.directory = b"/" * (room - 1)
                space.params.directory = b"//"
    scene.render.filepath = "//render.png"
    bpy.ops.wm.save_as_mainfile(filepath=S["blend"], compress=True)
scene.render.filepath = S["output"]
bpy.ops.render.render(write_still=True)
