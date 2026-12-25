"""Films a camera path through a 3D scene, the subject only, see-through behind. Runs inside Blender; run3d.py starts it.

blender -b --factory-startup -P engine/film3d.py -- <film> <camera.json> <folder> <height> <samples> <first> <last> [step]
Instead of <first> <last> [step], a list such as 0,12,30 films just those frames.

The camera file:
    "scene"   module in films/<film>/scenes with a function build(width, height, samples) that makes the whole scene
    "fps", "keys"   the camera path, see engine/camera.py
    "move"    optional {"object": [x, y, z]}: put objects of the scene somewhere else
    "blood"   optional {"vessels": file in the scenes folder, "none_left_of": x}: small lights run along the vessels
"""
import importlib
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path[:0] = [ROOT, f"{ROOT}/engine"]

from engine import camera

DOT_GAP = 1.0                                        # scene units between two lights in a vessel
DOT_SPEED = .62                                      # units per second
PULSE = 1.25                                         # seconds between two heartbeats of a big, slow heart


def make_dots(file):
    """One small glowing ball for every light, and what it needs to find its way. Two balls never touch."""
    import look
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=1)
    ball = bpy.context.object
    bpy.ops.object.shade_smooth()
    shape = ball.data
    shape.materials.append(look.glow("FFE3A6", 1.5))
    bpy.data.objects.remove(ball)
    dots = []
    with open(file, encoding="utf8") as handle:
        vessels = json.load(handle)["vessels"]
    for i, vessel in enumerate(vessels):
        line = np.array(vessel["scene"], float)
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        radius = np.linspace(*vessel["width"], len(line)) / 200      # widths are in drawing pixels, 100 to a unit
        count = math.ceil(along[-1] / DOT_GAP)
        for j in range(count):
            dot = bpy.data.objects.new("dot", shape)
            bpy.context.collection.objects.link(dot)
            look.hide(dot)                           # it lights nothing and throws no shadow
            dots.append((dot, line, along, radius, vessel["colour"], j * DOT_GAP + i * .37, count * DOT_GAP))
    return dots


def move_dots(dots, seconds, eye, none_left_of):
    """Puts every light where it is at this moment: red ones away from the heart, blue ones back to it, in a slow surge."""
    surge = .30 * PULSE / (2 * math.pi) * math.sin(2 * math.pi * seconds / PULSE)
    run = DOT_SPEED * (seconds - surge)
    for dot, line, along, radius, colour, start, loop in dots:
        place = (start + run) % loop
        size = min(1, max(0, min(place, along[-1] - place) / .25))   # grows at one end of the vessel, shrinks at the other
        if colour != "red":
            place = along[-1] - place
        centre = np.array([np.interp(place, along, line[:, axis]) for axis in range(3)])
        thick = float(np.interp(place, along, radius))
        if none_left_of is not None:                 # lights must not run out of the end of the vessel into the open mouth
            size *= min(1, max(0, (centre[0] - none_left_of) / .2))
        towards_eye = np.array(eye) - centre
        dot.location = centre + towards_eye / np.linalg.norm(towards_eye) * thick * .92      # on the near side
        dot.scale = [max(1e-4, thick * .36 * size)] * 3


def aim(blender_camera, keys, seconds):
    """Sets Blender's camera to the path. Must match view_at() in places.py, or place and subject drift apart."""
    spot, turn, height, distance, lens = camera.pose(keys, seconds)
    turn, height, spot = math.radians(turn), math.radians(height), Vector(spot)
    outward = Vector((math.sin(turn) * math.cos(height), -math.cos(turn) * math.cos(height), math.sin(height)))
    blender_camera.location = spot + distance * outward
    blender_camera.rotation_mode = "QUATERNION"
    blender_camera.rotation_quaternion = (spot - blender_camera.location).to_track_quat("-Z", "Y")
    blender_camera.data.sensor_fit = "VERTICAL"
    blender_camera.data.angle = math.radians(lens)
    blender_camera.data.clip_end = 500


def frames_wanted(arguments):
    if "," in arguments[0]:
        return [int(number) for number in arguments[0].split(",") if number]
    step = int(arguments[2]) if len(arguments) > 2 else 1
    return list(range(int(arguments[0]), int(arguments[1]) + 1, step))


def main():
    film, camera_file, folder, height, samples, *frames = sys.argv[sys.argv.index("--") + 1:]
    height = int(height)
    width = round(height * 16 / 9 / 2) * 2
    path = camera.load(camera_file)
    folder = os.path.abspath(folder).replace("\\", "/")
    os.makedirs(folder, exist_ok=True)
    scenes = f"{ROOT}/films/{film}/scenes"
    sys.path.insert(0, scenes)

    started = time.time()
    importlib.import_module(path["scene"]).build(width, height, int(samples))
    for name, place in path.get("move", {}).items():
        bpy.data.objects[name].location = place
    scene = bpy.context.scene
    scene.render.film_transparent = True             # nothing behind the subject: the painted place comes there
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.use_persistent_data = True          # keep the scene on the graphics card between frames
    scene.render.use_motion_blur = False             # blur.py does that later, for subject and place together
    blood = path.get("blood")
    dots = make_dots(f"{scenes}/{blood['vessels']}") if blood else []
    print(f"3D scene {path['scene']} built in {time.time() - started:.1f} s", flush=True)

    started, made = time.time(), 0
    for number in frames_wanted(frames):
        file = f"{folder}/{number:04d}.png"
        if os.path.exists(file):
            continue
        seconds = number / path["fps"]
        aim(scene.camera, path["keys"], seconds)
        if dots:
            move_dots(dots, seconds, scene.camera.location, blood.get("none_left_of"))
        scene.render.filepath = file + ".part.png"
        bpy.ops.render.render(write_still=True)
        os.replace(file + ".part.png", file)         # so a broken-off picture never counts as finished
        made += 1
        if made % 25 == 0:
            print(f"3D frame {number}, {(time.time() - started) / made:.2f} s each", flush=True)
    print(f"3D {made} frames at {(time.time() - started) / max(1, made):.2f} s each, {width} x {height}", flush=True)


main()
