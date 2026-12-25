"""The opened Spinosaurus as a 3D scene.

build(w, h, samples) makes the animal, the light and a camera that sees it exactly as it was drawn, 100 picture pixels to
a unit: x is right, y is away from the viewer, z is up, and the cut edge of the body lies in the plane y = 0.
The shapes come ready made from animal_parts.npz; recipe/animal/make_animal.py makes that file.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path[:0] = [os.path.abspath(f"{HERE}/../../.."), os.path.abspath(f"{HERE}/../../../engine")]

import look
from engine import packed

EYE = 68.61                                          # distance of the first camera; with 9 degrees the picture is 10.8 units high


def materials():
    """What each word in animal_parts.npz looks like. "line" is a stand-in that only gives its outline."""
    return {
        "bone": look.bone(),
        "thigh_bone": look.material("thigh_bone", "bone", .55, shine=.35, relief=[(160, .22, 3), (420, .25, 2)]),
        "tooth": look.material("tooth", "FFFDF4", .25, .4, painted=False),
        "muscle": look.muscle(),
        "artery": look.artery(),
        "vein": look.vein(),
        "organ": look.material("organ", "skin", .30, .45, .18, relief=[(30, .10, 2)]),
        "shell": look.material("shell", "F6E7C8", .55, .05, shine=.3, relief=[(60, .10, 3)]),
        "disc": look.material("disc", "C9DDE2", .35, .2, .1, painted=False),
        "dark": look.material("dark", "1C0B09", .9, shine=.1, painted=False),
        "line": None,
    }


def build(w=1920, h=1080, samples=16):
    look.start(w, h, samples, noise_limit=.008)      # finer than usual: the animal is full of thin things
    look.camera((0, -EYE, 0), (0, 0, 0), 9.)
    look.lights((-.58, -.50, .64), sun=4.0, fill=.40, sky=.27)
    material = materials()
    for part in packed.load_parts(f"{HERE}/animal_parts.npz"):
        ob = look.mesh(part["name"], part["points"], part["faces"], material[part["material"]], part["colours"], part["fibres"])
        if part["line"] > 0:
            look.outline(ob, part["line"])
        if part["material"] == "line":
            look.remove(ob)
