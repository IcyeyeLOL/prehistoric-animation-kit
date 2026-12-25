"""The depth map of a 3D subject: how far away its front is at every pixel of the drawing it was built on.

film.py uses it to turn a pixel of the drawing into a 3D point, so that a label stays on its spot while the camera
flies. Make it once, after the 3D subject is finished:

python engine/depth.py films/<film>/scenes/animal_parts.npz films/<film>/depth.npz
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import packed
from engine.places import H, W

EYE = 5.4 / math.tan(math.radians(9. / 2))           # distance of the camera the drawing was made for (see solids.py)
UNIT = 100                                           # drawing pixels per scene unit
BACKGROUND = 9.                                      # depth where there is no subject; check.py refuses labels there


def depth_map(parts):
    """The depth of the front-most part at every pixel. parts: a list with "points" (n, 3) in scene units."""
    nearest = np.full((H, W), BACKGROUND, np.float32)
    brush = np.ones((3, 3), np.uint8)
    for part in parts:
        if part["material"] == "line":               # a stand-in that only gives an outline
            continue
        right, away, up = part["points"].T
        further = 1 + away / EYE                     # every point lies on the line of sight of its own pixel
        x = np.round(right * UNIT / further + W / 2).astype(int)
        y = np.round(H / 2 - up * UNIT / further).astype(int)
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        depth = np.full((H, W), BACKGROUND, np.float32)
        np.minimum.at(depth, (y[inside], x[inside]), away[inside].astype(np.float32))
        depth = np.where(depth < BACKGROUND, depth, cv2.erode(depth, brush))     # closes the gaps between points
        nearest = np.minimum(nearest, depth)
    return nearest


if __name__ == "__main__":
    source, target = sys.argv[1:]
    np.savez_compressed(target, depth=depth_map(packed.load_parts(source)))
    print(target, f"{os.path.getsize(target) / 1e6:.1f} MB")
