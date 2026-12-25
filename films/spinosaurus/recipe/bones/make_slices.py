"""Makes the two cut thigh bones of the film: the relief and colour of the cut faces, and the struts in the middle of T. rex.
Takes about half a minute.

    python make_slices.py            writes slice_spinosaurus.npz and slice_trex.npz into ../../scenes
    python make_slices.py <folder>   writes them there instead

Measured: how much of the slice is bone. 0.968 for one Spinosaurus and 0.656 for one T. rex in the table of Fabbri 2022;
Myhrvold 2024 measured that Spinosaurus again and got 0.998. The T. rex slice is tuned to its number below. The pattern of
the struts, the shape of the hole and the pores are drawing choices. The Spinosaurus slice must never get a spongy middle.

For another animal: give it an outline in OUTLINES and a line in SLICES. If its bone is open in the middle, give Middle its
share of bone; if not, leave the middle out.
"""
import math
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path[:0] = [os.path.abspath(f"{HERE}/../../../.."), HERE]

from bone_texture import ANGLE, FROM_MIDDLE, PIXELS, W, X, cut_face, outer_wall, step
from engine import packed
from surface import Relief, direction, keep, surface

WALL_DEPTH = 1.1                                     # units of the outer wall that the map covers; bones.py has the same number
ANGLES = np.linspace(-math.pi, math.pi, 4096, endpoint=False)


# ---------- outlines: functions of the angle, 0 = right, plus = towards the viewer ----------

def egg(t):
    """Spinosaurus: a flat oval, blunter at one end."""
    uneven = 1 + .010 * np.cos(3 * t + .6) + .006 * np.cos(5 * t + 2)
    return np.cos(t) * uneven, np.sin(t) * (1 + .13 * np.cos(t)) * uneven


def rounded_triangle(t):
    """T. rex: rounder and deeper."""
    r = 1 + .062 * np.cos(3 * (t + math.pi / 2)) + .026 * np.cos(2 * t) + .018 * np.cos(5 * t + 1.1) + .010 * np.cos(7 * t + .4)
    return r * np.cos(t), r * np.sin(t)


OUTLINES = {"spinosaurus": (egg, 430 / 560), "trex": (rounded_triangle, 505 / 560)}          # shape, its depth compared with its width


def outline(name, angle):
    """Radius of the bone in units; the slice is exactly 2 units wide."""
    shape, depth = OUTLINES[name]
    x, w = shape(np.linspace(-math.pi, math.pi, 7200, endpoint=False))
    x = (x - (x.max() + x.min()) / 2) / (np.ptp(x) / 2)
    w = (w - (w.max() + w.min()) / 2) / (np.ptp(w) / 2) * depth
    at, radius = np.arctan2(w, x), np.hypot(x, w)
    order = np.argsort(at)
    at, radius = at[order], radius[order]
    return np.interp(angle, np.r_[at - 2 * math.pi, at, at + 2 * math.pi], np.r_[radius, radius, radius]).astype(np.float32)


# ---------- what differs between the two cut faces ----------
# The seeds, tiny_rows, angle_first and quiet have no meaning of their own; they are here so that exactly the film's slices come out again.
SLICES = {
    "spinosaurus": dict(middle_openness=.25, pore_size=1.02, big_pores=(.06, .06), unevenness=.001225,
                        seed=11, blood_seed=99, tiny_seed=5, grain_seed=11, tiny_rows=(420, 2380), angle_first=True, quiet=(.40, -.10)),
    "trex": dict(middle_openness=.55, pore_size=1.05, big_pores=(.08, .12), unevenness=.0012,
                 seed=23, blood_seed=98, tiny_seed=6, grain_seed=111, tiny_rows=(260, 2540), angle_first=False),
}


# ---------- the open middle: a hole, and struts between it and the wall ----------

class Middle:
    """The spongy middle as a rule for surface(): points are scattered in space, each gets a pocket round it, and what lies
    between two or three pockets is bone. Near the hole the struts are thin, towards the wall they melt together."""
    HOLE, WALL = .435, .665                          # share of the radius where the struts begin, and where the bone is solid
    POCKET, TALL = .118, 1.55                        # size of a pocket in units, and how much taller than wide it is

    def __init__(self, name):
        self.radius = outline(name, ANGLES)
        self.thickness = 1.
        rng = np.random.default_rng(3)
        places = np.mgrid[-9:10, -9:10, -10:3].reshape(3, -1).T.astype(float)
        places[:, 0] += .5 * (places[:, 1] % 2)
        places = places * (self.POCKET, self.POCKET * .87, self.POCKET * self.TALL) + rng.normal(0, self.POCKET * .20, places.shape)
        self.pockets = cKDTree(places * (1, 1, 1 / self.TALL))
        self.coarse, self.fine = Relief(1), Relief(2)

    def place(self, x, w):
        """0 in the middle, 1 on the outline."""
        return np.hypot(x, w) / np.interp(np.arctan2(w, x), ANGLES, self.radius, period=2 * math.pi).astype(np.float32)

    def __call__(self, points):
        """Distance to bone at points (x, w, z): below zero in bone."""
        x, w, z = points.T
        place = self.place(x, w)
        radius = np.hypot(x, w) / np.maximum(place, 1e-9)
        uneven = .030 * self.coarse(points * 3.1) + .012 * self.fine(points * 8.)
        distance, pocket = self.pockets.query(points * (1, 1, 1 / self.TALL), k=3, workers=-1)
        distance = distance.astype(np.float32)

        # between two pockets there may be a plate, between three a strut; some plates are left out, so that pockets join
        thick = self.thickness * (.030 + .030 * step(self.HOLE, self.WALL, place)) + .30 * step(self.WALL - .05, self.WALL + .035, place + uneven * .6)
        plate = (distance[:, 1] - distance[:, 0]) * .5 - thick * .5
        strut = (distance[:, 2] - distance[:, 0]) * .5 - thick * .62
        first, second = np.minimum(pocket[:, 0], pocket[:, 1]), np.maximum(pocket[:, 0], pocket[:, 1])
        has_plate = (first * 7919 + second * 104729) % 1000 < 620
        bone = np.where(has_plate, np.minimum(plate, strut), strut)

        # take the hole out with a soft edge, and cut everything off at the cut face
        hole = (self.HOLE + uneven - place) * radius
        h = np.clip(.5 + .5 * (bone - hole) / .03, 0, 1)
        bone = hole * (1 - h) + bone * h + .03 * h * (1 - h)
        return np.maximum(bone, z).astype(np.float32)

    def share_of_bone(self, q, gaps):
        """How much of the cut face is bone, measured on every fourth pixel. Pores, pockets and the hole do not count."""
        q, gaps = q[::4, ::4], gaps[::4, ::4]
        bone = ~gaps
        inner = q < .74
        x, w = X[::4, ::4][inner] / PIXELS, W[::4, ::4][inner] / PIXELS
        bone[inner] &= self(np.stack((x, w, np.full_like(x, -.006)), 1)) < 0
        return bone[q < 1].mean()

    def tune(self, share, q, gaps):
        """Finds the thickness of the struts that gives the measured share of bone, by halving."""
        low, high = .4, 2.2
        for _ in range(9):
            self.thickness = (low + high) / 2
            if self.share_of_bone(q, gaps) < share:
                low = self.thickness
            else:
                high = self.thickness
        self.thickness = (low + high) / 2

    def shape(self):
        """The struts in 3D, down to 1.3 units -> tables for the slice file"""
        points, faces = surface(self, (-.80, -.74, -1.32), (.80, .74, .03), .0088, polish=2)
        wanted = (self.place(points[:, 0], points[:, 1]) < .725) & (points[:, 2] > -1.30)
        _, points, faces = keep(wanted, points, faces)
        way = direction(self, points)
        up = way[:, 2] / np.linalg.norm(way, axis=1).clip(1e-6)
        cut = np.clip((points[:, 2] + .012) / .010, 0, 1) * np.clip(up * 2 - .6, 0, 1)                          # 1 on the cut face
        return dict(strut_points=(points, 1e-5), strut_faces=(faces, 1), strut_cut=(cut, .001),
                    strut_place=(self.place(points[:, 0], points[:, 1]), .0001))


def make(name, wall, folder, share_of_bone=None):
    q = FROM_MIDDLE / (outline(name, ANGLE) * PIXELS)
    face, gaps = cut_face(q, **SLICES[name])
    tables = dict(outline=(outline(name, ANGLES), 1e-6), height=(face["height"], 2e-6), white=(face["white"], .004),
                  shade=(face["shade"], .004), blood=(face["blood"], .004), side_height=(wall[0], 2e-6), side_shade=(wall[1], .004))
    if share_of_bone:
        middle = Middle(name)
        middle.tune(share_of_bone, q, gaps)
        print(f"{name}: struts {middle.thickness:.2f} times as thick as first drawn, {100 * middle.share_of_bone(q, gaps):.1f} % of the slice is bone")
        tables.update(middle.shape())
    else:
        print(f"{name}: {100 * (~gaps)[q < 1].mean():.1f} % of the slice is bone")
    packed.save(f"{folder}/slice_{name}.npz", tables)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(f"{HERE}/../../scenes")
    started = time.time()
    os.makedirs(target, exist_ok=True)
    sides = outer_wall(WALL_DEPTH)
    make("spinosaurus", sides, target)
    sides = [np.roll(side, side.shape[1] // 2, 1) for side in sides]          # turned half round, so the two do not look alike
    make("trex", sides, target, share_of_bone=.656)
    print(f"{time.time() - started:.0f} s")
