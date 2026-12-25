"""Turns the flat plan of the animal (anatomy.py) into the solid parts of the 3D scene. Takes 45 to 60 seconds.

    python make_animal.py            writes ../../scenes/animal_parts.npz and ../../scenes/vessels.json
    python make_animal.py <folder>   writes them there instead, to try something out

Every part gets three things here: a depth, a way to become solid (engine/solids.py) and a colour. Depth is in scene
units, 100 pixels to a unit: 0 is the plane of the cut edge, minus is towards the viewer. The usual depths:
    far limbs +.80 to +.85, far ribs +.10 to +.50, organs +.16 to 0, backbone 0, neck and tail muscles 0,
    near ribs -.20 to -.46, shoulder blade and thigh muscles about -.30, thigh bone -.60.
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path[:0] = [os.path.abspath(f"{HERE}/../../../.."), HERE]

import anatomy as plan
from engine import packed
from engine.drawing import HEIGHT, WIDTH, closed, fill, half_size, spline
from engine.solids import IVORY, IVORY_SHADE, Solids, evenly, grid, ivory, ivory_lines, linear, mix, noise, only_used, spotted, step, to_scene

FAR_DIM = np.array((.86, .77, .67))                  # limbs on the far side: a little darker and warmer


def skin_colours():
    """Colours of the living skin, for the narrow strip of it outside the cut edge.

    From skin_colours.png, a small soft copy of the painted living animal. For a new animal delete that file: then the
    skin is plain, dark above the backbone and pale below, until there is a painting to take the colours from."""
    painted = cv2.imread(f"{HERE}/skin_colours.png")
    if painted is not None:
        return cv2.resize(painted, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    middle = np.interp(x, plan.BACKBONE[:, 0], plan.BACKBONE[:, 1])
    pale = step(5, 75, y - middle + 14 * noise(x, y, 40, 91))[..., None]
    dark = np.array((62, 86, 98.)) * (1 + .22 * noise(x, y, 22, 92))[..., None]
    return np.clip(dark * (1 - pale) + np.array((222, 208, 178.)) * pale, 0, 255)[..., ::-1].astype(np.uint8)


skin_picture = skin_colours()
solids = Solids(plan.BODY_MASK, plan.FAR_MASK, plan.THIN_MASK, skin_picture, slim_snout=(360, 300))


def plain(colour, x):
    return np.broadcast_to(linear(colour), (len(x), 3))


# ---------- backbone ----------

def vertebra(v):
    """A round body with raised rims, an arch on top, and a wing at the side where there is one."""
    def at(a, b):
        """A place on the vertebra: a along the backbone in lengths, b upwards in half heights."""
        return v.centre + v.along * a * v.length + v.up * b * v.height

    name, big = f"{v.region}{v.number}", v.height > 8
    around = np.linspace(0, 2 * math.pi, 30, endpoint=False)
    profile = [(-.47, .0), (-.475, .45), (-.475, .78), (-.465, .92), (-.44, .99), (-.40, .98), (-.33, .87), (-.22, .75), (-.1, .69), (0, .675),
               (.1, .69), (.22, .75), (.33, .87), (.40, .98), (.44, .99), (.465, .92), (.475, .78), (.475, .45), (.47, .0)]
    rows = []
    for a, r in profile:
        r = r * v.height * (1 + .03 * np.sin(around * 3 + v.number)) + 1e-3
        flat = (v.centre + v.along * a * v.length)[:, None] + v.up[:, None] * np.cos(around) * r
        rows.append(np.stack((flat[0], flat[1], -np.sin(around) * r / 100 * 1.05), 1))
    points = np.concatenate(rows)
    solids.add("body " + name, points, grid(30, len(profile), True), "bone", ivory()(points[:, 0], points[:, 1]), line=.012 if big else .009)

    arch = [(-.62, 1.5), (-.30, 1.0), (-.2, .6), (.2, .6), (.30, 1.0), (.66, 1.55), (.40, 1.9), (.18, 2.1), (-.22, 2.1), (-.42, 1.8)]
    if v.region == "neck":
        arch = [(a, 1 + (b - 1) * .72) for a, b in arch]                      # lower, so that it stays under the skin
    solids.inflate("arch " + name, [closed([at(*p) for p in arch], 6)], detail=4 if big else 5, roundness=.8, colour=ivory(),
                   line=.011 if big else .009, margin=7)

    if v.region == "back":                                                    # the wing that carries the rib
        w = np.linspace(0, 1, 8)
        start, end = at(-.05, 1.15), at(.02, .35)
        solids.pipe("wing " + name, np.c_[start + (end - start) * w[:, None], -.06 - .14 * w], np.interp(w, [0, .6, 1], [4.0, 3.2, 3.4]),
                    "bone", IVORY, line=.010)
    if v.region == "tail" and v.number < 10:
        k = 1 - v.number / 13
        solids.loft("wing " + name, [at(-.05, .55), at(.12, .1), at(.36, -.5 * k - .1)], [3.6 * k, 3.2 * k, 2.2 * k], [.05 * k, .035 * k, .02 * k],
                    [-.10, -.13 * k - .02, -.15 * k - .02], colour=ivory(), sides=14, line=.009, spacing=1)
    if v.region == "neck":
        spine = [(-.25, 1.4), (-.1, 2.2 + v.number * .09), (.25, 2.4 + v.number * .11), (.35, 1.4)]
        solids.inflate("spine " + name, [closed([at(*p) for p in spine], 6)], detail=5, roundness=.8, colour=ivory(), line=.010, margin=7)


def cushion_between(v, following):
    """The pale disc between two vertebrae."""
    centre = v.centre + v.along * v.length / 2
    height = min(v.height, following.height) * .80
    around = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    rows = []
    for a, r in ((-2.6, .9), (-1.2, 1.04), (0, 1.08), (1.2, 1.04), (2.6, .9)):
        flat = (centre + v.along * a)[:, None] + v.up[:, None] * np.cos(around) * r * height
        rows.append(np.stack((flat[0], flat[1], -np.sin(around) * r * height / 100), 1))
    solids.add("disc", np.concatenate(rows), grid(24, 5, True), "disc", line=0)


def sail_and_tail_spines():
    for v in plan.VERTEBRAE:
        tail = v.region == "tail"
        name = f"{v.region}{v.number}"
        if v.spine > 26 or tail:
            start, end = v.centre + v.up * v.height * 1.25, plan.spine_tip(v) - v.up * (4 if tail else 6)
            half = v.length * (.20 if tail else .30)
            middle = (start + end) / 2 + v.along * (-4 if v.region in ("back", "hip") else -v.spine * .05)
            solids.loft("long spine " + name, spline([start, middle, end], 14), np.array([1.35, .95, .86, .92, 1.08, .85]) * half,
                        np.array([1.1, .75, .6, .55, .55, .4]) * half / 100, [-.01, -.03, -.03, -.02], colour=ivory_lines(), sides=18,
                        line=.009 if tail else .012, squareness=2.4, spacing=2.5, margin=7)
        length = plan.chevron_length(v)
        if tail and length > 8:
            start, end = v.centre - v.up * v.height * 1.0 + v.along * v.length * .35, plan.chevron_tip(v) + v.up * 4
            half = v.length * .17
            solids.loft("chevron " + name, spline([start, (start + end) / 2 - v.along * length * .06, end], 12),
                        np.array([1.6, 1.05, .95, 1.15, .8]) * half, np.array([1.2, .9, .7, .7, .5]) * half / 100, [-.0, -.03, -.02, -.0],
                        colour=ivory_lines(), sides=14, line=.009, squareness=2.3, spacing=2.5, margin=7)


def far_ribs():
    for v in plan.BACK:
        solids.loft(f"far rib {v.number}", plan.rib(v, 7, .97), [2.6, 3.0, 2.8, 2.4, 1.8], [.02, .024, .022, .02, .015],
                    [.10, .36, .50, .50, .40, .18], colour=ivory_lines(.9), sides=12, line=.010)


def near_ribs():
    for v in plan.BACK:
        bulge = np.interp(v.number, [0, 3, 6, 8, 12], [.75, 1, .95, .66, .5])          # how far the chest comes towards the viewer
        solids.loft(f"near rib {v.number}", plan.rib(v, 0), [3.0, 3.6, 3.3, 3.0, 2.5, 1.8], [.030, .030, .027, .025, .022, .016],
                    np.array([-.20, -.37, -.45, -.46, -.42, -.34, -.24]) * bulge, colour=ivory_lines(), line=.012, squareness=2.3)
    for k in range(14):
        solids.pipe(f"belly rib {k}", np.c_[plan.belly_rib(k), np.linspace(-.20, -.30, 17)], np.linspace(1.9, 1.1, 17), "bone", IVORY, 12, .009)


# ---------- limbs ----------

def pull_inside(shapes, margin=3.2):
    """Bones may not stick out of the skin: push outline points that come too near the edge back in."""
    body = half_size(np.maximum(plan.BODY_MASK, plan.FAR_MASK)) > 127
    away = cv2.distanceTransform(body.astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    away = cv2.GaussianBlur(away, (0, 0), 1.5)
    slope_y, slope_x = np.gradient(away)
    out = []
    for p in shapes:
        p = np.array(p, float)
        for _ in range(12):
            i, j = np.clip(np.round(p).astype(int).T, 0, [[WIDTH - 1], [HEIGHT - 1]])
            slope = np.stack((slope_x[j, i], slope_y[j, i]), 1)
            slope = slope / (np.linalg.norm(slope, axis=1)[:, None] + 1e-6)
            p = p + slope * np.clip(margin - away[j, i], 0, 2)[:, None]
        out.append(p)
    return out


def lower_leg(leg, knee, ankle, depth, dim, name, toe_line):
    """The bones below the knee. depth = (at the knee, at the ankle)."""
    knee, ankle = np.array(knee, float), np.array(ankle, float)
    way = ankle - knee

    def between(x, y):
        share = np.clip(((x - knee[0]) * way[0] + (y - knee[1]) * way[1]) / (way @ way), 0, 1)
        return depth[0] + (depth[1] - depth[0]) * share

    solids.inflate(name + " calf bone", pull_inside(leg["calf_bone"]), lambda x, y: between(x, y) - .02, roundness=.9, colour=ivory(dim))
    solids.inflate(name + " shin", pull_inside(leg["shin"]), between, roundness=.95, colour=ivory(dim))
    solids.inflate(name + " ankle", pull_inside(leg["ankle"]), depth[1] - .01, 5, .9, colour=ivory(dim))
    for i, shapes in enumerate(leg["metatarsals"]):
        solids.inflate(f"{name} foot {i}", shapes, depth[1] - .012 * i, 5, .9, colour=ivory(dim), line=.010)
    for i, shapes in enumerate(leg["toes"]):
        solids.inflate(f"{name} toe {i}", shapes, depth[1] - .012 * (i // 4), 6, .9, colour=ivory(dim), line=toe_line)


def far_limbs():
    solids.shell("far limbs", solids.far_limbs, .80, .90, deepest=.30)
    solids.muscle("far thigh muscle", [(944, 560), (962, 610), (1000, 660), (1040, 712)], [12, 18, 15, 4], [.08, .14, .12, .03], .85, 31,
                  dim=.72, outline=solids.far_limbs, margin=8)
    solids.inflate("far thigh bone", plan.FAR_LEG["thigh_bone"], .83, roundness=.9, colour=ivory(FAR_DIM))
    lower_leg(plan.FAR_LEG, (950, 640), (1052, 728), (.85, .80), FAR_DIM, "far", .012)
    for bone in ("ulna", "radius", "upper"):
        solids.inflate("far arm " + bone, plan.FAR_ARM[bone], .82, roundness=.9, colour=ivory(FAR_DIM), line=.011)
    for i, shapes in enumerate(plan.FAR_ARM["fingers"]):
        solids.inflate(f"far finger {i}", shapes, .80, 6, .9, colour=ivory(FAR_DIM), line=.009)


HIP, KNEE = np.array(plan.HIP, float), np.array(plan.KNEE, float)
THIGH_DOWN = (KNEE - HIP) / np.linalg.norm(KNEE - HIP)
THIGH_FRONT = np.array([-THIGH_DOWN[1], THIGH_DOWN[0]])
THIGH_FRONT = THIGH_FRONT if THIGH_FRONT[0] < 0 else -THIGH_FRONT


def near_thigh_bone():
    """The bone the film dives into: twice as many points as the other bones, small blood openings, fine lines along the shaft."""
    def on_bone(x, y):
        """Pixels down the bone, pixels towards its front."""
        x, y = x - HIP[0], y - HIP[1]
        return x * THIGH_DOWN[0] + y * THIGH_DOWN[1], x * THIGH_FRONT[0] + y * THIGH_FRONT[1]

    rng = np.random.default_rng(12)
    openings = np.c_[rng.uniform(4, 146, 210), rng.uniform(-15, 15, 210), rng.uniform(.16, .62, 210)]         # down, front, size

    def pits(x, y):
        down, front = on_bone(x, y)
        out = np.zeros(np.shape(x))
        for a, b, size in openings:
            near = (np.abs(down - a) < 4 * size + 1) & (np.abs(front - b) < 3 * size + 1)
            out[near] = np.maximum(out[near], np.exp(-(((down[near] - a) / (1.7 * size)) ** 2 + ((front[near] - b) / size) ** 2)))
        return out

    def lines(x, y):
        down, front = on_bone(x, y)
        return noise(front * 3.2, down * .16, 1., 31) + .6 * noise(front * 7, down * .4, 1., 32)

    def relief(x, y, edge):
        return -.010 * pits(x, y) + .0015 * lines(x, y) + .004 * noise(x, y, 15, 33)

    def colour(x, y, height, edge):
        c = mix(plain("FFFDF7", x), linear("E0CBA8"), np.clip(.17 * lines(x, y), 0, .35))
        return mix(c, linear("7A4A30"), .85 * step(.25, .8, pits(x, y)))

    solids.inflate("thigh bone", plan.NEAR_LEG["thigh_bone"], lambda x, y: -.60 - .02 * np.clip(on_bone(x, y)[0] / 148, 0, 1), 8,
                   material="thigh_bone", colour=colour, relief=relief, line=.017)


def hip_bone():
    """A flat blade with a shallow bowl, and a raised rim round the socket."""
    def relief(x, y, edge):
        bowl = -.034 * np.exp(-(((x - 925) / 56) ** 2 + ((y - 438) / 14) ** 2))
        rim = .030 * np.exp(-((np.hypot(x - 925, y - 492) - 27) / 5.) ** 2) * step(490, 474, y)
        ridge = .012 * np.exp(-((x - 922 - (y - 440) * .1) / 5.) ** 2) * step(462, 445, y)
        lines = .0022 * noise(np.arctan2(y - 500, x - 925) * 60, np.hypot(x - 925, y - 500) * .1, 2., 66)
        return bowl + rim + ridge + lines

    solids.inflate("hip bone", [plan.HIP_BONE], lambda x, y: -.42 + .0003 * (y - 440), roundness=.55, highest=.075, colour=ivory(.90),
                   relief=relief, line=.015)


# ---------- the shoulder: a flat blade on the ribs, a cup at its lower end, the ball of the upper arm in the cup ----------

JOINT, BLADE_TOP, BALL = np.array((578., 596.)), np.array((657., 490.)), np.array((577., 607.))
BLADE_LENGTH = np.linalg.norm(BLADE_TOP - JOINT)
BLADE_UP = (BLADE_TOP - JOINT) / BLADE_LENGTH
BLADE_FRONT = np.array((BLADE_UP[1], -BLADE_UP[0]))
BLADE_FRONT = BLADE_FRONT if BLADE_FRONT[0] < 0 else -BLADE_FRONT


def on_blade(x, y):
    """Place along the blade, 0 at the joint and 1 at its upper end; pixels towards its front edge."""
    x, y = x - JOINT[0], y - JOINT[1]
    return (x * BLADE_UP[0] + y * BLADE_UP[1]) / BLADE_LENGTH, x * BLADE_FRONT[0] + y * BLADE_FRONT[1]


def fit_blade_to_ribs():
    """The blade follows the bend of the ribs under it, .03 in front of them -> function (x, y) giving its depth"""
    places = np.linspace(.30, 1., 24)
    ribs = []
    for x, y in (JOINT + BLADE_UP * BLADE_LENGTH * place for place in places):
        ribs.append(solids.nearest[int(y) - 9:int(y) + 10, int(x) - 9:int(x) + 10].min())
    curve = np.polynomial.polynomial.polyfit(np.r_[places, [0., -.15]], np.r_[np.array(ribs) - .030, [-.46, -.46]], 3,
                                             w=np.r_[np.ones(24), [5, 3]])
    return lambda x, y: np.polynomial.polynomial.polyval(on_blade(x, y)[0], curve)


def shoulder_blade(depth):
    def at(place, front):
        return tuple(JOINT + BLADE_UP * BLADE_LENGTH * place + BLADE_FRONT * front)

    front_edge = [(-.02, 17), (.07, 21), (.14, 18.5), (.22, 12), (.32, 8.6), (.48, 8.4), (.66, 9.8), (.84, 11.6), (.95, 11), (1.02, 7)]
    back_edge = [(1.03, -2), (.98, -9), (.86, -11.4), (.68, -9.6), (.50, -8), (.34, -7.4), (.20, -8.4), (.10, -11), (.03, -13), (-.03, -12)]
    blade = closed([at(*p) for p in front_edge + back_edge])
    lower = closed([(566, 578), (556, 580), (548, 588), (547, 599), (553, 611), (563, 620), (574, 625), (582, 622), (584, 612), (578, 596)])
    turn = np.linspace(0, 6.283, 40)
    cup = np.c_[BALL[0] + 10.6 * np.cos(turn), BALL[1] + 10.6 * np.sin(turn)]

    def from_ball(x, y):
        return np.hypot(x - BALL[0], y - BALL[1])

    def seam(x, y):
        """Where the two bones of the shoulder have grown together."""
        place, front = on_blade(x, y)
        return np.exp(-((place + .015 + .006 * np.sin(front * .55)) * BLADE_LENGTH / 1.0) ** 2) * (front > 6)

    def hole(x, y):
        return np.exp(-(((x - 559) / 2.) ** 2 + ((y - 599) / 2.6) ** 2))

    def lines(x, y):
        place, front = on_blade(x, y)
        return noise(front * 2.2, place * 9, 1., 81) + .5 * noise(front * 5, place * 20, 1., 82)

    def relief(x, y, edge):
        place, front = on_blade(x, y)
        ridge = .022 * np.exp(-((front - 4 - 22 * np.clip(.16 - place, 0, 1)) / 3.4) ** 2) * step(.62, .10, place) * step(-.05, .06, place)
        rim = .020 * np.exp(-((from_ball(x, y) - 12.6) / 2.) ** 2)
        hollow = .010 * np.exp(-((front + 2) / 5.) ** 2) * step(.25, .5, place) * step(1., .8, place)
        return ridge + rim - hollow - .006 * seam(x, y) - .03 * hole(x, y) + .0016 * lines(x, y) + .004 * noise(x, y, 14, 83)

    def colour(x, y, height, edge):
        c = mix(ivory()(x, y), IVORY_SHADE, np.clip(.08 * lines(x, y), 0, .25))
        c = mix(c, linear("C9DDE2"), .55 * np.exp(-((from_ball(x, y) - 11.2) / 1.2) ** 2))                    # pale blue gristle in the cup
        return mix(mix(c, linear("8A5F42"), .28 * seam(x, y)), linear("4A241A"), .9 * hole(x, y))

    solids.inflate("shoulder blade", [blade, lower], depth, 6, .62, .042, colour=colour, relief=relief, holes=[cup], margin=6.5)
    shade_under([blade, lower], depth)


def shade_under(shapes, depth):
    """Paints a soft contact shadow on everything that lies close behind the shoulder blade."""
    shape = np.zeros((HEIGHT, WIDTH), np.uint8)
    for points in shapes:
        fill(shape, points, 1)
    shadow = gaussian_filter(np.roll(shape, (3, 3), (0, 1)).astype(np.float32) / 255, 3.6)
    for part in solids.parts:
        if part["colours"] is None or part["name"].startswith("shoulder"):
            continue
        x, y, z = part["points"].T
        near = (x > 520) & (x < 700) & (y > 460) & (y < 650)
        if near.any():
            dark = map_coordinates(shadow, [y[near], x[near]], order=1, mode="nearest")
            close = step(.62, .10, np.abs(z[near] - depth(x[near], y[near])))
            part["colours"][near] *= (1 - .62 * dark * close)[:, None]


def upper_arm_in_cup(shapes):
    """Turns the upper arm bone a little about the elbow, so that its ball sits in the cup."""
    elbow, drawn = np.array((604., 678.)), np.array((566., 602.))
    turn = complex(*(BALL - elbow)) / complex(*(drawn - elbow))
    out = []
    for shape in shapes:
        q = (shape - elbow) @ (1, 1j) * turn
        out.append(np.c_[q.real, q.imag] + elbow)
    return out


def near_arm():
    def depth(x, y):
        return np.interp(y, [600, 676, 716], [-.50, -.24, -.04])

    solids.inflate("upper arm", upper_arm_in_cup(plan.NEAR_ARM["upper"]), depth, 5, .95, colour=ivory(), line=.014)
    solids.inflate("ulna", plan.NEAR_ARM["ulna"], depth, 5, .95, colour=ivory())
    solids.inflate("radius", plan.NEAR_ARM["radius"], lambda x, y: depth(x, y) - .02, 5, .95, colour=ivory())
    for i, shapes in enumerate(plan.NEAR_ARM["fingers"]):
        solids.inflate(f"finger {i}", shapes, -.03, 6, .95, colour=ivory(), line=.009)


# ---------- skull ----------

def skull():
    def relief(x, y, edge):
        return .004 * noise(x, y, 18, 21) + .0006 * noise(x, y, 3.2, 22) + .012 * np.exp(-((edge - 2.6) / 1.3) ** 2)          # a raised rim round every opening

    def colour(x, y, height, edge):
        return mix(ivory()(x, y), IVORY_SHADE, .45 * step(3.0, .3, edge))

    dark_plate(plan.SKULL, .03, 3)
    for tooth in plan.TEETH:
        root, tip = (tooth[0] + tooth[1]) / 2, tooth[2]
        solids.loft("tooth", np.linspace(root, tip, 8), [2.1, 2.0, 1.6, .5], [.021, .020, .016, .005], -.06, "tooth", sides=12, line=.008, spacing=1.)
    solids.inflate("jaw", [plan.JAW], -.02, 4, .85, .13, colour=colour, relief=relief)
    solids.inflate("skull", [plan.SKULL], -.02, 5, 1.15, .22, colour=colour, relief=relief, holes=plan.SKULL_HOLES, soft=1.4)


def dark_plate(shape, depth, detail):
    """A flat dark sheet a little smaller than the shape, so that one looks into darkness through the holes of the skull."""
    x0, y0 = shape.min(0) - 1
    w, h = ((shape.max(0) - shape.min(0) + 2) * detail).astype(int)
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.round((shape - (x0, y0)) * detail).astype(np.int32)], 255)
    inside = cv2.erode(inside, np.ones((5, 5), np.uint8)).ravel() > 0
    faces = grid(w, h)
    used, faces = only_used(faces[inside[faces].all(1)], w * h)
    row, column = np.mgrid[0:h, 0:w]
    points = np.stack((x0 + column / detail, y0 + row / detail, np.full((h, w), depth)), -1).reshape(-1, 3)[used]
    solids.add("dark", points, faces, "dark", line=0)


# ---------- organs ----------

def organs():
    def organ(name, depth, highest, colour, relief=None, detail=3, roundness=1., line=.015):
        solids.inflate(name, [plan.ORGANS[name]], depth, detail, roundness, highest, "organ", colour, relief, line=line)

    organ("kidney", .16, .16, spotted("7E1F2C", "A33A3E", 12, 50), roundness=.8, line=.013)
    organ("lung", .06, .22, spotted("EE8E92", "F9BDB4", 9, 54),
          lambda x, y, edge: .010 * np.abs(noise(x, y, 7, 52)) + .012 * noise(x, y, 26, 53))
    organ("stomach", .06, .20, spotted("E9A56A", "F4C795", 20, 56), lambda x, y, edge: .006 * noise(x, y, 14, 57))
    organ("liver", .02, .21, spotted("7A3A1E", "A8602F", 24, 58), lambda x, y, edge: .004 * noise(x, y, 18, 59))
    organ("gall bladder", -.12, None, spotted("6F8F35", "9DB44E", 9, 60), detail=5, line=.012)

    depth = np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, 9), [.0, -.06, -.02, .02, -.08, -.10, -.02, -.10, -.06])       # the loops lie over each other

    def gut_colour(x, y, place, around):
        return mix(plain("F0917A", x), linear("FBC3A8"), np.clip(.45 + .55 * np.cos(place * 150), 0, 1) * .8)

    solids.loft("gut", plan.GUT, [8.6], [.086], gaussian_filter1d(depth, 2), "organ", gut_colour, sides=26, line=.014, spacing=.7,
                bulge=lambda place: 1 + .06 * np.cos(place * 150) * step(0, .03, place) * step(1, .97, place))


def heart():
    """Two chambers with a groove between them, fibres that wind round, small vessels in the groove, soft ears on top."""
    x0, y0 = 652., 602.
    groove = plan.HEART_GROOVE

    def from_groove(x, y):
        return np.min(np.hypot(x[..., None] - groove[:, 0], y[..., None] - groove[:, 1]), -1)

    def fibres(x, y):
        wind = (x - x0) * .80 + (y - y0) * .60 + .012 * (x - x0) ** 2
        return noise(wind, ((x - x0) * -.6 + (y - y0) * .8) * .06, 2.6, 61)

    def relief(x, y, edge):
        return -.035 * np.exp(-(from_groove(x, y) / 3.2) ** 2) + .004 * fibres(x, y)

    def colour(x, y, height, edge):
        c = mix(plain("C8161E", x), linear("F0594A"), np.clip(.45 + .30 * fibres(x, y), 0, 1))
        return mix(c, linear("E9A08A"), .55 * np.exp(-(from_groove(x, y) / 2.6) ** 2))

    def ear_colour(dark, light):
        return lambda x, y, height, edge: mix(plain(dark, x), linear(light), np.clip(.5 + .5 * noise(x, y, 6, 63), 0, 1))

    solids.inflate("heart ear 1", [plan.ORGANS["heart ear 1"]], -.12, 5, material="organ", colour=ear_colour("A81C2C", "D0464A"))
    solids.inflate("heart ear 2", [plan.ORGANS["heart ear 2"]], -.12, 5, material="organ", colour=ear_colour("6A2A4A", "95486A"))
    solids.inflate("heart", [plan.ORGANS["heart"]], -.08, 5, 1.0, .27, "organ", colour, relief, line=.016)
    for shift, material, radius in ((-1.0, "artery", 1.3), (1.3, "vein", 1.1)):
        line = evenly(groove + (shift, 0))[0]
        solids.lay("heart " + material, line, np.linspace(radius, .6, len(line)), material, line=.006, smooth=2)
    line = evenly(spline([(661, 592), (672, 601), (677, 614)], 14))[0]
    solids.lay("heart artery branch", line, np.linspace(1., .5, len(line)), "artery", line=.006, smooth=2)


# ---------- muscles and vessels ----------

def neck_and_tail_muscles():
    muscle = solids.muscle
    muscle("neck low", [(318, 424), (372, 447), (428, 484), (486, 532), (542, 592)], [5, 11, 14, 17, 9], [.05, .12, .16, .18, .10], .0, 1)
    muscle("neck side", [(316, 404), (378, 428), (440, 468), (502, 510), (562, 568)], [6, 13, 17, 20, 9], [.06, .13, .16, .18, .10], -.02, 2)
    muscle("neck top", [(320, 360), (372, 370), (430, 404), (490, 442), (562, 456)], [4, 7, 8, 8, 4], [.03, .08, .09, .10, .05],
           [.08, .03, .02, .02, .08], 3)
    muscle("tail low", [(1330, 548), (1240, 548), (1150, 548), (1070, 548), (1000, 556), (950, 580)], [2, 9, 14, 17, 17, 8],
           [.02, .08, .12, .16, .18, .08], .02, 6, tendons=(.05, .05))
    muscle("tail to thigh", [(1440, 536), (1320, 534), (1200, 528), (1100, 520), (1020, 512), (960, 516), (912, 532)], [2, 8, 14, 19, 21, 16, 6],
           [.02, .08, .13, .19, .24, .20, .10], [.0, .0, -.02, -.05, -.13, -.24, -.36], 5, tendons=(.06, .07))
    muscle("tail top", [(985, 446), (1050, 453), (1160, 469), (1300, 484)], [8, 10, 8, 1.5], [.10, .12, .10, .03], [-.02, -.02, -.03, -.05], 7,
           tendons=(.05, .05))


def leg_muscles():
    """A dark red bed with the muscles of the thigh round it, so that the thigh bone lies in a window."""
    muscle = solids.muscle
    muscle("thigh bed", [(930, 470), (890, 520), (850, 560), (816, 602)], [42, 50, 46, 22], [.05, .08, .07, .04], -.26, 10, dim=.5,
           tendons=(0, 0), pale_edge=0, bundles=30, line=0)
    muscle("thigh front 2", [(872, 452), (846, 486), (820, 522), (800, 560), (804, 604)], [10, 14, 15, 12, 5], [.10, .20, .24, .20, .10], -.34, 14)
    muscle("thigh front 1", [(846, 448), (812, 480), (786, 520), (772, 560), (794, 608)], [9, 15, 16, 13, 4], [.08, .20, .24, .20, .08], -.32, 12)
    muscle("thigh back 2", [(1006, 450), (1007, 504), (970, 554), (912, 593), (850, 621)], [12, 18, 17, 12, 4], [.08, .22, .26, .20, .08], -.28, 11,
           margin=13)
    muscle("thigh back 1", [(976, 452), (966, 508), (936, 556), (896, 590), (846, 616)], [12, 15, 15, 12, 5], [.10, .22, .26, .20, .08], -.34, 13)
    muscle("calf", [(838, 606), (866, 640), (882, 676), (888, 704), (886, 732)], [6, 13, 12, 6, 2.5], [.06, .14, .13, .07, .03],
           [-.42, -.30, -.18, -.07, -.02], 41, margin=7)
    muscle("shin muscle", [(808, 614), (826, 652), (850, 694), (870, 724)], [4, 8, 7, 2], [.05, .10, .08, .02], [-.42, -.30, -.15, -.03], 42, margin=7)


def arm_muscles(blade):
    """blade: the depth of the shoulder blade, from fit_blade_to_ribs"""
    def on(x, y, lift):
        return float(blade(x, y)) - lift

    muscle = solids.muscle
    muscle("arm back", [(602, 574), (606, 616), (612, 650), (607, 680)], [5, 9, 8, 3], [.05, .12, .10, .03], [-.30, -.32, -.26, -.18], 43, margin=6)
    muscle("arm front", [(562, 612), (568, 636), (582, 660), (594, 676)], [4, 7, 6, 3], [.05, .10, .08, .03], [-.42, -.36, -.28, -.20], 44, margin=6)
    muscle("neck to blade", [(480, 500), (508, 527), (540, 551), (570, 563), (602, 561)], [5, 11, 13, 11, 4], [.02, .07, .12, .09, .02],
           [.02, -.13, -.26, on(570, 563, .01), on(602, 561, .030)], 45, tendons=(0, .15), dim=.88, margin=6)
    muscle("blade to arm", [(615, 545), (605, 572), (597, 602), (593, 630), (594, 650)], [6, 9, 8.5, 5.5, 2], [.015, .08, .11, .06, .01],
           [on(615, 545, .030), on(605, 572, .01), -.44, -.40, -.35], 46, tendons=(.16, .06), margin=6)


def vessel(colour, part, start_radius, end_radius, **options):
    line = evenly(spline(plan.VESSELS[colour, part], 30), spacing=2.)[0]
    solids.lay(f"{colour} {part}", line, np.linspace(start_radius, end_radius, len(line)), {"red": "artery", "blue": "vein"}[colour],
               save_as=(colour, part), **options)


# ---------- everything together, from the back to the front ----------

def build():
    far_limbs()
    solids.shell("body", solids.body)
    far_ribs()
    organs()
    for v in plan.VERTEBRAE:
        vertebra(v)
    for v, following in zip(plan.VERTEBRAE[:-1], plan.VERTEBRAE[1:]):
        cushion_between(v, following)
    sail_and_tail_spines()
    neck_and_tail_muscles()
    leg_muscles()
    lower_leg(plan.NEAR_LEG, (826, 600), (884, 728), (-.50, -.03), 1., "near", .009)
    vessel("blue", "tail", 3.8, 1.3)
    vessel("red", "tail", 4.0, 1.4)
    vessel("blue", "neck", 3.8, 2.2)
    vessel("red", "neck", 4.0, 2.3)
    for colour, part in (("blue", "thigh a"), ("blue", "thigh b"), ("red", "thigh a"), ("red", "thigh b"), ("red", "thigh c")):
        vessel(colour, part, 2.1, .9, smooth=4, line=.009)
    vessel("blue", "main", 4.5, 3.0, smooth=12)
    vessel("red", "main", 4.7, 3.1, smooth=12)
    heart()
    near_ribs()
    blade = fit_blade_to_ribs()
    shoulder_blade(blade)
    near_arm()
    hip_bone()
    arm_muscles(blade)
    vessel("blue", "arm", 2.4, 1.4, smooth=5, line=.009, start_depth=(.0, .10, .36))
    vessel("red", "arm", 2.5, 1.5, smooth=5, line=.009, start_depth=(.0, .10, .36))
    near_thigh_bone()
    skull()


def vessel_lines():
    """The middle lines of the vessels in the 3D scene, for the small lights that run along them. width in pixels at both ends.

    The vessels.json that comes with the film was made just before the shoulder got its last shape. Its two arm lines differ from
    these by up to .03 units; the other eleven are the same."""
    out = []
    for (colour, part), (points, radius) in solids.vessels.items():
        keep = np.unique(np.r_[np.arange(0, len(points), 2), len(points) - 1])
        out.append(dict(name=f"{colour} {part}", colour=colour, width=[round(float(2 * r), 1) for r in (radius[0], radius[-1])],
                        scene=to_scene(points[keep]).round(4).tolist()))
    return out


# places the camera may want to look at, in picture pixels; their points in the scene are printed at the end
LOOK_AT = {"snout": (180, 420), "hand": (556, 716), "heart": (634, 606), "top of the sail": (800, 200), "thigh bone": (872, 537), "tail": (1500, 511)}

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(f"{HERE}/../../scenes")
    started = time.time()
    build()
    os.makedirs(folder, exist_ok=True)
    packed.save_parts(f"{folder}/animal_parts.npz", solids.finished_parts())
    with open(f"{folder}/vessels.json", "w", encoding="utf8") as file:
        json.dump({"vessels": vessel_lines()}, file)
    for name, (x, y) in LOOK_AT.items():
        depth = solids.nearest[y, x]
        if depth < 8:
            print(f"{name}: look at {[round(float(k), 3) for k in to_scene((x, y, depth))]}")
        else:
            print(f"{name}: ({x}, {y}) is not on the animal, choose another pixel in LOOK_AT")
    print(f"{len(solids.parts)} parts in {time.time() - started:.0f} s")
