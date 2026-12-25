"""Flat shapes for planning an animal: curves, limbs, bones and masks, all in picture pixels (1920 x 1080, y goes down).

A shape is a list of points round its edge. Everything in 3D starts as such a flat shape, see engine/solids.py.
"""
import math

import cv2
import numpy as np

WIDTH, HEIGHT = 1920, 1080
FINE = 2                                             # masks are drawn this many times larger, for clean edges


def spline(points, steps=20):
    """A smooth line through all points."""
    p = [np.array(q, float) for q in points]
    p = [2 * p[0] - p[1]] + p + [2 * p[-1] - p[-2]]
    out = []
    for i in range(1, len(p) - 2):
        out += _between(*p[i - 1:i + 3], steps)
    return np.array(out + [p[-2]])


def closed(points, steps=14):
    """A smooth closed shape through all points."""
    p = [np.array(q, float) for q in points]
    n = len(p)
    out = []
    for i in range(n):
        out += _between(p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n], steps)
    return np.array(out)


def _between(a, b, c, d, steps):
    """Points from b to c on a smooth curve that comes from a and goes on to d."""
    return [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3)
            for t in np.linspace(0, 1, steps, endpoint=False)]


def strip(path, half_widths):
    """The shape of a limb: a path with a half width at every place, and rounded ends."""
    p = np.asarray(path, float)
    along = np.gradient(p, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True) + 1e-9
    side = np.stack((-along[:, 1], along[:, 0]), 1)
    w = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(half_widths)), half_widths)[:, None]

    def cap(centre, direction, across, half):
        return np.array([centre + across * half * math.cos(t) + direction * half * .7 * math.sin(t)
                         for t in np.linspace(0, math.pi, 9)[1:-1]])

    return np.concatenate((p + side * w, cap(p[-1], along[-1], side[-1], w[-1, 0]),
                           (p - side * w)[::-1], cap(p[0], -along[0], -side[0], w[0, 0])))


def oval(centre, rx, ry=None, angle=0):
    """An oval with half axes rx and ry, turned by an angle in degrees."""
    t = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    q = np.stack((np.cos(t) * rx, np.sin(t) * (ry or rx)), 1)
    return q @ turning(angle) + np.array(centre, float)


def turning(angle):
    """Turns points (n, 2) by an angle in degrees: points @ turning(angle)"""
    a = math.radians(angle)
    return np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])


def long_bone(start, end, half_width, start_flare=1.9, end_flare=2.0, bend=0):
    """A limb bone as a list of shapes: a narrow shaft with a thick head at the start and two knobs at the end."""
    a, b = np.array(start, float), np.array(end, float)
    d = b - a
    side = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    path = spline([a, a + d * .33 + side * bend, a + d * .66 + side * bend, b], 14)
    t = np.linspace(0, 1, len(path))
    w = half_width
    widths = w * (1 + (start_flare - 1) * np.exp(-(t / .13) ** 2) + (end_flare - 1) * np.exp(-((1 - t) / .13) ** 2))
    return [strip(path, widths),
            oval(a, w * start_flare * .98, w * start_flare * .8, math.degrees(math.atan2(side[1], side[0]))),
            oval(b + side * w * end_flare * .45, w * end_flare * .68),
            oval(b - side * w * end_flare * .45, w * end_flare * .68)]


def flipper(joint, tip, width, upper, fingers=5, joints=7):
    """A paddle of a swimming animal that faces left: a short stout arm bone, two forearm bones, wrist bones, long fingers.

    joint: where it hangs on the body. tip: its far end. width: half its greatest width. upper: half width of the arm bone.
    Gives lists of shapes: upper, radius, ulna, wrist, fingers, and skin, the outline of the whole paddle."""
    joint, tip = np.array(joint, float), np.array(tip, float)
    d = tip - joint
    down = d / np.linalg.norm(d)
    front = np.array([down[1], -down[0]])
    front = front if front[0] < 0 else -front

    def at(share, across):
        """A place on the paddle: share of its length, half widths towards the front edge. It sweeps back a little."""
        return joint + d * share + front * width * (across - .42 * share ** 2 + .10)

    skin = [closed([at(*p) for p in ((-.10, .55), (.10, .80), (.30, .98), (.50, .96), (.72, .74), (.90, .42), (1.02, .06),
                                     (1.0, -.22), (.84, -.50), (.62, -.80), (.40, -.98), (.20, -.90), (.02, -.70), (-.10, -.50))])]
    bones = []
    for k in range(fingers):
        place = k / max(1, fingers - 1)
        across = .62 - 1.24 * place
        reach = np.interp(place, [0, .25, .5, .75, 1], [.90, .96, .92, .80, .64])
        path = spline([at(.47, across * .80), at((.47 + reach) / 2, across * .92), at(reach, across * .42 - .02)], 24)
        cut = np.linspace(0, 1, joints + 1) ** .9
        for j in range(joints):
            a, b = (path[int(c * (len(path) - 1))] for c in (cut[j] + .012, cut[j + 1] - .022))
            bones.append(long_bone(a, b, np.interp(j, [0, joints - 1], [3.5, 1.6]) * width / 48, 1.35, 1.35))
    wrist = [oval(at(.425, across), 5.6 * width / 48, 4.6 * width / 48) for across in (.50, .17, -.17, -.50)]
    return dict(upper=long_bone(at(.02, 0), at(.25, 0), upper, 1.5, 1.9),
                radius=long_bone(at(.285, .26), at(.385, .42), upper * .62, 1.5, 1.7),
                ulna=long_bone(at(.285, -.26), at(.385, -.36), upper * .56, 1.5, 1.7),
                wrist=wrist, fingers=bones, skin=skin, digits=[])


def fill(image, points, scale, value=255):
    """Fills a shape with soft edges. The points are placed to 1/16 of a pixel."""
    cv2.fillPoly(image, [np.round(np.asarray(points) * scale * 16).astype(np.int32)], value, cv2.LINE_AA, 4)


def mask(*shapes):
    """All shapes together, white on black, at 3840 x 2160."""
    image = np.zeros((HEIGHT * FINE, WIDTH * FINE), np.uint8)
    for shape in shapes:
        fill(image, shape, FINE)
    return image


def rounded(image, size):
    """Rounds off the kinks of a mask and keeps its edge clean. size: how much, in fine pixels."""
    soft = cv2.GaussianBlur(image, (0, 0), size).astype(np.float32)
    return (np.clip((soft - 127.5) * size * .035 + .5, 0, 1) * 255).astype(np.uint8)


def round_brush(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def close_gaps(image, size):
    """Fills narrow corners, such as the one between a thigh and the belly."""
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, round_brush(size))


def half_size(image):
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
