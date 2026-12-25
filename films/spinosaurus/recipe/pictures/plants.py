"""Ferns and cycads drawn in code. A whole plant grows from one point, like the real one.

The painter turns "ferns" into palms or grass. A drawn fern in the guide picture gives it the right form.
"""
import cv2
import numpy as np


def frond(paint, cover, root, angle, length, bend, pairs, wide, colours, sharp, lean):
    """One leaf: a curved stalk with leaflets in pairs. Leaflets that point to the light (upper left) are lighter."""
    dark, middle, light = colours
    t = np.linspace(0, 1, 40)
    angles = angle + bend * t ** 1.3
    steps = np.stack([np.cos(angles), -np.sin(angles)], 1) * length / 39
    stalk = np.vstack([[0, 0], np.cumsum(steps, 0)[:-1]]) + root
    for i in range(pairs):
        along = 0.10 + 0.88 * i / (pairs - 1)
        j = int(along * 39)
        start, heading = stalk[j], angles[j]
        leaf_length = length * wide * np.sin(np.pi * min(along * 0.80 + 0.16, 1)) ** 0.8 * (1 - 0.55 * along ** 3)
        leaf_width = length * 0.88 / pairs * 0.62
        for side in (-1, 1):
            direction = heading + side * lean * (1 - 0.35 * along)
            ahead = np.array([np.cos(direction), -np.sin(direction)])
            across = np.array([-ahead[1], ahead[0]])
            sun = np.clip(0.5 + 0.5 * (ahead @ np.array([-0.6, -0.8])), 0, 1)
            if sun > 0.4:
                shade = middle + (light - middle) * sun * (0.45 + 0.55 * along)
            else:
                shade = dark + (middle - dark) * (sun / 0.4) * (0.5 + 0.5 * along)
            points = np.array([
                start,
                start + ahead * leaf_length * 0.35 + across * leaf_width * 0.55,
                start + ahead * leaf_length * 0.75 + across * leaf_width * 0.36,
                start + ahead * leaf_length,
                start + ahead * leaf_length * 0.75 - across * leaf_width * 0.30,
                start + ahead * leaf_length * 0.35 - across * leaf_width * 0.50,
            ])
            points = np.int32(points * sharp * 16)
            cv2.fillPoly(paint, [points], shade.tolist(), cv2.LINE_AA, 4)
            cv2.fillPoly(cover, [points], 1.0, cv2.LINE_AA, 4)
    for k in range(39):
        a = tuple(np.int32(stalk[k] * sharp * 16))
        b = tuple(np.int32(stalk[k + 1] * sharp * 16))
        thick = max(int(sharp * length * 0.016 * (1 - k / 45)), 1)
        cv2.line(paint, a, b, (dark * 0.92).tolist(), thick, cv2.LINE_AA, 4)
        cv2.line(cover, a, b, 1.0, thick, cv2.LINE_AA, 4)


def plant(picture, x, y, size, fronds, colours, soft=0.6, root_shadow=0.35, sharp=3):
    """Put a fern on a picture (blue, green, red from 0 to 1).

    x, y          where it grows from
    size          length of a leaf in pixels
    fronds        for every leaf: (angle in degrees, share of the length, bend in degrees)
    colours       dark, middle, light
    root_shadow   soft dark on the ground where it stands; 0 for a crown on a trunk
    """
    height, width = picture.shape[:2]
    reach = int(size * 1.35) + 8
    x0, y0 = int(x) - reach, int(y) - reach
    colours = [np.array(paint, float) for paint in colours]
    paint = np.zeros((2 * reach * sharp, 2 * reach * sharp, 3), np.float32)
    paint[:] = colours[1]
    cover = np.zeros(paint.shape[:2], np.float32)
    root = np.array([x - x0, y - y0], float)
    for angle, share, bend in fronds:
        frond(paint, cover, root, np.radians(angle), size * share, np.radians(bend), 15, 0.26, colours, sharp, 1.12)
    paint = cv2.resize(paint, (2 * reach, 2 * reach), interpolation=cv2.INTER_AREA)
    cover = cv2.resize(cover, (2 * reach, 2 * reach), interpolation=cv2.INTER_AREA)
    cover = cv2.GaussianBlur(cover, (0, 0), soft)
    paint = cv2.GaussianBlur(paint, (0, 0), soft)

    left, top = max(x0, 0), max(y0, 0)
    right, bottom = min(x0 + 2 * reach, width), min(y0 + 2 * reach, height)
    here = np.s_[top:bottom, left:right]
    there = np.s_[top - y0:bottom - y0, left - x0:right - x0]
    picture = picture.copy()
    if root_shadow:
        rows, columns = np.mgrid[top:bottom, left:right]
        shadow = np.exp(-((columns - x) / (size * 0.28)) ** 2 - ((rows - y) / (size * 0.10)) ** 2)
        picture[here] *= 1 - (root_shadow * shadow)[..., None]
    cover = cover[there][..., None]
    picture[here] = picture[here] * (1 - cover) + paint[there] * cover
    return picture
