"""Low evening sun on a flat painted animal and on the person.

A painting has its own, even light. To make it belong into the river, every part gets a rounded form (height =
how far a pixel is from the part's edge), and the sun from the upper left is worked out on that form: warm light
on what faces it, warm brown shade on what turns away, green-gold light from the water on what faces down.
At last a thin light edge on the sunny side and a thin dark outline that disappears in the light.

Pictures are river size (1920 x 1097), colours in the order blue, green, red. Positions come from measures.py.
"""
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import measures as m

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE + "/../../river")
from living import HEIGHT, WIDTH, X, Y, colour, mix, ramp, soften

SUN = np.float32((-.52, -.77, .37))  # direction to the sun: left, up, towards us
GREY = np.float32((.114, .587, .299))  # how bright blue, green and red look to the eye


def area(points):
    """The inside of a shape as 0 to 1, with a soft edge."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(mask, [np.int32(np.array(points) * 16)], 255, cv2.LINE_AA, 4)  # 4 = positions in 1/16 pixel
    return cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), .8)


def find_seam(rgb, line, x1, x2, up, down):
    """The dark painted line nearest to a rough line, found in the picture and smoothed."""
    grey = soften(rgb @ GREY, 1.2)
    grey = grey - soften(grey, 1, 9)  # keeps only lines that run sideways
    columns = np.arange(x1, x2, 6)
    rough = np.interp(columns, *zip(*line))
    darkest = np.array([y - up + np.argmin(grey[int(y - up):int(y + down), x]) for x, y in zip(columns, rough)])
    shift = darkest - rough
    shift = np.array([np.median(shift[max(0, i - 9):i + 10]) for i in range(len(shift))])
    shift = np.convolve(np.pad(shift, 8, mode="edge"), np.ones(17) / 17, "valid")
    found = [(float(x), float(y)) for x, y in zip(columns, rough + shift)]
    return [p for p in line if p[0] < x1 - 20] + found + [p for p in line if p[0] > x2 + 20]


def facing(mask, sizes, flatness):
    """Direction every pixel faces (right, down, towards us) if the mask were a rounded, solid form.

    The form is the mask blurred by several sizes and added up: small sizes round the edge, large ones the middle.
    """
    height = sum(size * soften(mask, size) for size in sizes)
    right, down = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8
    length = np.sqrt(right * right + down * down + flatness * flatness)
    return np.dstack([-right / length, -down / length, flatness / length])


def sunlight(rgb, directions, light, dark, gold=.17, where=1.):
    """Light what faces the sun, shade what turns away; the shade keeps more red than blue, so it stays warm."""
    toward = directions @ SUN - SUN[2]
    lit, shaded = ramp(.02, .55, toward) * where, ramp(-.02, -.95, toward) * where * dark
    rgb = rgb * (1 + light * lit[..., None] * np.float32((.72, .95, 1.10)))
    rgb = mix(rgb, colour("FFC468"), gold * lit)
    return rgb * (1 - shaded[..., None] * (1 - np.float32((.27, .40, .55))))


def edge_of(alpha):
    """How much the edge near every pixel faces the sun (-1 to 1), and how far the pixel is from the edge."""
    smooth = soften(alpha, 2.2)
    right, down = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    length = np.sqrt(right * right + down * down) + 1e-4
    sunny = np.clip(-(right * SUN[0] + down * SUN[1]) / length / .93, -1, 1)
    double = (cv2.resize(alpha, None, fx=2, fy=2) > .5).astype(np.uint8)  # twice as fine: a steadier thin line
    inward = cv2.resize(cv2.distanceTransform(double, cv2.DIST_L2, 5) / 2, alpha.shape[::-1], interpolation=cv2.INTER_AREA)
    return soften(sunny.astype(np.float32), 1.5), inward


def thin_outline(rgb, alpha, sunny, inward, width, strength, code):
    """Dark line just inside the edge, almost gone where the sun hits."""
    line = cv2.GaussianBlur(np.clip(width - inward + .5, 0, 1), (0, 0), .5) * np.clip(alpha * 1.5, 0, 1)
    return mix(rgb, colour(code), line * strength * (1 - .92 * ramp(.05, .75, sunny)))


def sun_edge(rgb, alpha, sunny, inward, code, strength, middle, width, start, full):
    """Thin bright line along the sunny edge; middle = its distance from the edge in pixels."""
    return mix(rgb, colour(code), strength * np.exp(-((inward - middle) / width) ** 2) * ramp(start, full, sunny) * alpha)


def light_person(rgb, alpha):
    """The person: clean the ragged cut-out edge first, then sun, light edge and outline."""
    inward = distance_transform_edt(alpha > .5)
    core = (inward > 2.4).astype(np.float32)
    spread = soften(rgb * core[..., None], 1.6) / np.maximum(soften(core, 1.6), .02)[..., None]
    rgb = np.where(core[..., None] > 0, rgb, spread)
    alpha = np.clip((soften((inward > 1.3).astype(np.float32), 1.5) - .5) * 1.9 + .5, 0, 1)
    rgb = sunlight(rgb, facing(alpha, (2, 5, 10), .55), .22, .62, .12, where=alpha)
    sunny, inward = edge_of(alpha)
    rgb = sun_edge(rgb, alpha, sunny, inward, "FFE7B4", .40, 1.6, 1.2, .35, .95)
    return np.clip(thin_outline(rgb, alpha, sunny, inward, .95, .72, "5A2A1C"), 0, 1), alpha


def light_animal(rgb, alpha):
    """The living animal. Body, thigh, arm, sail and fins are lit as separate forms that lie on each other."""
    body, sail, fin = alpha, None, None
    if m.SAIL:
        upper = find_seam(rgb, **m.SAIL["seam"])
        sail = area(upper + m.SAIL["corners"]) * alpha * (X > m.SAIL["from_x"])
        body = np.clip(body - sail, 0, 1)
    if m.LOWER_FIN:
        lower = find_seam(rgb, **m.LOWER_FIN["seam"])
        fin = area(lower + m.LOWER_FIN["corners"]) * alpha * (X > m.LOWER_FIN["from_x"]) * (Y < m.LOWER_FIN["above"])
        body = np.clip(body - fin, 0, 1)
    thigh = area([m.in_river(point) for point in m.THIGH])
    (arm_x, arm_y), (arm_w, arm_h) = m.ARM["middle"], m.ARM["half_size"]
    arm = np.exp(-(((X - arm_x) / arm_w) ** 2 + ((Y - arm_y) / arm_h) ** 2) ** 3)

    # head, neck, trunk, tail and legs are one long round form; thigh and upper arm lie on it as their own
    lit = sunlight(rgb, facing(body, (4, 9, 18, 36, 60), .85), .36, 1.)
    for part, sizes, flatness in ((thigh, (6, 14, 30, 50), .85), (arm, (4, 9, 18), .8)):
        own = sunlight(rgb, facing(part * 1., sizes, flatness), .40, .95)
        take = soften(part, 1.4)[..., None]
        lit = lit * (1 - take) + own * take
        shadow = np.clip(np.roll(soften(part, 7), (6, 8), (0, 1)) - part, 0, 1) * body  # thrown down and to the right
        lit = lit * (1 - .34 * shadow[..., None] * np.float32((1, .95, .85)))
    out = rgb * (1 - body[..., None]) + lit * body[..., None]
    far_leg = area(m.FAR_LEG) * body
    out = out * (1 - soften(far_leg, 4)[..., None] * (1 - np.float32((.66, .70, .80))))
    belly = (ramp(*m.BELLY_SHADE["rows"], Y)
             * np.exp(-((X - m.BELLY_SHADE["middle_x"]) / m.BELLY_SHADE["half_width"]) ** 2) * body * (1 - thigh))
    out = out * (1 - .20 * belly[..., None] * np.float32((1.9, 1, .55)))

    sunny, inward = edge_of(alpha)
    if m.SAIL:  # thin skin: the sun comes through at the front and at the top edge
        foot = np.interp(X[0], *zip(*upper)).astype(np.float32)[None]  # row where the sail grows out of the back
        up = np.clip((foot - Y) / m.SAIL["tall"], 0, 1)
        through = ramp(*m.SAIL["sunny"], X) * (.35 + .65 * up) + .25 * up
        lit = sunlight(out, facing(sail, (10, 30, 60), 1.1), .22, .55, .10)
        lit = lit * (.74 + .42 * np.clip(through, 0, 1))[..., None] * np.float32((.95, .99, 1.0))
        lit = mix(lit, colour("FFB24E"), .42 * np.exp(-inward / 15) * ramp(-.1, .8, sunny))
        lit = lit * (1 - .30 * np.exp(-np.maximum(foot - Y, 0) / 12)[..., None])
        out = out * (1 - sail[..., None]) + lit * sail[..., None]
    if m.LOWER_FIN:  # hangs in the shade of the tail
        foot = np.interp(X[0], *zip(*lower)).astype(np.float32)[None]
        lit = out * np.float32((.50, .56, .68)) * (1 + .26 * np.clip((Y - foot) / 60, 0, 1))[..., None]
        out = out * (1 - fin[..., None]) + lit * fin[..., None]

    # green-gold light from the water on everything that faces down
    down = np.clip(facing(alpha, (4, 10, 24, 44), .8)[..., 1], 0, 1)
    out = mix(out, colour("C6AE58"), .30 * ramp(.30, .95, down) * ramp(*m.WATER_GLOW["rows"], Y) * alpha)

    # the dark rim painted into the skin would show as a second line on the sunny side: replace it from further inside
    core = (inward > 3.8).astype(np.float32)
    spread = soften(out * core[..., None], 2.2) / np.maximum(soften(core, 2.2), .02)[..., None]
    out = mix(out, spread, ramp(4.6, 3.0, inward) * ramp(.12, .55, sunny))
    out = sun_edge(out, alpha, sunny, inward, "FFE3A0", .62, 1.9, 1.7, .30, .90)
    return np.clip(thin_outline(out, alpha, sunny, inward, 1.25, .82, "5A2115"), 0, 1), alpha


def light_opened(rgb, alpha):
    """The opened animal keeps its own colours; only the sun along its edge ties it to the place."""
    sunny, inward = edge_of(alpha)
    return np.clip(sun_edge(rgb, alpha, sunny, inward, "FFDF9C", .42, 1.9, 1.8, .3, .9), 0, 1), alpha
