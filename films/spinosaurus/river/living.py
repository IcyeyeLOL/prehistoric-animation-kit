"""Everything that makes a still picture of an animal in water move.

Knows nothing about one film: every place, strength and speed comes in as an argument.
river.py holds them in one table. All pictures are float32, 0 to 1, blue-green-red, and
WIDTH x HEIGHT pixels; x counts from the left, y from the top; t is the time in seconds.

A movement is a pair (dx, dy): how many pixels every point of the picture is shifted.
Several movements are simply added up before the picture is bent once.
"""
import functools
import math

import cv2
import numpy as np

WIDTH, HEIGHT = 1920, 1097  # the film shows 1080 rows; the 17 extra ones are spare for the camera
Y, X = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
TURN = 2 * math.pi  # one full wave


# ---------- small helpers ----------

def soften(picture, size, size_down=None):
    """Blur by so many pixels; size_down only if it should differ from the sideways size."""
    return cv2.GaussianBlur(picture, (0, 0), size, sigmaY=size_down or size)


def ramp(start, end, value):
    """0 at start, 1 at end, smooth in between. start may be larger than end: then it falls."""
    k = np.clip((value - start) / (end - start), 0, 1)
    return k * k * (3 - 2 * k)


def colour(code):
    """'FFF0C0' (red, green, blue) as three numbers in the order the pictures use."""
    return np.array([int(code[i:i + 2], 16) / 255 for i in (4, 2, 0)], np.float32)


def mix(picture, other, share):
    """Blend towards another picture or colour; share is one number per pixel."""
    return picture + (other - picture) * share[..., None]


@functools.lru_cache(8)
def random_grid(size_x, size_y, seed):
    """A small sheet of random numbers, one for every patch of size_x by size_y pixels."""
    shape = max(4, int(HEIGHT / size_y)), max(4, int(WIDTH / size_x))
    return np.random.default_rng(seed).normal(size=shape).astype(np.float32)


def drifting_noise(size_x, size_y, seed, dx=0., dy=0.):
    """Soft random patches that can slide without end: the sheet is wrapped around at its edges."""
    grid = random_grid(size_x, size_y, seed)
    x = (X / size_x + dx) % grid.shape[1]
    y = (Y / size_y + dy) % grid.shape[0]
    return cv2.remap(grid, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def still_noise(size_x, size_y, seed):
    """Soft random patches that stay where they are, average 0, usual size 1."""
    shape = max(2, int(HEIGHT / size_y)) + 3, max(2, int(WIDTH / size_x)) + 3
    grid = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    field = cv2.resize(grid, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    return field / (field.std() + 1e-6)


# ---------- the animal moves ----------

def tail_sway(t, from_x, to_x, bend, up, whip, lag, seconds):
    """The tail swings up and down. It is stiff at from_x and moves most at to_x.

    whip is a second, smaller swing that runs `lag` radians late towards the tip, so the tail bends like a rope.
    """
    along = np.clip((X - from_x) / (to_x - from_x), 0, 1)
    reach = along ** bend
    swing = TURN * t / seconds
    dy = up * reach * math.sin(swing) + whip * reach * np.sin(swing - lag * along)
    return 0., dy


def head_sway(t, from_x, to_x, bend, up, along, seconds, up_start, along_start):
    """Neck and head nod a little: stiff at from_x, most at to_x. *_start = where in the wave each part begins."""
    reach = np.clip((X - from_x) / (to_x - from_x), 0, 1) ** bend
    swing = TURN * t / seconds
    return along * reach * math.sin(swing + along_start), up * reach * math.sin(swing + up_start)


def breathe(t, middle_x, half_width, top, bottom, down, seconds):
    """The belly sinks and rises. top and bottom are ramps (0 at the first row, full at the second)."""
    full = .5 - .5 * math.cos(TURN * t / seconds)
    belly = np.exp(-((X - middle_x) / half_width) ** 2) * ramp(*top, Y) * ramp(*bottom, Y)
    return 0., down * full * belly


def shift_layer(rgb, alpha, dx, dy):
    """Move a cut-out layer. Colours are multiplied by the alpha first, otherwise the edge gets a dark or light rim."""
    layer = np.dstack([rgb * alpha[..., None], alpha])
    layer = cv2.remap(layer, X - dx, Y - dy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
    alpha = np.clip(layer[..., 3], 0, 1)
    return np.clip(layer[..., :3] / np.maximum(alpha, 1e-3)[..., None], 0, 1), alpha


def eyelid(t, blinks, half_time, hold):
    """How far the eye is closed at time t, 0 to 1. hold above 1 keeps it shut for a moment."""
    shut = max((max(0., 1 - abs(t - middle) / half_time) for middle in blinks), default=0.)
    return min(1., hold * shut)


def blink(rgb, alpha, closed, eye, half_size, skin_from, line):
    """Pull a lid over the eye. The lid is the animal's own skin, copied from skin_from = (right, down) pixels away."""
    if closed <= .01:
        return rgb
    x0, y0 = eye
    half_w, half_h = half_size
    inside = ramp(1.06, .90, np.hypot((X - x0) / half_w, (Y - y0) / half_h)) * alpha
    lid_edge = y0 - half_h + 2 * half_h * closed + .10 * half_h * np.cos((X - x0) / half_w * 1.4)
    covered = inside * np.clip(lid_edge - Y + .5, 0, 1)
    move = np.float32([[1, 0, -skin_from[0]], [0, 1, -skin_from[1]]])
    lid = cv2.warpAffine(rgb, move, (WIDTH, HEIGHT))
    lid = lid * (1.02 - .30 * ramp(y0 - 1, y0 - half_h, Y))[..., None]  # darker under the brow
    out = rgb * (1 - covered[..., None]) + lid * covered[..., None]
    lashes = inside * np.exp(-((Y - lid_edge) / 1.2) ** 2) * .8
    return out * (1 - lashes[..., None]) + colour(line) * lashes[..., None]


def slide_skin(skin, opened, done, from_x, to_x, ragged, slant, slant_y, glow):
    """The skin slides away and shows the opened animal behind a glowing edge.

    skin and opened are (rgb, alpha) with the same outline. done runs evenly from 0 to 1; the edge
    starts and stops a little softer than that. ragged = pixels the edge is uneven, slant = how much it leans.
    """
    if done >= 1:
        return opened
    rgb, alpha = skin
    rgb_in, alpha_in = opened
    edge_x = from_x + (to_x - from_x) * (done * done * (3 - 2 * done) * .55 + done * .45)
    front = X + ragged * drifting_noise(70, 55, 8) + slant * (Y - slant_y)
    shown = ramp(8, -8, front - edge_x)
    shade = np.exp(-((front - edge_x - 5) / 26) ** 2) * (front > edge_x)  # the skin lifts: dark just before the edge
    rgb = rgb * (1 - .55 * shade)[..., None]
    rgb = rgb * (1 - shown[..., None]) + rgb_in * shown[..., None]
    alpha = alpha * (1 - shown) + alpha_in * shown
    light = np.exp(-((front - edge_x) / 5.) ** 2) + .30 * np.exp(-((front - edge_x) / 30.) ** 2)
    return mix(rgb, colour(glow), np.clip(light, 0, .95)), alpha


# ---------- the place moves ----------

def drift_clouds(t, speed, rows, columns):
    """The sky slides sideways, speed in pixels a second. rows and columns are ramps that end where the sky ends."""
    return speed * t * ramp(*rows, Y) * ramp(*columns, X), 0.


def sway_fern(t, root, reach, columns, rows, side, nod, side_seconds, nod_seconds, side_start, side_lag, nod_lag):
    """A plant swings around its root: still within the first reach (pixels), full at the second.

    columns and rows are ramps that keep the movement on the plant. The lags make leaves follow one another.
    """
    far = np.hypot(X - root[0], Y - root[1])
    plant = ramp(*reach, far) * ramp(*columns, X) * ramp(*rows, Y)
    dx = side * plant * np.sin(TURN * t / side_seconds + side_start + Y * side_lag)
    dy = nod * plant * np.sin(TURN * t / nod_seconds + X * nod_lag)
    return dx, dy


def shift_place(place, moves):
    """Bend the painting once by the sum of all its movements."""
    dx = sum(move[0] for move in moves)
    dy = sum(move[1] for move in moves)
    return cv2.remap(place, X - dx.astype(np.float32), Y - dy.astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


class Water:
    """Where the water is: between the far bank and the near bank, each a line of points (x, y)."""

    def __init__(self, far_bank, near_bank):
        self.below_far = Y - self._row(far_bank)
        self.mask = ramp(-4, 14, self.below_far) * ramp(6, -22, Y - self._row(near_bank))

    @staticmethod
    def _row(points):
        x, y = zip(*points)
        return np.interp(X[0], x, y).astype(np.float32)[None]


def ripple(picture, above, t, water, depth):
    """Bend the water into small waves: short and tiny at the far bank, longer and stronger towards us.

    above = what stands above the water; it stays still. depth = pixels from the far bank to full strength.
    Gives the picture and the share of every pixel that was kept still.
    """
    near = np.clip(water.below_far / depth, 0, 1)
    strength = (.7 + 3.0 * near) * water.mask
    phase = water.below_far * (.34 - .20 * near)
    dx = strength * (np.sin(phase - t * 2.3 + 1.6 * np.sin(X * .009 + t * .35))
                     + .6 * np.sin(phase * 1.7 + t * 1.7 + X * .012))
    dy = .42 * strength * np.sin(phase * .8 - t * 1.9 + X * .021)
    bent = cv2.remap(picture, X + dx.astype(np.float32), Y + dy.astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)
    still = np.clip(soften(np.clip(cv2.dilate(above, np.ones((7, 7), np.uint8)) * 1., 0, 1), 1.6), 0, 1)
    return bent * (1 - still[..., None]) + picture * still[..., None], still


def sun_glints(picture, still, t, water, sunny, depth, light):
    """Flat sparks on the water: two sheets of noise slide against each other, only the highest tips light up.

    sunny = ramp (x where weak, x where full), depth = ramp in pixels below the far bank.
    """
    tips = drifting_noise(34, 3.6, 5, t * .55, -t * .25) + drifting_noise(21, 2.9, 6, -t * .8, t * .15)
    spark = np.clip(tips - 2.0, 0, 1.4) / 1.4
    spark = spark * water.mask * (.25 + .75 * ramp(*sunny, X)) * ramp(*depth, water.below_far) * (1 - still)
    return mix(picture, colour(light), np.clip(1.15 * spark, 0, .85))


def floating_specks(picture, t, count, seed, lowest, sunny, light):
    """Pollen in the sun: small soft dots that wander right and bob. Changes the picture it is given."""
    for a, b, c, d, e, f in np.random.default_rng(seed).random((count, 6)):
        x = (a * WIDTH + t * (9 + 16 * c) + 10 * math.sin(t * .9 + 6 * d)) % WIDTH
        y = b * lowest + 9 * math.sin(t * (.6 + .5 * e) + 6 * f) - 5 * t * d
        radius = 1.3 + 2.6 * c ** 2
        strength = (.20 + .45 * d) * (.6 + .4 * math.sin(t * 1.6 + 7 * e))
        strength *= float(ramp(*sunny, x) * .75 + .25)
        box = int(radius * 4) + 2
        xi, yi = int(x), int(y)
        if yi - box < 0 or yi + box >= HEIGHT or xi - box < 0 or xi + box >= WIDTH:
            continue
        spot = np.s_[yi - box:yi + box + 1, xi - box:xi + box + 1]
        far = np.hypot(X[spot] - x, Y[spot] - y) / radius
        glow = np.exp(-far ** 2) + .22 * np.exp(-(far / 2.3) ** 2)
        picture[spot] = mix(picture[spot], colour(light), strength * glow)
    return picture


# ---------- standing in the water ----------

def leg_cuts(alpha, line):
    """Where the water line cuts the bodies: (middle, half width) of every leg."""
    columns = np.where(alpha[int(line)] > .5)[0]
    pieces = np.split(columns, np.where(np.diff(columns) > 3)[0] + 1)
    return [(float(p.mean()), (p[-1] - p[0]) / 2) for p in pieces if len(p) > 3]


def shade_on_water(picture, alpha, line, strength, lean, hanging):
    """Soft shadow of the bodies on the water. Sun from the upper left: it falls to the right and towards us.

    lean = (sideways, down) for every pixel of height. hanging = (columns, rows), two ramps that mark hands
    over the water; they throw no shadow. The shadow is broken by small waves and gets softer with distance.
    """
    columns, rows = hanging
    alpha = alpha * (1 - ramp(*columns, X) * ramp(*rows, Y))
    flat = np.float32([[1, -lean[0], lean[0] * line], [0, -lean[1], line * (1 + lean[1])]])
    shadow = cv2.warpAffine(alpha, flat, (WIDTH, HEIGHT))
    below = np.maximum(Y - line, 0)
    wobble = (still_noise(120, 7, 41) * 5 + still_noise(46, 4, 42) * 3) * ramp(0, 60, below)
    shadow = cv2.remap(shadow, (X + wobble).astype(np.float32), Y + still_noise(160, 9, 43) * 1.5, cv2.INTER_LINEAR)
    far = ramp(0, 110, below)
    shadow = soften(shadow, 15, 6) * (1 - far) + soften(shadow, 32, 12) * far
    shadow = shadow * (1 - .35 * far) * (.86 + .14 * np.clip(still_noise(110, 6, 44), -1, 1))
    dark_green = np.float32((.92, .80, 1.12))  # takes most from red, least from green
    return picture * (1 - strength * (shadow * ramp(-2, 10, Y - line))[..., None] * dark_green)


def reflection(picture, layer, line, scale, strength, water_colour, seed):
    """The bodies mirrored at the water line, more broken and softer the further they are from it."""
    below = np.maximum(Y - line, 0)
    side = (np.sin(below * .55 / (1 + below * .012) + still_noise(260, 9, seed) * 1.1) * (.6 + .030 * below)
            + still_noise(90, 5, seed + 1) * (.3 + .008 * below))
    x = X + side * scale
    y = line - below + still_noise(120, 7, seed + 2) * .02 * below
    mirror = cv2.remap(layer, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    mirror = soften(mirror, 1.6, 1.0)
    far = ramp(6 * scale, 120 * scale, below)[..., None]
    mirror = mirror * (1 - far) + soften(mirror, 11, 6) * far
    fade = strength * (1 - .9 * ramp(60 * scale, 290 * scale, below)) * ramp(0, 3, Y - line)
    tinted = mirror[..., :3] * .78 + water_colour * .22 * mirror[..., 3:]
    return picture * (1 - mirror[..., 3:] * fade[..., None]) + tinted * fade[..., None]


def sand_around_legs(picture, legs, line, scale, strength, sand):
    """Shallow, sunlit water: the light bottom shows through around the legs, so the feet can be seen."""
    for middle, half in legs:
        near = np.exp(-((X - middle + .7 * half) / (4.2 * half + 20 * scale)) ** 2
                      - ((Y - line - 24 * scale) / (40 * scale)) ** 2) * ramp(-1, 6, Y - line)
        picture = mix(picture, colour(sand), strength * .55 * near)
    return picture


def feet_under_water(picture, layer, line, scale, strength, water_colour):
    """The part below the line: a little shorter (water bends light), a little wavy, in the colour of the water."""
    below = np.maximum(Y - line, 0)
    x = X + np.sin(below * .8 + X * .05) * .9
    y = line + below / .86
    sunk = cv2.remap(layer, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    sunk = soften(sunk, .9)
    share = strength * (1 - .45 * ramp(0, 46 * scale, below)) * ramp(-.5, 1.5, Y - line)
    tinted = sunk[..., :3] * .62 + water_colour * .38 * sunk[..., 3:]
    return picture * (1 - sunk[..., 3:] * share[..., None]) + tinted * share[..., None]


def ripple_rings(picture, legs, line, horizon, scale, seed, light):
    """Four flat rings around every leg, light on one side of the wave and dark on the other."""
    flat = .17  # how flat a circle on the water looks from this low camera
    lift = np.zeros((HEIGHT, WIDTH), np.float32)
    for i, (middle, half) in enumerate(legs):
        for j, strength in enumerate((.34, .24, .16, .10)):
            ring = half * 1.18 + (5 + 15 * j + 4 * j * j) * scale
            wide, high = int(ring + 40), int(ring * flat + 12)  # nothing to see further out, so do not compute it
            spot = np.s_[int(line) - high:int(line) + high, max(0, int(middle) - wide):int(middle) + wide]
            far = np.hypot(X[spot] - middle - 2 * j, (Y[spot] - line) / flat)
            across = (far - ring) / ((2.2 + 1.1 * j) * max(scale, .75))
            broken = .55 + .45 * np.clip(still_noise(150, 40, seed + 11 * i + j)[spot], -1, 1)
            wave = np.exp(-across * across) - .75 * np.exp(-(across + 1.7) ** 2)
            lift[spot] += strength * broken * wave * ramp(-30, 4, Y[spot] - horizon - 20)
    dark, bright = np.minimum(lift, 0)[..., None], np.maximum(lift, 0)[..., None]
    return np.clip(picture * (1 + dark) + bright * (colour(light) - picture) * .9, 0, 1)


def stand_in_water(place, bodies, line, horizon, scale, water, sun, reflected, sunk, shade, shade_lean, hanging,
                   sand_share, sand="8FA876", ring_light="FFF8E4", rim_light="FFF6DE", seed=3):
    """Put cut-out bodies into the painted water.

    bodies = list of (rgb, alpha), the last one in front. Order from back to front: shadow on the water,
    reflection, sand showing through, feet under water, rings, everything above the water, and the wet
    line where skin meets water. Gives the picture and the share of every pixel that stands above the water.
    """
    rgb, alpha = bodies[0]
    for other, other_alpha in bodies[1:]:
        rgb = rgb * (1 - other_alpha[..., None]) + other * other_alpha[..., None]
        alpha = np.maximum(alpha, other_alpha)
    rgb = np.clip(rgb * np.float32(sun[::-1]), 0, 1)
    layer = np.dstack([rgb * alpha[..., None], alpha])
    legs = leg_cuts(alpha, line)
    water_colour = colour(water)

    out = shade_on_water(place, alpha, line, shade, shade_lean, hanging)
    out = reflection(out, layer, line, scale, reflected, water_colour, seed)
    out = sand_around_legs(out, legs, line, scale, sand_share, sand)
    out = feet_under_water(out, layer, line, scale, sunk, water_colour)
    out = ripple_rings(out, legs, line, horizon, scale, seed, ring_light)

    edge = line + .8 * np.sin(X * .055 + 1)  # the water line is never quite straight
    above = alpha * np.clip(edge - Y + .5, 0, 1)
    out = out * (1 - above[..., None]) + rgb * above[..., None]
    wet = above * ramp(16 * scale, 0, line - Y)
    out = out * (1 - .30 * wet[..., None])
    for middle, half in legs:
        far = np.hypot((X - middle) / (half * 1.10), (Y - edge) / (half * .16 + 1.2))
        rim = np.exp(-((far - 1) * half / 2.6) ** 2) * ramp(-1.5, 1, Y - edge) * (.75 + .25 * np.sin(X * .3))
        out = mix(out, colour(rim_light), .45 * np.clip(rim, 0, 1))
    return np.clip(out, 0, 1), above
