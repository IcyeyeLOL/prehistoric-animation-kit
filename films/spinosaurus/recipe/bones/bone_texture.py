"""What the cut face of a bone looks like up close: thousands of tiny ringed tubes, blood openings, growth rings, saw grain.

Everything is worked out on maps of SIZE x SIZE pixels; PIXELS of them are 1 unit, and a slice is about 2 units wide.
q is the place between the middle of the slice (0) and its outline (1).
"""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

SIZE = 2800                                          # pixels of the map, 2.5 units
PIXELS = 1120.                                       # pixels per unit
TUBE = 40                                            # pixels between two bone tubes (osteons)

ROW, COLUMN = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
X, W = COLUMN - SIZE / 2, ROW - SIZE / 2             # w points towards the viewer
ANGLE = np.arctan2(W, X)
FROM_MIDDLE = np.hypot(X, W)


def step(start, end, x):
    """0 before start, 1 after end, soft in between. start may be larger than end."""
    t = np.clip((x - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def blur(picture, size):
    return cv2.GaussianBlur(picture.astype(np.float32), (0, 0), size)


def noise(columns, rows, seed, width=SIZE, height=SIZE, octaves=1, closed=False):
    """Soft random numbers, about -1 to 1. columns, rows = how many blobs fit across. closed: left and right edge fit together."""
    rng = np.random.default_rng(seed)
    total, weight, squares = 0, 1, 0
    for octave in range(octaves):
        c, r = columns * 2 ** octave, rows * 2 ** octave
        coarse = rng.standard_normal((r + 3, c + (0 if closed else 3))).astype(np.float32)
        if closed:
            coarse = np.concatenate((coarse[:, -2:], coarse, coarse[:, :3]), 1)
            one = width / c
            fine = cv2.resize(coarse, (int(round(one * coarse.shape[1])), height), interpolation=cv2.INTER_CUBIC)
            fine = fine[:, int(round(2 * one)):][:, :width]
        else:
            fine = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        total = total + weight * fine
        squares += weight * weight
        weight *= .5
    return total / math.sqrt(squares)


# ---------- the tubes ----------

def scattered(spacing, seed, disorder):
    """Points in shifted rows, each pushed off its place a little."""
    rows, y = [], 0
    while y < SIZE + spacing:
        x = np.arange(-spacing, SIZE + spacing, spacing) + (len(rows) % 2) * spacing / 2
        rows.append(np.stack((x, np.full_like(x, y)), 1))
        y += spacing * .866
    points = np.concatenate(rows)
    return points + np.random.default_rng(seed).normal(0, spacing * disorder * .5, points.shape)


def nearest(points, count, bend):
    """For every pixel: distance to the nearest points, and the number of the nearest. Worked out at half size to save time."""
    half = SIZE // 2
    places = np.stack([(at[::2, ::2] + 1 + push[::2, ::2]).ravel() for at, push in zip((COLUMN, ROW), bend)], 1)
    distance, number = cKDTree(points).query(places, k=count, workers=-1)
    distance, number = distance.reshape(-1, count), number.reshape(-1, count)
    distances = [cv2.resize(distance[:, j].reshape(half, half).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
                 for j in range(count)]
    first = cv2.resize(number[:, 0].reshape(half, half).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
    return distances, first.astype(np.int32)


def dense_bone(q, openness, seed, pore_size, big_pores):
    """Dense bone. openness = map, 0 to 1: how many blood channels are open and how wide.
    big_pores = share of the few larger pores where openness is 0, and what is added where it is 1.
    -> tone (about 0 to 1), and for the small and the large pores: (map, 0 to 1; number of the pore each pixel belongs to; how many there are)"""
    rng = np.random.default_rng(seed)
    bend = [noise(26, 26, seed + a) * 9 + noise(60, 60, seed + a + 1) * 4 for a in (1, 3)]                      # tubes are not quite round

    # small tubes: rings of bone round a channel, a fine dark line where two tubes meet
    points = scattered(TUBE, seed, .42)
    tubes = len(points)
    (to_first, to_second), tube = nearest(points, 2, bend)
    size, shade, chance = rng.uniform(.65, 1.25, tubes), rng.normal(0, .55, tubes), rng.uniform(0, 1, tubes)
    rings = .5 + .5 * np.cos(to_first * 2 * math.pi / 4.6 + shade[tube] * 3)
    tone = .53 + .055 * shade[tube] + .085 * (rings - .5) * step(17, 6, to_first) - .075 * np.exp(-(to_second - to_first) / 3.2)
    radius = pore_size * (1.5 + 2.7 * size[tube]) * (.72 + .55 * openness)
    is_open = chance[tube] < .30 + .70 * openness
    small = is_open * step(radius + 1.6, radius - 1.2, to_first)
    tone = tone + .30 * .20 * is_open * np.exp(-((to_first - radius - 3.4) / 2.0) ** 2)                         # pale rim round a pore

    # a few larger pores
    points = scattered(TUBE * 2.4, seed + 9, .7)
    (to_big,), big = nearest(points, 1, bend)
    chance, radius = rng.uniform(0, 1, len(points)), rng.uniform(7, 13, len(points))[big]
    is_open = chance[big] < big_pores[0] + big_pores[1] * openness
    large = is_open * step(radius + 2, radius - 2, to_big)
    tone = tone + .30 * .24 * is_open * np.exp(-((to_big - radius - 4.5) / 2.6) ** 2)

    # bone is laid down in circles; near the outline a few clear growth rings, one pale and one dark line each
    wavy = q + .0035 * noise(34, 34, seed + 5) + .006 * noise(9, 9, seed + 6)
    tone += .035 * np.cos(wavy * 2 * math.pi * 46) * step(.25, .8, q)
    for place, strength in ((.957, 1.), (.925, .9), (.885, .8), (.838, .62), (.775, .48), (.70, .3)):
        tone += strength * (.16 * np.exp(-((wavy - place) / .0026) ** 2) - .15 * np.exp(-((wavy - place + .0075) / .004) ** 2))

    # faint rays outwards, and soft spots
    coarse = np.random.default_rng(seed + 7).standard_normal((40, 900)).astype(np.float32)
    rays = cv2.remap(coarse, ((ANGLE + math.pi) / (2 * math.pi) * 899).astype(np.float32), (q * 26 % 39).astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
    tone += .030 * rays * step(.1, .5, q)
    tone += .055 * noise(7, 7, seed + 8, octaves=3) + .02 * noise(500, 500, seed + 10)
    return tone, (small, tube, tubes), (large, big, len(points))


# ---------- maps for the 3D scene ----------

def cut_face(q, middle_openness, seed, pore_size, big_pores, blood_seed, tiny_seed, tiny_rows, angle_first, grain_seed, unevenness, quiet=None):
    """Height and look of a sawn face. The arguments are in the table SLICES in make_slices.py.
    -> dict with height (units), white, shade, blood (0 to 1), and pores: where there is no bone"""
    openness = .10 + middle_openness * np.clip(1 - q, 0, 1)
    tone, (small, tube, tubes), (large, big, bigs) = dense_bone(q, openness, seed, pore_size, big_pores)
    pore = np.clip(small + large, 0, 1)
    rng = np.random.default_rng(blood_seed)                                   # some pores still hold blood
    blood = small * (rng.uniform(0, 1, tubes) < .09)[tube] + large * (rng.uniform(0, 1, bigs) < .5)[big]
    blood = np.clip(blood, 0, 1)

    # many much smaller openings
    rng = np.random.default_rng(tiny_seed)
    tiny = np.zeros((SIZE, SIZE), np.uint8)
    for _ in range(9000):
        at = rng.uniform(260, 2540), rng.uniform(*tiny_rows)
        size = rng.choice([1.1, 1.5, 2.0], p=[.55, .33, .12])
        turn, stretch = rng.uniform(0, 1, 2) if angle_first else rng.uniform(0, 1, 2)[::-1]
        cv2.ellipse(tiny, (int(at[0] * 16), int(at[1] * 16)), (int(size * 16 * (1 + .6 * stretch)), int(size * 16)), turn * 180, 0, 360, 255, -1,
                    cv2.LINE_AA, 4)
    tiny = tiny.astype(np.float32) / 255
    if quiet:
        distance = np.hypot(X / PIXELS - quiet[0], W / PIXELS - quiet[1])
        clear = np.clip((distance - .050) / .006, 0, 1)
        pore, blood, tiny = pore * clear, blood * clear, tiny * np.clip((distance - .036) / .004, 0, 1)

    # pores go down steeply from their rim; blood stands a little below the rim
    fine = cv2.resize(pore, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    to_rim = cv2.distanceTransform((fine > .5).astype(np.uint8), cv2.DIST_L2, 5)
    deep = 3.4 * cv2.resize(to_rim, (SIZE, SIZE), interpolation=cv2.INTER_AREA) / 2 / PIXELS
    deep = np.where(blood > .4, np.minimum(deep, .0042), deep)
    lip = np.clip(blur(pore, 3.2) * 2.2, 0, 1) * (1 - np.clip(blur(pore, 1), 0, 1))
    grain = (noise(900, 900, grain_seed) * .55 + noise(420, 420, grain_seed + 1) * .8 + noise(170, 170, grain_seed + 2) * .8
             + noise(60, 60, grain_seed + 3) * .7)
    strokes = noise(26, 700, grain_seed + 4)                                                                    # very faint, from the saw
    height = (.013 * (blur(tone, 1.3) - blur(tone, 60)) + .00052 * blur(grain, .8) + .00025 * strokes + .0011 * lip - deep
              - .0034 * blur(tiny, .7) + unevenness * noise(9, 9, grain_seed + 5))
    white = np.clip((blur(tone, 1.1) - .30) / .46, 0, 1)
    shade = np.clip(1 - .55 * np.clip(blur(pore, 1.2) - blood, 0, 1) - .30 * blur(tiny, .8), 0, 1)
    return dict(height=height, white=white, shade=shade, blood=blood), (pore > .5) | (tiny > .5)


def outer_wall(depth):
    """The side of the bone as a map: round the bone from left to right, down from the cut edge from top to bottom, depth units deep.
    Fine lines along the bone, slits and pinpricks where small vessels went in. -> height (units), shade (about 1)"""
    columns, rows = 3000, 600

    def lines(c, r, seed):
        return noise(c, r, seed, columns, rows, closed=True)

    height = (.0014 * lines(760, 9, 21) + .0009 * lines(250, 5, 22) + .0016 * lines(70, 4, 23) + .0002 * lines(900, 160, 24) + .004 * lines(9, 3, 25))
    rng = np.random.default_rng(31)
    openings = np.zeros((rows, columns), np.uint8)

    def opening(x, y, long, wide, turn):
        for shift in (-columns, 0, columns):                                  # so that it is whole where the map closes
            cv2.ellipse(openings, (int((x + shift) * 16), int(y * 16)), (int(long * 16), int(wide * 16)), turn, 0, 360, 255, -1, cv2.LINE_AA, 4)

    for _ in range(620):
        long = rng.gamma(2.0, 2.6) + 2
        opening(rng.uniform(0, columns), rng.uniform(6, rows), long, rng.uniform(.55, 1.05) + long * .018, 90 + rng.normal(0, 5))
    for _ in range(2300):
        size = rng.choice([.8, 1.1, 1.6], p=[.62, .30, .08])
        opening(rng.uniform(0, columns), rng.uniform(4, rows), size * 1.3, size, 90)
    openings = openings.astype(np.float32) / 255
    to_rim = cv2.distanceTransform((openings > .5).astype(np.uint8), cv2.DIST_L2, 5) * depth / rows
    height = height - 3.2 * to_rim - .0025 * blur(openings, .7) + .0008 * blur(openings, 2.5) * (1 - openings)
    shade = np.clip(1 - .50 * blur(openings, .9), 0, 1) * (1 + .022 * lines(420, 7, 26) + .015 * lines(60, 4, 27))
    return height, shade
