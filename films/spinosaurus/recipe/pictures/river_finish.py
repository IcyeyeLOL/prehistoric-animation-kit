"""The golden river painting -> the empty river that the animal is put into.

    python river_finish.py     bank_gold_91.png -> river.png  (1920 x 1097)

The painter gave the light and the water. What it could not do is drawn here in code: a cooler upper sky behind
golden clouds, trees with branches that carry their leaves, tree-fern crowns, trunks that reach the ground.
All positions belong to exactly this painting.
"""
import cv2
import numpy as np

from helpers import OUT, brightness, colour, grid, mix, read, smooth

WIDTH, HEIGHT = 1920, 1097
ROWS, COLUMNS = grid(HEIGHT, WIDTH)
MIST = colour("E9CB88")
LEAF_TONES = [colour(code) for code in ("2C421F", "476028", "71822F", "A99B38", "E7C25A")]  # shade to sun
BARK, BRANCH, SUNLIT_BARK = colour("5C4128"), colour("6B4C2C"), colour("B08749")


def blur(picture, size, size_y=None):
    return cv2.GaussianBlur(picture, (0, 0), size, sigmaY=size_y or size)


def area(points, soft=1.0):
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(mask, [np.int32(np.array(points) * 16)], 255, cv2.LINE_AA, 4)
    return blur(mask.astype(np.float32) / 255, soft)


def noise(wide, high, seed):
    """Soft random waves; wide and high give the size of a wave in pixels."""
    shape = max(2, int(HEIGHT / high)) + 3, max(2, int(WIDTH / wide)) + 3
    values = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    values = cv2.resize(values, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    return values / (values.std() + 1e-6)


def leaf_tone(value):
    """Leaf colour from 0 (deep shade) to 1 (full evening sun)."""
    value = float(np.clip(value, 0, 0.999)) * 4
    i = int(value)
    return LEAF_TONES[i] * (1 - value + i) + LEAF_TONES[i + 1] * (value - i)


# ---------- light on what the painter made ----------

def golden_light(b):
    # The far bank a little softer than the animal will be.
    far = smooth(880, 960, COLUMNS) * smooth(735, 700, ROWS)
    soft = far * smooth(1700, 1500, COLUMNS) * 0.35 + far * 0.65
    b = b * (1 - soft[..., None]) + blur(b, 1.5) * soft[..., None]

    # The sunny side of the forest at the right gets gold. The leaves' own form decides where.
    green = blur(b[..., 1] - np.maximum(b[..., 0], 0.80 * b[..., 2]), 1.6)
    leaf = smooth(0.045, 0.11, green) * smooth(860, 940, COLUMNS) * smooth(700, 660, ROWS)
    light = blur(brightness(b), 1.5)
    mass = blur(leaf, 3) + 1e-3
    form = blur(mass, 9) * 9 + blur(mass, 22) * 22
    slope_x = cv2.Sobel(form, cv2.CV_32F, 1, 0, ksize=3) / 8
    slope_y = cv2.Sobel(form, cv2.CV_32F, 0, 1, ksize=3) / 8
    to_sun = smooth(0.02, 0.42, slope_x * 0.55 + slope_y * 0.80) * smooth(520, 380, ROWS)
    raised = smooth(0, 0.09, light - blur(light, 26))
    gilded = leaf * np.clip(0.95 * to_sun + 0.35 * raised, 0, 1)
    gold = colour("D9B238") * (0.62 + 1.25 * light[..., None])
    b = np.clip(b + (gold - b) * (0.88 * blur(gilded, 1.2))[..., None], 0, 1)

    # The sky stays honey gold to the right as well; same brightness steps, so that the clouds stay.
    light = brightness(b)
    sky = smooth(0.34, 0.46, light) * smooth(520, 380, ROWS) * smooth(420, 1050, COLUMNS)
    sky = sky * (1 - smooth(0.01, 0.06, b[..., 1] - b[..., 2]))
    honey = colour("F0B55C")
    honey = honey / brightness(honey)
    honey = np.clip(honey * (light * 1.10 + 0.02)[..., None], 0, 1)
    b = b + (honey - b) * (0.72 * blur(sky, 2))[..., None]

    # Dark corners a little lighter and warmer, also the fern at the lower right.
    light = brightness(b)
    lifted = np.interp(light, [0, 0.08, 0.20, 0.40, 1], [0.115, 0.15, 0.235, 0.41, 1]).astype(np.float32)
    has_colour = smooth(0.02, 0.10, light)[..., None]
    b = (
        b * has_colour * (lifted / np.maximum(light, 0.02))[..., None]
        + (1 - has_colour) * colour("2B3018") * (lifted / 0.165)[..., None]
    )
    fern = smooth(1640, 1720, COLUMNS) * smooth(820, 880, ROWS) * smooth(0.03, 0.12, b[..., 1] - b[..., 2])
    b = b + (b * np.float32((0.62, 0.92, 1.45)) - b) * (0.6 * fern)[..., None]
    return np.clip(b, 0, 1)


# ---------- sky ----------

# Clouds: x, y, radius of every puff.
PUFFS = [
    (1120, 168, 52), (1165, 137, 42), (1192, 192, 40), (1180, 247, 46), (1112, 250, 70), (1012, 286, 52),
    (958, 304, 40), (1066, 296, 50), (1502, 172, 50), (1572, 112, 60), (1592, 42, 60), (1682, 62, 110),
    (1802, 62, 130), (1902, 92, 110), (1640, 190, 50), (1742, 192, 58), (1842, 202, 50), (1562, 207, 44),
    (1918, 206, 46),
]
HILLS = [
    (333, 700), (333, 402), (400, 374), (470, 384), (533, 406), (600, 388), (653, 380), (720, 392), (853, 433),
    (933, 411), (985, 425), (1040, 453), (1100, 450), (1100, 700),
]


def paint_sky(b):
    """Cooler blue-green sky at the upper right, so that the red-brown sail stands clear in front of it."""
    light = brightness(b)
    fine = blur(light, 2)
    lit = smooth(0.015, 0.11, fine - blur(light, 90))

    # Clouds as heaps of balls with an uneven edge, lit from the upper left.
    shift_x = noise(34, 30, 51) * 3.6 + noise(90, 80, 52) * 5
    shift_y = noise(34, 30, 53) * 3.2 + noise(90, 80, 54) * 4
    height = np.zeros((HEIGHT, WIDTH), np.float32)
    for x, y, radius in PUFFS:
        ball = radius * radius - (COLUMNS + shift_x - x) ** 2 - ((ROWS + shift_y - y) * 1.08) ** 2
        height = np.maximum(height, np.sqrt(np.maximum(ball, 0)))
    cloud = blur(smooth(0, 9, height), 2.2)
    rounded = 0.45 * blur(height, 6) + 0.55 * blur(height, 20)
    slope_x = cv2.Sobel(rounded, cv2.CV_32F, 1, 0, ksize=3) / 8
    slope_y = cv2.Sobel(rounded, cv2.CV_32F, 0, 1, ksize=3) / 8
    sun = (slope_x * 0.60 + slope_y * 0.66 + 0.50) / np.sqrt(slope_x * slope_x + slope_y * slope_y + 1)
    sun = np.clip(sun, 0, 1)[..., None]
    left_cloud = area([(440, 300), (455, 160), (510, 128), (565, 124), (605, 146), (632, 190), (648, 225),
                       (664, 285)], 12) * 0.97

    to_right = smooth(395, 830, COLUMNS + 0.40 * (300 - ROWS))
    hills = area(HILLS, 1.6)
    down = np.clip(ROWS / 430, 0, 1)[..., None]
    upper = colour("9CC6C0") * (1 - 2 * down) + colour("BFD6C0") * 2 * down
    lower = colour("BFD6C0") * (2 - 2 * down) + colour("DCDDBB") * (2 * down - 1)
    cool = np.where(down < 0.5, upper, lower)
    o = mix(b, cool, 0.93 * to_right * smooth(500, 440, ROWS) * (1 - hills) * (1 - 0.9 * left_cloud))
    puff = colour("DDB48A") * (1 - sun) + colour("FFE0A0") * sun
    o = mix(o, puff, 0.92 * cloud * smooth(420, 340, ROWS))
    glow = np.clip(colour("FFD489") * (0.42 + 0.86 * light)[..., None], 0, 1)
    o = mix(o, glow, 0.62 * lit * to_right * (1 - hills) * smooth(470, 385, ROWS) * np.maximum(cloud, left_cloud))

    # Far hills in blue-green haze; they fade into the golden mist to the left and below.
    down = np.clip((ROWS - 375) / 150, 0, 1)[..., None]
    hill = colour("8FB0A2") * (1 - down) + colour("D9CF9C") * down
    hill = hill * (1 + 0.5 * np.clip(fine - blur(light, 25), -0.05, 0.05))[..., None]
    fade = smooth(420, 590, COLUMNS) * smooth(560, 470, ROWS) * smooth(1120, 1040, COLUMNS)
    return mix(o, hill, 0.88 * hills * fade)


# ---------- trees ----------

class Layer:
    """A part of the picture at double size in which lines are drawn, with its cover."""

    def __init__(self, left, top, width, height, haze):
        self.left, self.top, self.width, self.height, self.haze = left, top, width, height, haze
        self.paint = np.zeros((height * 2, width * 2, 3), np.uint8)
        self.paint[:] = (LEAF_TONES[1] * 255).astype(np.uint8)
        self.cover = np.zeros((height * 2, width * 2), np.uint8)

    def line(self, start, end, paint, thick):
        points = [(int((x - self.left) * 2), int((y - self.top) * 2)) for x, y in (start, end)]
        paint = np.clip((np.array(paint) * (1 - self.haze) + MIST * self.haze) * 255, 0, 255)
        cv2.line(self.paint, *points, tuple(int(v) for v in paint), thick, cv2.LINE_AA)
        cv2.line(self.cover, *points, 255, thick, cv2.LINE_AA)

    def put_on(self, picture, soft):
        cover = self.cover.astype(np.float32) / 255
        both = np.dstack([self.paint.astype(np.float32) / 255 * cover[..., None], cover])
        both = cv2.resize(both, (self.width, self.height), interpolation=cv2.INTER_AREA)
        both = cv2.GaussianBlur(both, (0, 0), soft)
        left, top = max(self.left, 0), max(self.top, 0)
        right, bottom = min(self.left + self.width, WIDTH), min(self.top + self.height, HEIGHT)
        both = both[top - self.top:bottom - self.top, left - self.left:right - self.left]
        picture = picture.copy()
        box = np.s_[top:bottom, left:right]
        picture[box] = picture[box] * (1 - both[..., 3:]) + both[..., :3]
        return picture


def leafy_tree(b, trunk, crowns, seed, haze=0.0, soft=0.9, needle=10.0, brighter=0.0):
    """A tree of small needle tufts.

    trunk     points from the ground up: x, y, thickness
    crowns    clouds of leaves: x, y, half width, half height; each hangs on a real branch
    soft      blur in pixels: far trees softer
    needle    length of a needle in pixels
    """
    random = np.random.default_rng(seed)
    left = int(max(0, min(c[0] - c[2] for c in crowns) - 40))
    right = int(min(WIDTH, max(c[0] + c[2] for c in crowns) + 40))
    top = int(max(0, min(c[1] - c[3] for c in crowns) - 40))
    bottom = int(max([p[1] for p in trunk] + [c[1] + c[3] for c in crowns]) + 30)
    layer = Layer(left, top, right - left, bottom - top, haze)

    trunk = np.array(trunk, float)

    def trunk_x(y):
        return np.interp(y, trunk[::-1, 1], trunk[::-1, 0])

    for low, high in zip(trunk[:-1], trunk[1:]):
        thick = max(3, int(low[2] * 2))
        layer.line(low[:2], high[:2], BARK, thick)
        sunny = (low[0] - low[2] * 0.28, low[1]), (high[0] - high[2] * 0.28, high[1])
        layer.line(*sunny, SUNLIT_BARK, max(1, int(thick * 0.30)))
    for x, y, _, half_height in crowns:
        if abs(x - trunk_x(y + half_height)) > 16:
            start = min(y + half_height * 1.3 + abs(x - trunk_x(y)) * 0.42, trunk[0][1])
            bend = ((x + trunk_x(start)) / 2, y + half_height * 0.55 + (start - y) * 0.42)
            layer.line((trunk_x(start), start), bend, BARK, 9)
            layer.line(bend, (x, y + half_height * 0.3), BRANCH, 6)

    tufts = []
    for x, y, half_width, half_height in crowns:
        phase = random.uniform(0, 6.3, 4)
        for _ in range(int(half_width * half_height * 0.30)):
            angle = random.uniform(0, 2 * np.pi)
            distance = np.sqrt(random.uniform(0, 1))
            edge = (1 + 0.16 * np.sin(3 * angle + phase[0]) + 0.11 * np.sin(5 * angle + phase[1])
                    + 0.09 * np.sin(9 * angle + phase[2]))
            across = distance * np.cos(angle) * edge
            down = distance * np.sin(angle) * edge
            down = down * (0.62 if down > 0 else 1.0)
            lump = 0.5 + 0.5 * np.sin(across * 7 + phase[3]) * np.sin(down * 6 + phase[0])
            order = down + 0.55 * random.uniform(-1, 1)
            sun = 0.40 - 0.30 * across - 0.50 * down + 0.20 * (lump - 0.5) + random.normal(0, 0.085) + brighter
            tufts.append((order, x + across * half_width, y + down * half_height, sun, across, down))
    tufts.sort(key=lambda tuft: tuft[3] * 0.6 - tuft[0] * 0.4)  # tufts in shade first, sunny ones over them
    for _, x, y, sun, across, down in tufts:
        heading = np.arctan2(down * 0.8 - 0.35, across * 1.1 + 1e-3)
        needles = random.integers(6, 9)
        length = needle * random.uniform(0.7, 1.15)
        for j in range(needles):
            spread = j / (needles - 1) - 0.5
            angle = heading + spread * 2.7 + random.normal(0, 0.10)
            reach = length * (1 - 0.32 * abs(spread) * 2)
            end = (x + reach * np.cos(angle), y + reach * np.sin(angle) * 0.82 + 0.8)
            layer.line((x, y), end, leaf_tone(sun + 0.05 * np.cos(angle + 2.2)), 3)

    # No loose tufts in the air: small separate pieces are taken out again.
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    solid = cv2.morphologyEx((layer.cover > 90).astype(np.uint8), cv2.MORPH_OPEN, disc)
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(solid)
    loose = np.isin(labels, [i for i in range(1, count) if sizes[i, 4] < 1600]).astype(np.uint8)
    keep = cv2.dilate(solid - loose, np.ones((9, 9), np.uint8))
    layer.cover[(cv2.dilate(loose, np.ones((15, 15), np.uint8)) > 0) & (keep == 0)] = 0
    return layer.put_on(b, soft)


def fern_crown(b, x, y, size, seed, haze):
    """The crown of a tree fern: arching leaves with fine leaflets, golden towards the sun."""
    random = np.random.default_rng(seed)
    reach = int(size * 1.5)
    layer = Layer(x - reach, y - reach, 2 * reach, 2 * reach, haze)
    angles = np.linspace(174, 6, 11) + random.normal(0, 5, 11)
    for k in np.argsort(np.abs(angles - 90)):  # upright leaves behind, spreading ones in front
        angle = np.radians(angles[k])
        length = size * random.uniform(0.86, 1.12)
        t = np.linspace(0, 1, 30)
        xs = x + length * np.cos(angle) * t * (1 + 0.10 * t)
        ys = (y - length * np.sin(angle) * t * (1.05 - 0.22 * t)
              + length * (0.16 + 0.40 * np.cos(angle) ** 2) * t ** 2.4)
        sun = 0.50 - 0.36 * np.cos(angle - np.radians(125)) * -1 - 0.16
        for i in range(2, 30):
            along = np.array((xs[i] - xs[i - 1], ys[i] - ys[i - 1]))
            along /= np.linalg.norm(along)
            across = np.array((-along[1], along[0]))
            wide = length * 0.23 * np.sin(np.pi * min(1, 0.10 + 0.90 * t[i])) ** 0.7 * (1.05 - 0.55 * t[i])
            for side in (-1, 1):
                end = np.array((xs[i], ys[i])) + (across * side * 0.80 + along * 0.62) * wide + (0, 0.10 * wide)
                upper = 0.13 if (across * side)[1] < 0 else -0.13
                layer.line((xs[i], ys[i]), end, leaf_tone(sun + upper + random.normal(0, 0.06)), 3)
        for i in range(1, 30):
            layer.line((xs[i - 1], ys[i - 1]), (xs[i], ys[i]), leaf_tone(sun + 0.12), 3)
    return layer.put_on(b, soft=0.85)


# Where the round crowns of the guide stood, and where painted tree ferns must stay.
OLD_CROWNS = [
    [(1096, 440), (1090, 395), (1100, 285), (1282, 285), (1290, 372), (1258, 380), (1215, 418), (1250, 420),
     (1262, 480), (1120, 492), (1100, 420)],
    [(1325, 143), (1560, 143), (1592, 262), (1592, 325), (1500, 330), (1470, 336), (1462, 384), (1335, 384),
     (1335, 320), (1420, 310), (1325, 262)],
    [(1595, 205), (1720, 200), (1712, 45), (1925, 45), (1925, 470), (1640, 470), (1652, 366), (1595, 350)],
]


def replace_trees(b, painting):
    """The painter made smooth green balls. They go out, and trees with branches and tufts come in."""
    green = painting[..., 1] - np.maximum(painting[..., 0], 0.80 * painting[..., 2])
    old = np.maximum.reduce([area(points, 2) for points in OLD_CROWNS])
    hole = np.maximum(
        old, smooth(0.012, 0.05, blur(green, 2)) * smooth(1090, 1110, COLUMNS) * smooth(470, 455, ROWS)
    )
    small = cv2.resize((np.clip(b, 0, 1) * 255).astype(np.uint8), None, fx=1 / 4, fy=1 / 4, interpolation=cv2.INTER_AREA)
    small_hole = cv2.resize(
        ((hole > 0.02) * 255).astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    filled = cv2.inpaint(small, cv2.dilate(small_hole, np.ones((3, 3))), 9, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    o = mix(b, blur(filled, 4), blur(old, 2))
    o = paint_sky(o)
    calm = smooth(1096, 1112, COLUMNS) * smooth(486, 470, ROWS) * smooth(255, 300, ROWS)
    o = mix(o, blur(o, 26), calm)

    # Far trees first, paler and with smaller tufts; no two alike.
    o = leafy_tree(o, [(1606, 470, 9), (1602, 380, 7), (1609, 285, 4)],
                   [(1610, 268, 46, 24), (1572, 300, 36, 17), (1646, 312, 40, 17), (1590, 345, 30, 13)],
                   21, haze=0.30, soft=1.5, needle=8)
    o = leafy_tree(o, [(1198, 480, 13), (1192, 400, 11), (1201, 318, 8), (1204, 292, 5)],
                   [(1206, 300, 56, 27), (1152, 338, 45, 20), (1250, 345, 38, 17), (1172, 392, 30, 14)],
                   22, haze=0.18, soft=1.3, needle=9)
    o = leafy_tree(o, [(1690, 470, 4), (1690, 440, 3)],
                   [(1690, 425, 70, 42), (1768, 405, 74, 56), (1850, 412, 70, 52), (1905, 392, 60, 70)],
                   23, haze=0.16, soft=1.4, needle=9, brighter=-0.20)
    o = leafy_tree(o, [(1190, 490, 4), (1190, 470, 3)], [(1168, 462, 46, 30), (1226, 468, 40, 26)],
                   24, haze=0.16, soft=1.4, needle=9, brighter=-0.20)
    o = leafy_tree(o, [(1436, 480, 18), (1444, 340, 15), (1440, 235, 11), (1444, 190, 6)],
                   [(1452, 192, 84, 36), (1376, 214, 52, 25), (1520, 226, 50, 22), (1540, 296, 48, 20),
                    (1386, 318, 38, 16)],
                   25, haze=0.10, soft=1.1, needle=11)
    o = leafy_tree(o, [(1712, 470, 15), (1706, 330, 12), (1717, 225, 8), (1719, 200, 5)],
                   [(1720, 206, 46, 33), (1678, 248, 48, 22), (1762, 258, 45, 21), (1702, 298, 40, 16),
                    (1776, 318, 42, 18), (1656, 330, 34, 14)],
                   26, haze=0.10, soft=1.1, needle=10)
    o = leafy_tree(o, [(1862, 480, 22), (1856, 260, 18), (1866, 120, 12), (1870, 80, 7)],
                   [(1876, 84, 78, 44), (1802, 124, 54, 27), (1930, 150, 50, 32), (1812, 212, 44, 18),
                    (1916, 240, 52, 22)],
                   27, haze=0.05, soft=1.0, needle=12)
    o = leafy_tree(o, [(1380, 490, 4), (1380, 470, 3)],
                   [(1290, 455, 80, 34), (1400, 448, 80, 30), (1500, 452, 80, 34), (1610, 446, 70, 40),
                    (1700, 466, 70, 30), (1775, 462, 70, 34), (1850, 466, 70, 34), (1910, 460, 50, 40)],
                   31, haze=0.10, soft=1.4, needle=10, brighter=-0.24)
    for crown in ((1326, 452, 118, 3, 0.10), (1622, 456, 92, 5, 0.12), (1545, 456, 132, 4, 0.05),
                  (1905, 470, 96, 6, 0.02)):
        o = fern_crown(o, *crown)
    low = smooth(474, 496, ROWS) * smooth(1090, 1110, COLUMNS)
    return mix(o, b, low)


# ---------- small repairs ----------

def trunks_to_the_ground(o):
    """Two trunks in the mist ended in the air: they go down to the bank, with a tuft of low plants."""
    half = 14
    for x, start, end in ((397, 655, 672), (450, 655, 678)):
        bark = o[640:646, x - half:x + half].mean(0)
        share = np.linspace(0, 1, 2 * half)[:, None]
        for y in range(648, end):
            t = (y - 648) / (end - 648)
            behind = o[y, x - half - 1] * (1 - share) + o[y, x + half + 1] * share
            distance = np.abs(np.arange(2 * half) - half + 0.5)
            trunk = np.clip(1.35 - distance / (4.2 + 3.2 * t * t), 0, 1)[:, None]
            o[y, x - half:x + half] = behind * (1 - trunk * 0.92) + bark[half] * trunk * 0.92
        bank = o[end + 1:end + 4, x - 30:x - 18].mean((0, 1))
        for dx, high, wide in ((-9, 5, 11), (8, 4, 12), (0, 3, 17)):
            tuft = np.exp(-(((COLUMNS - x - dx) / wide) ** 2 + ((ROWS - end - 1) / high) ** 2) ** 2)
            o = mix(o, bank * np.float32((0.55, 0.84, 0.84)), 0.62 * tuft)
    return o


def repair_stones(o):
    """A see-through tip above one stone away, and an open edge of another closed."""
    edge = np.interp(
        COLUMNS[0], [1538, 1550, 1562, 1574, 1584, 1594, 1604], [1032.5, 1028.5, 1027.5, 1029.5, 1034, 1041.5, 1052]
    )[None]
    above = smooth(1.0, -1.0, ROWS - edge) * smooth(1536, 1544, COLUMNS) * smooth(1642, 1634, COLUMNS)
    above = above * smooth(-18, -9, ROWS - edge)
    left, right = o[:, 1530:1538].mean(1, keepdims=True), o[:, 1644:1652].mean(1, keepdims=True)
    share = np.maximum(np.clip((COLUMNS - 1534) / 114, 0, 1), smooth(1024, 1030, ROWS))[..., None]
    grain = o - blur(o, 5)
    ground = blur(left * (1 - share) + right * share, 2, 0.8) + np.roll(grain, 90, 1) * 0.8
    o = mix(o, ground, above.astype(np.float32))

    stone = np.zeros((HEIGHT, WIDTH), np.uint8)
    outline = [(1580, 1080), (1583, 1072), (1590, 1067), (1601, 1064), (1616, 1063), (1622, 1080)]
    cv2.fillPoly(stone, [np.int32(outline)], 255, cv2.LINE_AA)
    stone = blur(stone.astype(np.float32) / 255, 0.8) * smooth(1622, 1610, COLUMNS)
    paint = o[1068:1074, 1622:1630].mean((0, 1))
    shade = (1.22 - 0.42 * np.clip((ROWS - 1063) / 16, 0, 1)) * (1 - 0.10 * smooth(1600, 1582, COLUMNS))
    return mix(o, paint * shade[..., None], stone)


def finish():
    painting = cv2.resize(read(f"{OUT}/bank_gold_91.png"), (WIDTH, 1088), interpolation=cv2.INTER_AREA)
    painting = painting.astype(np.float32) / 255
    painting = np.vstack([painting, np.repeat(painting[-1:], HEIGHT - 1088, 0)])
    lit = golden_light(painting)
    o = replace_trees(lit, painting)
    o = trunks_to_the_ground(o)
    o = repair_stones(o)
    cv2.imwrite(f"{OUT}/river.png", np.round(np.clip(o, 0, 1).astype(np.float32) * 255).astype(np.uint8))


if __name__ == "__main__":
    finish()
