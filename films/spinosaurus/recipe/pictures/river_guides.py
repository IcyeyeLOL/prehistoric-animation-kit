"""The guides for the two large river paintings.

    python river_guides.py bank       bank_draft_61.png -> bank_guide.png
    python river_guides.py repair     bank_large_71.png -> bank_repaired.png
    python river_guides.py gold       bank_repaired.png -> gold_guide.png

What a guide must fix here: the horizon has to lie at the eye height of the film's camera, and the plants must be
ones that lived about 95 million years ago in a warm place (tree ferns, conifers, horsetails; no grass, no palms).
All positions belong to exactly these paintings.
"""
import sys

import cv2
import numpy as np

from helpers import OUT, brightness, colour, grid, read, smooth
from plants import plant

WIDTH, HEIGHT = 1920, 1088
ROWS, COLUMNS = grid(HEIGHT, WIDTH)
HAZE = colour("F1E9C6")

DRAFT_SCALE = WIDTH / 1024             # the draft is 1024 wide; positions below are given in the draft
DRAFT_HORIZON = 302 * DRAFT_SCALE      # row of the horizon in the enlarged draft
HORIZON = 652.0                        # row where this film's camera needs it


def blur(picture, size, size_y=None):
    return cv2.GaussianBlur(picture, (0, 0), size, sigmaY=size_y or size)


# ---------- 1. guide for the river bank ----------

def row_of(y):
    """Row of the draft -> row of the guide, with the horizon moved."""
    y = y * DRAFT_SCALE
    if y < DRAFT_HORIZON:
        return y * HORIZON / DRAFT_HORIZON
    return HORIZON + (y - DRAFT_HORIZON) * (HEIGHT - HORIZON) / (HEIGHT - DRAFT_HORIZON)


def remove_palms_and_grass(draft):
    picture = draft.astype(np.float32)
    light = brightness(picture)
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    # Boxes in the draft (left, top, right, bottom) and the brightness below which something counts as a tree.
    boxes = (
        (465, 205, 535, 262, 208), (395, 232, 432, 285, 214), (530, 90, 950, 232, 212), (560, 225, 630, 285, 190),
        (655, 225, 735, 292, 190), (815, 225, 880, 292, 190), (955, 205, 1024, 285, 165),
    )
    for left, top, right, bottom, dark in boxes:
        box = np.s_[int(row_of(top)):int(row_of(bottom)), int(left * DRAFT_SCALE):int(right * DRAFT_SCALE)]
        mask[box] |= (light[box] < dark).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    quarter = (WIDTH // 4, HEIGHT // 4)  # filled at a quarter of the size: smooth, and quick
    small = cv2.resize(draft, quarter, interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, quarter, interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, small_mask, 7, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    cover = blur(mask.astype(np.float32) / 255, 3)[..., None]
    picture = picture * (1 - cover) + blur(filled.astype(np.float32), 5) * cover

    # Grass at the lower right: the ground beside it, mirrored.
    x0, y0 = int(842 * DRAFT_SCALE), int(row_of(385))
    grass = picture[y0:, x0:]
    clean = picture[y0:, x0 - (WIDTH - x0):x0][:, ::-1]
    share = smooth(0, 60, COLUMNS[:grass.shape[0], :grass.shape[1]])[..., None]
    picture[y0:, x0:] = grass * (1 - share) + clean * share
    return picture / 255


def tree_fern(picture, x, foot, top, size, far=0.0, lean=0.0, seed=0):
    """Slim dark trunk, wide flat crown of lacy leaves, two young leaves still rolled up. far = share of haze."""
    random = np.random.default_rng(seed)

    def hazy(code):
        return tuple(np.array(colour(code), float) * (1 - far) + HAZE * far)

    dark, middle, light = hazy("2F5A33"), hazy("5E8F45"), hazy("A9C567")
    picture = picture.copy()
    t = np.linspace(0, 1, 40)
    xs = x + lean * (1 - t) ** 1.5
    ys = top + (foot - top) * (1 - t)
    half = size * (0.085 + 0.05 * (1 - t) ** 2.5)
    outline = np.vstack([np.stack([xs - half, ys], 1), np.stack([xs + half, ys], 1)[::-1]])
    cv2.fillPoly(picture, [np.int32(outline * 16)], hazy("4B3423"), cv2.LINE_AA, 4)
    for i in range(1, 39):  # scars of old leaves
        a = (int(xs[i] - half[i]), int(ys[i]))
        b = (int(xs[i] - half[i] * 0.2), int(ys[i] + 4))
        cv2.line(picture, a, b, hazy("7D5C3A"), 2, cv2.LINE_AA)

    behind = [
        (angle + random.uniform(-4, 4), random.uniform(0.8, 0.95), bend)
        for angle, bend in ((164, 62), (142, 60), (116, 44), (64, -44), (38, -60), (16, -62))
    ]
    before = [
        (angle + random.uniform(-4, 4), random.uniform(0.88, 1.05), bend)
        for angle, bend in ((182, 52), (154, 72), (128, 78), (98, 40), (52, -78), (26, -72), (-2, -52))
    ]
    between = tuple(np.array(dark) * 0.5 + np.array(middle) * 0.5)
    picture = plant(picture, x, top, size, behind, (dark, between, middle), soft=0.8, root_shadow=0)
    picture = plant(picture, x, top, size, before, (dark, middle, light), soft=0.7, root_shadow=0)
    for side in (-1, 1):
        tip = (int(x + side * size * 0.05), int(top - size * 0.20))
        cv2.line(picture, (int(x), int(top)), tip, middle, 3, cv2.LINE_AA)
        roll = int(size * 0.035)
        cv2.ellipse(picture, (tip[0] + int(side * size * 0.03), tip[1]), (roll, roll), 0, 0, 300, light, 2, cv2.LINE_AA)
    return picture


def cut_out_conifer(draft):
    """The one good conifer of the draft, with its cover."""
    top, bottom = int(row_of(38)), int(row_of(232))
    left, right = int(944 * DRAFT_SCALE), int(1023 * DRAFT_SCALE)
    tree = draft[top:bottom, left:right].astype(np.float32)
    rows = np.mgrid[0:tree.shape[0], 0:tree.shape[1]][0].astype(np.float32)
    cover = blur(smooth(172, 138, brightness(tree)), 0.8) * smooth(tree.shape[0], tree.shape[0] * 0.8, rows)
    return np.dstack([tree / 255 * cover[..., None], cover])


def put_conifer(picture, tree, x, foot, top, far, mirrored=False):
    size = (foot - top) / tree.shape[0]
    tree = cv2.resize(tree, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
    if mirrored:
        tree = tree[:, ::-1]
    height, width = tree.shape[:2]
    left, top = int(x - width / 2), int(top)
    width = min(width, WIDTH - left)
    tree = tree[:, :width]
    picture = picture.copy()
    box = np.s_[top:top + height, left:left + width]
    cover = tree[..., 3:]
    picture[box] = picture[box] * (1 - cover) + (tree[..., :3] * (1 - far) + HAZE * far * cover)
    return picture


def horsetail(picture, x, y, height, wide, colours):
    for i in range(11):
        share = i / 11
        row = y - height * (0.12 + 0.84 * share)
        length = wide * (1 - share) ** 0.7 + 2
        for side in (-1, -0.55, 0.55, 1):
            end = (int(x + side * length), int(row - length * 0.55))
            cv2.line(picture, (int(x), int(row)), end, colours[1 if side > 0 else 2], 2, cv2.LINE_AA)
    cv2.line(picture, (int(x), int(y)), (int(x), int(y - height)), tuple(map(float, colour("7C9A4E"))), 4, cv2.LINE_AA)
    return picture


def bank_guide():
    draft = cv2.resize(read(f"{OUT}/bank_draft_61.png"), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    source_rows = np.where(
        ROWS < HORIZON,
        ROWS * DRAFT_HORIZON / HORIZON,
        DRAFT_HORIZON + (ROWS - HORIZON) * (HEIGHT - DRAFT_HORIZON) / (HEIGHT - HORIZON),
    ).astype(np.float32)
    draft = cv2.remap(draft, COLUMNS, source_rows, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    picture = remove_palms_and_grass(draft)

    # Paler forest behind the tail, the further the paler.
    haze = smooth(900, 1000, COLUMNS) * smooth(706, 640, ROWS) * 0.30 * smooth(1960, 1500, COLUMNS)
    haze = haze + smooth(900, 1000, COLUMNS) * smooth(730, 690, ROWS) * 0.12
    picture = picture + (HAZE - picture) * np.clip(haze, 0, 0.42)[..., None]

    # Trees: x, foot, top in the draft; far = share of haze.
    conifer = cut_out_conifer(draft)
    for x, foot, top, far, mirrored in (
        (520, 300, 205, 0.74, 0), (556, 302, 180, 0.68, 1), (640, 306, 128, 0.56, 0), (686, 306, 150, 0.52, 1),
        (770, 310, 78, 0.44, 0), (812, 310, 120, 0.42, 1), (925, 312, 92, 0.34, 1),
    ):
        picture = put_conifer(picture, conifer, x * DRAFT_SCALE, row_of(foot), row_of(top), far, mirrored)
    for x, foot, top, size, far, lean, seed in (
        (598, 312, 252, 104, 0.36, -14, 2), (905, 318, 236, 136, 0.28, 12, 3), (706, 322, 218, 168, 0.20, 16, 4),
        (832, 330, 208, 188, 0.14, -14, 5), (1006, 334, 252, 130, 0.08, 10, 6),
    ):
        picture = tree_fern(picture, x * DRAFT_SCALE, row_of(foot), row_of(top), size, far, lean, seed)

    # Horsetails and a fern on the near bank instead of the grass.
    greens = tuple(tuple(map(float, colour(code))) for code in ("234A2B", "4C8239", "A5C45A"))
    for x, y, height, wide in ((1706, 1040, 150, 30), (1748, 1010, 190, 36), (1790, 1030, 160, 32)):
        picture = horsetail(picture, x, y, height, wide, greens)
    leaves = [(174, 0.85, 34), (150, 1.0, 30), (126, 1.05, 18), (102, 1.1, 4), (78, 1.0, -12), (50, 0.9, -26)]
    picture = plant(picture, 1880, 1066, 200, leaves, greens, soft=0.7, root_shadow=0.4)
    cv2.imwrite(f"{OUT}/bank_guide.png", np.clip(picture * 255, 0, 255).astype(np.uint8))


# ---------- 2. repairs on the large river bank ----------

def repair_bank():
    """Reeds the painter invented out, a line in the water out, ferns over hard edges in the forest."""
    o = read(f"{OUT}/bank_large_71.png").astype(np.float32) / 255
    guide = read(f"{OUT}/bank_guide.png").astype(np.float32) / 255

    # Reeds: there the guide comes back, in the colour of the painting.
    zone = np.zeros((HEIGHT, WIDTH), np.uint8)
    for points in (
        [(338, 895), (380, 862), (412, 836), (470, 880), (440, 968), (372, 962)],
        [(492, 850), (530, 822), (562, 870), (540, 1000), (512, 1000)],
        [(616, 836), (652, 840), (692, 880), (664, 1026), (632, 1010)],
        [(744, 960), (792, 850), (824, 850), (846, 925), (816, 1088), (766, 1088)],
        [(1580, 955), (1625, 990), (1612, 1012), (1575, 972)],
    ):
        cv2.fillPoly(zone, [np.int32(points)], 255)

    def without_detail(picture):
        return cv2.medianBlur(np.uint8(np.clip(picture * 255, 0, 255)), 41).astype(np.float32) / 255

    clean = guide + blur(without_detail(o) - without_detail(guide), 45)
    box = np.s_[940:1020, 1560:1640]
    leaf = (o[box][..., 1] - blur(o, 9)[box][..., 1]) > 0.02
    leaf = cv2.dilate(leaf.astype(np.uint8), np.ones((5, 5), np.uint8))
    clean[box] = cv2.inpaint(np.uint8(o[box] * 255), leaf, 5, cv2.INPAINT_TELEA) / 255.0
    cover = blur(cv2.dilate(zone, np.ones((9, 9), np.uint8)).astype(np.float32) / 255, 4)[..., None]
    o = o * (1 - cover) + clean * cover

    # The line in the water at the right edge: water from beside it, mirrored.
    x0 = 1836
    wide = WIDTH - x0
    mirrored = o[:, x0 - wide:x0][:, ::-1]
    share = smooth(0, 26, COLUMNS[:, x0:] - x0) * smooth(728, 752, ROWS[:, x0:]) * smooth(880, 850, ROWS[:, x0:])
    o[:, x0:] = o[:, x0:] * (1 - share[..., None]) + mirrored * share[..., None]

    # Hard box edges in the forest become soft sideways.
    edges = np.zeros((HEIGHT, WIDTH), np.float32)
    for left, right, top, bottom in ((1586, 1650, 480, 652), (1742, 1862, 585, 645), (1640, 1676, 540, 655)):
        box = smooth(left - 14, left + 6, COLUMNS) * smooth(right + 14, right - 6, COLUMNS)
        box = box * smooth(top - 20, top + 20, ROWS) * smooth(bottom + 12, bottom - 14, ROWS)
        edges = np.maximum(edges, box)
    o = o + (blur(o, 16, 7) - o) * edges[..., None]

    # Low ferns along the far bank, paler towards the left.
    random = np.random.default_rng(4)
    greens = (colour("2C4F2C"), colour("52803C"), colour("9DBB58"))
    leaves = [(172, 0.85, 40), (148, 1.0, 38), (122, 1.05, 24), (96, 1.05, 4), (70, 1.0, -18), (42, 1.0, -36),
              (12, 0.85, -40)]
    for x, y, size in (
        (962, 676, 20), (1012, 678, 26), (1068, 684, 24), (1168, 690, 30), (1258, 690, 26), (1300, 694, 32),
        (1384, 696, 34), (1432, 700, 30), (1484, 700, 40), (1612, 690, 62), (1668, 702, 36), (1752, 668, 64),
        (1820, 640, 70), (1716, 706, 38), (1842, 706, 44), (1906, 700, 52),
    ):
        far = float(np.interp(x, (950, 1900), (0.42, 0.12)))
        paints = [paint * (1 - far) + HAZE * far for paint in greens]
        fronds = [
            (angle + random.uniform(-6, 6), share * random.uniform(0.85, 1.1), bend) for angle, share, bend in leaves
        ]
        o = plant(o, x, y, size, fronds, paints, soft=0.7, root_shadow=0.25)
    cv2.imwrite(f"{OUT}/bank_repaired.png", np.clip(o * 255 + 0.5, 0, 255).astype(np.uint8))


# ---------- 3. guide for the golden evening ----------

def fill_with_sky(o, polygons):
    """Take things out that stand against the sky."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    for points in polygons:
        cv2.fillPoly(mask, [np.int32(points)], 255)
    small = cv2.resize((o * 255).astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, cv2.dilate(small_mask, np.ones((5, 5))), 9, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    cover = blur((mask > 0).astype(np.float32), 3)[..., None]
    return o * (1 - cover) + blur(filled, 5) * cover


def round_crown(o, x, y, wide, tiers, trunk_to, haze=0.0, seed=0):
    """Crown of a warm-climate conifer: one broad dome, smaller clouds of leaves on side branches below it."""
    random = np.random.default_rng(seed)
    mist = colour("F0C883")

    def hazy(code):
        return tuple(float(v) for v in colour(code) * (1 - haze) + mist * haze)

    o = o.copy()
    trunk_end = (int(x + 0.02 * wide), int(trunk_to))
    cv2.line(o, (int(x), int(y)), trunk_end, hazy("7A5230"), max(5, int(wide * 0.075)), cv2.LINE_AA)
    lit = (int(x - wide * 0.02), int(y)), (int(x), int(trunk_to))
    cv2.line(o, *lit, hazy("B98448"), max(2, int(wide * 0.025)), cv2.LINE_AA)
    clouds = [(0.0, 0.0, 1.0)] + [
        ((-1) ** (i + seed) * random.uniform(0.20, 0.34), 0.34 + 0.27 * i + random.uniform(-0.03, 0.03),
         random.uniform(0.46, 0.62))
        for i in range(tiers)
    ]
    for across, down, size in clouds[::-1]:
        cx, cy, half = x + across * wide, y + down * wide, wide * size * 0.5
        branch = (int(x), int(cy + 0.20 * wide)), (int(cx), int(cy + 0.04 * wide))
        cv2.line(o, *branch, hazy("7A5230"), max(3, int(wide * 0.03)), cv2.LINE_AA)
        puffs = [
            (u, random.uniform(-0.06, 0.06), random.uniform(0.85, 1.15)) for u in np.linspace(-0.82, 0.82, 8)
        ] + [
            (u, -0.30 + random.uniform(-0.06, 0.06), random.uniform(0.9, 1.2)) for u in np.linspace(-0.50, 0.50, 5)
        ]
        # Dark first, then the middle tone, then light, each a little further to the sun (upper left).
        for code, dx, dy, share in (("3F5226", 0.05, 0.07, 1.0), ("6B7E32", -0.03, -0.03, 0.94),
                                    ("BDB04C", -0.13, -0.17, 0.62)):
            for u, v, q in puffs:
                radius = half * 0.30 * q * (1 - 0.35 * abs(u))
                middle = (int(cx + (u * 0.92 + dx) * half), int(cy + (v + dy) * half * 0.8))
                axes = (int(radius * 1.15 * share) + 1, int(radius * 0.85 * share) + 1)
                cv2.ellipse(o, middle, axes, 0, 0, 360, hazy(code), -1, cv2.LINE_AA)
    return o


def gold_guide():
    random = np.random.default_rng(5)
    o = read(f"{OUT}/bank_repaired.png")
    o = cv2.resize(o, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    # Pointed fir-like trees look like a cold country: out.
    o = fill_with_sky(o, [
        [(1200, 270), (1250, 420), (1140, 470), (1150, 380)],
        [(1440, 165), (1530, 260), (1500, 400), (1370, 400), (1400, 280)],
        [(1510, 260), (1540, 330), (1490, 330)],
        [(1722, 195), (1800, 430), (1650, 420), (1660, 330)],
        [(1843, 70), (1920, 200), (1920, 470), (1750, 440), (1760, 300)],
        [(1035, 380), (1080, 520), (1000, 560), (1000, 420)],
        [(970, 440), (1010, 560), (930, 580)],
        [(360, 440), (500, 440), (500, 560), (360, 560)],
    ])

    # Sky, mist and their mirror in the water to honey gold, brightest low at the left. Clouds keep their relief.
    light = brightness(o)
    strength = (o.max(2) - o.min(2)) / np.maximum(o.max(2), 0.02)
    sky = smooth(0.52, 0.72, light) * smooth(690, 640, ROWS) * smooth(0.55, 0.38, strength * (COLUMNS > 700))
    relief = light - blur(light, 60)
    near_sun = np.exp(-((COLUMNS - 180) / 620) ** 2 - ((ROWS - 330) / 330) ** 2)[..., None]
    gold = colour("EFB45E") * (1 - near_sun) + colour("FFE39A") * near_sun
    gold = gold * (1 + 1.5 * relief[..., None])
    gold = gold + np.clip(relief, 0, 1)[..., None] * np.float32((0.10, 0.22, 0.30))
    water = smooth(640, 700, ROWS) * smooth(900, 760, ROWS) * smooth(0.62, 0.85, light) * 0.75
    golden = np.maximum(sky, water)
    o = o * (1 - 0.88 * golden[..., None]) + np.clip(gold, 0, 1) * 0.88 * golden[..., None]

    # Everything green a little warmer.
    green = (1 - golden) * smooth(740, 640, ROWS)
    o = o * (1 + green[..., None] * (np.float32((0.80, 1.0, 1.12)) - 1))

    # Soft dark forest behind the tree ferns. Ferns and trunks themselves stay.
    forest = np.zeros((HEIGHT, WIDTH), np.float32)
    cv2.fillPoly(forest, [np.int32([
        (1010, 600), (1090, 520), (1200, 470), (1330, 440), (1480, 430), (1640, 420), (1800, 400), (1920, 380),
        (1920, 660), (1010, 660),
    ])], 1.0)
    uneven = blur(random.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32), 14)
    uneven /= uneven.std()
    forest_paint = colour("4A5A2C") * (1 + 0.16 * uneven + 0.30 * smooth(620, 430, ROWS))[..., None]
    at_right = COLUMNS > 1640
    fern = smooth(0.03, 0.10, o[..., 1] - np.maximum(o[..., 0], 0.82 * o[..., 2]))
    fern = fern * smooth(0.40 - 0.09 * at_right, 0.52 - 0.12 * at_right, o[..., 1])
    fern = fern * np.maximum(smooth(300, 318, ROWS), smooth(1660, 1640, COLUMNS))
    fern = fern * (1 - smooth(1700, 1720, COLUMNS) * smooth(425, 405, ROWS))
    trunks = np.zeros((HEIGHT, WIDTH), np.float32)
    for foot, top, thick in (
        ((1108, 690), (1114, 545), 34), ((1336, 700), (1328, 475), 46), ((1546, 710), (1552, 480), 58),
        ((1692, 690), (1692, 510), 24), ((1882, 660), (1880, 545), 32),
    ):
        cv2.line(trunks, foot, top, 1.0, thick)
    in_front = np.maximum(fern, trunks)
    keep = np.maximum(blur(in_front, 1.2), smooth(632, 660, ROWS))
    cover = (blur(forest, 9) * (1 - keep))[..., None]

    # Rounded crowns behind the ferns: x, y, width, tiers, end of the trunk, haze, seed.
    behind = o.copy()
    for tree in (
        (985, 530, 100, 1, 660, 0.55, 1), (1056, 485, 120, 1, 660, 0.45, 2), (1196, 335, 165, 1, 640, 0.26, 3),
        (1610, 330, 150, 1, 640, 0.30, 7), (1448, 215, 215, 2, 640, 0.18, 4), (1716, 250, 175, 1, 640, 0.20, 5),
        (1858, 130, 250, 2, 640, 0.08, 6),
    ):
        behind = round_crown(behind, *tree)
    behind = behind * (1 - cover) + forest_paint * cover
    keep = np.maximum(blur(in_front, 0.8), smooth(632, 660, ROWS)) * smooth(980, 1100, COLUMNS)
    zone = (smooth(900, 960, COLUMNS) * (1 - keep) * smooth(660, 632, ROWS))[..., None]
    o = o * (1 - zone) + behind * zone
    for tree in ((392, 515, 80, 1, 640, 0.80, 8), (446, 540, 64, 1, 640, 0.84, 9)):
        o = round_crown(o, *tree)
    cv2.imwrite(f"{OUT}/gold_guide.png", np.clip(o * 255 + 0.5, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    steps = {"bank": bank_guide, "repair": repair_bank, "gold": gold_guide}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit("river_guides.py " + "|".join(steps))
    steps[sys.argv[1]]()
