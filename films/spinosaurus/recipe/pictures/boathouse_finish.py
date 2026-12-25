"""The large boathouse painting -> the picture in the film.

    python boathouse_finish.py light      boathouse_large_21.png -> boathouse_light.png     light, colour, softness
    python boathouse_finish.py repair     boathouse_light.png    -> boathouse_place.png     seven local repairs
    python boathouse_finish.py shadow     boathouse_place.png    -> boathouse.png           the animal's shadow

boathouse.png is what the film reads. All positions belong to exactly this painting.
"""
import os
import sys

import cv2
import numpy as np

from helpers import MASKS, OUT, blur, brightness, colour, grid, mix, read, read_unit, save_unit, smooth
from rope import draw_coil

WIDTH, HEIGHT = 1920, 1080
ROWS, COLUMNS = grid(HEIGHT, WIDTH)


def tone(code, light):
    """A colour, made as bright as the given brightness."""
    paint = colour(code)
    return paint / brightness(paint[None])[0] * light[..., None]


def area(points):
    mask = np.zeros((HEIGHT, WIDTH), np.float32)
    cv2.fillPoly(mask, [np.int32(points)], 1.0)
    return mask


# ---------- 1. light, colour and softness ----------

def remove_net_from_sill(picture, x0=748, x1=966):
    """A net on the sill lay right behind the animal's front foot. The sill is continued from its two ends."""
    source = picture.astype(np.float32)
    result = source.copy()
    left_edges = (799.0, 808.0, 820.0, 833.5, 852.0)    # rows of the sill's edges at x0
    right_edges = (780.0, 788.0, 796.5, 815.5, 838.0)   # and at x1
    all_rows = np.arange(HEIGHT)

    def column_of(piece, rows):
        return np.stack([np.interp(rows, all_rows, piece.mean(1)[:, c]) for c in range(3)], 1)

    left, right = source[:, x0 - 10:x0 - 1], source[:, x1 + 1:x1 + 5]
    above = np.zeros((HEIGHT, WIDTH), np.uint8)
    for x in range(x0, x1 + 1):
        share = (x - x0) / (x1 - x0)
        edges = [a + (b - a) * (x - x0) / (x1 - x0) for a, b in zip(left_edges, right_edges)]
        rows = np.arange(int(np.ceil(edges[1])), int(edges[4]) + 1)
        share = share * share * (3 - 2 * share)
        result[rows, x] = (
            column_of(left, np.interp(rows, edges, left_edges)) * (1 - share)
            + column_of(right, np.interp(rows, edges, right_edges)) * share
        )
        above[int(edges[0]):int(np.ceil(edges[1])), x] = 255
    grain = np.random.default_rng(3).normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32)
    grain = blur(grain, 16, 0.7)
    grain = cv2.warpAffine(grain, np.float32([[1, 0, 0], [-0.085, 1, 0]]), (WIDTH, HEIGHT))
    sill = area([(x0, 809), (x1, 788), (x1, 838), (x0, 852)])
    result = result * (1 + (grain / grain.std() * 0.012 * sill)[..., None])
    result = np.clip(result, 0, 255).astype(np.uint8)
    return cv2.inpaint(result, above * (picture[..., 0] > 0), 4, cv2.INPAINT_TELEA)


def set_light():
    """Glare to honey gold, a little light thrown back into the dark wood, far things a little softer."""
    painting = cv2.resize(read(f"{OUT}/boathouse_large_21.png"), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    o = remove_net_from_sill(painting).astype(np.float32) / 255
    depth = np.load(f"{OUT}/boathouse_depth.npy").astype(np.float32)

    # Where the open gate and the green cloth are.
    gate = area([(22, 248), (384, 300), (706, 340), (706, 826), (500, 860), (110, 892), (22, 838)])
    strength = (o.max(2) - o.min(2)) / o.max(2)
    wood = smooth(0.52, 0.62, strength) * smooth(0.80, 0.70, brightness(o)) * smooth(470, 455, ROWS)
    gate = blur(gate * (1 - wood), 1.5)
    hem = [(x, 462) for x in np.linspace(42, 382, 30)[::-1]]
    cloth = area([(43, -5), (382, -5)] + hem)
    cloth = blur(cloth * (brightness(o) < 0.52), 1.2)
    gate = gate * (1 - cloth)

    # Lanterns a little dimmer, with their light on the wall.
    for x, y, wide, high in ((1151, 337, 34, 40), (1688, 735, 40, 52)):
        glow = np.exp(-(((COLUMNS - x) / wide) ** 2 + ((ROWS - y) / high) ** 2) ** 2)
        glow = glow * smooth(0.45, 0.75, brightness(o))
        o = mix(o, tone("F2B45A", np.minimum(brightness(o), 0.66) * 0.96), 0.85 * glow)
    cone = np.exp(-((COLUMNS - 1152) / (80 + 0.5 * np.clip(ROWS - 330, 0, 400))) ** 2)
    cone = cone * smooth(330, 400, ROWS) * smooth(620, 500, ROWS) * smooth(1014, 1036, COLUMNS)
    o = o * (1 - 0.13 * cone)[..., None]

    # Dark wood and wall get warm light thrown back from the floor.
    light = brightness(o)
    strength = (o.max(2) - o.min(2)) / np.maximum(o.max(2), 0.02)
    inside = (1 - gate) * (1 - cloth)
    lifted = np.interp(light * 255, [0, 20, 42, 67, 100, 150, 255], [27, 34, 52, 80, 111, 155, 255])
    lift = 1 + (lifted.astype(np.float32) / 255 / np.maximum(light, 0.03) - 1) * inside
    o = o * np.minimum(lift, 2.6)[..., None]
    light = brightness(o)
    wall = smooth(1018, 1026, COLUMNS) * smooth(1524, 1516, COLUMNS) * smooth(236, 250, ROWS) * smooth(748, 738, ROWS)
    grey = np.maximum(smooth(0.42, 0.24, strength), smooth(0.66, 0.50, strength) * wall)
    grey = grey * smooth(0.62, 0.46, light) * inside
    o = mix(o, tone("8D8A60", light), 0.62 * grey)
    o = mix(o, tone("A98454", light), 0.34 * grey * smooth(1500, 1620, COLUMNS))
    ceiling = smooth(300, 90, ROWS - 0.10 * (COLUMNS - 960)) * smooth(960, 1100, COLUMNS)
    o = mix(o, tone("B4763A", light), 0.42 * ceiling * inside * smooth(0.55, 0.40, light))
    o = mix(o, tone("6A4422", np.maximum(light, 0.155)), smooth(0.17, 0.10, light) * (1 - cloth) * 0.9)

    # Cloth: the painted green, folds a little lighter.
    light = brightness(o)
    fold = light / np.maximum(blur(light, 30), 0.02)
    o = mix(o, o * (1.10 + 1.5 * np.clip(fold - 1, -0.05, 0.14))[..., None], cloth)
    o = mix(o, tone("53803A", brightness(o)), 0.45 * cloth)

    # Glare to honey gold: brightest about 215 of 255. Glare goes towards gold, not grey, or evening light is lost.
    light = brightness(o)
    sky = smooth(652, 634, ROWS)
    near_sun = np.exp(-((COLUMNS - 400) / 400) ** 2 - ((ROWS - 520) / 230) ** 2)[..., None]
    honey = colour("F2C678") * (1 - near_sun) + colour("FFE49E") * 0.95 * near_sun
    held = np.interp(light, [0, 0.55, 0.75, 0.85, 0.93, 1], [0, 0.54, 0.71, 0.79, 0.825, 0.84]).astype(np.float32)
    o = mix(o, o * (held / np.maximum(light, 0.02))[..., None], gate)
    o = mix(o, honey, smooth(0.865, 0.925, light) * gate * sky * 0.96)
    golden = (0.26 * sky + 0.40 * (1 - sky) * smooth(0.70, 0.86, light)) * gate * smooth(0.60, 0.75, light)
    o = mix(o, tone("FFCF7C", brightness(o)), golden)
    light = brightness(o)
    o = o * (np.minimum(light, np.interp(light, [0, 0.78, 1], [0, 0.78, 0.84])) / np.maximum(light, 0.02))[..., None]
    far_bank = gate * np.exp(-((ROWS - 585) / 75) ** 2) * smooth(0.80, 0.66, brightness(o))
    o = mix(o, colour("F0CB80"), 0.05 * far_bank)

    # A little more colour everywhere.
    light = brightness(o)[..., None]
    more = 1.20 - 0.10 * cloth + 0.10 * gate * smooth(652, 634, ROWS) * smooth(0.84, 0.78, light[..., 0])
    o = np.clip(light + (o - light) * more[..., None], 0, 1)

    # Softness in pixels: floor sharp, wall and beams up to 1.4, far bank 2.6 at most.
    floor = ((depth < 22) & (ROWS > 700) & (gate < 0.5)).astype(np.float32)
    far = np.clip((depth - 14.5) / 8, 0, 1)
    soft = np.where(floor > 0, 0.9 * np.clip((depth - 16.5) / 5, 0, 1), 0.42 + 0.5 * far)
    soft = np.where(gate > 0.5, 0.8 + 1.3 * smooth(690, 640, ROWS), soft)
    soft = blur(soft.astype(np.float32), 3)
    lantern = (COLUMNS > 1640) & (COLUMNS < 1735) & (ROWS > 660) & (ROWS < 800)
    soft = np.where(lantern, np.minimum(soft, 0.9), soft)
    levels = [0, 0.7, 1.4, 2.6]
    versions = [o] + [cv2.GaussianBlur(o, (0, 0), size) for size in levels[1:]]
    result = np.zeros_like(o)
    for i in range(len(levels)):
        share = np.interp(soft, levels, np.eye(len(levels))[i]).astype(np.float32)
        result += versions[i] * share[..., None]
    save_unit(f"{OUT}/boathouse_light.png", result)


# ---------- 2. repairs ----------

def shape(points, corner=(0, 0), zoom=1.0, soft=0.6):
    """Soft polygon. Its points were read from an enlarged part of the picture: corner and zoom of that part."""
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    placed = np.int32([[((corner[0] + x / zoom) * 16, (corner[1] + y / zoom) * 16) for x, y in points]])
    cv2.fillPoly(mask, placed, 255, cv2.LINE_AA, 4)
    return blur(mask / 255.0, soft) if soft else np.float32(mask / 255.0)


def bench_view(points, soft=0.7):
    return shape(points, (1545, 660), 8, soft)


def back_view(points):
    return shape(points, (1010, 140), 3, 0.5)


def to_lab(picture):
    return cv2.cvtColor(np.float32(picture), cv2.COLOR_BGR2LAB)


def from_lab(lab):
    return np.clip(cv2.cvtColor(np.float32(lab), cv2.COLOR_LAB2BGR), 0, 1)


def flat(paint):
    """One colour over the whole picture."""
    return np.broadcast_to(paint, (HEIGHT, WIDTH, 3))


# The row where the wall meets the floor, for every column.
FLOOR_LINE = np.interp(
    COLUMNS[0],
    [742, 962, 1016, 1387, 1550, 1553, 1650, 1717, 1816, 1901, 1920],
    [745, 742, 742.5, 733.3, 731.7, 734, 747.5, 758.7, 771, 780, 781],
).astype(np.float32)

GREEN_BOX = [(435, 215), (780, 215), (800, 235), (800, 335), (590, 352), (435, 345)]
OLD_LANTERN = [
    (985, 185), (1060, 145), (1140, 132), (1215, 145), (1248, 180), (1222, 215), (1232, 240), (1290, 290), (1300, 305),
    (1345, 305), (1348, 340), (1318, 350), (1345, 500), (1382, 640), (1378, 730), (1340, 830), (1342, 880), (1368, 905),
    (1366, 950), (1300, 968), (1120, 972), (960, 960), (890, 930), (888, 900), (920, 870), (945, 810), (965, 790),
    (905, 720), (888, 640), (915, 560), (935, 440), (935, 350), (900, 335), (900, 295), (935, 280), (975, 300),
    (985, 265), (1050, 225), (1045, 205),
]
# Things in front of the back wall that must keep their colour: two boats, two small boxes, the hanging lantern.
IN_FRONT_OF_WALL = [
    [(293, 1330), (330, 1320), (410, 1320), (500, 1336), (600, 1348), (700, 1351), (800, 1347), (900, 1334),
     (991, 1311), (990, 1345), (984, 1390), (966, 1430), (915, 1468), (335, 1468)],
    [(302, 1578), (410, 1580), (500, 1595), (600, 1603), (700, 1605), (800, 1600), (900, 1585), (988, 1567),
     (988, 1640), (960, 1702), (335, 1735), (312, 1640)],
    [(1269, 1582), (1285, 1577), (1362, 1577), (1377, 1582), (1377, 1636), (1269, 1636)],
    [(1386, 1600), (1396, 1592), (1444, 1592), (1454, 1602), (1454, 1622), (1444, 1632), (1396, 1632), (1386, 1622)],
    [(416, 40), (431, 40), (431, 165), (434, 170), (434, 422), (450, 426), (450, 484), (506, 495), (506, 520),
     (488, 527), (488, 620), (504, 626), (504, 645), (440, 665), (345, 656), (344, 632), (366, 624), (366, 530),
     (341, 528), (341, 504), (404, 482), (404, 426), (414, 422), (414, 170), (416, 165)],
]


def rebuild_wall(o, original, box, lantern):
    """The lantern on the floor was as big as a person. Behind it the wall is continued from its own boards."""
    boards = o[606:645].mean(0)
    grain = o[560:645] - blur(o[560:645], 6)
    grain = np.vstack([grain[::-1], grain] * 3)[:HEIGHT - 645]
    rebuilt = o.copy()
    rebuilt[645:] = boards[None] * (1 - 0.05 * smooth(650, 780, ROWS[645:]))[..., None] + 0.8 * grain
    rebuilt[645:, 1546:1557] = boards[1546:1557]

    is_wall = blur(smooth(12, 8, blur(to_lab(o)[..., 1], 0.9)), 0.6) * (1 - box)
    tabletop = smooth(1649, 1651, COLUMNS) * smooth(1724, 1720, COLUMNS) * smooth(664, 668, ROWS)
    gone = np.maximum(blur(cv2.dilate(lantern, np.ones((7, 7))), 1), tabletop)
    above_floor = np.clip(FLOOR_LINE - ROWS - 0.5, 0, 1)
    left_end = np.where(ROWS < 700, smooth(1554.5, 1556, COLUMNS), smooth(1552.6, 1553.6, COLUMNS))
    zone = left_end * smooth(1885, 1860, COLUMNS) * smooth(640, 656, ROWS) * above_floor
    corner = smooth(1546, 1548, COLUMNS) * smooth(1557, 1555, COLUMNS) * smooth(640, 656, ROWS)
    corner = corner * smooth(696, 693, ROWS) * above_floor
    o = mix(o, rebuilt, np.maximum(corner, zone * np.maximum(is_wall, gone)))

    # The floor under the old lantern, continued along the boards from both sides.
    x0, x1 = 1646, 1727
    filled = o.copy()
    rows = np.arange(HEIGHT, dtype=np.float32)
    for x in range(x0, x1 + 1):
        share = (x - x0) / (x1 - x0)
        from_left = np.maximum(rows + 0.095 * (x - x0), FLOOR_LINE[x0] + 3)
        from_right = np.maximum(rows - 0.095 * (x1 - x), FLOOR_LINE[x1] + 3)
        left = [np.interp(from_left, rows, original[:, x0 - 3:x0 + 1, c].mean(1)) for c in range(3)]
        right = [np.interp(from_right, rows, original[:, x1:x1 + 4, c].mean(1)) for c in range(3)]
        filled[:, x] = np.stack(left, 1) * (1 - share) + np.stack(right, 1) * share
    under = smooth(1648, 1651, COLUMNS) * smooth(1727, 1722, COLUMNS)
    o = mix(o, filled, under * np.clip(ROWS - FLOOR_LINE + 0.5, 0, 1) * smooth(792, 786, ROWS))
    joint = 0.34 * np.clip(1.5 - np.abs(ROWS - FLOOR_LINE), 0, 1) * under
    return o * (1 - joint)[..., None]


def warm_walls(o, box):
    """Grey-green walls to honey, as if floor and river threw the evening light back. Boards keep their joints."""
    lab = to_lab(o)
    keep = [box, blur(cv2.dilate(box, np.ones((9, 9))), 0.7) * smooth(692, 696, ROWS)]
    keep = np.maximum.reduce(keep + [back_view(points) for points in IN_FRONT_OF_WALL])
    to_floor = np.clip(FLOOR_LINE - ROWS + np.where(COLUMNS > 1545, -0.3, 1.3), 0, 1)
    right = shape([(1016, 81), (1197, 115.5), (1296, 133), (1540, 222), (1573, 220), (1841, 140.5), (1921, 150),
                   (1921, 800), (1016, 800)], soft=0.5) * to_floor
    middle = shape([(382, -5), (962, -5), (962, 760), (742, 760), (742, 312), (382, 258)], soft=0.5)
    middle = middle * np.where(COLUMNS > 742, to_floor, 1)
    strength = np.maximum(right, middle * (0.20 + 0.30 * np.clip((COLUMNS - 700) / 260, 0, 1)))
    is_wall = blur(smooth(13, 8.5, blur(lab[..., 1], 0.9)), 0.6) * smooth(70, 62, lab[..., 0]) * (1 - keep)
    where = np.maximum(right, middle) * is_wall

    def soft_part(values, size):
        """Blur that only looks at wall, so that posts and boats do not bleed in."""
        return blur(values * where, size) / np.maximum(blur(where, size), 0.02)

    light, soft_light = lab[..., 0], soft_part(lab[..., 0], 5)
    away = np.clip((600 - ROWS) / 450, 0, 1) * 0.65 + np.clip((COLUMNS - 1100) / 800, 0, 1) * 0.35
    new_light = np.interp(
        soft_light, [0, 12, 22, 28, 33, 40, 52, 60, 100], [0, 16, 32, 42, 48, 52.5, 57, 61, 100]
    ).astype(np.float32)
    new_light = new_light * (1.06 - 0.24 * smooth(0.05, 0.92, away))
    share = np.clip(new_light / 48, 0.5, 1.25)
    warm = np.dstack([
        new_light + 0.85 * (light - soft_light),
        (11.8 - 3 * away) * share + 0.3 * (lab[..., 1] - soft_part(lab[..., 1], 12)),
        (36.5 - 5 * away) * share + 0.3 * (lab[..., 2] - soft_part(lab[..., 2], 12)),
    ])
    return mix(o, from_lab(warm), strength * is_wall)


def finish_bench(o, original, lantern):
    """Draw the end of the bench that the old lantern hid, then put the lantern back at 0.45 m."""
    under = shape([(1690, 706), (1742, 712), (1742, 762), (1712, 760), (1690, 752)], soft=0)
    o = o * (1 - 0.17 * blur(under * (ROWS < FLOOR_LINE), 10) * (ROWS < FLOOR_LINE))[..., None]
    under = shape([(1652, 772), (1700, 765), (1728, 768), (1700, 778)], soft=0)
    o = o * (1 - 0.30 * blur(under * (ROWS > FLOOR_LINE), 3))[..., None]

    leg = original[700:772, 1555:1571].copy()
    leg_mask = bench_view([(90, 380), (184, 385), (183, 832), (95, 832)], 0.5)[700:772, 1555:1571]

    def paste(picture, patch, mask, x, y):
        """A small patch at a place between pixels."""
        move = np.float32([[1, 0, x], [0, 1, y]])
        moved = cv2.warpAffine(patch * mask[..., None], move, (WIDTH, HEIGHT))
        cover = cv2.warpAffine(mask, move, (WIDTH, HEIGHT))
        return picture * (1 - cover[..., None]) + moved

    back_leg = leg * np.float32((0.80, 0.82, 0.84))
    o = paste(o, back_leg, leg_mask, 1555 + 131.4, 700 - 6)
    o = paste(o, back_leg, leg_mask, 1555 + 131.4, 700 + 2)
    o = mix(o, flat(colour("7A4218")), bench_view([(912, 395), (1225, 292), (1225, 345), (912, 462)]))
    top = np.median(original[697:706, 1646:1654].reshape(-1, 3), 0)
    top_mask = bench_view([(800, 268), (1225, 288), (912, 396), (800, 384)])
    o = mix(o, flat(top), top_mask * smooth(1644.5, 1647.5, COLUMNS))
    o = paste(o, leg, leg_mask, 1555 + 94.7, 700 + 10.4)
    front = np.median(original[708:714, 1634:1644].reshape(-1, 3), 0)
    front_mask = bench_view([(846, 389), (916, 396), (916, 461), (846, 454)])
    o = mix(o, flat(front), front_mask * smooth(1647.5, 1649.5, COLUMNS))
    edges = (((912, 395), (1225, 290)), ((912, 462), (1225, 345)), ((1225, 288), (1225, 346)), ((900, 268), (1225, 287)))
    for ends in edges:
        line = np.zeros((HEIGHT, WIDTH), np.uint8)
        a, b = [tuple(int(round((c + t / 8) * 16)) for c, t in zip((1545, 660), end)) for end in ends]
        cv2.line(line, a, b, 255, 1, cv2.LINE_AA, 4)
        o = mix(o, flat(colour("4A2810")), blur(line / 255.0, 0.5) * 0.6)

    size, x, foot = 0.391, 1686.3, 781.3
    shadow = np.exp(-(((COLUMNS - x - 9) / 19) ** 2 + ((ROWS - foot + 1) / 3.6) ** 2) ** 1.2)
    o = o * (1 - 0.50 * shadow)[..., None]
    mask = lantern[670:790, 1650:1725]
    patch = original[670:790, 1650:1725] * mask[..., None]
    shrink = np.float32([[size, 0, x - size * (x - 1650)], [0, size, foot - size * (foot - 670)]])
    patch, mask = [
        cv2.warpAffine(part, shrink, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC) for part in (blur(patch, 0.9), blur(mask, 0.9))
    ]
    mask = np.clip(mask, 0, 1)
    return np.clip(o * (1 - mask[..., None]) + patch, 0, 1)


def straighten_edge_board(o, original, random):
    """The board along the water in one straight piece, and a row of painted dashes above it gone."""
    x0, x1 = 724, 774
    left_edges, right_edges = (813.0, 824.7, 836.4, 870.0), (805.9, 818.5, 831.8, 865.5)
    rows = np.arange(HEIGHT, dtype=np.float32)
    left, right = original[:, x0 - 3:x0 + 1].mean(1), original[:, x1:x1 + 4].mean(1)
    result = o.copy()
    for x in range(x0, x1 + 1):
        share = (x - x0) / (x1 - x0)
        edges = [a + (b - a) * share for a, b in zip(left_edges, right_edges)]
        row_left, row_right = np.interp(rows, edges, left_edges), np.interp(rows, edges, right_edges)
        soft = share * share * (3 - 2 * share)
        board = np.stack(
            [np.interp(row_left, rows, left[:, c]) * (1 - soft) + np.interp(row_right, rows, right[:, c]) * soft
             for c in range(3)], 1
        )
        cover = (np.clip(rows - edges[0] + 0.5, 0, 1) * smooth(868, 856, rows))[:, None]
        result[:, x] = o[:, x] * (1 - cover) + board * cover
    grain = blur(random.normal(0, 1, (HEIGHT, WIDTH)), 14, 0.7)
    grain = cv2.warpAffine(grain, np.float32([[1, 0, 0], [-0.1, 1, 0]]), (WIDTH, HEIGHT))
    grain /= grain.std()
    zone = (COLUMNS > x0) & (COLUMNS < x1) & (ROWS > 805) & (ROWS < 868)
    o = np.where(zone[..., None], result * (1 + 0.010 * grain[..., None]), result)

    edge = np.float32(np.interp(COLUMNS[0], [743, 748.3, 965, 972], [809, 808.3, 788.3, 787.6]))
    above = cv2.remap(o, COLUMNS, edge - 30 + (ROWS - edge + 30) * (20.5 / 30.5), cv2.INTER_CUBIC)
    below = cv2.remap(o, COLUMNS, np.maximum(ROWS, edge + 2.5), cv2.INTER_LINEAR)
    stretched = np.where((ROWS < edge)[..., None], above, below)
    share = np.clip(edge - ROWS + 0.5, 0, 1)[..., None]
    stretched = above * share + below * (1 - share)
    zone = np.float32((COLUMNS >= 744) & (ROWS > edge - 30) & (ROWS < edge + 3))
    return mix(o, stretched, zone * smooth(963, 960, COLUMNS))


def smooth_water(o, random):
    """A scrap floating on the water out: the patch is filled so that it runs smoothly into its border."""
    y0, y1, x0, x1 = 774, 814, 644, 699
    patch = o[y0 - 1:y1 + 1, x0 - 1:x1 + 1].copy()
    for _ in range(6000):
        patch[1:-1, -1] = patch[1:-1, -2]
        patch[1:-1, 1:-1] = 0.25 * (patch[:-2, 1:-1] + patch[2:, 1:-1] + patch[1:-1, :-2] + patch[1:-1, 2:])
    o[y0:y1, x0:x1] = patch[1:-1, 1:-1] + random.normal(0, 0.003, (y1 - y0, x1 - x0, 1))
    share = ((ROWS[776:797] - 776) / 20)[..., None]
    between = o[776:777] * (1 - share) + o[796:797] * share
    zone = (smooth(697, 699, COLUMNS) * smooth(708, 703, COLUMNS))[776:797]
    o[776:797] = mix(o[776:797], between, zone)
    return o


def straighten_cloth_corner(o):
    moved = cv2.remap(o, COLUMNS + 3.0 * smooth(66, 50, COLUMNS), ROWS, cv2.INTER_LINEAR)
    zone = smooth(441.2, 442.6, ROWS) * smooth(472, 466, ROWS) * np.float32((COLUMNS > 28) & (COLUMNS < 68))
    o = mix(o, moved, zone)
    above, below = o[440:441, 30:60].copy(), o[446:447, 30:60].copy()
    share = ((ROWS[441:446, 30:60] - 440) / 6)[..., None]
    o[441:446, 30:60] = above * (1 - share) + below * share
    return o


def clean_floor_under_rope(o, original):
    """Floor boards where the painted rope lay, continued from both sides; the rope is drawn anew on top."""
    x0, x1 = 1545, 1872
    rows = np.arange(HEIGHT, dtype=np.float32)
    # Which row at the right end belongs to the same board as a row at the left end.
    left_rows = np.linspace(880, 1200, 2600)
    right_rows = np.interp(left_rows, [880, 1009.75, 1042, 1077.5, 1200], [842, 964.25, 993, 1027, 1144])
    left, right = original[:, x0 - 6:x0 + 1].mean(1), original[:, x1:x1 + 7].mean(1)
    result = o.copy()
    grain = original[900:1080, 1300:1540] - blur(original[900:1080, 1300:1540], 5)
    grain = np.hstack([grain, grain[:, ::-1]])
    for x in range(x0, x1 + 1):
        share = (x - x0) / (x1 - x0)
        row_left = np.interp(rows, (1 - share) * left_rows + share * right_rows, left_rows)
        row_right = np.interp(row_left, left_rows, right_rows)
        weight_left = (1 - share) * smooth(1079, 1070, row_left)  # below the picture there is nothing to copy
        weight_right = np.maximum(share, 0.02)
        result[:, x] = np.stack(
            [(np.interp(row_left, rows, left[:, c]) * weight_left + np.interp(row_right, rows, right[:, c]) * weight_right)
             / (weight_left + weight_right) for c in range(3)], 1
        )
    result[900:1080, x0:x1] += 0.5 * grain[:, :x1 - x0]
    zone = smooth(1546, 1553, COLUMNS) * smooth(1871, 1862, COLUMNS) * smooth(944, 952, ROWS)
    return mix(o, np.clip(result, 0, 1), zone)


def repair():
    """Every repair stays inside its own mask, so the rest of the painting is not touched."""
    original = read_unit(f"{OUT}/boathouse_light.png")
    random = np.random.default_rng(5)
    box = bench_view(GREEN_BOX, 0.8)
    lantern = bench_view(OLD_LANTERN, 0.35)
    o = rebuild_wall(original.copy(), original, box, lantern)
    o = warm_walls(o, box)
    o = finish_bench(o, original, lantern)
    o = straighten_edge_board(o, original, random)
    o = smooth_water(o, random)
    o = straighten_cloth_corner(o)
    o = clean_floor_under_rope(o, original)
    o = draw_coil(o)
    save_unit(f"{OUT}/boathouse_place.png", o)


# ---------- 3. the animal's shadow ----------

FLOOR_ROW = 855.0  # the feet stand on this row


def cast_shadow(animal, side=0.80, down=0.20):
    """The outline of the animal thrown on the floor to the lower right.

    A point h pixels above the floor lands h * side to the right and h * down lower. The higher the point,
    the softer its shadow (2.5 to 22 pixels).
    """
    height = (ROWS - FLOOR_ROW) / down
    flat_shadow = cv2.remap(animal, COLUMNS - height * side, FLOOR_ROW - height, cv2.INTER_LINEAR, borderValue=0)
    flat_shadow = flat_shadow * (height > -4)
    versions = [cv2.GaussianBlur(flat_shadow, (0, 0), size, sigmaY=max(size * 0.45, 0.8)) for size in (2.5, 7, 13, 22)]
    level = np.interp(np.clip(height, 0, 900), [0, 90, 260, 620], [0, 1, 2, 3])
    result = np.zeros((HEIGHT, WIDTH), np.float32)
    for i, version in enumerate(versions):
        result += version * np.clip(1 - np.abs(level - i), 0, 1).astype(np.float32)
    fade = 1 - 0.45 * smooth(FLOOR_ROW + 20, FLOOR_ROW + 135, ROWS)
    return np.clip(result, 0, 1) * fade * smooth(FLOOR_ROW - 6, FLOOR_ROW + 2, ROWS)


def add_shadow():
    """Without a shadow and a dark line under the feet the animal floats."""
    fresh = f"{OUT}/boathouse_place.png"             # just made by "repair"; else the film's own, kept beside this script
    o = read(fresh if os.path.exists(fresh) else os.path.dirname(MASKS) + "/boathouse_place.png").astype(np.float32)
    animal = read(f"{MASKS}/opened_animal_alpha.png").astype(np.float32) / 255
    shadow = cast_shadow(animal)
    lit = blur(brightness(o), 16)
    shadow = shadow * (0.45 + 0.55 * smooth(75, 135, lit))  # full strength only where evening light falls
    o = o * (1 - shadow[..., None] * (1 - np.float32((0.40, 0.46, 0.56))) * 0.92)

    feet = (animal * ((ROWS > 836) & (ROWS < 861))).astype(np.float32)
    contact = np.maximum(blur(feet, 10, 3.5) * 1.35, blur(feet, 3, 1.6))
    contact = np.roll(contact, (4, 5), (0, 1))
    contact = np.clip(contact, 0, 1) * smooth(842, 853, ROWS)
    o = o * (1 - contact[..., None] * (1 - np.float32((0.24, 0.27, 0.34))) * 0.9)
    cv2.imwrite(f"{OUT}/boathouse.png", np.clip(o + 0.5, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    steps = {"light": set_light, "repair": repair, "shadow": add_shadow}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit("boathouse_finish.py " + "|".join(steps))
    steps[sys.argv[1]]()
