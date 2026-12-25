"""The flat plan of this Spinosaurus: where every bone, organ and vessel lies, as outlines and tables.

All numbers are picture pixels (1920 x 1080, x to the right, y down). The animal faces left, one side towards us.
"near" limbs are on our side, "far" limbs on the other side. Nothing here knows about depth or colour: make_animal.py
adds those. For another animal, change the tables in this file first and look at the masks it makes:
    python anatomy.py plan.png
"""
import math
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(f"{os.path.dirname(os.path.abspath(__file__))}/../../../.."))

from engine.drawing import FINE, close_gaps, closed, half_size, long_bone, mask, oval, rounded, spline, strip, turning


# ---------- backbone: one smooth line from the skull to the tip of the tail, cut into vertebrae ----------

BACKBONE = spline([(312, 372), (350, 380), (400, 404), (450, 438), (500, 465), (548, 477), (620, 471), (700, 460), (780, 455),
                   (860, 458), (890, 461), (970, 468), (1060, 480), (1200, 498), (1350, 511), (1500, 511), (1650, 498),
                   (1760, 480), (1852, 458)], 60)
LENGTH = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(BACKBONE, axis=0), axis=1))))

# region, from x, to x, number of vertebrae, how much shorter the last one is than the first
REGIONS = [("neck", 318, 548, 9, 0), ("back", 548, 885, 13, 0), ("hip", 885, 972, 5, 0), ("tail", 972, 1846, 38, .62)]

# height of the bony spines above the backbone: sail and upper half of the tail fin
SPINE_X = [330, 480, 540, 575, 620, 680, 740, 800, 850, 900, 950, 1000, 1045, 1090, 1150, 1240, 1340, 1450, 1560, 1660, 1750, 1810, 1850]
SPINE_UP = [15, 22, 48, 95, 150, 205, 238, 246, 236, 212, 178, 136, 104, 90, 92, 104, 110, 104, 86, 64, 40, 22, 7]
# length of the bones under the tail: lower half of the tail fin
CHEVRON_X = [985, 1010, 1060, 1120, 1240, 1340, 1450, 1560, 1660, 1750, 1810, 1850]
CHEVRON_DOWN = [0, 46, 68, 78, 84, 86, 82, 69, 50, 31, 16, 6]
# how far the spines lean back
LEAN_X = [330, 540, 640, 760, 900, 1050, 1400, 1850]
LEAN = [.1, -.10, -.06, .03, .16, .42, .52, .75]


@dataclass
class Vertebra:
    region: str
    number: int              # place in its region, 0 is the first
    centre: np.ndarray
    along: np.ndarray        # direction towards the tail
    up: np.ndarray           # direction towards the back of the animal
    length: float
    height: float            # half the height of its round body
    spine: float             # length of the bony spine on it
    lean: float


def _at(length):
    return np.array([np.interp(length, LENGTH, BACKBONE[:, 0]), np.interp(length, LENGTH, BACKBONE[:, 1])])


def _vertebrae():
    out = []
    for region, x0, x1, count, shrink in REGIONS:
        start, end = np.interp((x0, x1), BACKBONE[:, 0], LENGTH)
        sizes = np.linspace(1, 1 - shrink, count)
        sizes = sizes / sizes.sum() * (end - start)
        for i, size in enumerate(sizes):
            middle = start + size / 2
            centre = _at(middle)
            along = _at(middle + 3) - _at(middle - 3)
            along = along / np.linalg.norm(along)
            height = {"neck": 11, "back": 13, "hip": 13.5}.get(region) or max(4.2, 14 * (1 - i / count) ** .72 + 2.2)
            out.append(Vertebra(region, i, centre, along, np.array([along[1], -along[0]]), size, height,
                                float(np.interp(centre[0], SPINE_X, SPINE_UP)), float(np.interp(centre[0], LEAN_X, LEAN))))
            start += size
    return out


VERTEBRAE = _vertebrae()
BACK = [v for v in VERTEBRAE if v.region == "back"]


def chevron_length(v):
    return np.interp(v.centre[0], CHEVRON_X, CHEVRON_DOWN)


def spine_tip(v):
    d = v.up + v.along * v.lean
    return v.centre + v.up * v.height + d / np.linalg.norm(d) * v.spine


def chevron_tip(v):
    d = -v.up + v.along * v.lean * 1.25
    return v.centre - v.up * v.height + d / np.linalg.norm(d) * chevron_length(v)


def rib(v, shift, longer=1.):
    """Middle line of the rib that hangs from a back vertebra."""
    length = np.interp(v.number, [0, 2, 5, 8, 10, 12], [92, 140, 176, 172, 140, 84]) * longer
    p = v.centre + np.array((shift, 6))
    return spline([p, p + np.array((13, length * .22)), p + np.array((24, length * .55)),
                   p + np.array((17, length * .86)), p + np.array((2, length))], 12)


# ---------- skull, drawn 1000 long in its own frame (snout at the left), then turned and shrunk into the picture ----------

def skull_to_picture(points):
    q = (np.asarray(points, float) - np.array((1000, 190))) * .236            # (1000, 190) is where it sits on the neck
    return q @ turning(-13) + np.array((312, 372), float)


def jaw_to_picture(points):
    """The lower jaw swings 5 degrees open around its joint."""
    joint = np.array((960, 360.))
    return skull_to_picture((np.asarray(points, float) - joint) @ turning(-5) + joint)


SKULL = skull_to_picture(closed([
    (4, 268), (18, 226), (70, 196), (150, 188), (260, 182), (400, 160), (540, 128), (640, 96), (700, 74), (740, 84), (800, 98),
    (880, 104), (960, 118), (1005, 150), (1015, 210), (1000, 290), (985, 352), (955, 366), (925, 330), (860, 306), (760, 312),
    (640, 306), (520, 300), (400, 302), (310, 296), (250, 272), (205, 268), (170, 300), (110, 322), (50, 316), (14, 298)]))
JAW = jaw_to_picture(closed([
    (28, 344), (90, 350), (150, 336), (210, 326), (320, 336), (460, 344), (620, 346), (760, 340), (870, 336), (940, 350),
    (985, 372), (1010, 402), (985, 428), (900, 444), (780, 446), (640, 430), (480, 408), (330, 394), (200, 388), (110, 398),
    (52, 392), (26, 370)]))
SKULL_HOLES = [skull_to_picture(closed(hole)) for hole in (
    [(618, 236), (650, 168), (708, 150), (716, 226), (680, 262)],
    [(766, 150), (800, 118), (842, 136), (846, 190), (818, 246), (790, 200)],                                 # eye
    [(884, 150), (930, 142), (960, 190), (948, 280), (912, 290), (888, 220)],
    [(470, 196), (520, 176), (548, 184), (516, 206)])]                                                        # nose

# place along the jaw, length
UPPER_TEETH = [(34, 40), (62, 56), (95, 62), (128, 52), (158, 38), (300, 30), (330, 44), (362, 56), (396, 60), (430, 56), (464, 48),
               (498, 42), (532, 38), (566, 34), (600, 30), (634, 26), (668, 22), (700, 18)]
LOWER_TEETH = [(48, 44), (80, 52), (112, 48), (144, 34), (240, 26), (280, 32), (320, 36), (360, 36), (400, 34), (440, 32), (480, 28),
               (520, 26), (560, 24), (600, 22), (640, 20)]


def _teeth():
    """Each tooth is a triangle: two corners at the gum, then the tip."""
    out = []
    for x, length in UPPER_TEETH:
        gum = np.interp(x, [20, 60, 110, 170, 250, 310, 400, 640, 760], [300, 314, 318, 298, 272, 294, 300, 304, 310])
        out.append(skull_to_picture([(x - 9, gum - 4), (x + 9, gum - 4), (x + 3, gum + length)]))
    for x, length in LOWER_TEETH:
        gum = np.interp(x, [28, 90, 150, 210, 320, 460, 660], [346, 350, 336, 326, 336, 344, 346])
        out.append(jaw_to_picture([(x - 7, gum + 4), (x + 7, gum + 4), (x + 1, gum - length)]))
    return out


TEETH = _teeth()


# ---------- legs and arms: give the joints, get the bones and the skin around them ----------

def thigh_bone(hip, knee, half_width):
    """Short, stout, slightly bowed. The ridge for the big tail muscle sits behind the upper shaft."""
    a, b = np.array(hip, float), np.array(knee, float)
    d = b - a
    length = np.linalg.norm(d)
    down = d / length
    front = np.array([-down[1], down[0]])
    front = front if front[0] < 0 else -front                                 # the animal faces left
    outline = [(-.08, .2), (-.045, 1.0), (.02, 1.5), (.10, 1.45), (.20, 1.18), (.36, 1.12), (.52, 1.14), (.68, 1.16), (.82, 1.32),
               (.92, 1.62), (1.0, 1.60), (1.06, 1.0), (1.055, .25), (1.03, -.10), (1.07, -.6), (1.04, -1.35), (.96, -1.72),
               (.87, -1.42), (.76, -1.02), (.62, -.84), (.50, -.82), (.44, -.86), (.39, -1.15), (.33, -1.85), (.25, -2.15),
               (.17, -1.90), (.11, -1.35), (.05, -1.15), (-.01, -1.25), (-.07, -.8)]                          # share of the length, half widths to the front
    return [closed([a + down * length * s + front * half_width * o for s, o in outline], 10)]


def leg(hip, knee, ankle, foot, toe):
    """The animal walks on its toes: foot = the ball of the foot, toe = the tip of the longest toe."""
    hip, knee, ankle, foot, toe = (np.array(p, float) for p in (hip, knee, ankle, foot, toe))
    down = (knee - hip) / np.linalg.norm(knee - hip)
    under_knee = knee + down * 15
    metatarsals = [long_bone(ankle + np.array((dx * .8, 17)), foot + np.array((dx * 1.1, k * 1.5)), w, 1.4, 1.5)
                   for k, (dx, w) in enumerate(((-9, 4.6), (0, 5.4), (9, 4.6)))]

    toes, digits = [], []                                                     # bones; skin and claw of each toe
    for k, (dx, reach, dy, w) in enumerate(((-7, .70, 0, 4.2), (0, 1.0, 5, 5.0), (8, .84, 9, 4.4))):
        p = foot + np.array((dx, 9 + k * 1.5))
        q = p + (toe + np.array((0, dy)) - p) * np.array((reach, 1))
        line = spline([p, p + (q - p) * np.array((.33, .55)), p + (q - p) * np.array((.68, .85)), q], 10)
        for j in range(3):
            start = line[int(len(line) * (j / 3 + .02))]
            end = line[int(min(len(line) - 1, len(line) * ((j + 1) / 3 - .03)))]
            toes.append(long_bone(start, end, w * (1 - .12 * j), 1.35, 1.35))
        toes.append([closed([q + np.array((-2, -1)) + np.array(o) for o in ((3, -4.5), (-9, -4.5), (-21, 4.5), (-10, 4.), (3, 4.5))])])
        claw = closed([q + np.array((-3, -1)) + np.array(o) for o in ((4, -6), (-9, -5.5), (-24, 6), (-10, 6), (4, 6))])
        digits.append((strip(line, [11, 9, 8, 7]), claw))

    skin = [strip(spline([hip + np.array((6, -12)), hip * .45 + knee * .55 + np.array((3, 0)), knee + down * 6], 14), [40, 52, 50, 42, 33]),
            oval(knee + down * 4, 33),
            strip(spline([knee + down * 2, knee * .55 + ankle * .45 + np.array((7, 0)), ankle + np.array((0, 8))], 14), [33, 36, 28, 19, 17]),
            oval(ankle + np.array((0, 9)), 17),
            strip(spline([ankle + np.array((0, 8)), (ankle + foot) / 2, foot + np.array((0, 8))], 12), [17, 16.5, 18, 20]),
            closed([foot + np.array(o) for o in ((14, -8), (22, 12), (14, 27), (-20, 30), (toe[0] - foot[0] - 14, toe[1] - foot[1] + 13),
                                                 (toe[0] - foot[0] - 16, toe[1] - foot[1] + 4), (toe[0] - foot[0] + 14, toe[1] - foot[1] - 8), (-22, -4))])]
    return dict(thigh_bone=thigh_bone(hip, knee, 12.5),
                shin=long_bone(under_knee + np.array((1, 4)), ankle, 7.2, 2.0, 1.6, bend=3),
                calf_bone=long_bone(under_knee + np.array((14, 8)), ankle + np.array((8, -5)), 2.9, 1.8, 1.6),
                ankle=[oval(ankle + np.array((-1, 9)), 10, 7)], metatarsals=metatarsals, toes=toes, skin=skin, digits=digits)


def arm(shoulder, elbow, wrist, fingers):
    """fingers: (direction in degrees, 0 = straight down and minus = forwards; length; half width) for each"""
    shoulder, elbow, wrist = (np.array(p, float) for p in (shoulder, elbow, wrist))
    bones, digits = [], []
    for angle, length, w in fingers:
        d = np.array((math.sin(math.radians(angle)), math.cos(math.radians(angle))))
        p = wrist + d * 7
        line = [wrist, p]
        for j, share in enumerate((.42, .32, .26)):                           # three bones, each bent a little further
            q = p + d * length * share
            bones.append(long_bone(p, q, w * (1 - .14 * j), 1.3, 1.3))
            line.append(q)
            d = d @ np.array([[.985, -.17], [.17, .985]])
            p = q + d * 2
        n = np.array([-d[1], d[0]])
        bones.append([closed([p - n * 3.4, p + d * 8 - n * 4.0, p + d * 19 + n * 3.5, p + d * 8 + n * 2.2, p + n * 3.2])])
        claw = closed([p - n * 4.2 - d * 3, p + d * 8 - n * 4.6, p + d * 20 + n * 3.5, p + d * 8 + n * 2.8, p + n * 4.0 - d * 3])
        digits.append((strip(spline(line, 8), [8.5, 7.6, 7, 6.6, 5.6]), claw))
    skin = [strip(spline([shoulder + np.array((8, -16)), (shoulder + elbow) / 2, elbow], 12), [30, 23, 19, 16]), oval(elbow, 16.5),
            strip(spline([elbow, (elbow + wrist) / 2, wrist], 12), [16, 15, 11]), oval(wrist + np.array((-2, 5)), 13)]
    return dict(upper=long_bone(shoulder, elbow, 5.6, 1.9, 1.8, bend=3),
                radius=long_bone(elbow + np.array((-3, 5)), wrist + np.array((-3, 0)), 3.4, 1.7, 1.5),
                ulna=long_bone(elbow + np.array((4, 3)), wrist + np.array((4, 2)), 3.8, 2.0, 1.5),
                fingers=bones, skin=skin, digits=digits)


HIP, KNEE = (925, 486), (818, 588)
NEAR_LEG = leg(HIP, KNEE, (884, 728), (848, 816), (770, 842))
FAR_LEG = leg((938, 486), (950, 626), (1052, 728), (1034, 818), (958, 842))
NEAR_ARM = arm((566, 602), (604, 676), (556, 716), ((-52, 34, 3.4), (-26, 42, 3.4), (2, 38, 3.0)))
FAR_ARM = arm((578, 598), (586, 678), (528, 698), ((-70, 32, 3.2), (-44, 38, 3.2), (-18, 34, 3.)))


# ---------- the skin: the outline that the living animal and the opened animal share ----------

TRUNK = closed([
    (300, 345), (345, 352), (400, 374), (455, 408), (505, 436), (560, 446), (700, 432), (860, 432), (980, 440), (1100, 462), (1240, 482),
    (1400, 496), (1560, 492), (1700, 477), (1800, 464), (1856, 454), (1800, 476), (1700, 500), (1560, 520), (1400, 532), (1240, 538),
    (1100, 546), (1010, 562), (930, 606), (850, 642), (750, 662), (660, 658), (585, 632), (530, 588), (478, 536), (420, 490), (360, 456),
    (312, 436), (285, 400)])
HEAD = closed(np.concatenate((
    skull_to_picture([(-22, 262), (4, 200), (80, 168), (260, 156), (420, 132), (560, 98), (680, 44), (740, 48), (800, 68), (900, 72),
                      (1000, 92), (1110, 110), (1130, 300), (1060, 440)]),
    jaw_to_picture([(1000, 470), (880, 482), (740, 480), (560, 448), (360, 424), (210, 414), (110, 424), (40, 416), (2, 380), (4, 345)]),
    skull_to_picture([(-14, 320)]))))


def _smoothed(tips):
    tips = np.array(tips)
    out = tips.copy()
    out[1:-1] = (tips[:-2] + tips[1:-1] + tips[2:]) / 3
    return out


def _sail_and_fin():
    """Thin skin over the tips of the spines, 9 pixels above them, and 8 pixels below the bones under the tail."""
    top = _smoothed([spine_tip(v) for v in VERTEBRAE if v.centre[0] > 535]) + np.array([0, -9.])
    top[-1] = (1858, 446)
    bottom = _smoothed([chevron_tip(v) for v in VERTEBRAE if v.centre[0] > 1000]) + np.array([0, 8.])
    return np.concatenate((spline([(505, 446), *top, (1878, 449)], 6), spline([(1878, 453), *bottom[::-1], (975, 545)], 6),
                           spline([(975, 545), (760, 520), (505, 470)], 6)))


def _limb_mask(limb, size):
    skin = rounded(mask(*limb["skin"]), size)
    digits = mask(*[digit for digit, _ in limb["digits"]])
    claws = mask(*[claw for _, claw in limb["digits"]])
    return np.maximum(rounded(np.maximum(skin, digits), 3), claws)


def _body_masks():
    trunk = rounded(np.maximum(mask(TRUNK), mask(HEAD)), 7)
    limbs = np.maximum(_limb_mask(NEAR_LEG, 9), _limb_mask(NEAR_ARM, 5))
    fin = rounded(mask(_sail_and_fin()), 3)
    upper = np.zeros_like(trunk)
    upper[:700 * FINE] = 255                                                  # soften the joins of limbs and belly, but not the toes
    body = np.maximum(trunk, limbs)
    body = np.where(upper > 0, rounded(close_gaps(body, 41), 4), body)
    body = np.maximum(body, fin)
    body = np.where(upper > 0, np.maximum(body, rounded(close_gaps(body, 25), 3)), body)
    tail = 1690 * FINE
    body[:, tail:] = rounded(body[:, tail - 200:], 14)[:, 200:]               # a clean, round tip of the tail
    far = np.maximum(_limb_mask(FAR_LEG, 9), _limb_mask(FAR_ARM, 5))
    thin = cv2.subtract(fin, cv2.erode(trunk, np.ones((9, 9), np.uint8)))
    return body, far, thin


# white on black, twice as large as the picture: body with near limbs; far limbs; sail and tail fin alone
BODY_MASK, FAR_MASK, THIN_MASK = _body_masks()


# ---------- soft parts and single bones ----------

ORGANS = {
    "kidney": closed([(790, 492), (822, 484), (852, 490), (856, 506), (836, 516), (804, 514), (788, 506)]),
    "lung": closed([(596, 530), (618, 505), (668, 491), (735, 488), (786, 496), (806, 514), (792, 536), (752, 548), (706, 556),
                    (668, 566), (628, 566), (602, 550)]),
    "stomach": closed([(730, 552), (758, 546), (788, 550), (806, 570), (802, 598), (782, 610), (762, 604), (750, 588), (730, 580), (720, 564)]),
    "liver": closed([(692, 592), (704, 574), (724, 566), (744, 578), (758, 598), (758, 622), (738, 638), (712, 643), (694, 634), (688, 614)]),
    "gall bladder": closed([(742, 608), (752, 606), (758, 615), (755, 627), (746, 629), (740, 620)]),
    "heart": closed([(632, 574), (654, 566), (676, 571), (688, 588), (686, 610), (672, 630), (650, 645), (632, 633), (619, 612), (619, 588)]),
    "heart ear 1": closed([(668, 560), (684, 564), (692, 578), (684, 588), (668, 582), (662, 570)]),
    "heart ear 2": closed([(618, 568), (634, 560), (648, 568), (644, 582), (626, 588), (614, 580)]),
}
GUT = spline([(770, 606), (800, 594), (818, 604), (812, 618), (786, 620), (766, 624), (764, 636), (790, 638), (820, 632), (832, 624)], 16)
HEART_GROOVE = spline([(668, 570), (661, 590), (654, 612), (650, 636)], 20)

HIP_BONE = closed([(836, 462), (838, 438), (858, 420), (900, 410), (945, 411), (985, 420), (1012, 438), (1018, 453), (998, 462), (968, 466),
                   (952, 482), (946, 500), (925, 506), (904, 500), (892, 482), (872, 472), (854, 474)])


def belly_rib(k):
    """Number k of the 14 thin ribs in the belly wall."""
    x = 628 + k * 15
    y = np.interp(x, [620, 700, 760, 850], [636, 642, 640, 622])
    return spline([(x, y), (x + 9, y - 10), (x + 21, y - 16)], 8)


# middle lines of the vessels, always starting at the heart. Red runs away from it, blue back to it.
VESSELS = {
    ("red", "main"): [(655, 590), (672, 518), (760, 486), (900, 498), (938, 512), (888, 552), (838, 604), (886, 700), (862, 812)],
    ("blue", "main"): [(662, 600), (682, 532), (765, 500), (868, 500), (857, 521), (806, 572), (812, 612), (872, 716), (846, 806)],
    ("red", "neck"): [(640, 588), (616, 548), (566, 512), (505, 490), (452, 464), (402, 432), (352, 405), (300, 398), (262, 404)],
    ("blue", "neck"): [(644, 600), (608, 562), (556, 529), (497, 506), (444, 479), (394, 447), (346, 419), (300, 411), (262, 416)],
    ("red", "tail"): [(900, 498), (975, 506), (1060, 513), (1200, 530), (1350, 542), (1500, 541), (1650, 525), (1760, 503), (1826, 482)],
    ("blue", "tail"): [(868, 500), (930, 526), (1060, 526), (1200, 542), (1350, 553), (1500, 551), (1650, 534), (1760, 510), (1822, 489)],
    ("red", "arm"): [(636, 606), (612, 624), (603, 652), (588, 681), (560, 709), (543, 742)],
    ("blue", "arm"): [(642, 616), (622, 632), (611, 654), (608, 677), (596, 694), (574, 710), (558, 724), (553, 746)],
    ("red", "thigh a"): [(912, 532), (934, 548), (942, 566), (934, 584)],
    ("red", "thigh b"): [(888, 552), (904, 570), (904, 590)],
    ("red", "thigh c"): [(860, 579), (872, 596), (868, 612)],
    ("blue", "thigh a"): [(862, 510), (838, 506), (816, 514), (800, 532)],
    ("blue", "thigh b"): [(846, 533), (822, 534), (802, 548), (792, 566)],
}


def draw_plan(file):
    """The plan as a simple picture, to check it before anything is made in 3D."""
    plan = np.full(BODY_MASK.shape + (3,), (200, 220, 240), np.uint8)
    for part, colour in ((FAR_MASK, (120, 130, 150)), (BODY_MASK, (60, 90, 190)), (THIN_MASK, (90, 130, 210))):
        plan[part > 127] = colour
    limbs = [shape for limb in (NEAR_LEG, NEAR_ARM, FAR_LEG, FAR_ARM) for name, shapes in limb.items() if name not in ("skin", "digits")
             for shape in (shapes if isinstance(shapes[0], np.ndarray) else sum(shapes, []))]
    bones = [SKULL, JAW, *TEETH, HIP_BONE, *limbs, *[strip(rib(v, 0), [3.2, 1.8]) for v in BACK],
             *[strip([v.centre, spine_tip(v)], [v.length * .3, v.length * .2]) for v in VERTEBRAE if v.spine > 5]]
    plan[mask(*bones) > 127] = (225, 240, 250)
    plan[mask(*SKULL_HOLES) > 127] = (40, 50, 90)
    plan[mask(*ORGANS.values(), strip(GUT, [8.6])) > 127] = (130, 130, 230)
    for (colour, _), line in VESSELS.items():
        plan[mask(strip(spline(line), [3.])) > 127] = (30, 30, 230) if colour == "red" else (240, 100, 40)
    if not cv2.imwrite(file, half_size(plan)):
        raise SystemExit(f"Could not write {file}. Does its folder exist?")


if __name__ == "__main__":
    draw_plan(sys.argv[1])
