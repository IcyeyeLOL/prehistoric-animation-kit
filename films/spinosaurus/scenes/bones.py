"""Two cut thigh bones side by side in 3D: Spinosaurus (solid right through) and T. rex (an open, spongy middle).

build(w, h, samples) makes both bones with their skin, muscles and vessels, the light and a camera. The Spinosaurus slice
stands at (0, 0, 0). Everything of T. rex hangs on the empty object "trex" at (3.5, 0, 0): move that and all of it moves.
The surface of the cut faces comes from slice_spinosaurus.npz and slice_trex.npz, made by recipe/bones/make_slices.py.

What is measured and what is drawn: that Spinosaurus is almost solid bone and this T. rex 66 % comes from published
measurements, see make_slices.py. The pattern of struts, the muscles and the low marrow are drawing choices; in life marrow
filled the space. Both slices are drawn equally wide, not to scale. The Spinosaurus slice must never get a spongy middle.

Places on a slice: x to the right, w towards the viewer, z up; the bone is about 2 units wide and its cut face lies at z = 0.
Angles go round the bone: 0 = right, 90 degrees = towards the viewer.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path[:0] = [os.path.abspath(f"{HERE}/../../.."), os.path.abspath(f"{HERE}/../../../engine")]

import bpy
import numpy as np
from mathutils import Vector

import look
from engine import packed

TREX_AT = (3.5, 0, 0)
MAP_SIZE = 2.5                                       # units that the map of a cut face is wide and high
WALL_DEPTH = 1.1                                     # units that the map of the outer wall reaches down
TURNED = math.radians(-14.)                          # both slices are turned a little, so the oval does not lie square in the picture

# the way a muscle runs off the bone: distance from the bone, height. Steep, so that air shows between the two thighs
MUSCLE_PATH = look.smooth_path([(-.06, -.60), (.045, -.655), (.17, -.80), (.29, -1.10), (.37, -1.65), (.41, -2.5), (.43, -3.5), (.44, -4.6),
                                (.45, -5.8), (.455, -7.2)], 40)

# the ring of muscles: middle, half width (degrees); thickness, how high it lies (units); how much it slants (degrees)
MUSCLES = [(92, 17, .085, .050, -5), (66, 16, .075, .000, 9), (121, 15, .080, .010, -8), (43, 17, .100, .055, -13), (146, 17, .095, .060, 12),
           (19, 15, .085, .010, 8), (171, 16, .090, .005, -9), (-8, 17, .095, .050, -8), (197, 17, .095, .050, 8), (-36, 18, .090, .005, 6),
           (224, 18, .090, .005, -7), (-66, 18, .09, .045, 0), (254, 18, .09, .045, 0), (-90, 14, .08, 0, 0)]
SLANT = .4                                           # share of that slant that is used
SHEETS = {3: -1, 4: 1, 8: -1}                        # muscles with a thin pale sheet drawn half back: number, and to which side

# small openings in the shaft where vessels go into the bone: angle in degrees, height, radius
OPENINGS = [(65.2, -.163, .021), (57.2, -.240, .013), (113.2, -.213, .021), (121, -.135, .013)]


# ---------- small tools ----------

def step(start, end, x):
    """0 before start, 1 after end, soft in between. start may be larger than end."""
    t = np.clip((x - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def rgb(colour):
    return np.array(look.linear(colour)[:3])


def mix(a, b, share):
    """Colour a with a share of colour b."""
    return a + (b - a) * np.asarray(share)[..., None]


def plain(colour, shape):
    return np.broadcast_to(rgb(colour), tuple(shape) + (3,))


def turned(x, w):
    """From the frame of the slice to the frame of the picture."""
    c, s = math.cos(TURNED), math.sin(TURNED)
    return x * c - w * s, x * s + w * c


def to_scene(points):
    """(x, w towards the viewer, height) -> (x, y away from the viewer, z)"""
    return np.stack((points[..., 0], -points[..., 1], points[..., 2]), -1)


def ring(radius, angle, height):
    """Points round the bone, in the scene."""
    x, w = turned(radius * np.cos(angle), radius * np.sin(angle))
    return to_scene(np.stack((x, w, np.broadcast_to(height, x.shape)), -1))


def round_angles(count):
    return np.linspace(-math.pi, math.pi, count, endpoint=False)


def waves(seed, strength, first, last):
    """An uneven wavy line round the bone, made of first to last waves per turn -> function of the angle."""
    rng = np.random.default_rng(seed)
    count = np.arange(first, last)
    size = rng.normal(0, 1, len(count)) / count ** .6
    start = rng.uniform(0, 7, len(count))

    def at(angle):
        return strength * (size * np.cos(np.asarray(angle)[..., None] * count + start)).sum(-1) / np.sqrt((size * size).sum())
    return at


def read(table, column, row):
    """A map read at places between its cells."""
    rows, columns = table.shape
    column, row = np.clip(column, 0, columns - 1.001), np.clip(row, 0, rows - 1.001)
    i, j = column.astype(np.int64), row.astype(np.int64)
    a, b = column - i, row - j
    return (table[j, i] * (1 - a) + table[j, i + 1] * a) * (1 - b) + (table[j + 1, i] * (1 - a) + table[j + 1, i + 1] * a) * b


def swell(s):
    """Muscles start thin at the bone and get full thickness on the way."""
    return .10 + .90 * step(.0, .30, s)


def spread(s):
    """... and wider."""
    return .80 + .44 * step(0, .5, s)


def skin_edge(angle):
    """Height at which the living skin of the bone has been cut back."""
    return -.475 + .016 * np.cos(2 * angle + .8) + .010 * np.cos(5 * angle + 2) + .004 * np.cos(11 * angle)


def shaft(z, angle):
    """The bone is not a plain pipe: a slight waist, wider low down, and one low ridge. -> factor for its radius"""
    ridge = np.arctan2(np.sin(angle - 2.35), np.cos(angle - 2.35))
    return (1 + .03 * np.clip(z + .3, -1.6, 0) ** 2 - .02 * step(0, -.5, z) - .022 * np.exp(-((z + .34) / .22) ** 2)
            + .016 * np.exp(-(ridge / .10) ** 2) * step(-.12, -.40, z))


class Slice:
    """One cut thigh bone with everything round it."""

    def __init__(self, file):
        self.maps = packed.load(file)

    # ---- the maps

    def radius(self, angle):
        """The outline of the bone, angle in the frame of the slice."""
        outline = self.maps["outline"]
        places = np.linspace(0, 2 * math.pi, len(outline) + 1)
        return np.interp((np.asarray(angle) + math.pi) % (2 * math.pi), places, np.r_[outline, outline[0]])

    def face(self, x, w):
        """Height and colour of the cut face at a place on the slice."""
        pixels = self.maps["height"].shape[0]
        place = [at / MAP_SIZE * pixels + pixels / 2 for at in (x, w)]
        height, white, open_, blood = (read(self.maps[name], *place) for name in ("height", "white", "shade", "blood"))
        colour = mix(rgb("F0E6D4"), rgb("FBFAF7"), np.clip(white, 0, 1) ** .7)
        colour = mix(rgb("7A4A30"), colour, np.clip((open_ - .30) / .70, 0, 1))          # brown inside the pores
        return height, mix(colour, rgb("C8101A"), np.clip(blood * 1.3, 0, 1))

    def wall(self, angle, z):
        """Height and shade of the outer wall."""
        rows, columns = self.maps["side_height"].shape
        column = (angle + math.pi) / (2 * math.pi) * columns % columns
        row = -z / WALL_DEPTH * rows
        out = []
        for name in ("side_height", "side_shade"):
            table = self.maps[name]
            out.append(read(np.c_[table, table[:, :2]], column, row))                    # the map closes round the bone
        return out

    # ---- the bone

    def cut_face(self, inner):
        """The cut face as one fine sheet, from inner (0 = middle, 1 = outline) to just before the rim."""
        gap = .0016
        x, w = np.meshgrid(np.arange(-1.02, 1.02, gap), np.arange(-.96, .96, gap))
        place = np.hypot(x, w) / self.radius(np.arctan2(w, x))
        height, colour = self.face(x.ravel(), w.ravel())
        faces = look.grid(x.shape[1], x.shape[0])
        faces = faces[((place >= inner) & (place < .915)).ravel()[faces].all(1)]
        used = np.unique(faces)
        new = np.full(x.size, -1)
        new[used] = np.arange(len(used))
        points = to_scene(np.stack((*turned(x.ravel(), w.ravel()), height), -1))
        look.mesh("bone_face", points[used], new[faces], look.bone(), colour[used], flip=True)

    def rim_and_wall(self):
        """The rim of the cut, the worn edge and the outer wall, in one piece."""
        angle = round_angles(3000)
        radius = self.radius(angle)
        worn = .0105 + .0020 * waves(1, 1, 20, 90)(angle) + .0013 * waves(2, 1, 90, 400)(angle)
        rng = np.random.default_rng(3)
        for _ in range(16):                                                   # little chips from the saw
            at = rng.uniform(-math.pi, math.pi)
            worn = worn + rng.uniform(.004, .014) * np.exp(-(np.angle(np.exp(1j * (angle - at))) / rng.uniform(.006, .022)) ** 2)
        worn = np.clip(worn, .005, .030)
        rows, colours = [], []

        for k in np.linspace(0, 1, 44):                                       # the outer tenth of the cut face
            r = radius * .900 * (1 - k) + (radius - worn) * k
            height, colour = self.face(r * np.cos(angle), r * np.sin(angle))
            rows.append((r, height - .004 * step(.913, .902, r / radius)))    # dips under the fine sheet, so no seam shows
            colours.append(colour)

        top = rows[-1][1]
        chip = 1 + .06 * waves(4, 1, 60, 500)(angle)
        edge_colour = mix(colours[43], plain("FBF8F1", angle.shape), np.full(len(angle), .5))
        for turn in np.linspace(0, math.pi / 2, 9)[1:]:                       # round the edge
            rows.append((radius - worn + worn * math.sin(turn) * chip, top * math.cos(turn) - worn * (1 - math.cos(turn)) * chip))
            colours.append(edge_colour)

        for down in np.r_[np.linspace(.0, -.62, 330), np.linspace(-.64, -1.3, 24)]:                              # and down the wall
            z = -worn * chip + down
            height, shade = self.wall(angle, np.clip(z, -1.09, 0))
            height = height * step(0, -.03, down) * (.25 + .75 * step(-.004, .02, z - skin_edge(angle)))         # smooth under the skin
            colour = mix(rgb("9A6A48"), rgb("F8F2E6"), np.clip((shade - .45) / .55, 0, 1.03))
            if down > -.6:
                near = [np.hypot(np.angle(np.exp(1j * (angle - (math.radians(a) - TURNED)))) * radius, (z - at) / 1.35) / size
                        for a, at, size in OPENINGS]
                height = height + sum(-.055 * step(1., .35, d) + .006 * np.exp(-((d - 1.15) / .28) ** 2) for d in near)
                colour = mix(colour, rgb("8E2A26"), np.clip(sum(step(.95, .5, d) for d in near), 0, 1))
            rows.append((radius * shaft(z, angle) + height, z))
            colours.append(colour)
        points = np.concatenate([ring(r, angle, z) for r, z in rows])
        look.mesh("bone_side", points, look.grid(len(angle), len(rows), True), look.bone(), np.concatenate(colours))

    def bone_line(self):
        """The dark line round the bone, from a plain stand-in."""
        angle = round_angles(240)
        radius = self.radius(angle)
        rows = [(0 * radius + 1e-3, 0), (radius - .012, 0), (radius, -.012)]
        rows += [(radius * shaft(z, angle), z) for z in np.linspace(-.03, -1.2, 24)] + [(0 * radius + 1e-3, -1.25)]
        points = np.concatenate([ring(r, angle, float(z)) for r, z in rows])
        stand_in = look.mesh("bone_simple", points, look.grid(len(angle), len(rows), True))
        look.outline(stand_in, .0115)
        look.remove(stand_in)

    def skin(self):
        """The thin pink living skin of the bone, with one neat, slightly thick upper edge."""
        angle = round_angles(720)
        radius = self.radius(angle)
        edge, thick = skin_edge(angle), .011
        rows = [(radius * shaft(edge - .02, angle) - .004, edge - .012)]
        for turn in np.linspace(math.pi, 0, 11):
            rows.append((radius * shaft(edge, angle) + thick / 2 - .001 + thick / 2 * math.cos(turn), edge + thick / 2 * math.sin(turn) * 1.2))
        wrinkles = waves(9, .0016, 12, 60)
        for down in np.linspace(.01, .6, 40):
            z = edge - down
            rows.append((radius * shaft(z, angle) + thick - .001 + wrinkles(angle + .12 * down) * step(0, .06, down), z))
        points = np.concatenate([ring(r, angle, z) for r, z in rows])
        look.mesh("skin", points, look.grid(len(angle), len(rows), True), look.bone_skin())

    def spongy_middle(self):
        """The struts of the open middle: white where they are cut, warm just below, dark further down, so it reads as a deep hole."""
        points = self.maps["strut_points"].copy()                             # x, w, height
        cut, place = self.maps["strut_cut"], self.maps["strut_place"]         # 1 on the cut face; 0 = middle, 1 = outline
        height, colour = self.face(points[:, 0], points[:, 1])
        deep = np.clip(-points[:, 2], 0, 2)
        points[:, 2] += height * cut - .004 * step(.714, .722, place) * cut
        inner = mix(plain("F4E4CC", deep.shape), rgb("D9A98C"), step(.02, .16, deep))
        inner = mix(inner, rgb("6E211C"), step(.10, .62, deep))
        inner = mix(inner, rgb("42110E"), step(.55, 1.0, deep))
        points[:, 0], points[:, 1] = turned(points[:, 0], points[:, 1])
        look.mesh("bone_struts", to_scene(points), self.maps["strut_faces"], look.bone(), mix(inner, colour, cut), flip=True)

    def low_marrow(self):
        """A plain dark red floor low down in the open middle."""
        angle = round_angles(160)
        rows = []
        for k in np.linspace(.02, .80, 40):
            z = -.86 + .10 * k * k + .018 * np.sin(angle * 2 + 1) * k + .012 * np.sin(angle * 5 + k * 9) * k
            rows.append(ring(self.radius(angle) * k, angle, z))
        red = look.material("marrow_low", "8A1A16", .50, painted=False, relief=[(30, .25, 3)])
        look.mesh("marrow_low", np.concatenate(rows), look.grid(len(angle), len(rows), True), red)

    # ---- muscles. s = place along a muscle: 0 at the bone, 1 far below the picture

    def on_muscle(self, angle, s, lift):
        """A point lift above the path of the muscles, in the frame of the picture."""
        def path(s):
            s = np.asarray(s, float)
            passed = 5 * s + 4 * (np.clip(s - .62, 0, None) / .38) ** 1.2      # the lower part goes by faster, it needs less detail
            places = np.linspace(0, 9, len(MUSCLE_PATH))
            return np.interp(passed, places, MUSCLE_PATH[:, 0]), np.interp(passed, places, MUSCLE_PATH[:, 1])
        out, z = path(s)
        (out0, z0), (out1, z1) = path(np.asarray(s) - 1e-3), path(np.asarray(s) + 1e-3)
        length = np.hypot(out1 - out0, z1 - z0) + 1e-9
        lift_out, lift_up = -(z1 - z0) / length, (out1 - out0) / length       # square to the path
        r = self.radius(angle - TURNED) * shaft(z, angle - TURNED) + out + lift_out * lift
        return np.stack((r * np.cos(angle), r * np.sin(angle), z + lift_up * lift), -1)

    def top_of_muscles(self, degrees, s):
        """Height of the muscles above their path, in one direction."""
        highest = 0.
        for middle, half, thick, lie, slant in MUSCLES:
            off = math.radians(degrees) - math.radians(middle + slant * SLANT * (s - .2) * 2)
            across = math.degrees(math.atan2(math.sin(off), math.cos(off))) / (half * spread(s))
            if abs(across) < 1:
                highest = max(highest, lie * swell(s) + thick * swell(s) * (1 - abs(across) ** 2.6) ** .55)
        return highest

    def muscles(self):
        for number, muscle in enumerate(MUSCLES):
            self.one_muscle(number, *muscle)

        # a dark red bed behind them, so no gap shows between two muscles
        angle, s = np.meshgrid(round_angles(200), np.linspace(.02, 1, 40))
        points = to_scene(self.on_muscle(angle, s, -.02 + 0 * angle).reshape(-1, 3))
        look.mesh("bed", points, look.grid(200, 40, True), look.material("bed", "6E1719", .5, painted=False))

    def one_muscle(self, number, middle, half, thick, lie, slant):
        """34 bundles of fibres that run its whole length, a pale tendon at the bone, a dark line round it."""
        front = -45 < middle < 225
        columns, rows = (260, 230) if front else (90, 70)
        rng = np.random.default_rng(100 + number)

        def centre(s):
            return np.radians(middle + slant * SLANT * (s - .2) * 2)

        def angle_at(a, s):
            return centre(s) + a * np.radians(half) * spread(s)

        # a = place across, -1 to 1, with more points near the edges
        across = np.sin(np.linspace(-1, 1, columns) * math.pi / 2 * .96) / math.sin(math.pi / 2 * .96)
        along = np.linspace(0, 1, rows) ** 1.25
        a, s = np.meshgrid(across, along)

        # bundles of uneven width that wander a little; u = place inside a bundle, -1 to 1
        count = 34
        borders = np.cumsum(np.r_[0, rng.uniform(.55, 1.5, count)])
        borders = borders / borders[-1] * 2 - 1
        wander = .035 * np.sin(s * 5 + rng.uniform(0, 6)) * (1 - a * a) + .018 * np.sin(s * 13 + a * 3 + rng.uniform(0, 6)) * (1 - a * a)
        q = np.clip(a + wander, -.9999, .9999)
        bundle = np.clip(np.searchsorted(borders, q.ravel(), "right") - 1, 0, count - 1).reshape(q.shape)
        u = (q - borders[bundle]) / (borders[bundle + 1] - borders[bundle]) * 2 - 1
        bundle_width = (borders[bundle + 1] - borders[bundle]) * count / 2
        bundle_dome = np.sqrt(np.clip(1 - u * u * .97, 0, 1))
        fine = np.cos(u * 7.5 + bundle * 2.1) * .5 + .5

        dome = (1 - np.abs(a) ** 2.6) ** .55
        ribs = (.0125 * bundle_width * (bundle_dome - .55) + .0022 * fine) * step(.0, .16, s) * np.clip(dome * 1.6, 0, 1)
        lift = swell(s) * (lie + thick * dome) + ribs + rng.normal(0, .003, count)[bundle] * step(.02, .2, s)
        upper = self.on_muscle(angle_at(a, s), s, lift)
        under_a = across[::-1][::6]
        under_s = np.repeat(along[:, None], len(under_a), 1)
        under = self.on_muscle(angle_at(under_a[None], along[:, None]), under_s, (swell(along) * lie - .05)[:, None])

        # each bundle a little different, dark between them, pale at the tendon and at the borders
        tone = rng.normal(0, 1, count)[bundle]
        colour = mix(plain("B31B19", a.shape), rgb("DE4A3C"), np.clip(.22 + .20 * tone + .22 * fine, 0, .8))
        colour = mix(colour, rgb("6A1114"), np.clip(.75 * np.abs(u) ** 5 + .12 * (tone < -.8), 0, 1))
        pale = (.075 + .055 * rng.uniform(0, 1, count) ** 1.5 + .02 * (number % 3))[bundle] + .03 * np.sin(a * 9 + number)
        colour = mix(colour, rgb("F6E0D2"), (1 - step(pale * .55, pale * 1.6, s)) * .92)
        colour = mix(colour, rgb("E8B7A6"), .75 * step(.90, .985, np.abs(a)))

        n = columns + len(under_a)
        points = to_scene(np.concatenate((upper, under), 1).reshape(-1, 3))
        colours = np.concatenate((colour, plain("7A2422", under_s.shape)), 1).reshape(-1, 3)
        fibres = np.stack((np.concatenate((a * .5 + number, under[..., 0]), 1), np.concatenate((s, under[..., 1]), 1)), -1).reshape(-1, 2)
        look.mesh(f"muscle{number}", points, look.grid(n, rows, True), look.muscle(), colours, fibres, flip=True)

        # the dark line, from a plain stand-in
        a, s = np.meshgrid(np.sin(np.linspace(-1, 1, 40) * math.pi / 2), np.linspace(.02, 1, 44))
        upper = self.on_muscle(angle_at(a, s), s, swell(s) * (lie + thick * (1 - np.abs(a) ** 2.6 * .9999) ** .55))
        under = self.on_muscle(angle_at(a[:, ::-1], s), s, swell(s) * lie - .05)
        points = to_scene(np.concatenate((upper, under), 1).reshape(-1, 3))
        stand_in = look.mesh("muscle_simple", points, look.grid(80, 44, True), flip=True)
        look.outline(stand_in, .019)
        look.remove(stand_in)

        if number in SHEETS:                                                  # a thin pale sheet, drawn back over part of the muscle
            inwards, s = np.meshgrid(np.linspace(0, 1, 90), np.linspace(.0, 1, 120))
            w1, w2 = rng.uniform(0, 6, 2)
            start = .52 + .05 * np.sin(s * 9 + w1) + .03 * np.sin(s * 23 + w2)
            a = SHEETS[number] * (start + (1.0 - start) * inwards)
            dome = (1 - np.abs(a) ** 2.6 * .99999) ** .55
            low = .11 + .89 * s
            lift = (swell(low) * (lie + thick * dome) + .016 + .010 * np.exp(-(inwards / .035) ** 2)
                    + .004 * np.sin(inwards * 22 + s * 7 + w1) * (1 - inwards))
            points = to_scene(self.on_muscle(angle_at(a, low), low, lift).reshape(-1, 3))
            solid = .12 + .50 * np.exp(-(inwards / .05) ** 2) + .40 * np.exp(-(s / .02) ** 2) + .25 * step(.70, 1, inwards)
            solid = np.repeat(np.clip(solid, 0, .92).reshape(-1, 1), 3, 1)
            look.mesh(f"sheet{number}", points, look.grid(90, 120), look.muscle_sheet(), solid,
                      np.stack((inwards, s), -1).reshape(-1, 2), flip=True)

    # ---- vessels. They lie on the muscles, climb the bone lengthwise, get thinner and go into small openings

    def vessels(self):
        """Angles in degrees; second number: s on a muscle, height on the bone."""
        self.vessel("artery", look.artery(),
                    on_muscle=[(36, .90), (42, .74), (49, .58), (56, .42), (61, .28), (64, .17)],
                    on_bone=[(65.5, -.56), (65.5, -.49), (64.4, -.41), (63.6, -.33), (64.2, -.25), (65.2, -.175)],
                    bone_branch=[(64.8, -.45), (62.4, -.40), (59.6, -.35), (57.8, -.295), (57.2, -.25)],
                    muscle_branches=[[(52, .52), (46, .43), (39, .36), (33, .28), (29, .22)], [(59, .35), (65, .32), (71, .26), (75, .20)]],
                    end=(36, -1))
        self.vessel("vein", look.vein(),
                    on_muscle=[(145, .90), (139, .74), (131, .58), (123, .42), (117, .28), (113.5, .17)],
                    on_bone=[(112, -.56), (112.2, -.49), (113.6, -.41), (114.6, -.33), (114.2, -.27), (113.2, -.225)],
                    bone_branch=[(114.2, -.37), (116.8, -.32), (119.4, -.265), (120.8, -.20), (121, -.145)],
                    muscle_branches=[[(128, .52), (135, .44), (143, .37), (149, .30), (154, .24)]],
                    end=(145, 1))

    def vessel(self, name, material, on_muscle, on_bone, bone_branch, muscle_branches, end):
        def lying(degrees, s, r):
            return self.on_muscle(np.radians(degrees), s, self.top_of_muscles(degrees, s) + r * .75)

        def bone_radius(angle, z):
            return self.radius(angle - TURNED) * shaft(z, angle - TURNED)

        def climbing(degrees, z, r):
            angle = math.radians(degrees)
            skin = .011 if z < skin_edge(angle - TURNED) + .01 else 0
            out = bone_radius(angle, z) + skin + r * .80
            return np.array((out * math.cos(angle), out * math.sin(angle), z))

        def going_in(degrees, z, r):
            angle = math.radians(degrees)
            out = bone_radius(angle, z)
            return [np.array(((out + d) * math.cos(angle), (out + d) * math.sin(angle), z + up)) for d, up in ((r * .3, 0), (-.030, .006), (-.06, .008))]

        def draw(points, radii, calm):
            p = look.smooth_path(np.c_[np.array(points), radii], 8)
            for _ in range(calm):                                             # takes the kink out where it turns from the muscle onto the bone
                p[1:-1] = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]
            look.tube(to_scene(p[:, :3]), np.clip(p[:, 3], .003, None), material, name, line=.0062)

        degrees, z = on_bone[-1]
        radii = np.linspace(.036, .013, len(on_bone))
        points = [lying(g, s, .06) for g, s in on_muscle] + [climbing(g, at, r) for (g, at), r in zip(on_bone, radii)]
        draw(points + going_in(degrees, z + .012, .012), np.r_[np.linspace(.062, .044, len(on_muscle)), radii, .012, .010, .009], 60)

        degrees, z = bone_branch[-1]
        radii = np.linspace(.0125, .0065, len(bone_branch))
        points = [climbing(g, at, r) for (g, at), r in zip(bone_branch, radii)] + going_in(degrees, z + .010, .007)
        draw(points, np.r_[radii, .0065, .006, .005], 6)

        for branch in muscle_branches:                                        # the tip sinks in between the fibres
            (g0, _), (g1, s1) = branch[-2:]
            points = [lying(g, s, .03) for g, s in branch] + [lying(g1 * 1.7 - g0 * .7, s1 - .035, -.035)]
            draw(points, np.r_[np.linspace(.030, .009, len(branch)), .006], 10)

        # the thick end: on from where the vessel starts, and down between the muscles, so that no cut end shows
        degrees, direction = end
        points = []
        for g, s, share, up in ((-1.5, .88, 1, .045), (0, .90, 1, .045), (3, .935, 1, .035), (6, .965, .7, -.02), (8, .985, .2, -.12), (9, .999, 0, -.30)):
            g = degrees + direction * g
            points.append(self.on_muscle(math.radians(g), s, self.top_of_muscles(g, s) * share + up))
        look.tube(to_scene(look.smooth_path(points, 10)), .062, material, name + "_end", line=.0062)


# ---------- the two bones ----------

def spinosaurus():
    bone = Slice(f"{HERE}/slice_spinosaurus.npz")
    bone.cut_face(inner=0)                           # solid right through
    bone.rim_and_wall()
    bone.bone_line()
    bone.skin()
    bone.muscles()
    bone.vessels()


def trex():
    bone = Slice(f"{HERE}/slice_trex.npz")
    bone.cut_face(inner=.712)                        # only the ring; the struts fill the rest
    bone.spongy_middle()
    bone.low_marrow()
    bone.rim_and_wall()
    bone.bone_line()
    bone.skin()
    bone.muscles()
    bone.vessels()


def build(w=1920, h=1080, samples=16):
    look.start(w, h, samples)
    look.lights((-.60, .02, .80))                    # from the left, high: the fine relief of the cut face shows
    spinosaurus()

    before = set(bpy.data.objects)
    trex()
    holder = bpy.data.objects.new("trex", None)
    bpy.context.collection.objects.link(holder)
    for ob in set(bpy.data.objects) - before - {holder}:
        ob.parent = holder
    holder.location = TREX_AT

    middle, height, distance = Vector((1.75, 0, -.30)), math.radians(48), 13.6
    look.camera(middle + distance * Vector((0, -math.cos(height), math.sin(height))), middle, 15.9)
