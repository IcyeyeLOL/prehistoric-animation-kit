"""A measured block model of the boathouse, drawn as a flat picture. The painter paints over it.

    python boathouse_model.py     -> boathouse_model.png

Why a model: words cannot tell the painter sizes. Here everything has a size in metres and there is one
camera, so boats, doors and beams fit an animal of 14 m. The camera is the one of the opened animal: the
eye is 2.01 m above the floor and 13 m away from the animal.
Room axes: x to the right, y up, z away from us. Lengths are metres.
"""
import cv2
import numpy as np

from helpers import OUT, colour, grid, smooth

WIDTH, HEIGHT = 1920, 1080
FOCAL = 1649.7             # focal length in pixels: 126.9 pixels are one metre at the animal
EYE_HEIGHT = 2.01          # metres above the floor
ANIMAL_DISTANCE = 13.0     # metres from the eye to the animal
CENTRE_X, HORIZON_Y = 960.0, 600.0
NEAREST = 2.5              # surfaces are cut off this close to the eye
SUN = np.array([-0.62, 0.62, -0.30])   # direction to the light, as on the animal: high left, a little in front
SUN /= np.linalg.norm(SUN)

GREEN_BOARDS = ("7A8463", "747E5E", "808A69", "6F7959")
TIMBER = "6A4E30"


class Room:
    """Collects flat surfaces and draws them from far to near."""

    def __init__(self, turn=0.0, centre_x=0.0):
        self.surfaces = []                 # (sorting depth, true depth, corners, colour)
        self.turn = np.radians(turn)       # turn of the whole room around the animal
        self.centre_x = centre_x

    def to_camera(self, points):
        """Room points as seen from the eye: x to the right, y up, z distance."""
        points = np.asarray(points, float)
        x = points[:, 0] - self.centre_x
        y = points[:, 1]
        z = points[:, 2] - ANIMAL_DISTANCE
        cos, sin = np.cos(self.turn), np.sin(self.turn)
        return np.stack([x * cos + z * sin, y, -x * sin + z * cos + ANIMAL_DISTANCE], 1)

    @staticmethod
    def to_pixels(corners):
        x = CENTRE_X + FOCAL * corners[:, 0] / corners[:, 2]
        y = HORIZON_Y - FOCAL * (corners[:, 1] - EYE_HEIGHT) / corners[:, 2]
        return np.stack([x, y], 1)

    def surface(self, points, paint, behind=0.0, light=1.0):
        """One flat piece. behind = metres it is pushed back in the drawing order, so that it lies under others."""
        corners = self.to_camera(points)
        kept = []
        for i in range(len(corners)):      # cut off what is too close to the eye
            a, b = corners[i], corners[(i + 1) % len(corners)]
            if a[2] > NEAREST:
                kept.append(a)
            if (a[2] > NEAREST) != (b[2] > NEAREST):
                share = (NEAREST - a[2]) / (b[2] - a[2])
                kept.append(a + (b - a) * share)
        if len(kept) < 3:
            return
        corners = np.array(kept)
        facing = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        facing = facing / (np.linalg.norm(facing) + 1e-9)
        if facing @ (-corners.mean(0) + [0, EYE_HEIGHT, 0]) <= 0:
            facing = -facing
        shade = light * (0.62 + 0.52 * max(facing @ SUN, 0) + 0.10 * facing[1])
        paint = colour(paint) if isinstance(paint, str) else paint
        depth = corners[:, 2].mean()
        self.surfaces.append((depth + behind, depth, corners, paint * shade))

    def box(self, x0, x1, y0, y1, z0, z1, paint):
        x, y, z = (x0, x1), (y0, y1), (z0, z1)
        sides = (
            ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
            ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
            ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
            ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),
            ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),
            ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
        )
        for side in sides:
            self.surface([(x[i], y[j], z[k]) for i, j, k in side], paint)

    def beam(self, start, end, thick, paint):
        """A square bar from one point to another."""
        start, end = np.array(start, float), np.array(end, float)
        along = (end - start) / np.linalg.norm(end - start)
        across = np.cross(along, [0, 0, 1.0])
        if np.linalg.norm(across) < 0.1:
            across = np.cross(along, [1.0, 0, 0])
        across = across / np.linalg.norm(across) * thick / 2
        up = np.cross(along, across)
        edges = [across + up, across - up, -across - up, -across + up]
        for i in range(4):
            a, b = edges[i], edges[(i + 1) % 4]
            self.surface([start + a, start + b, end + b, end + a], paint)

    def boat(self, x, y, z, length, paint, turn=0.0, behind=0.0):
        """A rowing boat, 1.5 m wide and 0.6 m high. turn 0 = side view, 90 = seen from its end."""
        rings, around = 14, 7
        t = np.linspace(-1, 1, rings)
        half_width = 0.75 * (1 - np.abs(t) ** 2.6) ** 0.8 + 0.02
        keel = 0.10 * np.abs(t) ** 3
        rim = 0.55 + 0.16 * t ** 2
        angle = np.linspace(-np.pi / 2, np.pi / 2, around)
        cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        hull = np.zeros((rings, around, 3))
        for i in range(rings):
            for j in range(around):
                side = half_width[i] * np.sin(angle[j])
                height = keel[i] + (rim[i] - keel[i]) * (1 - np.cos(angle[j]) ** 1.5) - 0.3
                along = t[i] * length / 2
                hull[i, j] = (x + along * cos - side * sin, y + height + 0.3, z + along * sin + side * cos)
        for i in range(rings - 1):
            for j in range(around - 1):
                wood = paint if j not in (0, around - 2) else "B89A62"  # a lighter board along the rim
                self.surface([hull[i, j], hull[i + 1, j], hull[i + 1, j + 1], hull[i, j + 1]], wood, behind)
        for i in (4, 8):  # two benches
            bench_ = [hull[i, 1], hull[i + 1, 1], hull[i + 1, around - 2], hull[i, around - 2]]
            self.surface(bench_, "8A6A45", behind - 0.2)

    def draw(self, background, haze_strength=0.55):
        """The room over a background. Far things fade into golden haze between 16 and 46 m."""
        sharp = 2  # drawn at double size, then made smaller: smooth edges
        picture = cv2.resize(background.astype(np.float32), (WIDTH * sharp, HEIGHT * sharp))
        haze = colour("F0D9A2")
        for _, depth, corners, paint in sorted(self.surfaces, key=lambda item: -item[0]):
            fade = haze_strength * smooth(16.0, 46.0, depth)
            points = np.clip(self.to_pixels(corners) * sharp * 16, -2e6, 2e6).astype(np.int32)
            tone = (np.clip(paint, 0, 1) * (1 - fade) + haze * fade).tolist()
            cv2.fillPoly(picture, [points], tone, cv2.LINE_AA, 4)
        return cv2.resize(picture, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    def mask(self, points):
        """Where one flat piece lies in the picture."""
        mask = np.zeros((HEIGHT, WIDTH), np.float32)
        pixels = np.clip(self.to_pixels(self.to_camera(points)) * 16, -2e6, 2e6).astype(np.int32)
        cv2.fillPoly(mask, [pixels], 1.0, cv2.LINE_AA, 4)
        return mask


# ---------- what is seen through the gate ----------

def river_view():
    """Soft golden haze, two lines of far trees, water, and dark roof space above."""
    rows, columns = grid(HEIGHT, WIDTH)
    down = smooth(380, 600, rows)[..., None]
    view = colour("E9C98A") * (1 - down) + colour("F0D8A0") * down
    for top, size, paint, seed in ((560, 16, "C9B27C", 1), (585, 14, "A9A06E", 2)):
        random = np.random.default_rng(seed)
        waves = sum(
            size / (i + 1) * np.sin(columns[0] * (0.012 * 1.9 ** i) + random.uniform(0, 6)) for i in range(5)
        )
        trees = smooth(-2, 3, rows - (top + waves)[None])[..., None]
        view = view * (1 - trees) + colour(paint) * trees
    water = smooth(612, 616, rows)[..., None]
    near = smooth(616, 760, rows)[..., None]
    view = view * (1 - water) + (colour("D9C48E") * (1 - near) + colour("7FA07C") * near) * water
    roof_space = smooth(330, 326, rows)[..., None]
    return view * (1 - roof_space) + colour("4A3824") * roof_space


# ---------- parts of the building and things in it ----------

def floor_boards(room, x0, x1, z0, z1):
    """Boards that run from left to right, each 0.45 m wide."""
    random = np.random.default_rng(2)
    paints = ("8A6034", "805930", "916639", "865D32")
    wide = 0.45
    for z in np.arange(z0, z1, wide):
        board = [(x0, 0, z), (x1, 0, z), (x1, 0, z + wide * 0.97), (x0, 0, z + wide * 0.97)]
        room.surface(board, paints[random.integers(4)], behind=40)
    room.surface([(x0, -0.02, z0), (x1, -0.02, z0), (x1, -0.02, z1), (x0, -0.02, z1)], "5E4426", behind=60)


def back_wall(room, x0, x1, top, z, paints, gate=None):
    """Upright boards across the view. gate = (x0, x1, bottom, top) of the opening."""
    random = np.random.default_rng(int(z * 10))
    wide = 0.5
    for x in np.arange(x0, x1, wide):
        open_here = gate and gate[0] < x + wide / 2 < gate[1]
        parts = [(0, gate[2]), (gate[3], top)] if open_here else [(0, top)]
        for low, high in parts:
            if high - low > 0.02:
                board = [(x, low, z), (x + wide * 0.96, low, z), (x + wide * 0.96, high, z), (x, high, z)]
                room.surface(board, paints[random.integers(len(paints))], behind=12)
        for low, high in parts:  # dark strip behind the gaps
            strip = [(x, low, z + 0.05), (x + wide, low, z + 0.05), (x + wide, high, z + 0.05), (x, high, z + 0.05)]
            room.surface(strip, "3C2C1C", behind=13)


def side_wall(room, x, z0, z1, top, paints):
    """Upright boards along the view."""
    random = np.random.default_rng(int(abs(x) * 10))
    wide = 0.6
    for z in np.arange(z0, z1, wide):
        board = [(x, 0, z), (x, 0, z + wide * 0.96), (x, top, z + wide * 0.96), (x, top, z)]
        room.surface(board, paints[random.integers(len(paints))], behind=6)


def roof_frame(room, x0, x1, z, eave, ridge):
    paint, thick = "6E5232", 0.3
    middle = (x0 + x1) / 2
    room.beam((x0, eave, z), (x1, eave, z), thick, paint)
    room.beam((x0, eave, z), (middle, ridge, z), thick, paint)
    room.beam((x1, eave, z), (middle, ridge, z), thick, paint)
    room.beam((middle, eave, z), (middle, ridge, z), thick * 0.8, paint)
    for side in (-1, 1):
        low = (middle + side * (x1 - x0) * 0.25, eave, z)
        room.beam(low, (middle, eave + (ridge - eave) * 0.55, z), thick * 0.6, paint)


def roof(room, x0, x1, z0, z1, eave, ridge):
    middle, boards = (x0 + x1) / 2, 9
    for edge in (x0, x1):
        def point(share, z):
            return edge + (middle - edge) * share, eave + (ridge - eave) * share + 0.2, z

        for i in range(boards):
            low, high = i / boards, (i + 1) / boards * 0.995
            board = [point(low, z0), point(high, z0), point(high, z1), point(low, z1)]
            room.surface(board, "7A5C38", behind=8, light=0.8 + 0.05 * (i % 2))


def boat_rack(room, x0, x1, z, heights, paints):
    """Two rowing boats above each other on a wooden rack."""
    for x in (x0, x1):
        room.box(x - 0.1, x + 0.1, 0, heights[-1] + 1.3, z - 0.8, z - 0.6, TIMBER)
        room.box(x - 0.1, x + 0.1, 0, heights[-1] + 1.3, z + 0.6, z + 0.8, TIMBER)
    for height in heights:
        room.box(x0 - 0.15, x1 + 0.15, height - 0.12, height, z - 0.8, z - 0.66, TIMBER)
        room.box(x0 - 0.15, x1 + 0.15, height - 0.12, height, z + 0.66, z + 0.8, TIMBER)
    for i, height in enumerate(heights):
        room.boat((x0 + x1) / 2, height, z, 4.0, paints[i % len(paints)], behind=-0.3)


def lantern(room, x, y, z):
    room.beam((x, y + 0.4, z), (x, y + 1.6, z), 0.03, "4A3826")
    room.box(x - 0.13, x + 0.13, y, y + 0.36, z - 0.13, z + 0.13, "D9A95A")
    room.box(x - 0.17, x + 0.17, y + 0.36, y + 0.42, z - 0.17, z + 0.17, "4F3D2A")
    room.box(x - 0.17, x + 0.17, y - 0.05, y, z - 0.17, z + 0.17, "4F3D2A")


def leaning_oars(room, x, z, count, lean):
    for i in range(count):
        foot = (x + i * 0.28, 0, z - 0.5)
        tip = (x + i * 0.28 + lean * 0.3, 2.7, z)
        room.beam(foot, tip, 0.06, "A98A58")
        room.beam(np.add(foot, np.subtract(tip, foot) * 0.78), tip, 0.16, "7F9068")


def rope_coil(room, x, z, radius):
    for ring in range(4):
        points = [
            (x + radius * np.cos(a), 0.06 + ring * 0.09, z + radius * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 15)
        ]
        for a, b in zip(points[:-1], points[1:]):
            room.beam(a, b, 0.1, "B79A66")


def fishing_net(room, x0, x1, y0, y1, z):
    count = 9

    def knot(across, down):
        sag = 0.5 * np.sin(np.pi * across) * (1 - down) * 0.8
        return x0 + (x1 - x0) * across, y1 - (y1 - y0) * down - sag, z

    for i in range(count + 1):
        share = i / count
        upright = [knot(share, v) for v in np.linspace(0, 1, 7)]
        level = [knot(t, share) for t in np.linspace(0, 1, 9)]
        for line in (upright, level):
            for a, b in zip(line[:-1], line[1:]):
                room.beam(a, b, 0.035, "A08C60")


def sail_cloth(room, x0, x1, y0, y1, z):
    folds = 16
    for i in range(folds):
        left = x0 + (x1 - x0) * i / folds
        right = x0 + (x1 - x0) * (i + 1) / folds
        piece = [
            (left, y0 + 0.12 * np.sin(i), z),
            (right, y0 + 0.12 * np.sin(i + 1), z),
            (right, y1 - 0.5 * np.sin(np.pi * (i + 1) / folds), z),
            (left, y1 - 0.5 * np.sin(np.pi * i / folds), z),
        ]
        room.surface(piece, colour("4E7A52") * (0.82 + 0.28 * np.sin(i * 1.9)), behind=-1)


def workbench(room, x0, x1, z):
    """0.9 m high and 0.8 m deep, with two small boxes on it."""
    room.box(x0, x1, 0.82, 0.9, z, z + 0.8, "9C7746")
    for x in (x0 + 0.15, x1 - 0.15):
        for depth in (0.1, 0.7):
            room.box(x - 0.06, x + 0.06, 0, 0.82, z + depth - 0.06, z + depth + 0.06, "7A5C38")
    room.box(x0 + 0.5, x0 + 0.95, 0.9, 1.12, z + 0.2, z + 0.45, "6F8A63")
    room.box(x0 + 1.3, x0 + 1.5, 0.9, 1.06, z + 0.3, z + 0.5, "8D8470")


def light_on_floor(picture, room, patches):
    """Evening light that falls through the openings onto the floor."""
    lit = np.zeros((HEIGHT, WIDTH), np.float32)
    for patch in patches:
        lit = np.maximum(lit, room.mask(patch))
    lit = cv2.GaussianBlur(lit, (0, 0), 9)[..., None]
    bright = np.clip(picture * 1.55 + colour("5A3C10") * 0.35, 0, 1)
    return picture + (bright - picture) * lit * 0.34 * 2


def boathouse():
    """Corner view: the river comes in through a gate at the left, a long green boarded wall runs away at the right."""
    room = Room(turn=-24)
    back = 24.0               # metres to the back wall
    left, right = -13.0, 17.0
    quay = 17.2               # where the floor ends and the water begins

    floor_boards(room, left, right, 2, quay)
    room.surface([(2.2, 0, quay), (right, 0, quay), (right, 0, back), (2.2, 0, back)], "8F6B3D", behind=30)
    room.surface([(left, -0.5, quay), (2.2, -0.5, quay), (2.2, -0.5, back), (left, -0.5, back)], "88A07A", behind=45)
    room.surface([(left, -0.5, quay), (2.2, -0.5, quay), (2.2, 0, quay), (left, 0, quay)], "5E4426", behind=20)
    room.box(left, 2.2, 0, 0.12, 17.0, 17.3, "7A5C38")

    back_wall(room, left, right, 10.0, back, GREEN_BOARDS, gate=(-8.6, 1.0, 0.0, 3.9))
    side_wall(room, left, 2, back, 10.0, GREEN_BOARDS)
    side_wall(room, right, 2, back, 10.0, GREEN_BOARDS)
    room.box(-8.9, 1.3, 3.9, 4.3, back - 0.3, back, TIMBER)
    for x in (-8.75, 1.15, 6.4, 11.6):
        room.box(x - 0.18, x + 0.18, -0.5, 7.6, back - 0.3, back, TIMBER)
    for z in (17.1, back - 0.3):
        roof_frame(room, left, right, z, 8.6, 12.2)
    roof(room, left, right, 4, back, 8.7, 12.3)
    room.boat(-3.4, -0.42, 20.3, 4.0, "9A8458", turn=18, behind=-2)
    for x in (-7.05, 2.4):
        room.box(x - 0.18, x + 0.18, 0, 8.6, 17.0, 17.4, TIMBER)

    boat_rack(room, 6.9, 11.2, back - 1.3, (0.5, 1.75), ("5F7F78", "9A8458"))
    room.beam((-7.2, 7.5, 17.1), (-3.6, 7.5, 17.1), 0.16, TIMBER)
    sail_cloth(room, -6.7, -4.0, 2.45, 7.7, 17.05)
    fishing_net(room, 2.0, 5.8, 3.6, 6.6, back - 0.4)
    leaning_oars(room, 3.0, back - 0.4, 4, 0.4)
    lantern(room, 4.4, 4.8, 17.2)
    lantern(room, -1.6, 5.2, 20.4)
    rope_coil(room, -4.2, 9.3, 0.42)
    room.beam((5.2, 0.06, 9.2), (3.4, 0.06, 8.6), 0.07, "A98A58")  # an oar on the floor
    rope_coil(room, 4.6, 8.7, 0.3)
    workbench(room, 12.2, 14.8, back - 1.6)

    picture = room.draw(river_view())
    return light_on_floor(picture, room, [
        [(-8, 0, 17), (0, 0, 17), (0.4, 0, 14.3), (-7.4, 0, 14.3)],
        [(-8.5, 0, 13.0), (-3.9, 0, 13.0), (-3.0, 0, 9.4), (-8, 0, 9.4)],
    ])


if __name__ == "__main__":
    cv2.imwrite(f"{OUT}/boathouse_model.png", np.clip(boathouse() * 255, 0, 255).astype(np.uint8))
