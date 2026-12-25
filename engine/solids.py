"""Turns flat shapes into solid 3D parts of an animal.

You give each part as a flat shape in picture pixels, and say how deep it lies. You get points in space with colours,
ready for a 3D scene. Depth is counted in scene units: 100 picture pixels are 1 unit. Depth 0 is the plane in which the
animal is cut open, minus is towards the viewer, plus is away.

Ways to make a part (all are methods of Solids):
    inflate   any flat shape, blown up like a cushion: skull, hip bone, organs, short bones
    loft      a long thing with an oval section: ribs, spines, gut
    pipe      a round pipe through points in space
    muscle    a belly of fibre bundles with pale tendons at its ends
    lay       a vessel that finds its own depth: it is laid on whatever is already there
    shell     the body itself: outer skin, thick cut edge, hollow inside
Build from the back to the front, because lay() can only lie on parts that were made before it.

Every point is put on its own line of sight (to_scene). Seen from the first camera, a part therefore covers exactly the
pixels of its flat shape, however deep it lies: the drawing decides what the viewer sees, depth only decides what is in
front and how things shift when the camera moves.
"""
import math

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.ndimage import minimum_filter1d, spline_filter
from scipy.sparse.linalg import spsolve

from engine.drawing import FINE, HEIGHT, WIDTH, fill, round_brush, spline

EYE = 5.4 / math.tan(math.radians(9. / 2))           # distance of the first camera: 9 degrees show the 10.8 units of the picture
NOTHING = 9.                                         # depth where there is no part yet


# ---------- small tools ----------

def linear(hex_colour):
    """'F5EFE4' -> three numbers the way a renderer counts light."""
    c = np.array([int(hex_colour[i:i + 2], 16) for i in (0, 2, 4)]) / 255.
    return to_linear(c)


def to_linear(c):
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def step(start, end, x):
    """0 before start, 1 after end, soft in between. start may be larger than end."""
    t = np.clip((np.asarray(x, float) - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, share):
    """Colour a with a share of colour b."""
    return a + (b - a) * np.asarray(share)[..., None]


_fields = {}


def noise(x, y, size, seed=0):
    """A soft random field, about -1 to 1. size = how large its blobs are, in pixels."""
    if seed not in _fields:
        _fields[seed] = spline_filter(np.random.default_rng(seed).normal(0, 1, (256, 256)), 3, mode="grid-wrap")
    where = [np.asarray(y, float) / size % 256, np.asarray(x, float) / size % 256]
    return map_coordinates(_fields[seed], where, order=3, mode="grid-wrap", prefilter=False) * .8


def grid(columns, rows, wrap=False):
    """Faces for points that lie in rows of so many columns. wrap joins the last column to the first (a pipe)."""
    i, j = np.meshgrid(np.arange(columns if wrap else columns - 1), np.arange(rows - 1))
    right = (i + 1) % columns
    return np.stack((j * columns + i, j * columns + right, (j + 1) * columns + right, (j + 1) * columns + i), -1).reshape(-1, 4)


def only_used(faces, points):
    """Which points the faces use, and the faces with new numbers for just those points."""
    used = np.unique(faces)
    new = np.full(points, -1)
    new[used] = np.arange(len(used))
    return used, new[faces]


def evenly(path, *columns, spacing=1.5):
    """Points along a path at even distances -> [points, each column stretched over the path, place on the path 0 to 1]"""
    p = np.asarray(path, float)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    n = max(int(length[-1] / spacing), 6)
    q = np.linspace(0, length[-1], n + 1)
    out = [np.stack([np.interp(q, length, p[:, i]) for i in range(p.shape[1])], 1)]
    for column in columns:
        column = np.atleast_1d(np.asarray(column, float))
        out.append(np.interp(q / length[-1], np.linspace(0, 1, len(column)), column))
    return out + [q / length[-1]]


def to_scene(points):
    """(picture x, picture y, depth) -> (x right, y away from the viewer, z up) in scene units, on the point's own line of sight."""
    points = np.asarray(points, float)
    x, y, depth = points[..., 0], points[..., 1], points[..., 2]
    further = 1 + depth / EYE                        # a point further away must lie further out to stay on the same pixel
    return np.stack(((x - WIDTH / 2) / 100 * further, depth, (HEIGHT / 2 - y) / 100 * further), -1)


# ---------- colours: functions of the place on a part ----------

IVORY, IVORY_LIGHT, IVORY_SHADE = linear("E4D7BD"), linear("EFE5D1"), linear("BC9D74")
FLESH, FLESH_LIGHT, FLESH_DARK, TENDON = linear("AE1616"), linear("DC4334"), linear("5E0C10"), linear("F6E0D2")
MUSCLE_EDGE, MUSCLE_BACK = linear("E8B7A6"), linear("7A2422")


def ivory(dim=1.):
    """Bone colour with soft spots."""
    def colour(x, y, *_):
        k = .5 + .35 * noise(x, y, 24, 5) + .25 * noise(x, y, 4, 6)
        c = mix(IVORY, IVORY_LIGHT, np.clip(k, 0, 1))
        c = mix(c, IVORY_SHADE, np.clip(.07 * noise(x, y, 9, 7) + .10 * noise(x, y, 1.6, 8), 0, .3))
        return c * dim
    return colour


def ivory_lines(dim=1., strength=.25):
    """Bone colour with fine lines along a loft."""
    base = ivory(dim)

    def colour(x, y, along, around):
        lines = noise(around * 9 + x[0], along * 9 + y[0], 1., 9)
        return mix(base(x, y), IVORY_SHADE * dim, np.clip(strength * lines, 0, .5))
    return colour


def spotted(dark, light, size, seed, balance=.5):
    """Two colours in soft spots, for organs."""
    def colour(x, y, *_):
        k = balance + .5 * noise(x, y, size, seed) + .2 * noise(x, y, size / 4, seed + 1)
        return mix(np.broadcast_to(linear(dark), (len(x), 3)), linear(light), np.clip(k, 0, 1))
    return colour


# ---------- the inside of the body ----------

class Outline:
    """A mask of the body (white inside, FINE times larger than the picture) that knows how far every place is from its edge."""

    def __init__(self, mask):
        if mask.shape != (HEIGHT * FINE, WIDTH * FINE):
            raise SystemExit(f"A mask must be {WIDTH * FINE} x {HEIGHT * FINE}, as drawing.mask() makes it, "
                             f"not {mask.shape[1]} x {mask.shape[0]}.")
        inside = mask > 127
        far = np.where(inside, distance_transform_edt(inside) - .5, .5 - distance_transform_edt(~inside))
        self.distance = gaussian_filter(far, 1.2) / FINE                      # picture pixels, plus is inside
        self.slope = np.gradient(self.distance)
        small = cv2.resize(np.clip(self.distance, 0, None).astype(np.float32), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        self._thickness = gaussian_filter(cv2.dilate(small, round_brush(17)), 5)

    @staticmethod
    def read(field, x, y):
        return map_coordinates(field, [np.asarray(y, float) * FINE, np.asarray(x, float) * FINE], order=1, mode="nearest")

    def thickness(self, x, y):
        """Half the width of the body near a place, in pixels."""
        return map_coordinates(self._thickness, [np.asarray(y) / 2, np.asarray(x) / 2], order=1, mode="nearest")

    def keep_inside(self, x, y, margin):
        """Pushes points that come nearer to the edge than margin back in."""
        for _ in range(3):
            push = np.clip(margin - self.read(self.distance, x, y), 0, 14)
            x = x + push * self.read(self.slope[1], x, y) * 2
            y = y + push * self.read(self.slope[0], x, y) * 2
        return x, y


class Solids:
    """Collects the parts of one animal."""

    def __init__(self, body, far_limbs, thin_skin, skin_picture, slim_snout):
        """body, far_limbs: masks. thin_skin: mask of sail and fins, which are flat inside instead of hollow.
        skin_picture: a picture (1920 x 1080, blue-green-red) with the colours of the living skin.
        slim_snout: (x1, x2), between these the cut edge gets narrow, so that it does not fill the snout."""
        self.parts = []
        self.vessels = {}                                                     # name: (points with depth, radius)
        self.nearest = np.full((HEIGHT, WIDTH), NOTHING, np.float32)          # depth of the front-most part at each pixel
        self.body = Outline(body)
        self.far_limbs = Outline(far_limbs)
        self.thin = gaussian_filter((thin_skin / 255.).astype(np.float32), 14)
        self.slim_snout = slim_snout
        self.skin = self._skin_colours(skin_picture)

    # ---- bookkeeping

    def add(self, name, points, faces, material, colours=None, fibres=None, line=.013, touch=True):
        """line = width of the dark outline in scene units, 0 for none. touch=False: vessels will not lie on this part.
        The material "line" marks a plain stand-in that only gives its outline."""
        points = np.asarray(points, np.float32)
        if colours is not None:
            colours = np.asarray(colours, np.float32)
        self.parts.append(dict(name=name, points=points, faces=np.asarray(faces, np.int32), material=material,
                               colours=colours, fibres=fibres, line=line))
        if touch and material != "line":
            self._remember_depth(points)

    def _remember_depth(self, points):
        x, y = np.round(points[:, 0]).astype(int), np.round(points[:, 1]).astype(int)
        ok = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
        depth = np.full_like(self.nearest, NOTHING)
        np.minimum.at(depth, (y[ok], x[ok]), points[ok, 2])
        brush = np.ones((3, 3), np.uint8)                                     # closes the gaps between points
        near_a_point = cv2.dilate((depth < 8).astype(np.uint8), brush) > 0
        depth = np.where(depth < 8, depth, np.where(near_a_point, cv2.erode(depth, brush), NOTHING))
        np.minimum(self.nearest, depth, out=self.nearest)

    def finished_parts(self):
        """The parts with their points in scene units, for packed.save_parts."""
        return [dict(part, points=to_scene(part["points"])) for part in self.parts]

    # ---- makers

    def inflate(self, name, shapes, depth=0., detail=4, roundness=1., highest=None, material="bone", colour=None,
                relief=None, holes=(), line=.013, margin=None, soft=1.):
        """A flat shape blown up into a rounded solid: thick where it is wide, thin where it is narrow.

        depth      of its middle: a number, or a function of (x, y)
        detail     points per pixel; 8 for the one thing the camera flies into
        roundness  1 = a long shape gets a round section, less is flatter
        highest    limit for the height, in units, so that wide shapes do not become balls
        colour     function (x, y, height, distance from the edge) -> colours
        relief     function (x, y, distance from the edge) -> extra height
        holes      shapes to cut out;  margin: stay at least this far inside the body
        """
        every = np.concatenate([np.asarray(shape) for shape in shapes])
        x0, y0 = np.floor(every.min(0)) - 3
        x1, y1 = np.ceil(every.max(0)) + 3
        w, h = int((x1 - x0) * detail) + 1, int((y1 - y0) * detail) + 1
        image = np.zeros((h * 2, w * 2), np.uint8)
        for shape in shapes:
            fill(image, np.asarray(shape) - (x0, y0), detail * 2)
        for hole in holes:
            fill(image, np.asarray(hole) - (x0, y0), detail * 2, 0)
        solid = image > 127
        edge = np.where(solid, distance_transform_edt(solid) - .5, .5 - distance_transform_edt(~solid))
        edge = gaussian_filter(edge, 2.4 * soft)[::2, ::2] / (detail * 2)     # distance to the edge in pixels, plus is inside
        row, column = np.mgrid[0:h, 0:w]
        x, y = x0 + column / detail, y0 + row / detail
        if margin is not None:
            edge = gaussian_filter(np.minimum(edge, self.body.read(self.body.distance, x, y) - margin), 1)
        inside = edge > 0
        if not inside.any():
            raise SystemExit(f"Nothing is left of '{name}': all of it is nearer than the margin to the skin of the body, or outside.")

        height = np.sqrt(2 * _cushion(inside, edge, detail)) * roundness / 100
        if highest:
            height = highest * np.tanh(height / highest)
        if relief is not None:
            height = height + relief(x, y, edge) * np.clip(height / .02, 0, 1)
        height = np.where(inside, np.maximum(height, 0), 0)

        # points just outside are pulled onto the edge, so the outline is smooth and not made of little steps
        slope_y, slope_x = np.gradient(edge, 1. / detail)
        steep = np.hypot(slope_x, slope_y) + 1e-6
        x = np.where(inside, x, x - edge * slope_x / steep)
        y = np.where(inside, y, y - edge * slope_y / steep)
        faces = grid(w, h)
        used, faces = only_used(faces[inside.ravel()[faces].any(1)], w * h)
        x, y, height, inside = x.ravel()[used], y.ravel()[used], height.ravel()[used], inside.ravel()[used]
        middle = depth(x, y) if callable(depth) else np.full(len(x), float(depth))
        colours = None if colour is None else colour(x, y, height, edge.ravel()[used])

        # front and back are the same shape; they share the points on the edge
        back = np.arange(len(used))
        back[inside] = len(used) + np.arange(inside.sum())
        points = np.r_[np.stack((x, y, middle - height), 1), np.stack((x, y, middle + height), 1)[inside]]
        faces = np.r_[faces, back[faces][:, ::-1]]
        if colours is not None:
            colours = np.r_[colours, colours[inside]]
        if relief is not None and line and detail >= 5:                       # fine relief would make the outline ragged
            self.add(name, points, faces, material, colours, line=0)
            self.inflate(name + "_line", shapes, depth, 3, roundness, highest, "line", holes=holes, line=line, margin=margin, soft=soft)
        else:
            self.add(name, points, faces, material, colours, line=line)

    def loft(self, name, path, half_width, half_depth, depth, material="bone", colour=None, sides=16, line=.012,
             spacing=1.5, squareness=2., margin=None, bulge=None):
        """A long solid along a path, with an oval section. half_width in pixels, half_depth and depth in units; each is
        a list of numbers spread over the path. squareness above 2 makes the section boxier. bulge(place) swells it."""
        p, a, b, depth, place = evenly(path, half_width, half_depth, depth, spacing=spacing)
        along = np.gradient(p, axis=0)
        along /= np.linalg.norm(along, axis=1)[:, None]
        side = np.stack((-along[:, 1], along[:, 0]), 1)
        around = np.linspace(0, 2 * math.pi, sides, endpoint=False)
        across, front = np.cos(around), np.sin(around)
        across = np.sign(across) * np.abs(across) ** (2 / squareness)
        front = np.sign(front) * np.abs(front) ** (2 / squareness)
        if bulge is not None:
            a, b = a * bulge(place), b * bulge(place)

        def ring(centre, i, size=1., extra_a=0., extra_b=0.):
            wide, deep = a[i] * size + extra_a, b[i] * size + extra_b
            return np.stack((centre[0] + side[i][0] * wide * across, centre[1] + side[i][1] * wide * across,
                             depth[i] - deep * front), 1)

        cap = np.linspace(0, math.pi / 2, 6)[:-1]
        rows = [ring(p[0] - along[0] * a[0] * .8 * math.cos(w), 0, math.sin(w), 1e-4, 1e-6) for w in cap]
        rows += [ring(p[i], i) for i in range(len(p))]
        rows += [ring(p[-1] + along[-1] * a[-1] * .8 * math.cos(w), -1, math.sin(w), 1e-4, 1e-6) for w in cap[::-1]]
        points = np.concatenate(rows)
        if margin is not None:
            points[:, 0], points[:, 1] = self.body.keep_inside(points[:, 0], points[:, 1], margin)
        place = np.repeat(np.r_[np.zeros(len(cap)), place, np.ones(len(cap))], sides)
        colours = None if colour is None else colour(points[:, 0], points[:, 1], place, np.tile(around, len(rows)))
        self.add(name, points, grid(sides, len(rows), True), material, colours, line=line)

    def pipe(self, name, points, radius, material, colour=None, sides=18, line=.012, touch=True):
        """A round pipe through points (x, y, depth). radius in pixels, one number or one per point."""
        p = np.array(points, float)
        p[:, 2] *= 100
        radius = np.broadcast_to(np.asarray(radius, float), (len(p),))
        along = np.gradient(p, axis=0)
        along /= np.linalg.norm(along, axis=1)[:, None] + 1e-9
        side = np.cross(along[0], (.3, .5, .8))
        side /= np.linalg.norm(side)
        turn = np.linspace(0, 2 * math.pi, sides, endpoint=False)

        def ring(centre, direction, r):
            return centre + r * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * np.cross(direction, side))

        cap = np.linspace(0, math.pi / 2, 5)[:-1]
        rows = [ring(p[0] - along[0] * radius[0] * math.cos(w), along[0], radius[0] * math.sin(w) + 1e-4) for w in cap]
        for i in range(len(p)):                                               # carry the side along, so the pipe does not twist
            side = side - along[i] * (side @ along[i])
            side /= np.linalg.norm(side)
            rows.append(ring(p[i], along[i], radius[i]))
        rows += [ring(p[-1] + along[-1] * radius[-1] * math.cos(w), along[-1], radius[-1] * math.sin(w) + 1e-4) for w in cap[::-1]]
        out = np.concatenate(rows)
        out[:, 2] /= 100
        colours = None if colour is None else np.broadcast_to(colour, out.shape)
        self.add(name, out, grid(sides, len(rows), True), material, colours, line=line, touch=touch)

    def muscle(self, name, path, half_width, height, depth, seed=0, tendons=(.09, .09), dim=1., outline=None, margin=9.,
               bundles=None, pale_edge=.75, line=.016):
        """One muscle: a rounded belly of fibre bundles that run its whole length, with a pale tendon at both ends.

        half_width in pixels, height and depth of its base in units, each spread over the path. tendons = how much of the
        length is pale at the start and at the end. outline = the body part it must stay in, the body if left out.
        """
        outline = outline or self.body
        p, half, height, depth, place = evenly(spline(path, 20), half_width, height, depth, spacing=.9)
        along = np.gradient(p, axis=0)
        along /= np.linalg.norm(along, axis=1)[:, None]
        along = np.stack((gaussian_filter1d(along[:, 0], 6), gaussian_filter1d(along[:, 1], 6)), 1)
        side = np.stack((-along[:, 1], along[:, 0]), 1)
        rng = np.random.default_rng(seed + 100)
        widest, length = half.max(), len(p) * .9

        # a = place across the muscle, -1 to 1, with more points near the edges; s = place along it
        columns = int(np.clip(widest * 2 * 2.6, 40, 170))
        across = np.sin(np.linspace(-1, 1, columns) * math.pi / 2 * .97) / math.sin(math.pi / 2 * .97)
        a, s = np.meshgrid(across, place)

        # bundles of uneven width that wander a little; u = place inside a bundle, -1 to 1
        count = bundles or max(int(widest * 2 / 4.4), 5)
        borders = np.cumsum(np.r_[0, rng.uniform(.55, 1.5, count)])
        borders = borders / borders[-1] * 2 - 1
        wander = .05 * np.sin(s * 5 + rng.uniform(0, 6)) + .022 * np.sin(s * 14 + a * 3)
        q = np.clip(a + wander * (1 - a * a), -.9999, .9999)
        bundle = np.clip(np.searchsorted(borders, q.ravel(), "right") - 1, 0, count - 1).reshape(q.shape)
        u = (q - borders[bundle]) / (borders[bundle + 1] - borders[bundle]) * 2 - 1
        bundle_width = (borders[bundle + 1] - borders[bundle]) * count / 2
        bundle_dome = np.sqrt(np.clip(1 - u * u * .97, 0, 1))
        fine = np.cos(u * 5 + bundle * 2.1) * .5 + .5

        dome = (1 - np.abs(a) ** 2.4) ** .55
        w = half[:, None]
        rib = .0052 * bundle_width * (bundle_dome - .55) * np.minimum(w * 2 / count, 4) / 1.6
        rib = (rib + rng.normal(0, .004, count)[bundle]) * np.clip(dome * 1.6, 0, 1) * step(0, .06, s) * step(1, .94, s)
        up = height[:, None] * dome + rib
        x, y = p[:, 0:1] + side[:, 0:1] * a * w, p[:, 1:2] + side[:, 1:2] * a * w
        x, y = outline.keep_inside(x, y, margin)

        # each bundle a little different, dark between them, pale at the borders and the tendons
        tone = rng.normal(0, 1, count)[bundle]
        light = .52 + .20 * tone + .20 * fine + .10 * noise(x, y, 14, seed + 40)
        colour = mix(np.broadcast_to(FLESH, a.shape + (3,)), FLESH_LIGHT, np.clip(light, 0, .9))
        colour = mix(colour, FLESH_DARK, np.clip(.62 * np.abs(u) ** 7 + .08 * (tone < -.8), 0, 1))
        colour = mix(colour, MUSCLE_EDGE, pale_edge * step(.90, .985, np.abs(a)))
        for share, from_end in zip(tendons, (s, 1 - s)):
            pale = (share * (.8 + .5 * rng.uniform(0, 1, count) ** 1.5))[bundle] + .015 * np.sin(a * 9 + seed)
            if share > 0:
                colour = mix(colour, TENDON, .92 * (1 - step(pale * .45, pale * 1.7, from_end)))

        # a plain back side; the ends stay open, they are narrow and lie under other parts
        under = np.linspace(0, columns - 1, 12).astype(int)[::-1]
        rows = len(place)
        front = np.stack((x, y, depth[:, None] - up), -1)
        behind = np.stack((x[:, under], y[:, under], np.broadcast_to(depth[:, None] + .04, (rows, 12))), -1)
        points = np.concatenate((front, behind), 1).reshape(-1, 3)
        colours = np.concatenate((colour, np.broadcast_to(MUSCLE_BACK, (rows, 12, 3))), 1).reshape(-1, 3) * dim
        n = columns + 12
        fibres = np.stack((np.concatenate((a * widest / 100 * .55 + seed, a[:, under] + seed), 1),
                           np.repeat(place[:, None] * length / 190, n, 1)), -1).reshape(-1, 2)
        self.add(name, points, grid(n, rows, True), "muscle", colours, fibres, line)

    def lay(self, name, path, radius, material, line=.011, smooth=9, start_depth=None, save_as=None):
        """A vessel laid on whatever is under it. radius in pixels, one number per point of the path.

        smooth       points over which it bridges a gap instead of following it down
        start_depth  (depth, from, to): it comes out of this depth and has reached the surface between these shares of its way
        save_as      remember its line under this name, for the small lights that run along the vessels
        """
        p = np.asarray(path, float)
        r = np.asarray(radius, float)
        around = ((0, 0), (.6, 0), (-.6, 0), (0, .6), (0, -.6))
        depth = np.min([map_coordinates(self.nearest, [p[:, 1] + dy * r, p[:, 0] + dx * r], order=0, mode="nearest")
                        for dx, dy in around], 0)
        depth = np.where(depth > 8, 0, depth)
        depth = minimum_filter1d(depth, 2 * int(smooth) + 1, mode="nearest")
        depth = gaussian_filter1d(depth, smooth, mode="nearest") - .75 * r / 100
        if start_depth is not None:
            deep, start, end = start_depth
            depth = deep + (depth - deep) * step(start, end, np.linspace(0, 1, len(p)))
        points = np.c_[p, depth]
        self.pipe(name, points, r, material, None, 22, line, touch=False)
        if save_as:
            self.vessels[save_as] = (points, r)

    # ---- the opened body

    def _skin_colours(self, picture):
        """The colours of the living skin, spread out softly. Only places inside the animal count, so no background creeps in."""
        colour = picture[:, :, ::-1].astype(np.float32) / 255
        small = [cv2.resize(o.distance.astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) > 3 for o in (self.body, self.far_limbs)]
        inside = (small[0] | small[1]).astype(np.float32)
        weight = gaussian_filter(inside, 7) + 1e-3
        return to_linear(np.stack([gaussian_filter(colour[..., i] * inside, 7) / weight for i in range(3)], -1))

    def _edge_width(self, outline, x, y):
        """Half the thickness of the cut edge in pixels: wide on the trunk, narrow on limbs, sail and snout."""
        r = np.clip(.25 * outline.thickness(x, y), 2.6, 9.4)
        r = r + (5.2 - r) * step(.35, .8, outline.read(self.thin, x, y)) * (r > 5.2)
        r = r + (3.6 - r) * step(*self.slim_snout, x) * (r > 3.6)
        return r * (1 + .15 * noise(x, y, 50, 71) + .07 * noise(x, y, 17, 72))

    def shell(self, name, outline, depth=0., dim=1., deepest=.72):
        """The body as a bowl that is open to the viewer: outer skin, a thick round cut edge, and a dark warm hollow inside.
        deepest = how deep the hollow may get. Made in two parts: the fine edge, and the plain inside with fewer points."""
        field = outline.distance
        rows, columns = np.where(field > 0)
        top, bottom = max(rows.min() - 4, 0), rows.max() + 5
        left, right = max(columns.min() - 4, 0), min(columns.max() + 5, field.shape[1])
        for part, every in (("edge", 1), ("inside", 3)):
            d = field[top:bottom:every, left:right:every]
            row, column = np.mgrid[top:bottom:every, left:right:every]
            x, y = column / 2., row / 2.
            near = np.clip(d, 0, None)                                        # pixels from the outline
            r = self._edge_width(outline, x, y)
            thin = step(.25, .8, outline.read(self.thin, x, y)) if deepest > .5 else 0 * x
            wide = outline.thickness(x, y)

            # depth: a round edge, then a hollow that is deep where the body is wide and flat in sail and fins
            deep = np.minimum(deepest, .011 * wide + .05) * (1 - thin) + .15 * thin
            bend = np.clip(wide * .8, 6, 62) * (1 - thin) + 26 * thin
            edge = -r / 100 * np.sqrt(np.clip(1 - (near / r - 1) ** 2, 0, 1))
            e = np.clip((near - 1.55 * r) / bend, 0, 1)
            z = np.where(near < 2 * r, edge, 0) + deep * np.sqrt(np.clip(1 - (1 - e) ** 2, 0, 1)) + .012 * noise(x, y, 30, 3) * e

            use = (d > -1.) & (d < 33) if part == "edge" else d > 16
            faces = grid(d.shape[1], d.shape[0])
            faces = faces[(d.ravel()[faces] > 0).any(1) & use.ravel()[faces].all(1)]
            used, faces = only_used(faces, d.size)
            outside = d <= 0
            slope_x, slope_y = outline.read(outline.slope[1], x, y), outline.read(outline.slope[0], x, y)
            steep = np.hypot(slope_x, slope_y) + 1e-6
            x = np.where(outside, x - d * slope_x / steep, x)
            y = np.where(outside, y - d * slope_y / steep, y)

            # colours from the outside in: dark rim, skin, cream cut edge, pink lining, dark hollow
            t = near / (2 * r)
            skin = np.stack([map_coordinates(self.skin[..., i], [y, x], order=1, mode="nearest") for i in range(3)], -1)
            hollow = mix(np.broadcast_to(linear("51291F"), x.shape + (3,)), linear("6B2A22"), thin * .8)
            hollow = mix(hollow, linear("7A3A2C"), np.clip(.25 * noise(x, y, 40, 11) + .12 * noise(x, y, 9, 12), 0, .5))
            border = .40 + .06 * noise(x, y, 23, 13)
            colour = mix(skin * .95, linear("F8E6C6"), step(border, border + .10, t))
            colour = mix(colour, linear("DE8F7C"), step(.70, .84, t + .04 * noise(x, y, 12, 14)))
            colour = mix(colour, linear("7E2A24"), step(.90, 1.04, t))
            colour = mix(colour, hollow, step(1.05, 1.6, t))
            colour = mix(linear("3B1512"), colour, step(.8, 1.5, near)) * dim

            # where the two parts overlap, each dips a little under the other, so no seam shows
            under = .03 * (step(24, 32, near) if part == "edge" else step(24, 17, near))
            z = np.where(outside, 0, z) + under + depth
            points = np.stack((x, y, z), -1).reshape(-1, 3)[used]
            self.add(f"{name}_{part}", points, faces, "shell", colour.reshape(-1, 3)[used], line=0)


def _cushion(inside, edge, detail):
    """A field that is 0 at the edge and bends by the same amount everywhere, like a cushion under even pressure.
    The square root of twice this field is an exact half circle over a long shape, and a slightly flat ball over a round one."""
    index = np.full(inside.shape, -1)
    count = inside.sum()
    index[inside] = np.arange(count)
    rows, columns, values = [np.arange(count)], [np.arange(count)], [np.full(count, 4.)]
    i, j = np.where(inside)
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        neighbour = index[i + di, j + dj]
        ok = neighbour >= 0
        rows.append(np.arange(count)[ok])
        columns.append(neighbour[ok])
        values.append(np.full(ok.sum(), -1.))
    system = sparse.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), (count, count))
    u = np.zeros(inside.shape)
    u[inside] = spsolve(system, np.full(count, 1. / detail ** 2))
    # the solution has small steps along the edge; divide by the distance to the edge, smooth that, multiply again
    weight = gaussian_filter(inside.astype(float), 1.6)
    ratio = np.where(inside, u / np.maximum(edge, .6 / detail), 0)
    return np.clip(edge, 0, None) * gaussian_filter(ratio, 1.6) / np.maximum(weight, 1e-3)
