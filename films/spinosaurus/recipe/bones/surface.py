"""Turns a rule into a clean 3D surface. The rule is a function of points (n, 3) that gives the distance to the surface: below
zero inside the solid, above zero outside. That is the easy way to describe shapes such as struts that melt together."""
import numpy as np


def _in_pieces(rule, points, size=2_000_000):
    return np.concatenate([rule(points[i:i + size]) for i in range(0, len(points), size)])


def direction(rule, points, reach=.004):
    """The way out of the solid at each point; its length is how fast the distance grows."""
    out = []
    for axis in np.eye(3, dtype=np.float32):
        out.append(_in_pieces(rule, points + reach * axis) - _in_pieces(rule, points - reach * axis))
    return np.stack(out, -1) / (2 * reach)


def surface(rule, low, high, gap, polish=3):
    """The surface inside the box from low to high, with a point about every gap -> points, faces with four corners.

    Method (surface nets): look at the corners of small cubes; a cube with corners inside and outside holds a piece of the
    surface and gets one point; cubes that share an edge which crosses the surface are joined by a face. At the end the
    points are moved onto the exact surface, polish times.
    """
    axes = [np.arange(a, b + gap, gap, dtype=np.float32) for a, b in zip(low, high)]
    distance = np.empty([len(axis) for axis in axes], np.float32)
    for i in range(0, len(axes[0]), 8):                                       # in slabs, to save memory
        slab = np.stack(np.meshgrid(axes[0][i:i + 8], axes[1], axes[2], indexing="ij"), -1)
        distance[i:i + 8] = _in_pieces(rule, slab.reshape(-1, 3)).reshape(slab.shape[:3])
    inside = distance < 0

    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    nx, ny, nz = inside.shape
    count = sum(inside[a:nx - 1 + a, b:ny - 1 + b, c:nz - 1 + c].astype(np.uint8) for a, b, c in corners)
    cubes = np.argwhere((count > 0) & (count < 8))
    number = np.full(count.shape, -1, np.int32)
    number[tuple(cubes.T)] = np.arange(len(cubes))

    # each point: the average of the places where the edges of its cube cross the surface
    total, crossings = np.zeros((len(cubes), 3), np.float32), np.zeros(len(cubes), np.float32)
    for corner in corners:
        for axis in range(3):
            if corner[axis]:
                continue
            other = list(corner)
            other[axis] = 1
            a, b = distance[tuple((cubes + corner).T)], distance[tuple((cubes + other).T)]
            crosses = (a < 0) != (b < 0)
            place = np.repeat(np.array([corner], np.float32), len(cubes), 0)
            place[:, axis] = np.where(crosses, a / np.where(crosses, a - b, 1), 0)
            total += place * crosses[:, None]
            crossings += crosses
    points = (np.array(low, np.float32) + (cubes + total / crossings[:, None]) * gap).astype(np.float32)

    faces = []
    for axis in range(3):
        u, v = [(1, 2), (2, 0), (0, 1)][axis]
        here, there = [slice(None)] * 3, [slice(None)] * 3
        here[axis], there[axis] = slice(0, -1), slice(1, None)
        edges = np.argwhere(inside[tuple(here)] != inside[tuple(there)])
        whole = (edges[:, u] > 0) & (edges[:, v] > 0) & (edges[:, u] < inside.shape[u] - 1) & (edges[:, v] < inside.shape[v] - 1)
        edges = edges[whole]

        def cube(du, dv):
            at = edges.copy()
            at[:, u] += du
            at[:, v] += dv
            return number[tuple(at.T)]
        four = np.stack((cube(-1, -1), cube(0, -1), cube(0, 0), cube(-1, 0)), 1)
        turn = ~inside[tuple(here)][tuple(edges.T)]
        four[turn] = four[turn][:, ::-1]
        faces.append(four)

    for _ in range(polish):
        way = direction(rule, points)
        off = _in_pieces(rule, points) / (way * way).sum(-1).clip(.05)
        points = points - off.clip(-gap, gap)[:, None] * way * .9
    return points, np.concatenate(faces)


def keep(wanted, points, faces):
    """Only the faces whose points are all wanted -> which points stay, the new points, the new faces"""
    faces = faces[wanted[faces].all(1)]
    used = np.unique(faces)
    new = np.full(len(points), -1)
    new[used] = np.arange(len(used))
    return used, points[used], new[faces]


class Relief:
    """Smooth random numbers in space, about 1 in size, one bump per unit of length."""

    def __init__(self, seed, size=64):
        self.size = size
        self.numbers = np.random.default_rng(seed).standard_normal((size, size, size)).astype(np.float32)

    def __call__(self, points):
        corner = np.floor(points)
        t = points - corner
        t = t * t * (3 - 2 * t)
        corner = corner.astype(np.int64)
        total = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    weight = np.prod([t[:, k] if far else 1 - t[:, k] for k, far in enumerate((a, b, c))], 0)
                    total = total + weight * self.numbers[tuple((corner + (a, b, c)).T % self.size)]
        return total * 1.7
