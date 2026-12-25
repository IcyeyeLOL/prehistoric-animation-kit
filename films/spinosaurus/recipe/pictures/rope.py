"""A coil of rope drawn in code: one twisted rope of three strands, with light, dark gaps and a shadow.

Painted rope came out as a tangle. A coil is simple geometry, so it is worked out here point by point:
the middle line of the rope, then its round surface, then every surface point is drawn from far to near.
"""
import cv2
import numpy as np

from helpers import blur, colour, grid, smooth

FULL_TURN = 2 * np.pi
SHARP = 4                              # drawn at four times the size, then made smaller
RADIUS = 7.0                           # half thickness of the rope in pixels
CENTRE_X, CENTRE_Y = 1752.0, 1024.0    # middle of the coil in the picture
FLAT, UPRIGHT = 0.34, 0.94             # how much a depth and a height count on the screen (view from slightly above)
BOX_X, BOX_Y, BOX_WIDTH, BOX_HEIGHT = 1540, 930, 340, 150   # the part of the picture that is drawn anew


def winding(radius_from, radius_to, height_from, height_to, angle_from, angle_to):
    """Middle line of a winding. Small waves keep it from looking like a machine part."""
    angle = np.linspace(angle_from, angle_to, int(900 * abs(angle_to - angle_from) / 6.28))
    share = np.linspace(0, 1, len(angle))
    wave = 1.3 * np.sin(2 * angle + radius_from) + 0.8 * np.sin(3 * angle + height_from)
    radius = radius_from + (radius_to - radius_from) * share + wave
    height = height_from + (height_to - height_from) * share
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), height], 1)


def curve_through(points, steps=60):
    """A soft curve through some points."""
    points = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    pieces = [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
        for a, b, c, d in zip(points, points[1:], points[2:], points[3:])
    ]
    return np.vstack(pieces)


def sink(line, start, end, height):
    """Let one end of a line go down to another height."""
    t = np.linspace(0, 1, len(line))
    line = line.copy()
    line[:, 2] += (height - line[:, 2]) * (smooth(start, end, t) if end > start else 1 - smooth(end, start, t))
    return line


def middle_lines():
    """All windings: three layers, the top one running inwards, the outer one running out as the loose end."""
    r = RADIUS
    start = np.deg2rad(100)
    end = np.array([
        (CENTRE_X + 87 * np.cos(start), 87 * np.sin(start) * FLAT + CENTRE_Y, r),
        (1700, 1057, r), (1660, 1060, r), (1618, 1058, r), (1583, 1049, r), (1560, 1035, r),
    ])
    end = np.stack([end[:, 0] - CENTRE_X, (end[:, 1] - CENTRE_Y) / FLAT, end[:, 2]], 1)
    top = winding(87.2, 44.4, 5 * r, 5 * r, start + 0.6, start + 0.6 + 3 * FULL_TURN)
    top = sink(sink(top, 0.07, 0, 3 * r), 0.94, 1.0, 3 * r)
    outer = sink(winding(88, 87, r, r, start - 2 * FULL_TURN, start), 0.58, 0.42, 3 * r)
    return [
        winding(44, 46, r, r, 0, FULL_TURN),
        winding(45, 44, 3 * r, 3 * r, 0, FULL_TURN),
        top,
        winding(73, 73, 3 * r, 3 * r, 0, FULL_TURN),
        winding(59, 59, 3 * r, 3 * r, 0, FULL_TURN),
        winding(87, 88, 3 * r, 3 * r, 0, FULL_TURN),
        np.vstack([outer, curve_through(end)]),
    ]


def surface_points(line, is_last):
    """Points on the round surface: screen x, screen y, nearness, light, whether it is the bound end."""
    line = line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-3]]
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    along = np.arange(0, length[-1], 0.17)
    line = np.stack([np.interp(along, length, line[:, i]) for i in range(3)], 1)
    direction = np.gradient(line, axis=0)
    direction[:, 2] = 0
    direction /= np.linalg.norm(direction, axis=1)[:, None] + 1e-9
    sideways = np.stack([-direction[:, 1], direction[:, 0], 0 * direction[:, 0]], 1)
    radius = RADIUS * np.ones(len(along))
    if is_last:  # round off the end
        radius = RADIUS * np.sqrt(np.clip(1 - np.clip((along - along[-1] + 3) / 3.2, 0, 1) ** 2, 0, 1))
    bound = is_last & (along > along[-1] - 10) & (along < along[-1] - 3)

    points = []
    for angle in np.linspace(0, FULL_TURN, 230, endpoint=False):
        normal = sideways * np.cos(angle) + np.float32([0, 0, 1]) * np.sin(angle)
        seen = normal[:, 1] * UPRIGHT + normal[:, 2] * FLAT > -0.02
        strand = (3 * angle / FULL_TURN + along / 13.5) % 1  # three strands, one twist every 40 pixels
        bump = np.sqrt(np.clip(1 - 0.85 * (2 * strand - 1) ** 2, 0, 1))
        place = line + normal * (radius * (0.90 + 0.10 * bump))[:, None]
        sun = np.clip(normal @ np.float32([-0.62, -0.18, 0.76]), -1, 1)
        light = (0.60 + 0.40 * sun) * (0.80 + 0.20 * bump + 0.10 * (0.5 - strand))
        light = np.where(np.minimum(strand, 1 - strand) < 0.075, light * 0.74, light)  # groove between strands
        light = light * (0.80 + 0.20 * np.clip(place[:, 2] / (5 * RADIUS), 0, 1))
        points.append(np.stack([
            (place[:, 0] + CENTRE_X) * SHARP,
            (CENTRE_Y + place[:, 1] * FLAT - place[:, 2] * UPRIGHT) * SHARP,
            place[:, 1] * UPRIGHT + place[:, 2] * FLAT,
            light,
            bound + 0.0,
        ], 1)[seen])
    return np.vstack(points)


def draw_coil(o):
    """The picture with shadow and coil."""
    height, width = o.shape[:2]
    rows, columns = grid(height, width)
    lines = middle_lines()
    points = np.vstack([surface_points(line, i == len(lines) - 1) for i, line in enumerate(lines)])
    x = np.round(points[:, 0] - BOX_X * SHARP).astype(int)
    y = np.round(points[:, 1] - BOX_Y * SHARP).astype(int)
    inside = (x >= 0) & (x < BOX_WIDTH * SHARP) & (y >= 0) & (y < BOX_HEIGHT * SHARP)
    points, x, y = points[inside], x[inside], y[inside]
    order = np.argsort(points[:, 2], kind="stable")  # far points first, near ones over them
    near = np.full((BOX_HEIGHT * SHARP, BOX_WIDTH * SHARP), -1e3, np.float32)
    light = np.zeros_like(near)
    bound = np.zeros_like(near)
    near[y[order], x[order]] = points[order, 2]
    light[y[order], x[order]] = points[order, 3]
    bound[y[order], x[order]] = points[order, 4]

    cover = cv2.morphologyEx(np.float32(near > -900), cv2.MORPH_CLOSE, np.ones((3, 3)))
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    gap = np.float32(cv2.dilate(near, small) - near > 5.0) * cover  # a jump in nearness: one winding over another
    edge = np.maximum(gap, cover - cv2.erode(cover, large))

    light = np.clip(light, 0, 1.1)
    shades = [colour(code) for code in ("5A3014", "8E5626", "BC8143", "DDAE6A")]
    paint = np.stack([np.interp(light, [0.25, 0.5, 0.75, 1.05], [shade[c] for shade in shades]) for c in range(3)], 2)
    binding = colour("D8B27A") * (0.45 + 0.6 * light[..., None])
    paint = paint + bound[..., None] * (binding - paint) * 0.7
    paint = paint * (1 - 0.85 * edge[..., None]) + colour("4E2810") * 0.85 * edge[..., None]
    paint = np.where(cover[..., None] > 0, paint, 0)

    def shrink(picture):
        return cv2.resize(np.float32(picture), (BOX_WIDTH, BOX_HEIGHT), interpolation=cv2.INTER_AREA)

    small_cover = blur(shrink(cover), 0.55)
    small_paint = blur(shrink(paint * cover[..., None]), 0.55)
    box = np.s_[BOX_Y:BOX_Y + BOX_HEIGHT, BOX_X:BOX_X + BOX_WIDTH]
    full = np.zeros((height, width), np.float32)
    full[box] = small_cover
    dimmer = smooth(1950, 1560, columns)[box][..., None] * 0.12 + 0.88  # less light towards the right

    foot = np.zeros((height, width), np.float32)
    cv2.ellipse(foot, (int(CENTRE_X), int(CENTRE_Y - 1)), (95, 33), 0, 0, 360, 1.0, -1)
    foot = np.maximum(foot, full * np.float32(columns < 1700))
    shadow = np.maximum(
        0.62 * blur(np.roll(foot, (5, 12), (0, 1)), 7), 0.55 * blur(np.roll(foot, (3, 4), (0, 1)), 2.5)
    )
    o = o * (1 - shadow[..., None] * (1 - np.float32((0.40, 0.46, 0.56))) * 0.95)
    small_cover = np.clip(small_cover, 0, 1)[..., None]
    o[box] = o[box] * (1 - small_cover) + small_paint * dimmer
    return np.clip(o, 0, 1)
