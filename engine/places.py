"""Painted places behind a 3D subject, and the camera geometry they need.

A flat painting behind a moving 3D animal gives the trick away at once. Two cures:
    folded_place   the painting is folded into a floor and a back wall; when the camera flies, both move differently
    hung_wall      the painting hangs as one wall some way behind the subject
Pictures are arrays of 1080 x 1920 x 3 in blue, green, red order (the way cv2 reads them).
"""
import functools
import math
from typing import NamedTuple

import cv2
import numpy as np

from engine import camera

W, H = 1920, 1080                                    # size of the finished film
f32 = np.float32
YY, XX = np.mgrid[0:H, 0:W].astype(f32)              # row and column of every pixel


class View(NamedTuple):
    """A camera at one moment. right, up and forward are directions of length 1."""
    position: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    half_height: float                               # half the picture height, seen at a distance of 1


# ---------- small helpers

def smooth_step(start, end, x):
    """0 before start, 1 after end, soft in between. Works backwards too when end is smaller than start."""
    k = np.clip((x - start) / (end - start), 0, 1)
    return k * k * (3 - 2 * k)


def to_linear(colour):
    """Screen values (0 to 1) to amounts of light. Edges and shadows must be mixed as light, or they turn dark and dirty."""
    return np.where(colour <= .04045, colour / 12.92, ((colour + .055) / 1.055) ** 2.4).astype(f32)


def to_screen(light):
    """Amounts of light back to screen values (0 to 1)."""
    return np.where(light <= .0031308, light * 12.92, 1.055 * np.clip(light, 1e-9, None) ** (1 / 2.4) - .055).astype(f32)


def read(file):
    """A picture with all its channels. Stops with the file name when it is missing."""
    picture = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise SystemExit(f"Picture is missing or broken: {file}")
    return picture


@functools.lru_cache(4)
def read_place(file):
    """A painted place without its see-through channel. Kept in memory, because every frame needs it again."""
    return read(file)[..., :3]


# ---------- camera geometry

def view_at(keys, seconds):
    """The camera of a path at one moment, as a position and three directions."""
    spot, turn, height, distance, lens = camera.pose(keys, seconds)
    turn = math.radians(turn)
    height = math.radians(height)
    outward = np.array([math.sin(turn) * math.cos(height), -math.cos(turn) * math.cos(height), math.sin(height)])
    right = np.cross(-outward, [0, 0, 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, -outward)
    return View(np.array(spot, float) + distance * outward, right, up, -outward, math.tan(math.radians(lens) / 2))


def rays(view):
    """The direction every pixel looks in, as three pictures (x, y and z part)."""
    x = (XX - W / 2 + .5) / (H / 2) * view.half_height
    y = -(YY - H / 2 + .5) / (H / 2) * view.half_height
    return [(view.forward[i] + x * view.right[i] + y * view.up[i]).astype(f32) for i in range(3)]


def seen_from(view, x, y, z):
    """The pixel (column, row) on which a camera sees each scene point. x, y, z are whole pictures."""
    offset = [x - view.position[0], y - view.position[1], z - view.position[2]]

    def along(direction):
        return offset[0] * direction[0] + offset[1] * direction[1] + offset[2] * direction[2]

    depth = np.maximum(along(view.forward), 1e-3)
    column = (along(view.right) / depth / view.half_height * H / 2 + W / 2 - .5).astype(f32)
    row = (-along(view.up) / depth / view.half_height * H / 2 + H / 2 - .5).astype(f32)
    return column, row


def on_screen(view, point):
    """The place (x, y) in the picture where a camera sees one scene point. Labels are pinned with this."""
    offset = np.array(point) - view.position
    depth = offset @ view.forward
    x = float(offset @ view.right / depth / view.half_height * H / 2 + W / 2)
    y = float(-(offset @ view.up) / depth / view.half_height * H / 2 + H / 2)
    return x, y


def enlargement(columns, rows):
    """How many times the painting is enlarged in the middle of the picture."""
    y, x = H // 2, W // 2
    step = np.hypot(columns[y, x + 40] - columns[y, x - 40], rows[y, x + 40] - rows[y, x - 40]) / 80
    return float(1 / max(1e-3, step))


def soft(picture, radius):
    """Blur, like a lens focused on the subject in front. Radii under 0.4 pixel are left out: nobody can see them."""
    if radius < .4:
        return picture
    return cv2.GaussianBlur(picture, (0, 0), radius)


# ---------- the two kinds of place

DRAWN_FROM = [0, [0, 0, 0], 0, 0, 68.61, 9]          # the drawing's own view: every folded painting is made for it


def folded_place(painting, keys, seconds, floor, wall, moving_water=None):
    """A painting folded into a floor (z = floor) and a back wall (y = wall), seen by the camera at a moment.

    The painting is taken as the view from DRAWN_FROM, so there it looks exactly as painted. On the line where floor
    and wall meet, the painting should also change from ground to background.
    moving_water: a function that takes the painting and gives it back with its water moved, or None.
    """
    first = view_at([DRAWN_FROM], 0)
    now = view_at(keys, seconds)
    direction = rays(now)
    eye = now.position
    to_floor = np.where(direction[2] < -1e-5, (floor - eye[2]) / np.minimum(direction[2], -1e-5), 1e9)
    to_wall = (wall - eye[1]) / np.maximum(direction[1], 1e-3)
    reach = np.minimum(to_floor, to_wall)
    columns, rows = seen_from(first, *(eye[i] + direction[i] * reach for i in range(3)))
    zoom = enlargement(columns, rows)
    if moving_water:
        painting = moving_water(painting)
    how = cv2.INTER_CUBIC if zoom > 1 else cv2.INTER_AREA
    place = cv2.remap(painting, columns, rows, how, borderMode=cv2.BORDER_REFLECT_101)
    # the closer the camera, the softer the place: it hides that the painting is only 1920 wide
    return soft(place, min(18., 2.6 * max(0, zoom - 1.02) + 3.4 * max(0, zoom - 2.)))


def hung_wall(painting, keys, seconds, front_key, behind):
    """A painting hung as one wall, `behind` units behind the subject, seen by the camera at a moment.

    front_key: the key [0, spot, turn, height, distance, lens] from which the painting looks exactly as painted.
    """
    front = view_at([front_key], 0)
    now = view_at(keys, seconds)
    direction = rays(now)
    eye, facing = now.position, front.forward
    middle = front.position + facing * (front_key[4] + behind)
    closing = np.maximum(direction[0] * facing[0] + direction[1] * facing[1] + direction[2] * facing[2], 1e-3)
    reach = float(np.dot(middle - eye, facing)) / closing
    columns, rows = seen_from(front, *(eye[i] + direction[i] * reach for i in range(3)))
    zoom = enlargement(columns, rows)
    place = cv2.remap(painting, columns, rows, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return soft(place, min(9., 5. * max(0, zoom - 1.03)))


# ---------- subject over place

def _shadow(cover, right, down, radius):
    """The subject's outline moved right and down and blurred, worked out at a quarter of the size to save time."""
    pad = 60                                         # room round the edge, so the blur does not fade there
    small = cv2.resize(cover, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    small = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    move = f32([[1, 0, right / 4], [0, 1, down / 4]])
    small = cv2.warpAffine(small, move, small.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    small = cv2.GaussianBlur(small, (0, 0), radius / 4)
    return cv2.resize(small[pad:-pad, pad:-pad], (W, H), interpolation=cv2.INTER_LINEAR)


def lay(place, layer, shade=0.):
    """The 3D subject over its place, edges mixed in linear light. Gives values from 0 to 1.

    layer: picture with a see-through channel, colours not multiplied by it (as Blender writes a PNG).
    shade: strength of the soft shadow the subject throws on a wall just behind it; 0 = none.
    """
    cover = layer[..., 3:].astype(f32) / 255
    back = to_linear(place.astype(f32) / 255)
    if shade:
        near = _shadow(cover[..., 0], 12, 9, 13)     # a tight, dark shadow at the edge
        far = _shadow(cover[..., 0], 34, 26, 58)     # and a wide, soft one
        back = back * (1 - shade * .50 * near)[..., None] * (1 - shade * .42 * far)[..., None]
    front = to_linear(layer[..., :3].astype(f32) / 255)
    return to_screen(front * cover + back * (1 - cover))


# ---------- a camera over a flat, finished picture

def flat_shot(start, end, k):
    """A view between two views of a flat picture, k from 0 to 1. A view = (zoom, middle column, middle row).

    The size changes by the same share in every moment, and the middle moves in step with the size. So a push goes
    straight to its goal instead of swinging past it.
    """
    zoom = start[0] * (end[0] / start[0]) ** k
    way = k
    if start[0] != end[0]:
        way = (1 / zoom - 1 / start[0]) / (1 / end[0] - 1 / start[0])
    return zoom, start[1] + (end[1] - start[1]) * way, start[2] + (end[2] - start[2]) * way


def flat_view(picture, view):
    """The part of a flat picture that a view shows, enlarged to the whole film picture. Gives values from 0 to 1."""
    zoom, x, y = view
    crop = f32([[1 / zoom, 0, x - W / 2 / zoom], [0, 1 / zoom, y - H / 2 / zoom]])
    shown = cv2.warpAffine(picture, crop, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE).astype(f32)
    if zoom > 1.05:                                  # enlarging makes soft, so the edges are lifted a little again
        amount = min(.45, .7 * (zoom - 1.05))
        shown = np.clip(shown + (shown - cv2.GaussianBlur(shown, (0, 0), 1.3 * zoom)) * amount, 0, 255)
    return shown / 255


def read_layer(file):
    """A see-through picture from the 3D scene. A quick version filmed smaller is enlarged to the size of the film."""
    layer = read(file)
    if layer.shape[:2] != (H, W):
        layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_CUBIC)
    return layer
