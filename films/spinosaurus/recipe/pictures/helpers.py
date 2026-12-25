"""Small picture tools shared by the scripts in this folder.

Pictures are arrays of height x width x 3 in the order blue, green, red, with values from 0 to 1.
Masks are arrays of height x width with values from 0 (leave alone) to 1 (change fully).
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT = HERE.split("/films/")[0]
FILM = HERE.split("/films/")[1].split("/")[0]
sys.path.insert(0, KIT)
from engine import paths  # noqa: E402

ASSETS = paths.film_folder(FILM) + "/assets"
MASKS = HERE + "/masks"
OUT = paths.out_folder(FILM, "pictures")  # guides, paintings and finished pictures all land here

EYE = np.float32((0.114, 0.587, 0.299))  # how bright blue, green and red look to the eye


def read(path):
    """A picture as saved (0 to 255), with a clear message when it is not there."""
    picture = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise SystemExit(f"Missing picture: {path}")
    return picture


def read_unit(path):
    """A picture with values from 0 to 1."""
    return read(path).astype(np.float32) / 255


def save_unit(path, picture):
    """Save a picture with values from 0 to 1, rounded to the nearest step."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, np.clip(np.clip(picture, 0, 1) * 255 + 0.5, 0, 255).astype(np.uint8))


def smooth(start, end, value):
    """Goes softly from 0 at start to 1 at end. With start larger than end it runs the other way."""
    t = np.clip((value - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def blur(picture, size, size_y=None):
    """Soft blur; size_y is given when the blur is flatter or taller than it is wide."""
    return cv2.GaussianBlur(np.float32(picture), (0, 0), size, sigmaY=size_y or size)


def colour(code):
    """'E9C98A' -> blue, green, red from 0 to 1."""
    return np.float32([int(code[i:i + 2], 16) / 255 for i in (4, 2, 0)])


def brightness(picture):
    """How bright every point looks to the eye."""
    return picture @ EYE


def mix(picture, target, weight):
    """Move a picture towards a target (picture or colour) by a mask."""
    return picture + (target - picture) * weight[..., None]


def polygon(shape, points, soft=0.0, exact=False):
    """Mask of a filled polygon with a soft edge. exact = edge placed to a sixteenth of a pixel."""
    mask = np.zeros(shape[:2], np.uint8)
    if exact:
        cv2.fillPoly(mask, [np.int32(np.array(points) * 16)], 255, cv2.LINE_AA, 4)
    else:
        cv2.fillPoly(mask, [np.int32(points)], 255)
    return blur(mask, soft) / 255 if soft else np.float32(mask / 255)


def grid(height, width):
    """Row number and column number of every point."""
    rows, columns = np.mgrid[0:height, 0:width].astype(np.float32)
    return rows, columns


def fill_screen(picture, width=1920, height=1080):
    """Scale a painting until it covers the screen and cut the middle out."""
    scale = max(width / picture.shape[1], height / picture.shape[0])
    method = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=method)
    top = int((picture.shape[0] - height) * 0.5)
    left = (picture.shape[1] - width) // 2
    return picture[top:top + height, left:left + width]
