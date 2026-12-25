"""The person who shows the size: a painted, made-up figure, cut out of its plain grey background.

    person.py <painting.png> <out.png>

The painting comes from engine/paint.py with prompts.json ("person"). The result has a see-through background.
How tall the person is in the river is not decided here but by the sum in measures.py.
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE + "/../../river")
from living import colour, ramp

NECK = .172  # row of the neck, as a share of the cut-out's height
HEAD = .86  # the painter makes heads too big for an adult; shrink the head to this share
TROUSERS = "5E4030"  # dark brown: the painted teal ones vanished against the green water


def largest_piece(mask):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)


def background_distance(lab):
    """How far the colour of every pixel is from the background, whose soft shading is guessed from the frame."""
    height, width = lab.shape[:2]
    y, x = np.mgrid[0:height, 0:width]
    x, y = x.ravel() / width, y.ravel() / height
    terms = np.stack([np.ones(height * width), x, y, x ** 2, y ** 2], 1)
    frame = np.zeros((height, width), bool)
    frame[:12] = frame[-12:] = frame[:, :12] = frame[:, -12:] = True
    fit = np.linalg.lstsq(terms[frame.ravel()], lab[frame], rcond=None)[0]
    grey = np.median(np.r_[lab[:12].reshape(-1, 3), lab[-12:].reshape(-1, 3), lab[:, :12].reshape(-1, 3),
                           lab[:, -12:].reshape(-1, 3)], 0)
    return np.linalg.norm(lab - (terms @ fit).reshape(height, width, 3), axis=2), grey


def cut_out(painting):
    """The figure as blue-green-red-alpha, 8 bit."""
    height, width = painting.shape[:2]
    y = np.arange(height)[:, None] * np.ones((1, width))
    lab = cv2.cvtColor((painting / 255).astype(np.float32), cv2.COLOR_BGR2LAB)
    far, grey = background_distance(lab)

    # background = everything close to its colour that is connected to the frame
    close = (far < 7).astype(np.uint8)
    _, labels = cv2.connectedComponents(close)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    figure = (~np.isin(labels, border[border > 0])).astype(np.uint8)
    figure = largest_piece(cv2.morphologyEx(figure, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))

    # the grey floor shadow is not a foot: below the trousers only skin colour counts
    rows = np.where(figure.any(1))[0]
    top, tall = rows[0], rows[-1] - rows[0]
    tint = np.hypot(lab[..., 1] - grey[1], lab[..., 2] - grey[2])
    figure[(y > top + .84 * tall) & (tint < 9)] = 0
    figure = cv2.morphologyEx(figure, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # a white cuff that melts into the grey background is closed again
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    closed = cv2.morphologyEx(np.pad(figure, 60), cv2.MORPH_CLOSE, disc)[60:-60, 60:-60]
    shirt = (y > top + .17 * tall) & (y < top + .60 * tall) & (tint < 14)
    figure = largest_piece(np.where(shirt, closed, figure).astype(np.uint8))
    # a gap between arm and body is background too, a white shirt is not: take only pieces of exactly that colour
    count, labels, stats, _ = cv2.connectedComponentsWithStats((close * figure).astype(np.uint8))
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] > 150 and np.median(far[labels == i]) < 2.2:
            figure[labels == i] = 0

    alpha = cv2.GaussianBlur(cv2.erode(figure, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .8)
    rows, columns = np.where((alpha > .5).any(1))[0], np.where((alpha > .5).any(0))[0]
    out = np.dstack([painting, (alpha * 255).astype(np.uint8)])
    return out[rows[0] - 4:rows[-1] + 5, max(columns[0] - 4, 0):columns[-1] + 5]


def smaller_head(figure):
    """Shrink the head around the neck; everything below stays."""
    height, width = figure.shape[:2]
    neck = NECK * height
    middle = np.where(figure[int(neck), :, 3] > 127)[0].mean()
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    head = np.clip((neck - y) / (.02 * height) + .5, 0, 1)
    source_x = middle + (x - middle) / (1 - (1 - HEAD) * head)
    source_y = np.where(y < neck, neck + (y - neck) / HEAD, y)
    out = cv2.remap(figure, source_x.astype(np.float32), source_y.astype(np.float32), cv2.INTER_CUBIC, borderValue=0)
    top = np.where((out[..., 3] > 127).any(1))[0][0]
    return out[max(top - 4, 0):]


def new_trousers(figure):
    """Greenish-blue cloth in the lower part gets a new colour; its folds (light and dark) stay."""
    figure = figure.astype(np.float32) / 255
    lab = cv2.cvtColor(figure[..., :3], cv2.COLOR_BGR2LAB)
    cloth = ramp(-4, -9, lab[..., 1]) * (np.arange(len(lab))[:, None] > .4 * len(lab))
    wanted = cv2.cvtColor(colour(TROUSERS)[None, None], cv2.COLOR_BGR2LAB)[0, 0]
    light = wanted[0] + (lab[..., 0] - np.median(lab[..., 0][cloth > .5])) * .8
    new = np.dstack([light, np.full_like(light, wanted[1]), np.full_like(light, wanted[2])])
    lab = lab + (new - lab) * cloth[..., None]
    rgb = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1)
    return (np.dstack([rgb, figure[..., 3]]) * 255 + .5).astype(np.uint8)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    person = new_trousers(smaller_head(cut_out(cv2.imread(sys.argv[1]))))
    cv2.imwrite(sys.argv[2], person)
    print("person", person.shape[1], "x", person.shape[0], "pixels; look at head, hands and feet before using it")
