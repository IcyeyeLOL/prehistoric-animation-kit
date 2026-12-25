"""Does the subject stand clear of its background everywhere along its edge?

    python check_edge.py <finished picture> <mask of the subject>

The mask is white where the subject is; a see-through picture of the subject works too. Along the whole edge the
colour just inside (8 to 20 pixels) is compared with the colour just outside, in tiles of 40 pixels. The number is a
distance in the colour space LAB, which counts brightness and colour together: red muscle on red-brown wood can be
equally bright and still be fine, or differ in brightness and still melt. Below 25 the eye loses the edge.
"""
import sys

import cv2
import numpy as np

from helpers import read, read_unit

TILE = 40            # pixels
NEAR, FAR = 8, 20    # the rings: this many pixels away from the edge
ENOUGH = 60          # a tile counts when it has more points than this on both sides
LIMIT = 25


def check(picture, mask):
    """List of (distance, x, y), weakest place first."""
    if mask.ndim == 3:
        mask = mask[..., -1] if mask.shape[2] == 4 else mask[..., 0]
    inside = cv2.distanceTransform((mask > 250).astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((mask < 5).astype(np.uint8), cv2.DIST_L2, 5)
    inner = (inside >= NEAR) & (inside <= FAR)
    outer = (outside >= NEAR) & (outside <= FAR)
    lab = cv2.cvtColor(picture[..., :3], cv2.COLOR_BGR2LAB)
    places = []
    for y in range(0, mask.shape[0], TILE):
        for x in range(0, mask.shape[1], TILE):
            box = np.s_[y:y + TILE, x:x + TILE]
            if inner[box].sum() > ENOUGH and outer[box].sum() > ENOUGH:
                difference = np.median(lab[box][inner[box]], 0) - np.median(lab[box][outer[box]], 0)
                places.append((float(np.linalg.norm(difference)), x, y))
    return sorted(places)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("check_edge.py <finished picture> <mask of the subject>")
    found = check(read_unit(sys.argv[1]), read(sys.argv[2]))
    weak = sum(distance < LIMIT for distance, _, _ in found)
    print(f"{len(found)} places along the edge, middle value {np.median([place[0] for place in found]):.0f}")
    print(f"below {LIMIT}: {weak}   weakest (distance, x, y): " + str([(round(d), x, y) for d, x, y in found[:6]]))
