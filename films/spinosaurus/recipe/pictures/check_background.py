"""Is a background quiet enough to stand behind the subject?

    python check_background.py <background> <mask of the subject>

Prints numbers for the part that stays visible, with the values that worked in this film.
"""
import sys

import cv2
import numpy as np

from helpers import EYE, read


def check(background, mask):
    if mask.ndim == 3:
        mask = mask[..., -1] if mask.shape[2] == 4 else mask[..., 0]
    seen = mask < 3
    picture = background[..., :3]
    light = picture @ EYE
    hsv = cv2.cvtColor(np.float32(picture) / 255, cv2.COLOR_BGR2HSV)
    hue, strength, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = seen & (value > 0.62) & (strength > 0.18)
    blue = seen & (hue > 190) & (hue < 270) & (strength > 0.27)
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    print(f"brightest points (99.9 %) {np.percentile(light[seen], 99.9):5.0f}    up to 215: nothing may outshine bone")
    print(f"darker than 25            {100 * (light[seen] < 25).mean():5.1f} %  close to 0: black holes pull the eye")
    print(f"blue                      {100 * blue.sum() / seen.sum():5.1f} %  0 indoors: the place is warm")
    print(f"colour strength           {255 * strength[seen].mean():5.0f}    of 255")
    if lit.any():
        print(f"hue of lit places         {np.percentile(hue[lit], 50):5.0f}    28 to 44 degrees is honey, above 48 greenish")
    print(f"sharpness of the whole    {cv2.Laplacian(grey, cv2.CV_64F).var():5.0f}    34 to 60: more fights with the subject")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("check_background.py <background> <mask of the subject>")
    check(read(sys.argv[1]), read(sys.argv[2]))
