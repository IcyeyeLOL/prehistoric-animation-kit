"""Contact sheet: many frames in one picture, each with its number. The quickest way to look over a whole film.

python engine/sheet.py <sheet.jpg> <columns> <width of one picture> <picture> <picture> ...
"""
import os
import sys

import cv2
import numpy as np


def sheet(pictures, target, columns=8, width=320):
    """Writes a contact sheet of picture files to `target`."""
    small = []
    for file in pictures:
        picture = cv2.imread(file)
        if picture is None:
            raise SystemExit(f"Picture is missing or broken: {file}")
        height = round(width * picture.shape[0] / picture.shape[1])
        picture = cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)
        name = os.path.splitext(os.path.basename(file))[0]
        cv2.putText(picture, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4)
        cv2.putText(picture, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        small.append(picture)
    lowest = min(picture.shape[0] for picture in small)
    small = [picture[:lowest] for picture in small]
    small += [np.zeros_like(small[0])] * (-len(small) % columns)     # fill up the last row
    rows = [np.hstack(small[i:i + columns]) for i in range(0, len(small), columns)]
    cv2.imwrite(target, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    sheet(sys.argv[4:], sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
