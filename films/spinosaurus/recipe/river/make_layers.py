"""Puts the animal and the person into the river at their true size, lights them and saves the pictures river.py reads.

    make_layers.py <folder> [living_skin.png opened_animal.png person.png]

Writes river_living.png, river_opened.png and river_person.png (1920 x 1097, see-through around the body).
Look at them first, then copy them into assets/. Without names it takes the three pictures in pictures/.
For a new animal opened_animal.png is the first picture of its 3D flight, out/tour/0000.png: then the river turns
into the flight without a jump. The outline of the living skin must come from the same picture (skin.py).

The whole way, typed in the kit folder. All numbers of the animal are in measures.py. Loading the painter takes about
20 s more each time. First give the two folders short names (PowerShell):
    $R = "films/spinosaurus/recipe/river"
    $O = "films/spinosaurus/out/skin"
    python engine/paint.py $R/prompts.json $O --only "skin_first,person"  # 26 s
    python $R/skin.py first $O/skin_first_21.png $R/pictures/first_guide.png $O
    python $R/skin.py muscles $O  # 6 s
    python $R/skin.py pieces $O
    python engine/paint.py $R/prompts.json $O --only "skin_front,skin_rear"  # 44 s
    python $R/skin.py join $O front=$O/skin_front_31.png rear=$O/skin_rear_32.png  # 8 s
    python $R/person.py $O/person_11.png $O/person.png
    python $R/make_layers.py $O/layers $O/living_skin.png $R/pictures/opened_animal.png $O/person.png  # 4 s
pictures/living_skin.png is the skin of the film: the same, plus two repairs by hand (nostril, fold of the neck).
"""
import os
import sys

import cv2
import numpy as np

import light
import measures as m
import skin
from bend import soften
from living import HEIGHT, WIDTH


def place(rgb, alpha, size, point, target):
    """Scale a cut-out by `size` and move its `point` onto `target` in the river picture."""
    layer = np.dstack([rgb * alpha[..., None], alpha])
    if size < .95:  # a little blur before shrinking, otherwise fine scales flicker
        layer = cv2.GaussianBlur(layer, (0, 0), max(.01, .45 / size - .4))
    move = np.float32([[size, 0, target[0] - point[0] * size], [0, size, target[1] - point[1] * size]])
    layer = cv2.warpAffine(layer, move, (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC, borderValue=0)
    alpha = np.clip(layer[..., 3], 0, 1)
    return np.clip(layer[..., :3] / np.maximum(alpha, 1e-3)[..., None], 0, 1), alpha


def place_animal(rgb, alpha):
    """An animal picture of 3840 x 2160: snout tip and water line go to their places in the river."""
    fine = rgb.shape[1] / 1920
    return place(rgb, alpha, m.SCALE / fine, (m.SNOUT_X * fine, m.WATER_Y * fine), (m.ANIMAL_X, m.WATER_LINE))


def place_person(rgb, alpha):
    """The person at true size, soles on the same ground as the animal's feet."""
    rows, columns = np.where((alpha > .5).any(1))[0], np.where((alpha > .5).any(0))[0]
    size = m.PERSON_REPAIR * m.PERSON_PIXELS * m.SCALE / (rows[-1] - rows[0])
    ground = m.WATER_LINE + (m.SOLE_Y - m.WATER_Y) * m.SCALE
    return place(rgb, alpha, size, ((columns[0] + columns[-1]) / 2, rows[-1]), (m.PERSON_X, ground))


def clean_opened(picture):
    """The opened animal (1920 x 1080, see-through) twice as fine, without a dark or light rim at its edge."""
    rgb, alpha = picture[..., :3], np.clip(picture[..., 3], 0, 1)
    spread = soften(np.dstack([rgb * alpha[..., None], alpha]), 2.)
    rgb = np.where(alpha[..., None] > .97, rgb, spread[..., :3] / np.maximum(spread[..., 3:], 1e-3))
    size, way = (3840, 2160), cv2.INTER_CUBIC
    rgb = cv2.resize(np.clip(rgb, 0, 1).astype(np.float32), size, interpolation=way)
    return np.clip(rgb, 0, 1), np.clip(cv2.resize(alpha.astype(np.float32), size, interpolation=way), 0, 1)


def make(living_skin, opened_animal, person):
    """The three finished layers as (rgb, alpha) from the paths of the three pictures."""
    def see_through(path):
        return skin.read(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255

    figure = see_through(person)
    return {
        "living": light.light_animal(*place_animal(skin.read_float(living_skin), skin.share(skin.fine_outline()))),
        "opened": light.light_opened(*place_animal(*clean_opened(see_through(opened_animal)))),
        "person": light.light_person(*place_person(figure[..., :3], figure[..., 3])),
    }


def report(layers):
    """The size check: print what was really drawn, not what was planned."""
    animal, person = layers["living"][1] > .5, layers["person"][1] > .5
    columns, rows = np.where(animal.any(0))[0], np.where(person.any(1))[0]
    long, tall = columns[-1] - columns[0], rows[-1] - rows[0]
    print(f"animal {long} px = {m.BODY_METRES} m, so 1 m = {long / m.BODY_METRES:.1f} px; "
          f"person {tall} px = {tall / long * m.BODY_METRES:.2f} m; horizon at row {m.HORIZON}")
    differ = np.abs(layers["living"][1] - layers["opened"][1]) > .5
    print(f"outline of the living against the opened animal: {differ.mean():.3%} of the picture differs")


def main():
    if len(sys.argv) not in (2, 5):
        raise SystemExit(__doc__)
    names = ("living_skin.png", "opened_animal.png", "person.png")
    paths = sys.argv[2:] or [f"{skin.HERE}/pictures/{name}" for name in names]
    layers = make(*paths)
    report(layers)
    os.makedirs(sys.argv[1], exist_ok=True)
    for name, (rgb, alpha) in layers.items():
        # The opened animal in 16 bit: the edge of its leg at the water line decides where the ripple rings lie, and
        # with 8 bit they jumped by half a pixel in one frame. For the others 8 bit makes no visible difference.
        top, kind = (65535, np.uint16) if name == "opened" else (255, np.uint8)
        rgb = rgb * (alpha[..., None] > 0)  # nothing hidden in the see-through part
        layer = (np.clip(np.dstack([rgb, alpha]), 0, 1) * top + .5).astype(kind)
        cv2.imwrite(f"{sys.argv[1]}/river_{name}.png", layer)


if __name__ == "__main__":
    main()
