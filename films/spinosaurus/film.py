"""The Spinosaurus film: 48 seconds at 24 pictures per second, 1920 x 1080. Everything that is special to this film.

     0.0 -  8.9 s   the living animal stands in the river, its skin slides away
     7.8 - 30.6 s   a flight along the opened animal, in a painted boathouse
    30.2 - 42.7 s   its thigh bone, cut through, beside one of T. rex, in a painted workroom
    41.4 - 48.0 s   back at the river, then black

picture(n) makes finished picture number n. It needs these layers in out/ (make.py makes them):
    riverA, riverD   the river, before and after            tour   the opened animal, 3D
                                                            pair   the two cut bones, 3D
"""
import functools
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from engine import camera, check, labels, places
from engine.blur import smear
from engine.places import XX, YY, f32, flat_shot, flat_view, on_screen, smooth_step, view_at

NAME = "spinosaurus"
FPS = 24
END = 48.0                                           # seconds
TOTAL = int(END * FPS)                               # pictures in the film
OUT = f"{HERE}/out"
ASSETS = f"{HERE}/assets"

# ---------- timeline: second of the film at which the clock of each shot starts at 0
TOUR = 8.7                                           # in a new film start shots on a whole picture, for example 209 / 24
PAIR = 30.35
RETURN = 41.35
SWEEP = 7.75                                         # the river turns into the boathouse from here on ...
SWEPT = 8.85                                         # ... until here; both move along when TOUR moves

# How make.py makes the layers. A shot that is taken out here is left out of the whole film. Then move the shots after it,
# or the film is black in between: ANIMATION.md, step 8, has the numbers.
SHOTS_3D = {"tour": "tour.json", "pair": "pair.json"}                # layer: its camera file
RIVER = {"riverA": "A", "riverD": "D"}                               # layer: name of the shot in river/river.py
HEIGHT, SAMPLES = 1080, 16                                           # size and quality of the 3D pictures
NEEDS = [f"{ASSETS}/boathouse.png", f"{ASSETS}/workroom.png", f"{ASSETS}/note_scale.png"]

# where the picture changes on purpose: from, to, what. check.py names these instead of calling them faults
CROSSINGS = [(7.75, 8.9, "river turns into boathouse"), (30.0, 30.8, "dive into the thigh bone, with a flash"),
             (40.9, 42.7, "dive into the hole, which opens onto the river"), (47.1, 48.0, "fade to black")]

TOUR_KEYS = camera.load(f"{HERE}/tour.json")["keys"]
PAIR_KEYS = camera.load(f"{HERE}/pair.json")["keys"]
TOUR_ENDS = TOUR + TOUR_KEYS[-1][0]

# last picture of every layer; a shot that lasts longer holds it. 213 and 155: see SHOTS in river/river.py
LAST = {"riverA": 213, "tour": int(TOUR_KEYS[-1][0] * FPS), "pair": int(PAIR_KEYS[-1][0] * FPS), "riverD": 155}

TITLE = ("Spinosaurus", 1.9, 4.5)                    # words, on, off (seconds of the film); None = no title


def ease(x):
    """0 to 1, with a very soft start and end (no jerk where it begins and stops)."""
    if 0 < x < 1:
        return float(x * x * x * (x * (6 * x - 15) + 10))
    return float(x >= 1)


# ---------- which layers a picture is made of

def _number(layer, seconds):
    """The picture of a layer that belongs to a moment of its shot."""
    return int(np.clip(round(seconds * FPS), 0, LAST[layer]))


def layers_for(n):
    """The layer pictures that finished picture n needs, for example {"riverA": 190, "tour": 0}."""
    now = n / FPS
    needed = {}
    if "riverA" in RIVER and now < TOUR + .2:
        needed["riverA"] = _number("riverA", min(now, SWEPT))
    if "tour" in SHOTS_3D and (SWEEP if "riverA" in RIVER else TOUR) <= now < TOUR_ENDS:
        needed["tour"] = _number("tour", max(0., now - TOUR))
    if "pair" in SHOTS_3D and PAIR - .12 <= now < (RETURN + 1.35 if "riverD" in RIVER else END):
        needed["pair"] = _number("pair", max(0., now - PAIR))
    if "riverD" in RIVER and now >= RETURN:
        needed["riverD"] = _number("riverD", now - RETURN)
    return needed


def layer_file(layer, number):
    return f"{OUT}/{layer}/{number:04d}.png"


# ---------- the river: a camera moving over a flat picture
# views: zoom, middle column, middle row
HEAD = (2.25, 470, 445)
WHOLE = (1., 960, 540)
# the animal exactly as large and in the same place as in the tour. From recipe/river/measures.py:
# 1 / SCALE, ANIMAL_X + (960 - SNOUT_X) * SCALE, WATER_LINE + (540 - WATER_Y) * SCALE
MATCH = (1 / .88, 978.52, 560.64)
CLOSE_AFTER = (1.42, 700, 500)


def river_before(number, seconds):
    """From the head back to the whole animal, then on to where the tour begins."""
    if seconds < 4.3:
        view = flat_shot(HEAD, WHOLE, ease(seconds / 3.9))
    else:
        view = flat_shot(WHOLE, MATCH, ease((seconds - 4.3) / 3.4))
    return flat_view(places.read(layer_file("riverA", number)), view)


def river_after(number, seconds):
    """Quickly away from the animal at first, then slower and slower."""
    view = flat_shot(CLOSE_AFTER, WHOLE, 1 - (1 - min(1, seconds / 6.2)) ** 2.6)
    return flat_view(places.read(layer_file("riverD", number)), view)


# ---------- the boathouse, with the opened animal
BOATHOUSE_FLOOR = -3.17                              # height of the floor: (540 - row of the soles in the drawing) / 100
BOATHOUSE_WALL = 27.                                 # distance of the back wall behind the animal


def water_at_the_door(painting, seconds):
    """The strip of water outside the boathouse door moves."""
    strip = smooth_step(455, 425, XX) * smooth_step(655, 690, YY) * smooth_step(880, 850, YY)
    wave = np.sin(YY * .16 + seconds * 1.7 + 1.3 * np.sin(XX * .021 + seconds * .6)) * 2.2 * strip
    return cv2.remap(painting, XX + wave, YY + .35 * wave, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def tour(number, now):
    """The flight along the opened animal. now = second of the film, so the water keeps moving when the camera waits."""
    seconds = number / FPS
    place = places.folded_place(places.read_place(f"{ASSETS}/boathouse.png"), TOUR_KEYS, seconds, BOATHOUSE_FLOOR,
                                BOATHOUSE_WALL, lambda painting: water_at_the_door(painting, now))
    picture = places.lay(place, places.read_layer(layer_file("tour", number)))
    return smear(picture, TOUR_KEYS, seconds, plane=(1, -.4), fps=FPS)               # the animal's side


# ---------- the workroom, with the two cut bones
WORKROOM_FRONT = [0, [1.75, 0, -.30], 0, 48, 13.6, 15.9]             # the resting view on both bones
WORKROOM_BEHIND = 8                                                  # units from the bones to the painting


def pair(number):
    """Out of the cut bone, over to T. rex, and into the hole of its bone."""
    seconds = number / FPS
    place = places.hung_wall(places.read_place(f"{ASSETS}/workroom.png"), PAIR_KEYS, seconds, WORKROOM_FRONT,
                             WORKROOM_BEHIND)
    picture = places.lay(place, places.read_layer(layer_file("pair", number)), shade=1.)
    return smear(picture, PAIR_KEYS, seconds, plane=(2, 0.), fps=FPS)                # the cut faces


# ---------- crossings between the shots

def sweep(before, after, seconds):
    """The new place comes in from right to left behind a wide, soft, slanting edge, while the animal stands still."""
    edge = 2500 - 3150 * ease(seconds / 1.1)
    share = smooth_step(edge - 560, edge, XX + .25 * (YY - 540))[..., None]
    return before * (1 - share) + after * share


def flash(picture, seconds):
    """A short pale flash hides the change at the fastest moment of a dive."""
    return picture + (f32((.93, .985, 1.)) - picture) * (.55 * math.exp(-(seconds / .10) ** 2))


def hole_opens(outside, inside, seconds):
    """A slightly uneven hole with a glowing rim grows from the middle until it is the whole picture."""
    k = seconds / 1.3
    angle = np.arctan2(YY - 540, XX - 960)
    radius = 1350 * k ** 2.2 * (1 + .02 * np.sin(5 * angle + 1) + .02 * np.sin(3 * angle))
    distance = np.hypot(XX - 960, YY - 540)
    share = smooth_step(radius + 10, radius - 45 - 60 * k, distance)[..., None]
    rim = np.exp(-((distance - radius) / (16 + 26 * k)) ** 2)[..., None] * .5
    picture = outside * (1 - share) + inside * share
    return picture + (f32((.72, .90, 1.)) - picture) * rim * smooth_step(.02, .2, k)


# ---------- words
# The spots are pixels of the drawing the 3D animal was built on. The depth map of the scene turns them into 3D points.
START_DISTANCE = 5.4 / math.tan(math.radians(4.5))   # from the drawing's camera to the animal: 68.61
UNIT = 100                                           # drawing pixels per scene unit

# words, spot in the drawing, plate (x, y), plate side, on, off (seconds of the tour)
# side "l": x is the left edge of the plate, "r": its right edge; y is its middle
TOUR_LABELS = [
    ("long, narrow snout", (132, 436), (110, 890), "l", 2.15, 4.45),
    ("grabbing hands", (556, 748), (110, 905), "l", 5.55, 7.65),
    ("the sail", (798, 330), (110, 110), "l", 8.95, 11.35),
    ("paddle tail", (1592, 440), (1810, 900), "r", 12.75, 15.05),
    ("short back legs", (958, 663), (1810, 900), "r", 16.45, 18.40),
    ("thigh bone", (872, 537), (110, 900), "l", 19.30, 21.05),
]
TREX_BONE = 3.5                                      # how far to the right the T. rex bone stands (also in pair.json)


@functools.lru_cache(1)
def _depth_map():
    """Depth of the animal at every pixel of the drawing; engine/depth.py makes it."""
    with np.load(f"{HERE}/depth.npz") as file:
        return file["depth"]


@functools.lru_cache(None)
def on_animal(x, y):
    """The 3D point of the animal under a pixel of the drawing. Stops when there is no animal at that pixel."""
    depth = check.depth_of_spot(_depth_map(), x, y)
    size = 1 + depth / START_DISTANCE
    return (x - 960) / UNIT * size, depth, (540 - y) / UNIT * size


@functools.lru_cache(1)
def _hole():
    """Outline of the hole in the T. rex bone, measured from the middle of that bone."""
    return np.array(camera.load(f"{HERE}/hole.json")["hole"])


@functools.lru_cache(1)
def _note():
    """The small note "not to same scale", a picture with a see-through channel."""
    return places.read(f"{ASSETS}/note_scale.png").astype(f32) / 255


def _fade_out(seconds, end):
    """1 until 0.22 seconds before the end, then down to 0."""
    return 1 - ease((seconds - end + .22) / .22)


def words(picture, now):
    """All labels, the ring and the note that are on at this second of the film."""
    picture = labels.draw_on(picture, lambda canvas: _draw_words(canvas, now))
    seconds = now - PAIR
    if "pair" in SHOTS_3D and 4.9 < seconds < 9.95:
        cover = _note()[..., 3:] * ease((seconds - 4.9) / .3) * _fade_out(seconds, 9.95)
        picture = picture * (1 - cover) + _note()[..., :3] * cover
    return picture


def _draw_words(canvas, now):
    if TITLE and TITLE[1] < now < TITLE[2]:
        labels.label(canvas, TITLE[0], (960, 120), None, now - TITLE[1], _fade_out(now, TITLE[2]), 92, "c")

    seconds = now - TOUR
    for text, spot, box, side, on, off in TOUR_LABELS:
        if on < seconds < off:
            where = on_screen(view_at(TOUR_KEYS, seconds), on_animal(*spot))
            labels.label(canvas, text, box, where, seconds - on, _fade_out(seconds, off), 72, side)

    if "pair" not in SHOTS_3D:
        return
    seconds = now - PAIR
    if 1.4 < seconds < 3.95:
        labels.label(canvas, "the same bone, cut through", (960, 965), None, seconds - 1.4, _fade_out(seconds, 3.95),
                     66, "c")
    if 5.0 < seconds < 9.95:
        view = view_at(PAIR_KEYS, seconds)
        fade = _fade_out(seconds, 9.95)
        # the ring lights up round the hole of T. rex and carries its shape over to the bone that has none
        away = TREX_BONE * (1 - ease((seconds - 6.2) / .95))
        outline = [on_screen(view, (x + away, y, z)) for x, y, z in _hole()]
        labels.ring(canvas, outline, seconds, on=5.15, land=7.15, size=.85, fade=fade)
        if seconds > 5.45:
            x = on_screen(view, (TREX_BONE, 0, 0))[0]
            labels.label(canvas, "this T. rex\nhole", (x, 150), None, seconds - 5.45, fade, 60, "c")
        if seconds > 7.2:
            x = on_screen(view, (0, 0, 0))[0] + 20
            labels.label(canvas, "this Spinosaurus\nno hole", (x, 150), None, seconds - 7.2, fade, 60, "c")


def pointers():
    """For check.py: every label with a line, its layer, that layer's pictures, and where the line ends in each one."""
    found = []
    for text, spot, _, _, on, off in TOUR_LABELS:
        point = on_animal(*spot)
        numbers = range(math.ceil(on * FPS), math.floor(off * FPS) + 1)
        ends = [on_screen(view_at(TOUR_KEYS, n / FPS), point) for n in numbers]
        found.append((text, [layer_file("tour", n) for n in numbers], ends))
    return found


# ---------- the finished picture

def picture(n):
    """Finished picture number n (0 to TOTAL - 1): 1080 x 1920 x 3, blue green red, values from 0 to 1."""
    now = n / FPS
    need = layers_for(n)
    if "riverA" in need:
        result = river_before(need["riverA"], min(now, SWEPT))
        if "tour" in need:
            result = sweep(result, tour(need["tour"], now), now - SWEEP)
    elif "tour" in need:
        result = tour(need["tour"], now)
        if "pair" in need:                           # the end of the dive into the thigh bone melts into the cut bone
            k = ease((now - PAIR + .12) / .36)
            result = result * (1 - k) + pair(need["pair"]) * k
            result = flash(result, now - PAIR - .06)
    elif "pair" in need:
        result = pair(need["pair"])
        if "riverD" in need:
            result = hole_opens(result, river_after(need["riverD"], now - RETURN), now - RETURN)
    elif "riverD" in need:
        result = river_after(need["riverD"], now - RETURN)
    else:
        result = np.zeros((1080, 1920, 3), f32)      # no shot at this second: black
    result = words(np.clip(result, 0, 1), now)
    return np.clip(result * (1 - ease((now - END + .85) / .8)), 0, 1)
