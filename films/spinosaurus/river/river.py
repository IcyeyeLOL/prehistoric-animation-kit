"""The living animal in the river: it breathes, blinks and sways; clouds, ferns, water and sun glints move;
then the skin slides away and the opened animal stands there with the same outline.

    river.py A|D <folder> <worker> <workers> [frame,frame,...]

A = the opening (214 frames), D = the ending (156 frames). Every worker makes every <workers>-th frame.
Frames that exist are skipped, unless they are named. Each frame is the whole picture, 1920 x 1097;
the camera moves over it later, when the film is put together.

For another animal or another painting: put the four pictures into assets/ (recipe/river makes them)
and change the table below. living.py holds the movements themselves.
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import living

ASSETS = os.path.dirname(HERE) + "/assets"
FPS = 24

# ======================================================================================
# The table: where things are in this picture (pixels from the left, from the top) and how strongly they move.
# A pair such as (300, 200) is a ramp: nothing at the first number, full strength at the second.
# ======================================================================================

PICTURES = dict(place="river_place.png",      # the painting without anybody in it
                living="river_living.png",    # these three are lit, in their place, and see-through around the body
                opened="river_opened.png",
                person="river_person.png")

SHOTS = {
    # clock = added to the time, so that the ending does not repeat the movements of the opening
    # calm  = seconds in which breathing and swaying die away: the opened animal must stand still, because the 3D
    #         flight takes over from it;  opens = seconds in which the skin slides away
    "A": dict(frames=214, clock=0., blinks=(1.15, 3.55), calm=(5.0, 7.2), opens=(4.7, 7.0)),
    "D": dict(frames=156, clock=21.3, blinks=(2.3, 4.7), calm=None, opens=None),
}

TAIL = dict(from_x=1090, to_x=1790, bend=1.7, up=15, whip=6, lag=2.2, seconds=3.6)
HEAD = dict(from_x=560, to_x=220, bend=1.6, up=8, along=3, seconds=4.4, up_start=.7, along_start=-.5)
BELLY = dict(middle_x=775, half_width=125, top=(540, 655), bottom=(720, 690), down=5.5, seconds=3.0)
BLINK = dict(half_time=.13, hold=1.35)
EYE = dict(eye=(365.5, 419.), half_size=(14.5, 8.6), skin_from=(62, -10), line="35160F")
SKIN = dict(from_x=170, to_x=1870, ragged=16, slant=.22, slant_y=560, glow="FFF0C0")

CLOUDS = dict(speed=2.2, rows=(300, 200), columns=(1230, 1060))
FERNS = [
    dict(root=(0, 1085), reach=(70, 330), columns=(400, 330), rows=(765, 800), side=6.5, nod=3.5,
         side_seconds=3.9, nod_seconds=3.1, side_start=0, side_lag=.010, nod_lag=.02),
    dict(root=(1800, 1090), reach=(50, 250), columns=(1640, 1690), rows=(805, 850), side=5.5, nod=2.5,
         side_seconds=3.3, nod_seconds=2.8, side_start=1, side_lag=.012, nod_lag=.02),
]

# the water lies between these two lines
FAR_BANK = [(0, 700), (300, 690), (700, 678), (900, 690), (1100, 706), (1500, 722), (1920, 742)]
NEAR_BANK = [(0, 900), (300, 905), (370, 955), (560, 1005), (760, 1040), (1000, 1062), (1200, 1060), (1500, 1050),
             (1650, 1000), (1700, 860), (1920, 830)]
WAVES = dict(depth=330)
GLINTS = dict(sunny=(980, 300), depth=(330, 20), light="FFF3C8")
SPECKS = dict(count=46, seed=9, lowest=860, sunny=(1500, 200), light="FFF0BE")

# how the bodies stand in the water; line, horizon and scale come from recipe/river/measures.py
STANDING = dict(line=800, horizon=648, scale=.88, water="3F8F6E", sun=(1.05, 1.01, .88), reflected=.42, sunk=.70,
                shade=.62, shade_lean=(.55, .24), hanging=((700, 684), (628, 650)), sand_share=.40)

# ======================================================================================


def read(name):
    """A finished picture as float 0 to 1; with a see-through part it comes as (rgb, alpha)."""
    picture = cv2.imread(f"{ASSETS}/{name}", cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise SystemExit(f"Missing picture: {ASSETS}/{name}")
    picture = picture.astype(np.float32) / np.iinfo(picture.dtype).max
    return (picture[..., :3], picture[..., 3]) if picture.shape[2] == 4 else picture


def load():
    """All four pictures of this river, ready for frame()."""
    return {key: read(name) for key, name in PICTURES.items()}


def body_movement(t, calm, clock):
    """Shift of every point of the animal at time t."""
    moves = [living.tail_sway(t + clock, **TAIL), living.head_sway(t + clock, **HEAD),
             living.breathe(t + clock, **BELLY)]
    strength = 1 - float(living.ramp(*calm, t)) if calm else 1.
    dx = sum(move[0] for move in moves) * strength
    dy = sum(move[1] for move in moves) * strength
    return dx.astype(np.float32), dy.astype(np.float32)


def animal(shot, t, pictures):
    """The animal at time t: moved, blinking, and with its skin on, half open or open."""
    move = body_movement(t, shot["calm"], shot["clock"])
    rgb, alpha = pictures["living"]
    rgb = living.blink(rgb, alpha, living.eyelid(t, shot["blinks"], **BLINK), **EYE)
    body = living.shift_layer(rgb, alpha, *move)
    if shot["opens"] and t > shot["opens"][0]:
        start, end = shot["opens"]
        opened = living.shift_layer(*pictures["opened"], *move)
        body = living.slide_skin(body, opened, (t - start) / (end - start), **SKIN)
    return body[0].astype(np.float32), body[1].astype(np.float32)


def frame(name, number, pictures):
    """One finished picture of shot A or D, 1920 x 1097, float 0 to 1."""
    shot = SHOTS[name]
    t = number / FPS
    clock = t + shot["clock"]
    water = living.Water(FAR_BANK, NEAR_BANK)

    place = living.shift_place(pictures["place"], [living.drift_clouds(clock, **CLOUDS)]
                               + [living.sway_fern(clock, **fern) for fern in FERNS])
    bodies = [animal(shot, t, pictures), pictures["person"]]
    out, above = living.stand_in_water(place, bodies, **STANDING)
    out, still = living.ripple(out.astype(np.float32), above.astype(np.float32), clock, water, **WAVES)
    out = living.sun_glints(out, still, clock, water, **GLINTS)
    out = living.floating_specks(out, clock, **SPECKS)
    return np.clip(out, 0, 1)


def main():
    if len(sys.argv) < 5 or sys.argv[1] not in SHOTS:
        raise SystemExit(__doc__)
    name, folder, worker, workers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    named = [int(n) for n in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
    cv2.setNumThreads(3)
    os.makedirs(folder, exist_ok=True)
    pictures = load()
    start, made = time.time(), 0
    for number in named or range(worker, SHOTS[name]["frames"], workers):
        path = f"{folder}/{number:04d}.png"
        if os.path.exists(path) and not named:
            continue
        picture = (frame(name, number, pictures) * 255 + .5).astype(np.uint8)
        cv2.imwrite(path + ".part.png", picture, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        os.replace(path + ".part.png", path)  # a frame only gets its name when it is complete
        made += 1
    print(f"{made} frames, {(time.time() - start) / max(1, made):.2f} s each")


if __name__ == "__main__":
    main()
