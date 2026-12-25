"""All the numbers of this animal, its person and its place in the river. For a new animal,
change this file and the table at the top of river/river.py.
An animal without a sail or tail fins: set FIN, SAIL and LOWER_FIN to None.

Two kinds of positions are used, both in pixels from the left and from the top:
  side view   the 1920 x 1080 picture of the animal straight from the side: the first picture of the 3D flight
              (out/tour/0000.png). The outline, the skin and all body parts are drawn there.
  river       the 1920 x 1097 picture of the river, where the animal is a little smaller (SCALE).
"""

# ---------- size: everything follows from pixels per metre ----------

BODY_METRES = 14.0  # length of this animal, just under 14 m
PERSON_METRES = 1.75  # a plain adult
SNOUT_X, TAIL_X = 81, 1871  # side view: first and last column of the body
SOLE_Y = 857  # side view: underside of the feet
WATER_Y = 812  # side view: where the water cuts the ankles
CAMERA_METRES = 1.35  # height of the camera above the water; it decides where the horizon is

SCALE = .88  # size in the river against the side view
ANIMAL_X = 205  # river: column of the snout tip
WATER_LINE = 800  # river: row of the water line
PERSON_X = 1181  # river: middle of the person, beside the back leg and under the tail
PERSON_REPAIR = 1.018  # cleaning the person's edge (light.py) takes 2 % off the height; this puts it back

PIXELS_PER_METRE = (TAIL_X - SNOUT_X) / BODY_METRES  # side view: 1790 px / 14 m = 127.9
PERSON_PIXELS = PERSON_METRES * PIXELS_PER_METRE  # side view: 223.8 px = 12.5 % of the animal
HORIZON = round(WATER_LINE - CAMERA_METRES * PIXELS_PER_METRE * SCALE)  # river: row 648


def in_river(point):
    """A point of the side view -> the same point of the animal in the river."""
    return (point[0] - SNOUT_X) * SCALE + ANIMAL_X, (point[1] - WATER_Y) * SCALE + WATER_LINE


# ---------- body parts, side view ----------

THIGH = [(930, 439), (890, 447), (840, 486), (800, 540), (782, 588), (790, 618), (812, 652), (878, 652), (882, 634),
         (912, 616), (962, 588), (982, 545), (984, 508), (968, 462)]  # the whole visible thigh, also over the belly

# ---------- skin.py: colours and forms of the guide, side view ----------

LIMBS_SPLIT_X = 700  # in parts.png the arms are left of this column, the legs right of it
FLANK = (700, 725, 470, 530)  # x from, x to, y from, y to: a clean piece of flank that gives the skin colour
FIN = dict(colour="97401F", edge="D9A052", above=520, tail_from=1000, below=640)  # sail and tail fin
SCALE_SIZE = dict(thigh=7.2, arm=5.6, limbs=5.4)  # half the width of one scale, in pixels of the 3840 wide skin

# One muscle = a curve and its half thickness along the curve. Together they replace a smooth, egg-like form.
MUSCLES = {
    "thigh": dict(box=(740, 400, 290, 280),  # x, y, width, height that is worked on
                  bands=[([(915, 452), (842, 505), (806, 580), (826, 648)], (9, 30, 31, 13)),
                         ([(940, 447), (900, 510), (862, 580), (842, 650)], (12, 33, 29, 12)),
                         ([(966, 474), (934, 538), (890, 600), (858, 650)], (12, 27, 22, 9)),
                         ([(980, 512), (962, 560), (915, 604), (868, 645)], (8, 17, 17, 8))],
                  swell=(885, 530, 105, 95, 1.),  # one broad bulge under the bands: middle, half size, strength
                  soft=5, strength=30, fade=(655, 615),  # the form fades out towards the knee
                  ring=(432, 560, 470)),  # the painter's hard edge at the hip: softened below row 432, from row 560 up
    "arm": dict(box=(530, 540, 110, 150),
                bands=[([(584, 560), (570, 598), (592, 645)], (17, 25, 12)),
                       ([(607, 578), (609, 620), (606, 668)], (8, 13, 10))],
                swell=(580, 600, 45, 45, .4), soft=3.5, strength=26, fade=(668, 640), ring=None),
}

# Pieces that are painted again, larger: x, y, width, height in the side view, then the size of the painting.
# blend = columns over which the new piece takes over from what lies there already
PIECES = {
    "front": dict(box=(40, 160, 1093, 733), painted=(1312, 880), blend=None),
    "rear": dict(box=(994, 190, 896, 512), painted=(1344, 768), blend=(1066, 1122)),
}

# ---------- light.py: where the light meets which part, river positions ----------

# Sail (with the upper tail fin) and lower tail fin. seam = the dark painted line where the fin grows out of the body:
# a rough line is enough, light.py finds the true one between x1 and x2, up to `up` pixels above and `down` pixels
# below it. corners = close the area between seam and fin edge, anywhere outside the body.
SAIL = dict(seam=dict(line=[(560, 462), (588, 470), (640, 477), (700, 467), (780, 463), (870, 463), (960, 468),
                            (1000, 475), (1050, 488), (1100, 499), (1200, 513), (1300, 521), (1400, 527), (1500, 524),
                            (1600, 516), (1700, 501), (1779, 488)], x1=640, x2=1720, up=9, down=7),
            corners=[(1790, 200), (560, 200)], from_x=575,
            sunny=(1230, 620), tall=200)  # the sun shines through at the front (x 620) and at the top
LOWER_FIN = dict(seam=dict(line=[(1060, 572), (1100, 567), (1200, 561), (1300, 556), (1400, 551), (1500, 543),
                                 (1600, 528), (1700, 507), (1779, 488)], x1=1090, x2=1690, up=9, down=9),
                 corners=[(1790, 640), (1060, 640)], from_x=1056, above=640)
ARM = dict(middle=(648, 612), half_size=(36, 50))
FAR_LEG = [(940, 625), (1008, 588), (1090, 700), (1090, 820), (1010, 820), (1030, 740), (960, 660)]
BELLY_SHADE = dict(rows=(560, 660), middle_x=760, half_width=130)
WATER_GLOW = dict(rows=(440, 620))  # light thrown back by the water: starts at the first row, full at the second
