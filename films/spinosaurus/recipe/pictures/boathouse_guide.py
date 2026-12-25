"""Turns the first small boathouse painting into the guide for the large one.

    python boathouse_guide.py     boathouse_draft_11.png -> boathouse_guide.png, boathouse_depth.npy

The painter keeps what a guide shows, mistakes included. So everything wrong is taken out here first: thin
black lines, invented things, wrong sizes, and light that does not match the approved workroom.
Positions belong to exactly this draft. boathouse_depth.npy holds the distance of every point in metres;
the finishing step uses it to make far things softer.
"""
import cv2
import numpy as np

from boathouse_model import (
    CENTRE_X, EYE_HEIGHT, FOCAL, ANIMAL_DISTANCE, HEIGHT, HORIZON_Y, WIDTH, GREEN_BOARDS,
    Room, back_wall, floor_boards, river_view, roof, side_wall, workbench,
)
from helpers import EYE, OUT, colour, grid, read, smooth

ROWS, COLUMNS = grid(HEIGHT, WIDTH)
# Positions were read from a side-by-side view, 1440 wide, in which the draft began at row 810.
VIEW = 1.3333
VIEW_TOP = 810
TURN = -24  # turn of the room, as in the model


def blur(picture, size, size_y=None):
    return cv2.GaussianBlur(picture, (0, 0), size, sigmaY=size_y or size)


def at(*points):
    """Points of the side-by-side view -> points of the picture."""
    return [(x * VIEW, (y - VIEW_TOP) * VIEW) for x, y in points]


def bare_room():
    """The model without things in it: only floor, walls and roof."""
    room = Room(turn=TURN)
    back = 24.0
    left, right = -13.0, 17.0
    floor_boards(room, left, right, 2, 17.2)
    room.surface([(2.2, 0, 17.2), (right, 0, 17.2), (right, 0, back), (2.2, 0, back)], "865D32", behind=30)
    room.surface([(left, -0.5, 17.2), (2.2, -0.5, 17.2), (2.2, -0.5, back), (left, -0.5, back)], "88A07A", behind=45)
    back_wall(room, left, right, 10.0, back, GREEN_BOARDS, gate=(-8.6, 1.0, 0.0, 3.9))
    side_wall(room, right, 2, back, 10.0, ("7C6A4A", "766446", "83704F", "716043"))
    roof(room, left, right, 4, back, 8.7, 12.3)
    return room


def depth_map():
    """Distance of every point from the eye in metres, worked out exactly on every flat piece of the model."""
    depth = np.full((HEIGHT, WIDTH), 60.0, np.float32)
    for _, _, corners, _ in sorted(bare_room().surfaces, key=lambda item: -item[0]):
        points = np.clip(Room.to_pixels(corners), -1e5, 1e5)
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv2.fillPoly(mask, [np.int32(points)], 1)
        inside = mask > 0
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        ray_x = (COLUMNS[inside] - CENTRE_X) / FOCAL
        ray_y = (HORIZON_Y - ROWS[inside]) / FOCAL
        distance = (normal @ corners[0] - normal[1] * EYE_HEIGHT) / (
            normal[0] * ray_x + normal[1] * ray_y + normal[2] + 1e-9
        )
        depth[inside] = np.clip(distance, 2, 60)
    return depth


def put_patch(picture, points, source, soft):
    """Take a polygon of the picture from another picture, with a soft edge."""
    mask = np.zeros((HEIGHT, WIDTH), np.float32)
    cv2.fillPoly(mask, [np.int32(points)], 1.0)
    mask = blur(mask, soft)[..., None]
    return picture * (1 - mask) + source * mask


def draw_things(picture, add):
    """Draw model things over the picture. Drawn once on black and once on white, so that their edges are known."""
    room = Room(turn=TURN)
    add(room)
    on_black = room.draw(np.zeros((HEIGHT, WIDTH, 3), np.float32), haze_strength=0.0)
    on_white = room.draw(np.ones((HEIGHT, WIDTH, 3), np.float32), haze_strength=0.0)
    cover = 1 - np.clip((on_white - on_black).mean(2, keepdims=True), 0, 1)
    return picture * (1 - cover) + on_black


def room_point(column, distance, height=0.0):
    """The point of the room that is seen in this picture column at this distance."""
    x = (column - CENTRE_X) * distance / FOCAL
    z = distance - ANIMAL_DISTANCE
    cos, sin = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
    return x * cos - z * sin, height, x * sin + z * cos + ANIMAL_DISTANCE


def fill_from_sides(picture, x0, x1, y0, y1):
    """Fill a strip row by row from the boards left and right of it."""
    x0, x1 = int(x0 * VIEW), int(x1 * VIEW)
    y0, y1 = int((y0 - VIEW_TOP) * VIEW), int((y1 - VIEW_TOP) * VIEW)
    left = blur(picture[y0:y1, x0 - 14:x0 - 2].mean(1, keepdims=True), 0.6)
    right = blur(picture[y0:y1, x1 + 2:x1 + 14].mean(1, keepdims=True), 0.6)
    share = np.linspace(0, 1, x1 - x0)[None, :, None]
    picture = picture.copy()
    picture[y0:y1, x0:x1] = left * (1 - share) + right * share
    return picture


def wooden_bar(picture, start, end, thick, paint):
    """A clean beam, lighter on its upper side."""
    start, end = np.float32(at(start)[0]), np.float32(at(end)[0])
    length = np.linalg.norm(end - start)
    along = (end - start) / length
    across = np.float32((-along[1], along[0]))
    side = (COLUMNS - start[0]) * across[0] + (ROWS - start[1]) * across[1]
    forward = (COLUMNS - start[0]) * along[0] + (ROWS - start[1]) * along[1]
    mask = (
        np.clip(thick / 2 - np.abs(side) + 0.5, 0, 1)
        * np.clip(forward + 0.5, 0, 1)
        * np.clip(length - forward + 0.5, 0, 1)
    )
    down = side * (1 if across[0] + across[1] > 0 else -1)
    shaded = colour(paint) * (1 - 0.32 * down / thick * 2 * 0.7)[..., None]
    return picture * (1 - mask[..., None]) + shaded * mask[..., None]


def repair_walls(picture, model):
    """Clean boards where the painter had invented things."""
    model_shade = blur(model, 60)
    clean = model / np.maximum(model_shade, 0.02) * (
        picture[430:500, 1100:1270].mean((0, 1)) * (1.10 - 0.16 * smooth(300, 760, ROWS))[..., None]
    )
    picture = put_patch(picture, at((566, 926), (737, 947), (737, 1364), (566, 1364)), clean, 2)

    # The wall right of the big post: colour from the clean boards beside it, with their joints every 50 pixels.
    for x0, x1, y0, y1 in ((777, 962, 973, 1176), (777, 813, 1176, 1392)):
        x0, x1 = int(x0 * VIEW), int(x1 * VIEW)
        y0, y1 = int((y0 - VIEW_TOP) * VIEW), int((y1 - VIEW_TOP) * VIEW)
        upper = y1 < 700
        if upper:
            source = picture[y0:y1, int(964 * VIEW):int(972 * VIEW)]
        else:
            source = picture[y0:y1, x1 + 2:x1 + 8]
        boards = blur(source.mean(1, keepdims=True), 0.6)
        joints = np.ones((1, x1 - x0, 1), np.float32)
        joints[:, 14::50] = 0.80
        joints[:, 15::50] = 0.86
        mask = np.zeros((HEIGHT, WIDTH), np.float32)
        mask[y0:y1, x0:x1] = 1
        if upper:
            mask = blur(mask, 9) * (COLUMNS > 1034) * (ROWS > (952 - VIEW_TOP) * VIEW)
        else:
            mask = blur(mask, 1.2)
        # A border of 26 pixels continues the boards, so that the soft edge has the right colour to fade into.
        filled = picture.copy()
        filled[y0:y1, x0:x1] = boards * joints
        filled[y1:y1 + 26, x0:x1] = (boards * joints)[-1:]
        filled[y0:y1, x1:x1 + 26] = boards
        filled[y0 - 26:y0, x0:x1] = (boards * joints)[:1]
        picture = picture * (1 - mask[..., None]) + filled * mask[..., None]
    picture = fill_from_sides(picture, 980, 1016, 990, 1236)
    return fill_from_sides(picture, 1166, 1326, 1296, 1392)


def repair_gate(picture):
    """A pale square and an oar in front of the river out; river up to the post; clean beams around the gate."""
    hole = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(hole, [np.int32(at((392, 1052), (532, 1070), (532, 1150), (392, 1150)))], 255)
    whole = (np.clip(picture, 0, 1) * 255).astype(np.uint8)
    sky = cv2.inpaint(whole, hole, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255
    picture = put_patch(picture, at((396, 1056), (505, 1056), (520, 1110), (520, 1146), (396, 1146)), blur(sky, 6), 3)

    # The strip beside the post is the mirror image of the river next to it.
    x0 = int(462 * VIEW)
    wide = int(536 * VIEW) - x0
    y0, y1 = int(250 * VIEW), int(606 * VIEW)
    picture[y0:y1, x0:x0 + wide] = picture[y0:y1, x0 - wide:x0][:, ::-1]
    column = int(400 * VIEW)
    plain = blur(np.repeat(picture[:, column:column + 1], WIDTH, 1), 3)
    picture = put_patch(picture, at((405, 1052), (540, 1060), (540, 1130), (405, 1130)), plain, 2)

    picture = wooden_bar(picture, (412, 1034), (540, 1158), 26, "7A4E22")
    picture = wooden_bar(picture, (289, 1021), (578, 1053), 42, "85562A")
    picture = wooden_bar(picture, (549, 962), (549, 1412), 38, "8A5A28")
    return fill_from_sides(picture, 488, 530, 1408, 1428)


def clean_floor(picture, model):
    """Clubs, tubs and ropes out: plain boards with one warm pool of evening light from the gate to the lower right."""
    floor = np.zeros((HEIGHT, WIDTH), np.float32)
    outline = at((0, 1486), (400, 1452), (745, 1418), (1440, 1380), (1440, 1625), (0, 1625))
    cv2.fillPoly(floor, [np.int32(outline)], 1.0)
    floor = blur(floor, 2)[..., None]
    lit = np.exp(-(((COLUMNS - 760) - (ROWS - 900) * 1.4) / 760) ** 2 - ((ROWS - 890) / 210) ** 2)
    lit = np.clip(lit, 0, 1)[..., None]
    boards = model / np.maximum(model[860:1060, 500:1500].mean((0, 1)), 0.01)
    boards = boards * (colour("6E4A22") * (1 - lit) + colour("CE9646") * lit)
    return picture * (1 - floor) + boards * floor


def set_light(picture):
    """Same brightness steps as the workroom (there 5/25/50/75/95 % of the points lie at 53/81/105/146/194)."""
    light = np.clip(picture @ EYE * 255, 0, 255)
    steps = np.interp(
        light, [0, 14, 24, 36, 52, 104, 180, 225, 255], [30, 38, 50, 70, 92, 136, 182, 204, 212]
    ).astype(np.float32)
    picture = np.clip(picture * (blur(steps, 0.8) / np.maximum(light, 6))[..., None], 0, 1.4)
    grey = picture.mean(2, keepdims=True)
    picture = grey + (picture - grey) * 0.92

    # Right half and ceiling lie in reflected evening light: warm.
    warm = smooth(1450, 1620, COLUMNS) * smooth(790, 700, ROWS)
    warm = warm + smooth(280, 60, ROWS - 0.10 * (COLUMNS - 960)) * smooth(380, 520, COLUMNS)
    warm = np.clip(warm, 0, 1)[..., None]
    light = (picture @ EYE)[..., None]
    return picture * (1 - 0.6 * warm) + light * colour("E0A560") / 0.68 * 0.6 * warm


def green_cloth(picture):
    """The sail cloth at the upper left, with soft folds, like the curtain in the workroom."""
    mask = np.zeros((HEIGHT, WIDTH), np.float32)
    hem = [(x, 446 + 7 * np.sin(x * 0.045)) for x in np.linspace(46, 386, 40)[::-1]]
    cv2.fillPoly(mask, [np.int32([(46, -5), (386, -5)] + hem)], 1.0)
    mask = blur(mask, 1.0)[..., None]
    wave = (COLUMNS - 46) / 340 * 2 * np.pi * 4.5 + 0.35 * np.sin(ROWS / 160.0)
    fold = 0.5 + 0.5 * np.sin(wave) * (0.75 + 0.25 * np.sin(wave * 0.37 + 1))
    lit = (0.35 + 0.5 * fold + 0.16 * smooth(420, 0, ROWS) * smooth(400, 120, COLUMNS))[..., None]
    cloth = colour("25481F") * (1 - lit) + colour("6C9340") * lit
    return picture * (1 - mask) + cloth * mask


def add_true_sized_things(picture):
    """Bench 0.9 m high, oars 2.6 m long, a lantern, each at its real distance."""

    def bench_and_oar(room):
        x, _, z = room_point(1660, 20.2)
        workbench(room, x - 0.85, x + 0.85, z)
        foot, tip = room_point(748, 16.6), room_point(772, 17.2, 2.55)
        room.beam(foot, tip, 0.055, "B98F55")
        room.beam(np.add(foot, np.subtract(tip, foot) * 0.74), tip, 0.15, "C39A5C")

    def oars_and_lantern(room):
        for i, column in enumerate((868, 890, 912, 934)):
            foot, tip = room_point(column, 23.4), room_point(column - 6 + 3 * i, 23.9, 2.6)
            room.beam(foot, tip, 0.06, "A87A42")
            room.beam(np.add(foot, np.subtract(tip, foot) * 0.76), tip, 0.17, "C08F50")
        x, _, z = room_point(1163, 17.0)
        room.beam((x, 5.3, z), (x, 6.2, z), 0.035, "4A3420")
        room.box(x - 0.13, x + 0.13, 4.6, 4.96, z - 0.13, z + 0.13, "9A8F62")
        room.box(x - 0.18, x + 0.18, 4.96, 5.04, z - 0.18, z + 0.18, "5A4028")
        room.box(x - 0.18, x + 0.18, 4.52, 4.6, z - 0.18, z + 0.18, "5A4028")
        room.beam((x, 5.0, z), (x, 5.3, z), 0.1, "5A4028")

    return draw_things(draw_things(picture, bench_and_oar), oars_and_lantern)


def hanging_net(picture):
    """A brown fishing net in front of the wall."""

    def knot(across, down):
        x = 598 + 134 * across
        y = 150 + 8 * across + 205 * down + 34 * np.sin(np.pi * across) * (1 - 0.3 * down)
        return int(x * VIEW), int(y * VIEW)

    paint = (colour("8A6236") * 0.95).tolist()
    steps = np.linspace(0, 1, 13)
    for i in range(12):
        for a, b in zip(steps[:-1], steps[1:]):
            cv2.line(picture, knot(i / 11, a), knot(i / 11, b), paint, 3, cv2.LINE_AA)
            cv2.line(picture, knot(a, i / 11), knot(b, i / 11), paint, 3, cv2.LINE_AA)
    return picture


def things_on_the_floor(picture):
    """One oar and one coil of rope in front, both with a soft shadow. Things near the eye give the room depth."""
    layer = picture.copy()
    cover = np.zeros((HEIGHT, WIDTH), np.float32)

    def ink(draw, paint):
        nonlocal cover
        draw(layer, colour(paint).tolist())
        shape = np.zeros((HEIGHT, WIDTH), np.float32)
        draw(shape, 1.0)
        cover = np.maximum(cover, shape)

    def line(start, end, thick, paint):
        ink(lambda image, tone: cv2.line(image, start, end, tone, thick, cv2.LINE_AA), paint)

    line((66, 978), (420, 1010), 15, "8A5A28")
    line((66, 975), (420, 1007), 7, "D09A54")
    blade = np.int32([(392, 1003), (430, 997), (480, 996), (540, 1003), (562, 1014), (556, 1028), (520, 1034),
                      (460, 1030), (410, 1016)])
    ink(lambda image, tone: cv2.fillPoly(image, [blade], tone, cv2.LINE_AA), "4F7A35")
    line((430, 1008), (548, 1016), 6, "86AA58")

    # The coil is 0.8 m across: flat rings that lie on each other, open in the middle, with a loose end.
    for up, outer in ((0, 88), (-9, 84), (-18, 80), (-26, 74)):
        for radius in (outer, outer - 17, outer - 34):
            size = (radius, int(radius * 0.34))
            ink(lambda image, tone: cv2.ellipse(image, (1748, 1016 + up), size, 0, 0, 360, tone, 13, cv2.LINE_AA), "7E5626")
            ink(lambda image, tone: cv2.ellipse(image, (1748, 1013 + up), size, 0, 0, 360, tone, 7, cv2.LINE_AA), "C89C5A")
            for angle in np.arange(0, 360, 14):
                x = 1748 + radius * np.cos(np.radians(angle))
                y = 1014 + up + radius * 0.34 * np.sin(np.radians(angle))
                strand = (int(x - 3), int(y - 5)), (int(x + 3), int(y + 5))
                cv2.line(layer, *strand, colour("8F6430").tolist(), 2, cv2.LINE_AA)
    end_low = np.int32([(1670, 1030), (1640, 1048), (1600, 1050), (1572, 1040)])
    end_top = np.int32([(1670, 1027), (1640, 1045), (1600, 1047), (1572, 1037)])
    ink(lambda image, tone: cv2.polylines(image, [end_low], False, tone, 13, cv2.LINE_AA), "8F6430")
    ink(lambda image, tone: cv2.polylines(image, [end_top], False, tone, 7, cv2.LINE_AA), "C89C5A")

    picture = picture * (1 - cover[..., None]) + layer * cover[..., None]
    shadow = np.roll(blur(cover, 9, 4), (9, 10), (0, 1)) * 1.1 - cover
    shadow = np.clip(shadow, 0, 1)[..., None]
    return picture * (1 - 0.45 * shadow * smooth(860, 900, ROWS)[..., None])


def make_guide():
    draft = cv2.resize(read(f"{OUT}/boathouse_draft_11.png"), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    picture = draft.astype(np.float32) / 255

    # Thin black lines out: they make a painting look like a comic. A little is kept as soft joints.
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    without_lines = cv2.morphologyEx((picture * 255).astype(np.uint8), cv2.MORPH_CLOSE, brush)
    picture = picture * 0.30 + blur(without_lines.astype(np.float32) / 255, 1.2) * 0.70

    model = bare_room().draw(river_view(), haze_strength=0.12)
    picture = repair_walls(picture, model)
    picture = repair_gate(picture)
    picture = clean_floor(picture, model)
    picture = set_light(picture)
    picture = green_cloth(picture)
    picture = add_true_sized_things(picture)
    picture = hanging_net(picture)
    picture = things_on_the_floor(picture)
    cv2.imwrite(f"{OUT}/boathouse_guide.png", np.clip(picture * 255 + 0.5, 0, 255).astype(np.uint8))
    np.save(f"{OUT}/boathouse_depth.npy", depth_map().astype(np.float16))


if __name__ == "__main__":
    make_guide()
