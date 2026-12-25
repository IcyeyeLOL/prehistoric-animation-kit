"""The fossil workroom behind the two cut bones: everything that is done by code between and after the paintings.

    python workroom.py guide      room_draft_11.png -> room_guide.png        (before the painting room_fossils)
    python workroom.py finish     room_large_51.png -> workroom.png          (the picture the film uses)
    python workroom.py small      workroom.png -> workroom_small.png         (the example of style for the boathouse)

All pixel positions belong to exactly these paintings. For another room, look at the painting and set them anew.
"""
import sys

import cv2
import numpy as np

from helpers import MASKS, OUT, blur, brightness, fill_screen, grid, polygon, read, read_unit, save_unit, smooth

WIDTH, HEIGHT = 1920, 1080


def make_guide():
    """Turn the first small painting into a guide with everything in its right place.

    The painter does not follow words like "at the far left" well, but it keeps the places of a guide picture.
    So: the window goes to the far left, and calm wall comes where the labels will stand.
    """
    draft = read(f"{OUT}/room_draft_11.png")
    height, width = 1097, 1920  # the draft is 1344 x 768; this is the same shape
    room = cv2.resize(draft, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    rows, columns = grid(height, width)

    # The pinned drawings at the right would sit behind a label: put plain wood of the same wall over them.
    hole = np.zeros((height, width), np.uint8)
    cv2.fillPoly(hole, [np.int32([(1400, 20), (1770, 60), (1690, 310), (1395, 260)])], 255)
    wood = cv2.inpaint(
        (room * 255).astype(np.uint8), cv2.dilate(hole, np.ones((9, 9), np.uint8)), 9, cv2.INPAINT_TELEA
    ).astype(np.float32) / 255
    cover = blur((hole > 0) * 1.0, 8)[..., None]
    grain = (np.sin(np.arange(width) / 28.0) * 0.012)[None, :, None]
    room = room * (1 - cover) + (blur(wood, 14) + grain) * cover

    # Squeeze the window into the far left and stretch the plain wall beside it (only above the table).
    source_column = np.interp(np.arange(width), [0, 330, 800, width], [0, 640, 800, width]).astype(np.float32)
    above_table = smooth(560, 470, rows)
    from_column = columns + (source_column[None] - columns) * above_table
    room = cv2.remap(np.float32(room), from_column.astype(np.float32), rows, cv2.INTER_CUBIC)

    # Lighter honey-coloured wood at the right side, but not on the table.
    right = smooth(1340, 1480, columns + (rows - 540) * 0.25 * (rows > 540))
    table = (rows > 540) & (columns < 1600 + (rows - 540) * 0.58)
    right = blur(right * (~table), 6)[..., None]
    lab = cv2.cvtColor(np.clip(room, 0, 1), cv2.COLOR_BGR2LAB)
    honey = lab.copy()
    honey[..., 0] = 26 + lab[..., 0] * 0.95
    honey[..., 1] = 10 + (lab[..., 1] - 20) * 0.25
    honey[..., 2] = 34 + (lab[..., 2] - 25) * 0.4
    room = room * (1 - right) + cv2.cvtColor(honey, cv2.COLOR_LAB2BGR) * right

    small = np.clip(cv2.resize(room, (1344, 768), interpolation=cv2.INTER_AREA), 0, 1)
    cv2.imwrite(f"{OUT}/room_guide.png", (small * 255).astype(np.uint8))


def finish():
    """The large painting, nearly untouched. Only places that compete with the bones are calmed.

    Seven versions with stronger corrections were worse than the painting itself, so every step here is small.
    """
    room = fill_screen(read(f"{OUT}/room_large_51.png")).astype(np.float32) / 255
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
    shape = room.shape

    # 1. Depth: the wall is softened by 2.5 pixels, the cabinet by 1.75. The table stays sharp.
    cabinet = polygon(shape, [(700, -9), (1430, -9), (1352, 300), (1240, 547), (830, 547), (796, 300)], 2.5)
    above_table = smooth(548, 540, rows)
    room = room + (blur(room, 2.5) - room) * ((1 - cabinet) * above_table)[..., None]
    room = room + (blur(room, 1.75) - room) * (cabinet * above_table)[..., None]
    room = np.float32(room)

    # 2. The painted skull is as pale as the bones in front of it: 15 % darker, all colours alike.
    hsv = cv2.cvtColor(room, cv2.COLOR_BGR2HSV)
    skull = polygon(shape, cv2.ellipse2Poly((988, 250), (128, 70), 0, 0, 360, 6), 4)
    skull = skull * smooth(0.50, 0.66, hsv[..., 2]) * smooth(0.62, 0.48, hsv[..., 1])
    room = room * (1 - 0.15 * blur(skull, 1.2))[..., None]

    # 3. Red muscle melted into red-brown wood at the right: light on the wood beside the right thigh.
    bones = read_unit(f"{MASKS}/pair_alpha.png")  # where the two bones stand in this picture
    distance = cv2.distanceTransform((bones < 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    beside = smooth(125, 15, distance) * (columns > 1700) * smooth(520, 660, rows) * smooth(1085, 960, rows)
    beside = (blur(beside, 9) * (columns > 1700))[..., None]
    room = room * (1 + beside * np.float32((0.40, 1.02, 1.06))) + beside * np.float32((0.0, 0.025, 0.055))

    # 4. Nothing in the room may be brighter than the bones: softly held below 212 of 255.
    light = brightness(room)
    top = 212 / 255
    knee = 0.82 * top
    held = np.where(light > knee, knee + (top - knee) * (1 - np.exp(-(light - knee) / (top - knee))), light)
    room = room * (held / np.maximum(light, 1e-3))[..., None]

    # 5. Two more places where wood and muscle were too alike: behind the left thigh and at the lower left.
    corner = 0.7 * polygon(shape, [(40, 985), (112, 985), (125, 1090), (40, 1090)], 12)
    behind = polygon(shape, [(745, 455), (838, 455), (862, 541), (790, 541)], 8)
    lift = blur(np.maximum(behind, corner), 4) * smooth(545, 539, rows) + blur(corner, 4)
    hsv = cv2.cvtColor(np.float32(np.clip(room, 0, 1)), cv2.COLOR_BGR2HSV)
    grey_bowl = polygon(shape, [(735, 425), (822, 425), (828, 500), (735, 500)], 6)
    grey_bowl = blur(grey_bowl * smooth(0.50, 0.34, hsv[..., 1]), 2.5)
    honey = np.float32((0.50, 0.80, 1.10)) * 0.82 - 1
    room = room + brightness(room)[..., None] * honey * grey_bowl[..., None] * 0.75
    lift = (lift * smooth(0.62, 0.34, brightness(room)))[..., None]
    room = room * (1 + lift * np.float32((0.35, 0.80, 0.75))) + lift * np.float32((0.0, 0.03, 0.045))

    # 6. The left thigh throws a soft warm shadow on the table, longer towards us, to the lower right.
    left_bone = bones * (columns < 972)
    shift = np.interp(rows[:, 0], [540, 600, 700, 800, 900, 1080], [16, 44, 78, 104, 122, 140])
    shift = shift[:, None].astype(np.float32)
    shadow = cv2.remap(left_bone, np.float32(columns) - shift, np.float32(rows) - shift * 0.55, cv2.INTER_LINEAR)
    shadow = shadow * 0.5 + blur(shadow, 5) * 0.5
    shadow = blur(shadow, 4) * smooth(541, 549, rows)
    room = room * (1 - shadow[..., None] * np.float32((0.52, 0.50, 0.33)))

    save_unit(f"{OUT}/workroom.png", room)


def small_copy():
    """The finished workroom at 1024 x 576: the boathouse painting borrows its style from it."""
    room = read(f"{OUT}/workroom.png")
    cv2.imwrite(f"{OUT}/workroom_small.png", cv2.resize(room, (1024, 576), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    steps = {"guide": make_guide, "finish": finish, "small": small_copy}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit("workroom.py " + "|".join(steps))
    steps[sys.argv[1]]()
