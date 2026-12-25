"""The living skin: painted on the computer, then fitted to exactly the outline of the opened animal.

Same outline = the skin can slide off without a jump. Steps, all files in one work folder:

    skin.py first <painting.png> <guide.png> <work>    a first, small painting of the whole animal -> first_skin.png
    skin.py muscles <work>                             draws muscles, scales and fin colours on it -> skin_guide.png
    skin.py pieces <work>                              cuts the guide into pieces -> piece_front.png, piece_rear.png
    (paint every piece again, larger: engine/paint.py with prompts.json)
    skin.py join <work> front=<painting> rear=<painting>       fits the painted pieces -> living_skin.png

first_skin.png is 1920 x 1080 (side view), skin_guide.png and living_skin.png are 3840 x 2160, twice as fine.
Needs three pictures of the animal straight from the side, all in the same place:
    pictures/outline.png      1920 x 1080, the body in white. For a new animal: the see-through channel of the first
                              picture of its 3D flight, out/tour/0000.png.
    pictures/parts.png        3840 x 2160, painted in flat colours: blue = head, body and tail core, green = near arm
                              and leg, red = far arm and leg. What is in the outline but in no part is sail or fin.
    pictures/first_guide.png  1344 x 768 on plain tan: a simple flat picture of the living animal in that outline,
                              colours and stripes in place, no shine. It only has to be right, not beautiful.
"""
import os
import sys

import cv2
import numpy as np

import measures as m
from bend import align, bend, find_animal, keep_inside, overlap, soften

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE + "/../../river")
from living import colour, mix, ramp

TAN = colour("DDBB8A")  # plain ground behind the animal in every guide
Y, X = np.mgrid[0:2160, 0:3840].astype(np.float32) / 2  # side view position of every pixel of the fine skin


# ---------- reading, writing, colours ----------

def read(path, flag=cv2.IMREAD_COLOR):
    picture = cv2.imread(path, flag)
    if picture is None:
        raise SystemExit(f"Missing picture: {path}")
    return picture


def read_float(path):
    return read(path).astype(np.float32) / 255


def save(path, picture):
    cv2.imwrite(path, (np.clip(picture, 0, 1) * 255 + .5).astype(np.uint8))


def to_lab(picture):
    """Lightness (0 to 100) and two colour numbers: lets us change light without touching colour."""
    return cv2.cvtColor(picture.astype(np.float32), cv2.COLOR_BGR2LAB)


def from_lab(picture):
    return np.clip(cv2.cvtColor(picture.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1)


def share(mask):
    """An 8-bit mask as float 0 to 1."""
    return mask.astype(np.float32) / 255


def outline():
    """The wanted outline, side view size."""
    return read(HERE + "/pictures/outline.png", cv2.IMREAD_GRAYSCALE)


def fine_outline():
    """The outline twice as fine, with a smooth edge one pixel wide."""
    big = cv2.resize(outline(), (3840, 2160), interpolation=cv2.INTER_CUBIC)
    big = np.clip((soften(big.astype(np.float32), 1.2) - 127.5) * .02 + .5, 0, 1)
    return (big * 255).astype(np.uint8)


# ---------- 1 first painting ----------

def fit_first(painting, guide):
    """The first painting (1344 x 768) bent onto the outline."""
    def side_view(picture):  # 1344 x 768 enlarges to 1920 x 1097; the lowest 17 rows are spare
        return cv2.resize(picture, (1920, 1097), interpolation=cv2.INTER_CUBIC)[:1080]

    wanted = outline()
    painting = align(side_view(painting), side_view(guide))
    found = find_animal(painting, wanted, 9)
    bent, edge = bend(painting, found, wanted, reach=14, limit=8)
    print(f"painted outline against the wanted one: {overlap(found, wanted):.2%}, after bending {overlap(edge, wanted):.2%}")
    return keep_inside(bent, edge, wanted, 2)


# ---------- 2 guide with muscles, scales and fins ----------

def curve(points, steps, closed=False):
    """A smooth curve through the points (Catmull-Rom)."""
    p = [np.array(q, float) for q in points]
    p = [p[-1]] + p + p[:2] if closed else [2 * p[0] - p[1]] + p + [2 * p[-1] - p[-2]]
    out = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:]):
        for t in np.linspace(0, 1, steps, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out if closed else out + [p[-2]])


def muscle(points, thickness, x, y):
    """Height of one muscle: a rounded band along a curve, thick in the middle."""
    path = curve(points, 24)
    along = np.linspace(0, 1, len(path))
    radius = np.interp(along, np.linspace(0, 1, len(thickness)), thickness)
    height = np.zeros(x.shape, np.float32)
    for (px, py), r in zip(path, radius):
        height = np.maximum(height, np.sqrt(np.maximum(r * r - (x - px) ** 2 - (y - py) ** 2, 0)))
    return height


def light_on(height, softness, sun=(-.55, -.62, .56)):
    """Light on a form given as heights; the sun stands at the upper left."""
    height = soften(height, softness)
    right = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 4
    down = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 4
    length = np.sqrt(right * right + down * down + 1)
    return (-right * sun[0] - down * sun[1] + sun[2]) / length / np.sqrt(sun[0] ** 2 + sun[1] ** 2 + sun[2] ** 2)


def scales(shape, size, seed=1):
    """Small pebbly scales: light in the middle, dark in the grooves. Centres lie on a shaken honeycomb."""
    from scipy.spatial import cKDTree
    step = size * 2
    row, column = np.mgrid[-2:shape[0] / step / .87 + 2, -2:shape[1] / step + 2]
    centres = np.stack([(row * step * .87).ravel(), ((column + .5 * (row % 2)) * step).ravel()], 1)
    centres = centres + np.random.default_rng(seed).normal(0, step * .16, centres.shape)
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    far, _ = cKDTree(centres).query(np.stack([y.ravel(), x.ravel()], 1), k=2, workers=-1)
    groove = ((far[:, 1] - far[:, 0]) / step).reshape(shape).astype(np.float32)
    return ramp(0, .45, groove) - .62


def paint_fins(lab, body, parts):
    """Sail and tail fin: one thick rust red skin with a light ochre edge; the painted ribs stay."""
    solid = parts.max(2)
    fin = share(cv2.subtract(body, solid)) * ((Y < m.FIN["above"]) | (X > m.FIN["tail_from"])) * (Y < m.FIN["below"])
    fin = soften(fin, 1.2)
    light = lab[..., 0]
    ribs = light - soften(light, 40)
    tone = 34 + 7 * ramp(620, 200, Y) + ribs * 1.15
    base = to_lab(colour(m.FIN["colour"])[None, None])[0, 0]
    new = np.dstack([tone, base[1] + (tone - 34) * .25, base[2] + (tone - 34) * .35])
    wide = 11 * ramp(520, 700, X) * (1 - ramp(1040, 1160, X)) + 8 + 10 * ramp(545, 580, Y)  # width of the edge band
    inward = cv2.distanceTransform((body > 127).astype(np.uint8), cv2.DIST_L2, 5) / 2
    band = 1 - ramp(wide * .55, wide * 1.5, inward)
    ochre = to_lab(colour(m.FIN["edge"])[None, None])[0, 0]
    edge = np.dstack([np.full_like(light, ochre[0]) + ribs * .8, np.full_like(light, ochre[1]),
                      np.full_like(light, ochre[2])])
    return mix(lab, mix(new, edge, band * .92), fin)


def paint_muscles(lab, name, region, flank):
    """Replace the smooth form of a thigh or arm by real muscle bands with scales on them. Changes lab."""
    part = m.MUSCLES[name]
    x0, y0, width, height = part["box"]
    area = np.s_[y0 * 2:(y0 + height) * 2, x0 * 2:(x0 + width) * 2]
    x, y, region = X[area], Y[area], region[area]
    form = np.maximum.reduce([muscle(points, thick, x, y) for points, thick in part["bands"]])
    mx, my, half_w, half_h, swell = part["swell"]
    round_form = 1 - ((x - mx) / half_w) ** 2 - ((y - my) / half_h) ** 2
    form = form * .75 + 26 * np.sqrt(np.clip(round_form, 0, 1)) * swell
    light = (light_on(form, part["soft"] * 1.6) - .56) * part["strength"]
    new = np.dstack([flank[0] + light, flank[1] + 1 - light * .12, flank[2] + 1 + light * .15])
    new[..., 0] += scales(x.shape, m.SCALE_SIZE[name]) * 9
    lab[area] = mix(lab[area], new, soften(region, 3) * ramp(*part["fade"], y) * .92)
    if part["ring"]:  # soften the hard dark ring the painter drew around the top of the thigh
        first_row, *rows = part["ring"]
        edge = ramp(*rows, y) * np.exp(-((soften(region, 4) - .5) / .28) ** 2) * (y > first_row)
        blurred = np.dstack([soften(lab[area][..., i], 9) for i in range(3)])
        lab[area] = mix(lab[area], blurred, edge * .85)


def scale_limbs(lab, limb, strength):
    """Scales on the smooth lower legs and arms too. Changes lab."""
    rows, columns = np.where(limb > 127)
    area = np.s_[rows.min():rows.max(), columns.min():columns.max()]
    y = Y[area]
    lab[area][..., 0] += (scales(y.shape, m.SCALE_SIZE["limbs"], 5) * 7 * strength * soften(share(limb[area]), 2)
                          * ramp(640, 660, y) * ramp(835, 815, y))


def make_guide(first_skin):
    """The picture the painter gets: right forms and colours, still rough."""
    body, parts = fine_outline(), read(HERE + "/pictures/parts.png")
    lab = to_lab(cv2.resize(first_skin, (3840, 2160), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255)
    if m.FIN:
        lab = paint_fins(lab, body, parts)
    x1, x2, y1, y2 = m.FLANK
    flank = np.median(lab[2 * y1:2 * y2, 2 * x1:2 * x2].reshape(-1, 3), 0)

    split = m.LIMBS_SPLIT_X * 2
    limbs = {}
    for name, channel in (("near", 1), ("far", 2)):
        arm, leg = parts[..., channel].copy(), parts[..., channel].copy()
        arm[:, split:] = 0
        leg[:, :split] = 0
        limbs[name + " arm"], limbs[name + " leg"] = arm, leg
    thigh = np.round(curve(m.THIGH, 14, closed=True) * 2).astype(np.int32)
    thigh = share(cv2.fillPoly(np.zeros((2160, 3840), np.uint8), [thigh], 255))
    paint_muscles(lab, "thigh", soften(thigh, 2), flank)
    paint_muscles(lab, "arm", share(limbs["near arm"]), flank)
    for name, strength in (("near leg", 1.), ("far leg", .8), ("near arm", .7), ("far arm", .7)):
        scale_limbs(lab, limbs[name], strength)
    return mix(np.broadcast_to(TAN, lab.shape), from_lab(lab), share(body))


# ---------- 3 pieces out, 4 pieces back in ----------

def cut_piece(picture, name):
    """One piece of a 3840 wide picture in the size in which it is painted."""
    x, y, width, height = m.PIECES[name]["box"]
    size = m.PIECES[name]["painted"]
    way = cv2.INTER_AREA if size[0] < width * 2 else cv2.INTER_CUBIC
    return cv2.resize(picture[y * 2:(y + height) * 2, x * 2:(x + width) * 2], size, interpolation=way)


def guide_piece(guide, name):
    """One piece of the guide for the painter. The plain ground is laid around the body once more, so that no dark
    line of the first painting is left at the edge."""
    flat = mix(np.broadcast_to(TAN, guide.shape), guide, share(fine_outline()))
    return cut_piece((flat * 255 + .5).astype(np.uint8), name)


def broad(picture, weight, size):
    """Only the broad colours, without the fine drawing and without the ground outside the body."""
    return np.dstack([soften(picture[..., i] * weight, size) for i in range(3)]) / soften(weight, size)[..., None]


def invented(bent, guide, body):
    """Share of the body where the broad colours are not those of the guide. The outline test cannot see an
    extra leg painted on the belly; this one can."""
    weight = share(body) + 1e-3
    change = broad(to_lab(bent), weight, 12) - broad(to_lab(guide), weight, 12)
    inside = body > 200
    change = change - np.median(change[inside], 0)
    return float(((np.linalg.norm(change, axis=2) > 16) & inside).sum() / inside.sum())


def join_piece(skin, guide, name, painting):
    """Bend one painted piece onto the outline and lay it into the skin. Changes skin."""
    x0, y0, width, height = m.PIECES[name]["box"]
    body = fine_outline()
    small_body = cut_piece(body, name)
    small_guide = guide_piece(guide, name).astype(np.float32) / 255
    painting = align(painting, small_guide)
    found = find_animal(painting, small_body, 10)
    bent, edge = bend(painting, found, small_body, reach=16, limit=10)
    strange = invented(bent, small_guide, small_body)
    print(f"{name}: outline {overlap(found, small_body):.2%}, after bending {overlap(edge, small_body):.2%}, inside "
          f"different from the guide {strange:.1%}" + ("  LOOK AT IT: probably invented parts" if strange > .06 else ""))

    piece = keep_inside(bent, edge, small_body, 2).astype(np.float32)
    piece = cv2.resize(piece, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
    area = np.s_[y0 * 2:(y0 + height) * 2, x0 * 2:(x0 + width) * 2]
    wanted, weight = to_lab(guide[area]), share(body[area]) + 1e-3
    # the painter pales the colours a little: bring the broad colour (not the fine drawing) back towards the guide
    lab = to_lab(piece)
    lab = lab + (broad(wanted, weight, 60) - broad(lab, weight, 60)) * np.float32((.55, .8, .85))
    lab = to_lab(from_lab(lab))
    # deeper dark stripes, a little more contrast and colour
    stripes = ramp(26, 14, soften(wanted[..., 0], 3)) * ramp(20, 8, np.hypot(wanted[..., 1], wanted[..., 2]))
    lab[..., 0] = lab[..., 0] + (lab[..., 0] - 42) * .10 - 9 * stripes * (lab[..., 0] > 14)
    lab[..., 1:] *= 1.08
    take = np.ones(lab.shape[:2], np.float32)
    if m.PIECES[name]["blend"]:
        take *= ramp(*m.PIECES[name]["blend"], np.arange(width * 2) / 2 + x0)[None]
    skin[area] = mix(skin[area], from_lab(lab), take)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    step, work = sys.argv[1], sys.argv[4] if sys.argv[1] == "first" else sys.argv[2]
    os.makedirs(work, exist_ok=True)
    if step == "first":
        save(f"{work}/first_skin.png", fit_first(read_float(sys.argv[2]), read_float(sys.argv[3])))
    elif step == "muscles":
        save(f"{work}/skin_guide.png", make_guide(read(f"{work}/first_skin.png")))
    elif step == "pieces":
        for name in m.PIECES:
            cv2.imwrite(f"{work}/piece_{name}.png", guide_piece(read_float(f"{work}/skin_guide.png"), name))
    elif step == "join":
        guide = read_float(f"{work}/skin_guide.png")
        skin = guide.copy()
        for pair in sys.argv[3:]:
            name, path = pair.split("=", 1)
            join_piece(skin, guide, name, read_float(path))
        save(f"{work}/living_skin.png", skin)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
