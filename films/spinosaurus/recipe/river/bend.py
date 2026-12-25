"""Bend a painting so that its animal fills exactly the outline we want.

A painter never keeps an outline to the pixel. So: find the animal in the painting, measure for every point
how far its edge is from the wanted edge, and push the picture there. Only a band along the edge moves.
Outlines are 8-bit pictures: 255 inside, 0 outside. Paintings are float32, 0 to 1.
"""
import cv2
import numpy as np


def soften(picture, size):
    """Blur by so many pixels."""
    if picture.dtype == np.float64:
        picture = picture.astype(np.float32)
    return cv2.GaussianBlur(picture, (0, 0), size)


def distance(outline):
    """Pixels from the edge: plus inside, minus outside."""
    inside = (outline > 127).astype(np.uint8)
    return cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)


def overlap(one, other):
    """Shared area divided by the area of both together: 1 = the same outline."""
    one, other = one > 127, other > 127
    return float(np.logical_and(one, other).sum() / np.logical_or(one, other).sum())


def _edges(picture):
    grey = soften(cv2.cvtColor(picture.astype(np.float32), cv2.COLOR_BGR2GRAY), 2.5)
    return soften(np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)), 3)


def align(painting, guide):
    """Undo the small shift and shrinking (1 to 2 %) of the painter by matching the edges of both pictures."""
    start = np.eye(2, 3, dtype=np.float32)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    move = cv2.findTransformECC(_edges(guide)[::2, ::2], _edges(painting)[::2, ::2], start, cv2.MOTION_AFFINE,
                                stop, None, 5)[1]
    move[:, 2] *= 2  # it was found on half-size pictures
    size = painting.shape[1], painting.shape[0]
    return cv2.warpAffine(painting, move, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _disc(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def find_animal(painting, outline, reach):
    """Cut the animal out of a plain background. The true edge may lie `reach` pixels inside or outside the outline."""
    cv2.setRNGSeed(0)  # grabCut throws dice; this way the same painting always gives the same cut
    seeds = np.full(outline.shape, cv2.GC_PR_FGD, np.uint8)
    seeds[outline < 127] = cv2.GC_PR_BGD
    seeds[cv2.erode(outline, _disc(reach)) > 127] = cv2.GC_FGD
    seeds[(cv2.erode(outline, _disc(5)) > 127) & (distance(outline) < reach)] = cv2.GC_PR_FGD
    seeds[cv2.dilate(outline, _disc(reach)) < 127] = cv2.GC_BGD

    found = np.zeros_like(outline)
    height, width = outline.shape
    for x in range(0, width, 240):  # the colours differ from snout to tail, so cut in overlapping columns
        left, right = max(x - 120, 0), min(x + 360, width)
        part = seeds[:, left:right].copy()
        rows = np.where((part != cv2.GC_BGD).any(1))[0]
        if not len(rows):
            continue
        top, bottom = max(rows[0] - 40, 0), min(rows[-1] + 40, height)
        labels = part[top:bottom].copy()
        picture = (np.clip(painting[top:bottom, left:right], 0, 1) * 255).astype(np.uint8)
        try:
            cv2.grabCut(picture, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            pass  # a column with only animal or only background: keep the first guess
        body = np.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255
        found[top:bottom, x:x + 240] = body[:, x - left:x - left + 240]

    # drop loose specks, close small holes
    _, labels, stats, _ = cv2.connectedComponentsWithStats(found)
    found = np.where(stats[labels, cv2.CC_STAT_AREA] > 400, found, 0).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(255 - found)
    found[(stats[labels, cv2.CC_STAT_AREA] < 900) & (labels > 0)] = 255
    return cv2.morphologyEx(found, cv2.MORPH_OPEN, _disc(1))


def bend(painting, found, outline, reach, limit):
    """Push the painted edge onto the wanted edge.

    reach = how deep (pixels) the push goes into the body, limit = longest push. Gives painting and edge after it.
    """
    painted, wanted = distance(found), distance(outline)
    smooth = soften(painted, 2)
    out_x, out_y = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8
    length = np.maximum(np.hypot(out_x, out_y), .3)
    push = np.clip(wanted - painted, -limit, limit) * np.exp(-(wanted / reach) ** 2)
    y, x = np.mgrid[0:outline.shape[0], 0:outline.shape[1]].astype(np.float32)
    x = x + soften((push * out_x / length).astype(np.float32), 5)
    y = y + soften((push * out_y / length).astype(np.float32), 5)
    bent = cv2.remap(painting, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return bent, cv2.remap(found, x, y, cv2.INTER_LINEAR)


def spread_colours(picture, good):
    """Carry the colours of the good area (True) outwards, so that no background shines through at the edge."""
    weight = good.astype(np.float32)
    colours = picture * good[..., None]
    out = picture.copy()
    missing = 1 - weight
    for size in (2, 4, 8, 16, 40):
        near = soften(weight, size)
        filled = soften(colours, size) / np.maximum(near, 1e-4)[..., None]
        share = np.clip(near * 8, 0, 1) * missing
        out = out * (1 - share[..., None]) + filled * share[..., None]
        missing = missing * (1 - np.clip(near * 8, 0, 1))
    return out


def keep_inside(bent, bent_edge, outline, shrink):
    """The bent painting with its own edge pixels thrown away and replaced by colours from further inside."""
    core = cv2.erode(cv2.min(bent_edge, outline), np.ones((3, 3), np.uint8), iterations=shrink) > 127
    return spread_colours(bent, core)
