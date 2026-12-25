"""Words on the picture: large cream letters on a dark brown plate, with a line that ends on the exact spot, and a ring.

Everything here is drawn with skia on top of a finished picture; see draw_on().
"""
import functools

import numpy as np
import skia

CREAM = "FFF6E4"
BROWN = "2A1310"
GOLD = "FFD23F"

# The first bold font that this computer has. The film was made with Segoe UI, which comes with Windows. With another
# font the plates get a little wider or narrower and everything still fits, because each plate is measured.
FONTS = ["Segoe UI", "Helvetica Neue", "Noto Sans", "DejaVu Sans", "Liberation Sans", "Arial"]


@functools.lru_cache(1)
def bold_font():
    """The typeface for all words."""
    known = skia.FontMgr()
    for name in FONTS:
        found = known.matchFamilyStyle(name, skia.FontStyle.Bold())
        if found:
            return found
    return known.legacyMakeTypeface("", skia.FontStyle.Bold())     # whatever the computer uses itself


def _font(size):
    font = skia.Font(bold_font(), size)
    font.setEdging(skia.Font.Edging.kAntiAlias)
    font.setSubpixel(True)                           # letters may stand between pixels, so moving words do not tremble
    return font


def _clamp(x, low=0., high=1.):
    return max(low, min(high, x))


def _ease(x):
    """0 to 1 with a soft start and a soft end."""
    x = _clamp(x)
    return x * x * (3 - 2 * x)


def _between(a, b, k):
    return a + (b - a) * k


def _paint(colour, strength=1., line=0, blur=0):
    """Paint for an area, or for a line when `line` gives its width in pixels."""
    red, green, blue = (int(colour[i:i + 2], 16) for i in (0, 2, 4))
    paint = skia.Paint(AntiAlias=True, Color=skia.Color(red, green, blue, int(255 * _clamp(strength))))
    if line:
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(line)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
        paint.setStrokeJoin(skia.Paint.kRound_Join)
    if blur:
        paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return paint


def draw_on(picture, draw):
    """Calls draw(canvas) on a picture with values from 0 to 1 (blue, green, red) and gives the new picture back."""
    height, width = picture.shape[:2]
    pixels = np.clip(picture * 255 + .5, 0, 255).astype(np.uint8)
    pixels = np.ascontiguousarray(np.dstack([pixels, np.full((height, width), 255, np.uint8)]))
    info = skia.ImageInfo.Make(width, height, skia.kBGRA_8888_ColorType, skia.kPremul_AlphaType)
    surface = skia.Surface.MakeRasterDirect(info, pixels)          # skia draws straight into `pixels`
    draw(surface.getCanvas())
    surface.flushAndSubmit()
    return pixels[..., :3].astype(np.float32) / 255


def label(canvas, words, box, spot, seconds, fade=1., size=66, side="l"):
    """One label.

    words    one line, or "name\\nfact": the fact stands under the name, larger and in gold
    box      (x, y): the left edge (side "l"), middle ("c") or right edge ("r") of the plate, and its middle height
    spot     (x, y) of the exact thing it names, or None for a label without a line
    seconds  since the label came on. First the dot lands on the spot (0.14 s), then the line runs out (0.06 to 0.32 s),
             then the plate comes up (0.20 to 0.48 s). The eye is on the thing before there is anything to read.
    fade     1 = fully there, 0 = gone
    size     height of the letters in pixels
    """
    if seconds <= 0 or fade <= 0:
        return
    lines = words.split("\n")
    if len(lines) == 1:
        fonts = [_font(size)]
        height = size * 1.46
    else:
        fonts = [_font(size * 1.20), _font(size * 1.30)]
        height = size * 2.62
    widths = [font.measureText(line) for font, line in zip(fonts, lines)]
    width = max(widths) + size * .86
    left = box[0] - {"l": 0, "c": width / 2, "r": width}[side]
    top = box[1] - height / 2

    if spot:
        _pointer(canvas, spot, (left, top, width, height), box[1], seconds, fade, side)

    strength = _ease((seconds - .20) / .20) * fade
    if strength <= 0:
        return
    top += (1 - _ease((seconds - .20) / .28)) * 14   # the plate rises 14 pixels into its place
    corner = size * .44
    plate = skia.Rect.MakeXYWH(left, top, width, height)
    canvas.drawRoundRect(plate.makeOffset(0, 5), corner, corner, _paint(BROWN, .35 * strength, blur=9))
    canvas.drawRoundRect(plate, corner, corner, _paint(BROWN, .93 * strength))
    canvas.drawRoundRect(plate, corner, corner, _paint(CREAM, strength, 4))
    if len(lines) == 1:
        canvas.drawString(words, left + size * .43, top + height / 2 + size * .335, fonts[0], _paint(CREAM, strength))
        return
    for line, line_width, font, down, colour in zip(lines, widths, fonts, (1.12, 2.32), (CREAM, GOLD)):
        canvas.drawString(line, left + (width - line_width) / 2, top + size * down, font, _paint(colour, strength))


def _pointer(canvas, spot, plate, middle, seconds, fade, side):
    """A dot on the spot, and a line that runs from there to the nearest edge of the plate."""
    x, y = spot
    left, top, width, height = plate
    along = _clamp(x, left + 40, left + width - 40)  # never into the round corners
    if side == "c":
        end_x = along
        end_y = top + height if y > top + height else top
    else:
        end_x = left if x < left else left + width if x > left + width else along
        if not left <= x <= left + width:
            end_y = middle
        else:
            end_y = top + height if y > middle else top
    dot = _ease(seconds / .14) * fade
    run = _ease((seconds - .06) / .26)
    tip_x = _between(x, end_x, run)
    tip_y = _between(y, end_y, run)
    canvas.drawLine(x, y, tip_x, tip_y, _paint(BROWN, .85 * fade, 11))
    canvas.drawCircle(x, y, 15 * dot, _paint(BROWN, .9 * fade))
    canvas.drawLine(x, y, tip_x, tip_y, _paint(CREAM, fade, 5))
    canvas.drawCircle(x, y, 10 * dot, _paint(CREAM, fade))


def ring(canvas, outline, seconds, on, land, size=1., fade=1.):
    """A thick golden ring along an outline, for carrying a shape from one thing to another.

    It lights up as a full line at `on`. From `land` on it breaks up into dashes, which says: "here it would be".
    outline: its points on the screen now; the caller moves them. seconds, on and land are on the same clock.
    """
    glow = _ease((seconds - on) / .14)
    if glow <= 0 or fade <= .01:
        return
    path = skia.Path()
    path.addPoly([skia.Point(*point) for point in outline], True)
    length = skia.PathMeasure(path, True).getLength()
    dashes = max(12, round(length / (62 * size)))
    gap = length / dashes * .44 * _ease((seconds - land) / .45)

    def draw(paint):
        if gap > .5:
            paint.setPathEffect(skia.DashPathEffect.Make([length / dashes - gap, gap], 0))
        canvas.drawPath(path, paint)

    canvas.saveLayerAlpha(None, int(255 * min(1, fade)))
    canvas.save()
    canvas.translate(0, 5 * size)
    draw(_paint("000000", .34 * glow, 20 * size, 5 * size))         # shadow
    canvas.restore()
    draw(_paint(BROWN, .92 * glow, 19 * size))
    draw(_paint(GOLD, glow, 12 * size))
    canvas.restore()
