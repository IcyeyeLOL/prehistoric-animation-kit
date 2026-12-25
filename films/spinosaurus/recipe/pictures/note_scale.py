"""The plate "not to / same scale" as a see-through picture.

    python note_scale.py     -> note_scale.png  (1920 x 1080)

Two things side by side at different scales look the same size to a viewer. The note says that they are not.
Both lines are the same size and cream, because gold is kept for the point of a scene.
"""
import skia

from helpers import OUT  # helpers also makes the engine folder importable
from engine.labels import BROWN, CREAM, _font, _paint

WIDTH, HEIGHT = 1920, 1080
MIDDLE_X, MIDDLE_Y = 952, 968   # middle of the plate: on the table between the two bones
SIZE = 54                       # height of the type in pixels
LINES = ("not to", "same scale")


def draw_note():
    surface = skia.Surface(WIDTH, HEIGHT)
    canvas = surface.getCanvas()
    canvas.clear(0)
    font = _font(SIZE)
    widths = [font.measureText(line) for line in LINES]
    plate_width = max(widths) + SIZE * 0.86
    plate_height = SIZE * (1.46 + 1.12 * (len(LINES) - 1))
    x, y = MIDDLE_X - plate_width / 2, MIDDLE_Y - plate_height / 2
    corner = SIZE * 0.44
    plate = skia.Rect.MakeXYWH(x, y, plate_width, plate_height)
    canvas.drawRoundRect(plate.makeOffset(0, 5), corner, corner, _paint(BROWN, 0.35, blur=9))
    canvas.drawRoundRect(plate, corner, corner, _paint(BROWN, 0.93))
    canvas.drawRoundRect(plate, corner, corner, _paint(CREAM, 1, 4))
    for i, (line, width) in enumerate(zip(LINES, widths)):
        canvas.drawString(line, MIDDLE_X - width / 2, y + SIZE * (1.065 + 1.12 * i), font, _paint(CREAM))
    surface.makeImageSnapshot().save(f"{OUT}/note_scale.png", skia.kPNG)


if __name__ == "__main__":
    draw_note()
