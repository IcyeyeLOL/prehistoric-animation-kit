"""Blur of a fast camera. Without it a quick dive looks like a row of still pictures."""
import cv2
import numpy as np

from engine.places import H, W, f32, on_screen, view_at

CORNERS = [(0, 0), (W, 0), (W, H), (0, H)]
SHUTTER = .5                                         # the shutter is open for half of each frame, as in film cameras


def _hit(view, x, y, plane):
    """The scene point on the plane that a camera sees at a place in the picture. plane = (axis, value)."""
    axis, value = plane
    direction = (view.forward + (x - W / 2) / (H / 2) * view.half_height * view.right
                 - (y - H / 2) / (H / 2) * view.half_height * view.up)
    return view.position + direction * (value - view.position[axis]) / direction[axis]


def smear(picture, keys, seconds, plane, fps=24):
    """The picture blurred by the movement of the camera during one frame.

    plane: the flat surface the camera looks at, (axis, value) with axis 0 = x, 1 = y, 2 = z. Everything is blurred as
    if it lay on that plane: right for the subject, close enough for the rest.
    The picture is moved to where it was, or will be, at 3 to 17 moments while the shutter is open, and averaged.
    """
    now = view_at(keys, seconds)

    def corners_at(shift):
        """Where the four corners of the picture are `shift` seconds later, seen by the camera of now."""
        view = view_at(keys, seconds + shift)
        return [on_screen(now, _hit(view, *corner, plane)) for corner in CORNERS]

    edge = SHUTTER / 2 / fps                         # the shutter opens and closes this long before and after
    travel = max(float(np.hypot(*(np.array(moved) - corner)))
                 for shift in (-edge, edge)
                 for moved, corner in zip(corners_at(shift), CORNERS))
    if travel < 1.2:                                 # pixels; less than this cannot be seen
        return picture
    steps = int(np.clip(travel / 2.2, 3, 17)) | 1    # always odd, so that one of them is the picture itself
    total = np.zeros_like(picture)
    for shift in np.linspace(-SHUTTER / 2, SHUTTER / 2, steps) / fps:
        warp = cv2.getPerspectiveTransform(f32(CORNERS), f32(corners_at(shift)))
        total += cv2.warpPerspective(picture, warp, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
    return total / steps
