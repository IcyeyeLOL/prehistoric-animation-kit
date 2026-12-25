"""The camera path of a shot. Blender and the picture mixer both read it, so the 3D and the painted place always agree.

A path is a list of keys: [seconds, [x, y, z], turn, height, distance, lens]
    [x, y, z]   the spot the camera looks at (x right, y away from the viewer, z up)
    turn        degrees the camera walks round that spot; 0 = straight in front, positive = to the right
    height      degrees above that spot; negative = from below
    distance    from the camera to that spot, in scene units
    lens        height of the view in degrees; small = long lens, little perspective
Plain Python only, because Blender imports this file too.
"""
import json
import math


def load(file):
    """One camera file, for example tour.json: {"fps", "scene", "keys", ...}."""
    with open(file, encoding="utf8") as handle:
        return json.load(handle)


def _curve(start, end, slope_start, slope_end, u):
    """Smooth curve between two values (cubic Hermite), u from 0 to 1."""
    u2 = u * u
    u3 = u * u * u
    return ((2 * u3 - 3 * u2 + 1) * start + (u3 - 2 * u2 + u) * slope_start
            + (-2 * u3 + 3 * u2) * end + (u3 - u2) * slope_end)


def _slope(times, values, key, channel):
    """Speed at a key: zero at both ends and at every turning point, so the camera never swings past a key."""
    if key == 0 or key == len(times) - 1:
        return 0.0
    before = (values[key][channel] - values[key - 1][channel]) / (times[key] - times[key - 1])
    after = (values[key + 1][channel] - values[key][channel]) / (times[key + 1] - times[key])
    if before * after <= 0:
        return 0.0
    return 2 * before * after / (before + after)


def pose(keys, seconds):
    """Where the camera is at a moment: (spot it looks at, turn, height, distance, lens).

    It passes through every key, starts gently and comes to rest at the last one. The distance is blended as a
    logarithm, so a dive from far to very near grows the picture evenly instead of rushing at the end.
    """
    times = [key[0] for key in keys]
    values = [[*key[1], key[2], key[3], math.log(key[4]), key[5]] for key in keys]
    if seconds <= times[0]:
        now = values[0]
    elif seconds >= times[-1]:
        now = values[-1]
    else:
        i = max(j for j in range(len(times)) if times[j] <= seconds)
        length = times[i + 1] - times[i]
        u = (seconds - times[i]) / length
        now = []
        for channel in range(7):
            slope_start = _slope(times, values, i, channel) * length
            slope_end = _slope(times, values, i + 1, channel) * length
            now.append(_curve(values[i][channel], values[i + 1][channel], slope_start, slope_end, u))
    return now[:3], now[3], now[4], math.exp(now[5]), now[6]
