"""Looks a finished film over for faults that are easy to miss: jumps, frozen pictures, flicker, labels that slide off.

python engine/check.py <film.mp4 or folder with 0000.png ...> [frames per second, for a folder; 24 if left out]
Run like this it does not know which crossings are planned and calls them faults. For a film of this kit use
python make.py <film> check, which knows them and also checks the labels.
"""
import glob
import os
import sys

import cv2
import numpy as np

SMALL = (480, 270)                                   # size at which pictures are compared for standing still
TINY = (32, 18)                                      # and for jumps: so small that even a fast flight changes it little
FROZEN = .02                                         # mean difference to the picture before, of 255
STILL = .5                                           # seconds a picture may stand still before it counts as a fault
JUMP = 3.                                            # a jump: at least this mean difference (of 255) ...
JUMP_RATIO = 3.                                      # ... and this many times the usual difference around it
FLICKER = 5.                                         # brightness step (of 255) that does not fit the steps around it
BLACK = 2.                                           # mean brightness (of 255) that counts as black


# ---------- the whole film

def pictures(source, fps=24.):
    """(frames per second, the pictures one by one) of an mp4, or of a folder with numbered PNG files."""
    if os.path.isdir(source):
        files = sorted(glob.glob(f"{source}/[0-9]*[0-9].png"))
        if not files:
            raise SystemExit(f"No pictures in {source}")
        return fps, (cv2.imread(file) for file in files)
    if not os.path.exists(source):
        raise SystemExit(f"There is no film {source}")
    video = cv2.VideoCapture(source)

    def one_by_one():
        while True:
            there, picture = video.read()
            if not there:
                return
            yield picture

    return video.get(cv2.CAP_PROP_FPS), one_by_one()


def measure(source, fps=24.):
    """Numbers for every picture, all of 255: its brightness, and how much it differs from the one before.

    change: compared at a fair size, so that any movement counts; leap: compared very small and soft, so that only a cut
    or a missing piece of film counts.
    """
    fps, stream = pictures(source, fps)
    brightness, change, leap, before, size = [], [0.], [0.], None, None
    for picture in stream:
        size = size or (picture.shape[1], picture.shape[0])
        if (picture.shape[1], picture.shape[0]) != size:
            raise SystemExit(f"Picture {len(brightness)} has another size than the first one")
        small = cv2.resize(picture, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        brightness.append(float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()))
        tiny = cv2.GaussianBlur(cv2.resize(small, TINY, interpolation=cv2.INTER_AREA), (0, 0), 1)
        if before is not None:
            change.append(float(np.abs(small - before[0]).mean()))
            leap.append(float(np.abs(tiny - before[1]).mean()))
        before = small, tiny
    return {"fps": fps, "size": size, "brightness": np.array(brightness), "change": np.array(change),
            "leap": np.array(leap)}


def _groups(numbers):
    """[3, 4, 5, 9] to [(3, 5), (9, 9)]"""
    groups = []
    for n in numbers:
        if groups and n - groups[-1][1] <= 1:
            groups[-1][1] = n
        else:
            groups.append([n, n])
    return groups


def report(source, crossings=(), fps=24., expected=None):
    """Prints what was found and returns the number of faults.

    crossings: (from, to, what) in seconds: places where the picture changes on purpose. Jumps there are named, not counted.
    expected: number of pictures the film should have.
    """
    found = measure(source, fps)
    fps, brightness, change, leap = found["fps"], found["brightness"], found["change"], found["leap"]
    count = len(brightness)
    faults = 0

    def planned(first, last):
        for start, end, what in crossings:
            if start <= first / fps and last / fps <= end:
                return f"planned: {what}"
        return None

    def tell(kind, first, last, numbers):
        nonlocal faults
        reason = planned(first, last)
        faults += reason is None
        frames = f"picture {first}" if first == last else f"pictures {first} to {last}"
        print(f"  {'ok   ' if reason else 'FAULT'} {kind} at {first / fps:.2f} s, {frames}, {numbers}"
              + (f" ({reason})" if reason else ""))

    width, height = found["size"]
    print(f"{source}\n  {count} pictures, {count / fps:.2f} s at {fps:g} per second, {width} x {height}")
    if expected and count != expected:
        faults += 1
        print(f"  FAULT there should be {expected} pictures")

    for first, last in _groups([n for n in range(1, count) if change[n] < FROZEN and brightness[n] > BLACK]):
        length = (last - first + 1) / fps
        if length >= STILL:
            tell("frozen picture", first, last, f"nothing moves for {length:.2f} s")
        elif min(change[first - 1], change[min(last + 1, count - 1)]) > .5:      # it moves before and after
            tell("stutter", first, last, "the same picture again in the middle of a movement")
        else:
            print(f"  note  the picture rests for {length:.2f} s at {first / fps:.2f} s")

    lit = [n for n in range(count) if brightness[n] > BLACK]
    for first, last in _groups([n for n in range(count) if brightness[n] <= BLACK and lit and n < lit[-1]]):
        faults += 1
        print(f"  FAULT black for {(last - first + 1) / fps:.2f} s at {first / fps:.2f} s, pictures {first} to {last}:"
              " no shot covers this time")

    jumps = []
    for n in range(1, count):
        around = np.r_[leap[max(1, n - 6):n], leap[n + 1:n + 7]]
        usual = float(np.median(around)) if len(around) else 0.
        if leap[n] > JUMP and leap[n] > JUMP_RATIO * usual:
            jumps.append(n)
    for first, last in _groups(jumps):
        worst = first + int(np.argmax(leap[first:last + 1]))
        tell("sudden jump", first, last, f"change {leap[worst]:.1f} of 255")

    # a dive into something bright gets lighter step by step and is fine; a flicker is a step unlike its neighbours
    steps = np.diff(brightness, prepend=brightness[0])
    odd = np.zeros(count)
    for n in range(1, count):
        around = np.r_[steps[max(1, n - 3):n], steps[n + 1:n + 4]]
        odd[n] = abs(steps[n] - np.median(around)) if len(around) else 0.
    for first, last in _groups([n for n in range(1, count) if odd[n] > FLICKER]):
        worst = first + int(np.argmax(odd[first:last + 1]))
        tell("brightness jump", first, last, f"{steps[worst]:+.1f} of 255 in one picture")

    fade = count - 1                                 # where the closing fade to black begins
    while fade > 0 and brightness[fade - 1] <= BLACK:
        fade -= 1
    while fade > 0 and brightness[fade - 1] > brightness[fade] + .05:
        fade -= 1
    darkest = int(np.argmin(brightness[:fade + 1]))
    print(f"  darkest picture before the closing fade: {darkest / fps:.2f} s, brightness {brightness[darkest]:.0f} of 255"
          f" (whole film: {brightness[:fade + 1].mean():.0f})")
    if brightness[-1] > BLACK:
        faults += 1
        print(f"  FAULT the last picture is not black, brightness {brightness[-1]:.1f}")
    else:
        print(f"  ok    the last picture is black, the fade begins at {fade / fps:.2f} s")
    print(f"  {faults} fault{'' if faults == 1 else 's'}")
    return faults


# ---------- labels

def depth_of_spot(depth_map, x, y, background=9.0):
    """The depth of the subject under a pixel of its drawing. Refuses a pixel where there is only background.

    A pointer aimed at an empty pixel right beside a leg took the depth of the background and slid 137 pixels away from
    the leg while the camera moved. In a still picture it looked right.
    """
    depth = float(depth_map[y, x])
    if depth >= background:
        raise SystemExit(f"The label spot ({x}, {y}) is not on the subject: the depth there is {depth:g}, which is the "
                         "background. Its pointer would slide off when the camera moves. Choose a pixel on the subject.")
    return depth


def pointer_drift(files, places, reach=15):
    """How far a pointer slides off its spot, in pixels: (largest distance, picture where it happens).

    files:  the pictures without words, in order
    places: (x, y) where the pointer ends in each of them, as the film works it out
    It starts at the first place, follows what is seen there from picture to picture, and compares. The search in each
    picture begins one step of the pointer further on; without that it hops to the next rib when ribs stand in a row
    and the camera is quick. reach = half the size of the patch it follows, in pixels.
    """
    def grey(file):
        picture = cv2.imread(file, cv2.IMREAD_UNCHANGED)
        if picture is None:
            raise SystemExit(f"Picture is missing or broken: {file}")
        if picture.shape[2] == 4:                    # a see-through layer goes on an even middle grey
            cover = picture[..., 3:] / 255
            picture = (picture[..., :3] * cover + 128 * (1 - cover)).astype(np.uint8)
        return cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)

    window = (2 * reach + 1, 2 * reach + 1)
    before = grey(files[0])
    size = before.shape
    spot = np.float32([[places[0]]])
    worst, where = 0., files[0]
    for i in range(1, len(files)):
        file, place = files[i], places[i]
        now = grey(file)
        if now.shape != size:
            raise SystemExit(f"{file} has another size than the picture before it")
        guess = spot + np.float32(place) - np.float32(places[i - 1])
        spot, there, _ = cv2.calcOpticalFlowPyrLK(before, now, spot, guess, winSize=window, maxLevel=1,
                                                  flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        if not there[0, 0]:                          # the spot has left the picture or cannot be recognised any more
            return float("inf"), file
        distance = float(np.hypot(*(spot[0, 0] - place)))
        if distance > worst:
            worst, where = distance, file
        before = now
    return worst, where


def report_pointers(pointers, limit=10.):
    """Prints how far each pointer slides and returns the number of faults. pointers = (words, files, places)."""
    faults = 0
    for words, files, places in pointers:
        drift, where = pointer_drift(files, places)
        faults += drift > limit
        name = os.path.basename(where)
        if drift <= limit:
            print(f"  ok    pointer \"{words}\" stays within {drift:.1f} pixels of its spot")
        elif drift < float("inf"):
            print(f"  FAULT pointer \"{words}\" slides {drift:.0f} pixels off its spot, worst in {name}")
        else:
            print(f"  FAULT pointer \"{words}\": what it points at cannot be followed after {name}; look at it")
    return faults


if __name__ == "__main__":
    sys.exit(1 if report(sys.argv[1], fps=float(sys.argv[2]) if len(sys.argv) > 2 else 24.) else 0)
