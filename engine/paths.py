"""Where things are on this computer, and whose turn it is on the graphics card.

Nothing in the kit may contain a fixed path such as C:/Users/...: ask here instead.
"""
import contextlib
import glob
import os
import re
import shutil
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")


def film_folder(name):
    """Folder of one film, for example films/spinosaurus."""
    return f"{ROOT}/films/{name}"


def out_folder(name, *parts):
    """Folder for everything the tools make for a film. It is made when needed and never goes into git."""
    folder = "/".join([film_folder(name), "out", *parts])
    os.makedirs(folder, exist_ok=True)
    return folder


def blender():
    """The Blender program: the BLENDER setting, else the search path, else the newest one in the usual places."""
    if os.environ.get("BLENDER"):
        return os.environ["BLENDER"]
    if shutil.which("blender"):
        return shutil.which("blender")
    usual = [
        "C:/Program Files/Blender Foundation/Blender */blender.exe",
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/opt/blender*/blender",
    ]
    found = [f for pattern in usual for f in glob.glob(pattern)]
    if not found:
        raise SystemExit("Blender was not found. Install it, or put its full path in the BLENDER environment variable.")
    return max(found, key=lambda f: [int(n) for n in re.findall(r"\d+", f)] or [0])


@contextlib.contextmanager
def gpu():
    """Take turns on the graphics card between programs: 12 GB is not enough for two big jobs at once."""
    handle = open(os.path.join(tempfile.gettempdir(), "animation-kit-gpu.lock"), "a+")
    if os.name == "nt":
        import msvcrt

        def lock():
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

        def unlock():
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        def lock():
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def unlock():
            fcntl.flock(handle, fcntl.LOCK_UN)
    told = False
    while True:
        try:
            lock()
            break
        except OSError:
            if not told:
                print("Another program is using the graphics card; waiting for it ...", flush=True)
                told = True
            time.sleep(0.5)
    try:
        yield
    finally:
        unlock()
        handle.close()
        time.sleep(1)                                # longer than the waiting above, so that another program gets its turn
