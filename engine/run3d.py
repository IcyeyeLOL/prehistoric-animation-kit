"""Starts Blender for film3d.py, in turns, so that other programs can use the graphics card in between.

python engine/run3d.py <film> <camera.json> <folder> <height> <samples> <first> <last> [step]
"""
import hashlib
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import camera, paths

TURN = 400                                           # frames filmed before the graphics card is given free once


def _mark(files):
    """A short mark that changes when one of the files changes."""
    mark = hashlib.md5()
    for file in files:
        with open(file, "rb") as handle:
            mark.update(handle.read())
    return mark.hexdigest()[:8]


def _scene_files(scene, camera_file):
    """Everything the look of a scene depends on: its script, the data files that script names, the vessels, the look."""
    folder = os.path.dirname(scene)
    with open(scene, encoding="utf8") as handle:
        named = set(re.findall(r"[\w-]+\.(?:npz|json)", handle.read()))
    named.add(camera.load(camera_file).get("blood", {}).get("vessels", ""))
    return [scene, f"{paths.ROOT}/engine/look.py"] + [f"{folder}/{name}" for name in sorted(named)
                                                      if os.path.isfile(f"{folder}/{name}")]


def _same_settings(scene, camera_file, folder, height, samples):
    """Refuses to add frames to a folder that holds frames of another size, quality, camera path or scene.

    Existing frames are skipped, so after a change the old ones would stay in: a corrected animal would look as if
    nothing had happened, and after a change of camera the subject would no longer fit its place.
    """
    wanted = (f"height {height}, samples {samples}, camera path {_mark([camera_file])}, "
              f"scene {_mark(_scene_files(scene, camera_file))}")
    note = f"{folder}/settings.txt"
    has_frames = any(name.endswith(".png") for name in os.listdir(folder))
    if has_frames and os.path.exists(note):
        with open(note, encoding="utf8") as handle:
            found = handle.read().strip()
        if found != wanted:
            raise SystemExit(f"{folder} holds frames made with other settings or another scene.\n  there: {found}\n  now:   {wanted}\n"
                             "Delete that folder and the finished pictures in out/final, then run this again.")
    with open(note, "w", encoding="utf8") as handle:
        handle.write(wanted + "\n")


def film_frames(film, camera_file, folder, height, samples, frames):
    """Films the frames of a list that are not there yet. Stops with Blender's own message when something is wrong."""
    scene = f"{paths.film_folder(film)}/scenes/{camera.load(camera_file)['scene']}.py"
    if not os.path.exists(scene):
        raise SystemExit(f"The 3D scene is missing: {scene}")
    os.makedirs(folder, exist_ok=True)
    _same_settings(scene, camera_file, folder, height, samples)
    missing = [n for n in frames if not os.path.exists(f"{folder}/{n:04d}.png")]
    if not missing:
        print(f"3D nothing to film, all {len(frames)} pictures are in {folder} already", flush=True)
        return
    program = paths.blender()
    for i in range(0, len(missing), TURN):
        turn = missing[i:i + TURN]
        numbers = ",".join(map(str, turn)) + ","     # the comma at the end marks it as a list, even with one frame
        started = time.time()
        with paths.gpu():
            waited = time.time() - started
            code = _blender([program, "-b", "--factory-startup", "--python-exit-code", "1", "-P",
                             f"{paths.ROOT}/engine/film3d.py", "--", film, camera_file, folder, str(height),
                             str(samples), numbers])
        print(f"3D waited {waited:.0f} s for the graphics card, used it {time.time() - started - waited:.0f} s", flush=True)
        if code:
            raise SystemExit(f"Blender stopped with an error while filming {folder}; see the lines above.")


def _blender(command):
    """Runs Blender and passes on only the lines that matter: progress, and what went wrong. Gives its exit code back."""
    job = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8",
                           errors="replace")
    for line in job.stdout:
        if line.startswith("3D") or "rror" in line or 'File "' in line:
            print(line.rstrip(), flush=True)
    return job.wait()


if __name__ == "__main__":
    film, camera_file, folder, height, samples, first, last, *step = sys.argv[1:]
    film_frames(film, camera_file, folder, int(height), int(samples),
                range(int(first), int(last) + 1, int(step[0]) if step else 1))
