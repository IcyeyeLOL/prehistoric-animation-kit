"""One command for a whole film.

python make.py <film> <step> [options]

Steps, in the order they need each other:
    film     the 3D layers, with Blender on the graphics card
    river    the living animal in the river
    mix      puts places, layers, blur, crossings and words together, one finished picture per frame
    encode   the finished pictures as a film, out/<film>.mp4, silent
    sheet    out/sheet.jpg, small pictures of the whole film side by side
    check    looks the film over for jumps, frozen pictures, flicker and labels that slide off their spot
    all      all of the above

Options:
    --every N      only every Nth picture of the film, for a quick rough look; layers that are not needed are left out
    --workers N    programs mixing at the same time; left out: as many as memory and processor allow
    --samples N    light samples per pixel of the 3D pictures; fewer is quicker and grainier
    --height N     height of the 3D pictures in pixels; smaller is quicker, the mixer enlarges them to the film's size

Pictures that exist are skipped, so a stopped run goes on where it was. That also means: after a change, delete the
pictures it touches in films/<film>/out, or they stay as they were.

What this asks of films/<film>/film.py:
    NAME, OUT, FPS, TOTAL        folder name, folder for everything made, pictures per second, pictures in the film
    SHOTS_3D, HEIGHT, SAMPLES    {layer: camera file} for Blender, size and quality; {} when there is no 3D shot
    RIVER                        {layer: shot name} for river/river.py; {} when there is no such shot
    NEEDS, CROSSINGS             finished paintings it reads; [(from, to, what)] seconds where it changes on purpose
    layers_for(n)                {layer: number}, the layer pictures that finished picture n is made of
    layer_file(layer, number)    the file of one of them
    picture(n)                   the finished picture n, 1080 x 1920 x 3, blue green red, 0 to 1
    pointers()                   [(words, layer files, places)] for every label with a line
"""
import argparse
import importlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import psutil

from engine import check, paths, run3d
from engine.sheet import sheet

STEPS = ["film", "river", "mix", "encode", "sheet", "check"]      # check is last: it stops when it finds something
MIX_MEMORY = .6                                      # GB one mixing worker needs
RIVER_MEMORY = .6                                    # GB one river worker needs
SPARE_MEMORY = 1.5                                   # GB left for everything else on the computer
THREADS = 3                                          # processor threads per mixing worker


def load_film(name):
    if not os.path.exists(f"{paths.film_folder(name)}/film.py"):
        raise SystemExit(f"There is no film called {name}: {paths.film_folder(name)}/film.py is missing.")
    return importlib.import_module(f"films.{name}.film")


def missing_files(files):
    return [file for file in files if not os.path.exists(file)]


def demand(files, advice):
    """Stops with a clear message when files are missing."""
    gone = missing_files(files)
    if gone:
        raise SystemExit(f"{len(gone)} of {len(files)} files are missing, the first is\n  {gone[0]}\n{advice}")


def worker_count(asked, memory):
    """How many programs may run side by side: as many as asked for, else what memory and processor allow."""
    if asked:
        return asked
    free = psutil.virtual_memory().available / 1024 ** 3
    return max(1, min((os.cpu_count() or 1) // THREADS, int((free - SPARE_MEMORY) / memory)))


def layer_numbers(film, wanted):
    """{layer: sorted picture numbers} that the wanted pictures of the film need."""
    needed = {}
    for n in wanted:
        for layer, number in film.layers_for(n).items():
            needed.setdefault(layer, set()).add(number)
    return {layer: sorted(numbers) for layer, numbers in needed.items()}


# ---------- the steps

def step_film(film, wanted, options):
    needed = layer_numbers(film, wanted)
    for layer, camera_file in film.SHOTS_3D.items():
        folder = f"{film.OUT}/{layer}"
        frames = needed.get(layer, [])
        print(f"3D {layer}: {len(frames)} pictures", flush=True)
        run3d.film_frames(film.NAME, f"{paths.film_folder(film.NAME)}/{camera_file}", folder,
                          options.height or film.HEIGHT, options.samples or film.SAMPLES, frames)


def step_river(film, wanted, options):
    if not film.RIVER:
        return
    program = f"{paths.film_folder(film.NAME)}/river/river.py"
    demand([program], "The river of this film cannot be made without it.")
    needed = layer_numbers(film, wanted)
    for layer, shot in film.RIVER.items():
        folder = paths.out_folder(film.NAME, layer)
        frames = [n for n in needed.get(layer, []) if not os.path.exists(f"{folder}/{n:04d}.png")]
        print(f"river {layer}: {len(frames)} pictures to make", flush=True)
        if not frames:
            continue
        workers = min(len(frames), worker_count(options.workers, RIVER_MEMORY))
        jobs = []
        for w in range(workers):
            numbers = ",".join(map(str, frames[w::workers]))
            jobs.append(subprocess.Popen([sys.executable, "-B", "-X", "utf8", program, shot, folder, "0", "1", numbers]))
        if any([job.wait() for job in jobs]):
            raise SystemExit(f"The river stopped with an error while making {folder}; see the lines above.")


def _start_worker(name):
    """Runs once in every mixing worker."""
    global _film
    cv2.setNumThreads(THREADS)
    _film = load_film(name)


def _mix_one(n, file):
    picture = (_film.picture(n) * 255 + .5).astype(np.uint8)
    cv2.imwrite(file + ".tmp.png", picture, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    os.replace(file + ".tmp.png", file)              # so a broken-off picture never counts as finished


def step_mix(film, wanted, options):
    demand(film.NEEDS, "These finished pictures belong to the kit.")
    film.pointers()                                  # stops here when a label points at nothing
    folder = paths.out_folder(film.NAME, "final")
    todo = [n for n in wanted if not os.path.exists(f"{folder}/{n:04d}.png")]
    layers = [film.layer_file(layer, n) for layer, numbers in layer_numbers(film, todo).items() for n in numbers]
    demand(layers, f"Make them first, with the same options:  python make.py {film.NAME} film   and   ... river")
    workers = min(max(1, len(todo)), worker_count(options.workers, MIX_MEMORY))
    print(f"mix: {len(todo)} pictures to make, {workers} at a time", flush=True)
    started = time.time()
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(film.NAME,)) as pool:
        jobs = [pool.submit(_mix_one, n, f"{folder}/{n:04d}.png") for n in todo]
        for done, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                pool.shutdown(cancel_futures=True)
                raise SystemExit(f"Mixing stopped: {job.exception()!r}\nWhen it is about memory, use fewer --workers.")
            if done % 50 == 0 or done == len(todo):
                print(f"mix: {done} of {len(todo)}, {(time.time() - started) / done:.2f} s each", flush=True)


def film_file(film, options):
    rough = f"_every{options.every}" if options.every > 1 else ""
    return f"{film.OUT}/{film.NAME}{rough}.mp4"


def step_encode(film, wanted, options):
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg was not found. Install it and make sure it is on the search path.")
    files = [f"{film.OUT}/final/{n:04d}.png" for n in wanted]
    demand(files, f"Make them first:  python make.py {film.NAME} mix")
    target = film_file(film, options)
    # the colour settings matter: without them many players show the film a little too green or too pale
    job = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-c:v", "png", "-framerate", f"{film.FPS}/{options.every}",
         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-vf",
         "scale=out_color_matrix=bt709:out_range=tv,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709",
         "-movflags", "+faststart", target + ".part.mp4"], stdin=subprocess.PIPE)
    try:
        for file in files:
            with open(file, "rb") as handle:
                job.stdin.write(handle.read())
        job.stdin.close()
    except OSError:
        pass                                         # ffmpeg gave up; it has said why, and its exit code follows
    if job.wait():
        raise SystemExit("ffmpeg stopped with an error; see the lines above.")
    os.replace(target + ".part.mp4", target)
    print(f"{target}, {os.path.getsize(target) / 1e6:.1f} MB")


def step_check(film, wanted, options):
    target = film_file(film, options)
    if options.every > 1:
        print("check: left out, it needs every picture of the film")
        return
    faults = check.report(target if os.path.exists(target) else f"{film.OUT}/final", film.CROSSINGS, film.FPS, film.TOTAL)
    pointers = film.pointers()
    if any(missing_files(files) for _, files, _ in pointers):
        print("  labels not checked: not all 3D pictures are there")
    else:
        faults += check.report_pointers(pointers)
    if faults:
        raise SystemExit(f"{faults} places to look at")


def step_sheet(film, wanted, options):
    """One picture a second of the whole film; of a rough one every picture."""
    files = [f"{film.OUT}/final/{n:04d}.png" for n in wanted]
    files = files if options.every > 1 else files[::film.FPS]
    demand(files, f"Make them first:  python make.py {film.NAME} mix")
    sheet(files, f"{film.OUT}/sheet.jpg")
    print(f"{film.OUT}/sheet.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("film", help="folder name in films/, for example spinosaurus")
    parser.add_argument("step", choices=STEPS + ["all"])
    parser.add_argument("--every", type=int, default=1, metavar="N")
    parser.add_argument("--workers", type=int, metavar="N")
    parser.add_argument("--samples", type=int, metavar="N")
    parser.add_argument("--height", type=int, metavar="N")
    options = parser.parse_args()
    film = load_film(options.film)
    os.makedirs(film.OUT, exist_ok=True)
    wanted = list(range(0, film.TOTAL, options.every))
    for step in STEPS if options.step == "all" else [options.step]:
        globals()[f"step_{step}"](film, wanted, options)


if __name__ == "__main__":
    main()
