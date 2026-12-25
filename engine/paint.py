"""Paints pictures on this computer from words, guide pictures and a seed.

    python engine/paint.py <jobs.json> <output folder> [--only name,name] [--seeds 1,2,3]

The painter is FLUX.2 klein 4B (Black Forest Labs, Apache 2.0 licence). It is free and runs without
internet, but it is not part of the kit: put its folder in the environment variable KLEIN_MODEL.

A jobs file looks like this:
    {"style": "words added to every description",
     "pictures": {
        "room": {"prompt": "what the picture shows",
                 "seed": 11,                      the number that decides the "throw of the dice"
                 "width": 1344, "height": 768,    both must be multiples of 16
                 "guide": "rough_room.png",       optional: a picture to paint over, or a list of pictures
                 "style": "..."}}}                optional: replaces the shared style

The result is saved as <name>_<seed>.png. Guides are looked up in the output folder first, because a guide
is often made from an earlier painting, and then next to the jobs file.
The first guide is stretched to the size of the painting; further ones only show a style and keep their size.
"""
import argparse
import gc
import json
import os
import sys
import time

# Never download anything and never report usage. This must stand before torch and diffusers are imported.
# Keep it in this file: a program started without it once fetched a package by itself.
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    USE_HUB_KERNELS="0",
    DIFFUSERS_ENABLE_HUB_KERNELS="0",
)

if __package__:
    from . import paths
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import paths

STEPS = 4        # klein is a distilled model: made for 4 steps
GUIDANCE = 1.0   # and for no extra guidance


def model_folder():
    """The folder with the painter's weights, from the environment variable KLEIN_MODEL."""
    folder = os.environ.get("KLEIN_MODEL", "")
    if not os.path.isfile(os.path.join(folder, "model_index.json")):
        raise SystemExit(
            "The painter was not found. Put the folder of the model FLUX.2 klein 4B (the one that holds "
            "model_index.json) in the environment variable KLEIN_MODEL.\n"
            f"KLEIN_MODEL is now: {folder or 'not set'}\n"
            "The film itself does not need the painter: its finished pictures are in films/<film>/assets."
        )
    return folder


def find_guide(name, output_folder, jobs_folder):
    """Full path of a guide picture: from the output folder, else from beside the jobs file."""
    for folder in (output_folder, jobs_folder):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    raise SystemExit(f"Guide picture {name} is neither in {output_folder} nor in {jobs_folder}. Make it first.")


def load_guides(names, width, height, output_folder, jobs_folder):
    """The guide pictures of one job. Only the first one is stretched to the size of the painting."""
    from PIL import Image

    names = names if isinstance(names, list) else [names]
    guides = [Image.open(find_guide(name, output_folder, jobs_folder)).convert("RGB") for name in names]
    guides[0] = guides[0].resize((width, height), Image.LANCZOS)
    return guides


def paint(jobs_file, output_folder, only=None, seeds=None):
    """Paint every picture of a jobs file. only = names to paint; seeds = try these instead of the kept ones."""
    with open(jobs_file, encoding="utf8") as file:
        jobs = json.load(file)
    pictures = {name: job for name, job in jobs["pictures"].items() if not only or name in only}
    if not pictures:
        raise SystemExit(f"No picture to paint. The names in {jobs_file} are: {', '.join(jobs['pictures'])}")
    os.makedirs(output_folder, exist_ok=True)
    jobs_folder = os.path.dirname(os.path.abspath(jobs_file))
    model = model_folder()

    # Stop before the slow loading if a guide is missing.
    for job in pictures.values():
        if job.get("guide"):
            guides = job["guide"] if isinstance(job["guide"], list) else [job["guide"]]
            for name in guides:
                find_guide(name, output_folder, jobs_folder)

    import torch
    from diffusers import Flux2KleinPipeline

    saved = []
    with paths.gpu(), torch.no_grad():
        start = time.time()
        # 12 GB is not enough for the reading part and the painting part together. So first all the
        # words are read, then that part is thrown out, and only then the painting part is loaded.
        reader = Flux2KleinPipeline.from_pretrained(
            model, transformer=None, vae=None, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        meanings = {}
        for name, job in pictures.items():
            style = job.get("style", jobs.get("style", ""))
            words = f"{job['prompt']} {style}".strip()
            meanings[name] = reader.encode_prompt(prompt=words, device="cuda", num_images_per_prompt=1)[0].cpu()
        del reader
        gc.collect()
        torch.cuda.empty_cache()

        painter = Flux2KleinPipeline.from_pretrained(
            model, text_encoder=None, tokenizer=None, torch_dtype=torch.bfloat16, device_map="cuda"
        )
        painter.vae.enable_tiling()
        painter.set_progress_bar_config(disable=True)
        print(f"painter ready after {time.time() - start:.1f} s", flush=True)

        for name, job in pictures.items():
            width = job.get("width", 1344)
            height = job.get("height", 768)
            extra = {}
            if job.get("guide"):
                extra["image"] = load_guides(job["guide"], width, height, output_folder, jobs_folder)
            for seed in seeds or [job["seed"]]:
                start = time.time()
                picture = painter(
                    prompt_embeds=meanings[name].to("cuda"),
                    width=width,
                    height=height,
                    guidance_scale=GUIDANCE,
                    num_inference_steps=STEPS,
                    generator=torch.Generator("cuda").manual_seed(seed),
                    **extra,
                ).images[0]
                target = f"{output_folder}/{name}_{seed}.png"
                picture.save(target)
                saved.append(target)
                print(f"{name}_{seed}.png  {width} x {height}  {time.time() - start:.1f} s", flush=True)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paint the pictures of a jobs file.")
    parser.add_argument("jobs_file")
    parser.add_argument("output_folder")
    parser.add_argument("--only", help="names to paint, with commas between them")
    parser.add_argument("--seeds", help="try these seeds instead of the kept ones, with commas between them")
    choice = parser.parse_args()
    paint(
        choice.jobs_file,
        choice.output_folder,
        only=choice.only.split(",") if choice.only else None,
        seeds=[int(seed) for seed in choice.seeds.split(",")] if choice.seeds else None,
    )
