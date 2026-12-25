# Where every picture and data file comes from

Nothing here was downloaded or bought. Every picture was drawn by code, rendered from 3D shapes that code builds, or
painted by an AI painter on the maker's own computer. Two small places of the living skin were then repaired by hand.

**Other people's pictures: none is in this kit, and none was used as an input for a picture in the film.**

## Tools and their licences

| Tool | Used for | Licence |
|---|---|---|
| FLUX.2 klein 4B by Black Forest Labs | paintings | Apache 2.0 (licence file of the model folder). The model is not in the kit |
| Blender 5.2 | 3D pictures | GPL. It covers the program, not the pictures made with it. The scripts here that run inside Blender (`engine/film3d.py`, `engine/look.py`, `films/*/scenes/*.py`) use Blender's Python interface, so they have to be shared under a licence that fits the GPL. The [MIT licence](../../../LICENSE) of this kit does. Blender itself is not in the kit |
| Python with numpy, OpenCV, scipy, skia, pillow, psutil, torch, diffusers, transformers, accelerate, safetensors | everything drawn or finished by code | free licences (BSD, MIT or Apache type). Not in the kit |
| ffmpeg with x264 | writes the mp4 | LGPL and GPL. They cover the programs, not the film. Not in the kit |
| Segoe UI Bold, a font of Microsoft that comes with Windows | letters in the film and in `note_scale.png` | only finished letters inside pictures. The font file is not in the kit; without it another bold font is used |

The licence of the painter puts no condition on its pictures. Whether a picture painted by an AI is protected by
copyright, and for whom, differs from country to country. Say openly that these places are AI paintings. This table is
a record of facts, not legal advice.

"No" in the last column of the tables below means: no picture or model made by somebody else was used as an input. Which
pictures the AI painter was trained on, and whether a painting resembles one of them, is not known.

## Pictures (`assets/`)

| File | What it is | How it was made | Someone else's work in it |
|---|---|---|---|
| `workroom.png` | the fossil workroom behind the two thigh bones | three paintings, each made from the one before (seeds 11, 32, 51), a guide corrected by code in between, light finishing by code: `recipe/pictures/workroom.py`. The lower right has a hard edge at column 1700; the right thigh bone hides it in this film. For another use, take out step 3 in `workroom.py` and finish it again | no |
| `boathouse.png` | the boathouse around the opened animal | block model in metres, two paintings (seeds 11, 21), guide, repairs and the animal's shadow by code: `recipe/pictures/boathouse_*.py`, `rope.py`. `recipe/pictures/boathouse_place.png` is the same place without the shadow. The second painting also got the workroom above as an example of style | no |
| `river_place.png` | the empty river | three paintings (seeds 61, 71, 91), guides and trees by code: `recipe/pictures/river_guides.py`, `river_finish.py`, `plants.py` | no |
| `river_living.png` | the living animal in the light of the river | skin painted in pieces over a guide drawn by code, fitted to the outline of the 3D animal, two small repairs by hand (nostril, fold of the neck): `recipe/river/` | no |
| `river_opened.png` | the opened animal in the light of the river | the 3D animal of this film, lit for the river: `recipe/river/` | no |
| `river_person.png` | the person who shows the size | painted from words only, a made-up figure, then cut out: `recipe/river/person.py` | no; it shows no real person |
| `note_scale.png` | the plate "not to same scale" | drawn by code: `recipe/pictures/note_scale.py` | only letters of the font named above |

## Shapes and numbers

| File | What it is | How it was made | Someone else's work in it |
|---|---|---|---|
| `scenes/*.npz` | points, faces and colours of the animal and of the bones, maps of pores and heights | computed by the scripts in `recipe/animal/` and `recipe/bones/`; the skin's colours come from `skin_colours.png` below | no scan and no model of anybody; sizes from the papers below. The origin of the single outline points is not recorded, see "What could not be traced" |
| `depth.npz` | how far away the front of the animal is at every pixel, for the labels | `engine/depth.py`, from `scenes/animal_parts.npz` | no |
| `scenes/vessels.json` | the lines of the blood vessels, for the running lights | computed by `recipe/animal/make_animal.py`, just before the shoulder got its last shape; the two arm lines differ from the animal by up to 0.03 units | no |
| `hole.json` | outline of the hole in the T. rex bone on the screen | measured from this film's own 3D picture | no |
| `tour.json`, `pair.json` | camera paths | written by hand | no |
| `recipe/pictures/prompts/*.json`, `recipe/river/prompts.json` | words, seeds and sizes for the painter | written by hand | no |
| `recipe/pictures/masks/pair_alpha.png` | outline of the two thigh bones | see-through channel of this film's own 3D picture | no |
| `recipe/pictures/masks/opened_animal_alpha.png` | outline of the opened animal | the same | no |
| `recipe/animal/skin_colours.png` | a small, soft map of the skin's colours for the 3D animal | from this film's own earlier painting of the living animal, which was painted over an outline drawn by code | no |
| `recipe/river/pictures/outline.png`, `parts.png` | outline of the body, map of its parts | drawn by code from the plan of the animal | none known, see "What could not be traced" |
| `recipe/river/pictures/first_guide.png` | guide for the skin | the same earlier painting of the living animal, with its shine taken off by code | no |
| `recipe/river/pictures/living_skin.png`, `opened_animal.png`, `person.png` | the three figures before the light of the river is put on them | like the `river_*.png` pictures above | no |
| `media/*` (at the top of the kit) | the finished film and a short preview | made from everything above | no |

The small scripts that made `hole.json`, the two masks, `outline.png`, `parts.png`, `skin_colours.png` and
`first_guide.png` are not in the kit.

## Measured facts used for the shapes

Only numbers were taken over. No picture from these papers is in the kit or was used as an input picture.

- Body length just under 14 m, long low skull, tall sail, short back legs: Sereno and others 2022,
  doi.org/10.7554/eLife.80092. The same paper gives 61 cm for the thigh bone of an animal that was not fully grown. The
  drawn one is longer: about 1.3 m at the scale of the film
- Widest part of the thigh bone's shaft 81.5 mm, and the share of the slice that is bone measured again: Myhrvold and
  others 2024, doi.org/10.1371/journal.pone.0298957
- Share of the slice that is bone, 0.968 for this Spinosaurus (FSAC-KK 11888) and 0.656 for one T. rex (MOR 009): Fabbri
  and others 2022, doi.org/10.1038/s41586-022-04528-0, table of thigh bones in its data files
- Short and stout form of the thigh bone: Ibrahim and others 2014, doi.org/10.1126/science.1258750

## What is a drawing choice, not a fact

Skin colour and pattern, the length of the thigh bone, exact muscle form, vessels and organs, the surface of the bone between the measured points, the
thinner side of the thigh bone (no source gives it), the plants' exact form, the river, the boathouse and the workroom.

## What could not be traced

- The outline of the animal is typed into code as points. The notes name the papers for its proportions, but do not say
  how each single point was chosen. If you find that the outline follows a published drawing, please say so in an issue:
  it will be credited or redrawn.
- The paintings were compared again with the kept originals: same model, words, guide, size and seed gave the same
  picture, point for point. That was tested on the computer they were made on, not on another one.
