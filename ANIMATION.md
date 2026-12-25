# How these animations are made

This is the full method behind `media/spinosaurus-first-video.mp4`: 48 seconds, 1920 x 1080, 24 pictures a second, made on one home computer with free tools. Follow it to make that film again, or to make a new one about another animal.

**If you do not program:** sections 1, 2, 5, 7 and 8 are for you, and section 3 if you want to start the film yourself. Section 4 is programming work. Give it to an AI helper with these words:

> Read CLAUDE.md and ANIMATION.md to the end. Make a film about (your animal), following section 4 step by step. Show me the still from step 5 before you go on.

You decide at the steps Look, Place, Rough flight and Show in section 2.

**If you are an AI working in this repo:** read this file to the end before you change anything. Section 9 lists mistakes that were really made.

**Contents**
1. [Why it looks the way it does](#1-why-it-looks-the-way-it-does)
2. [The order of work](#2-the-order-of-work)
3. [Make the Spinosaurus film again](#3-make-the-spinosaurus-film-again)
4. [Make a new film](#4-make-a-new-film)
5. [The camera](#5-the-camera)
6. [The parts of the picture](#6-the-parts-of-the-picture)
7. [Look rules](#7-look-rules)
8. [Checks before anyone sees it](#8-checks-before-anyone-sees-it)
9. [Mistakes already made](#9-mistakes-already-made)
10. [Weak spots and limits](#10-weak-spots-and-limits)

---

## 1. Why it looks the way it does

Seven choices do most of the work.

1. **Solid 3D for the subject, a painting for the place.** The animal and the bones are real 3D, so light, shadow and overlap stay right from every side. The places are paintings, because a painted room looks warm and full at once.
2. **One camera for both.** The same small file of camera positions moves the 3D camera and the painted place. The painting is folded into a floor and a back wall, so near and far parts slide past each other like in a real room.
3. **Same outline, always.** The living animal and the opened animal fill the same shape (0.007 % of the picture differs). That is why the skin can slide off without a jump, and why the river can turn into a boathouse while the animal stands still.
4. **One unbroken flight.** There are no hard cuts. The scene changes while a soft edge sweeps across, or inside something: into the bone, out through the hole.
5. **Blur when the camera is fast.** Half a frame of motion blur makes a quick dive smooth instead of stuttering.
6. **Small things never stop moving.** Breathing, a blink, a slow tail, water, clouds, ferns, floating specks, lights running along the blood vessels. Each is small. Together they make a still picture feel alive.
7. **Vibrant, natural colours.** White grainy bone, red muscle, bright red and blue vessels, a warm place behind. Never a plain colour behind the subject.

## 2. The order of work

Each step is cheap compared with the next one, so problems are found while they are still cheap to fix.

| Step | What you make | Go on when |
|---|---|---|
| 1. Look | One finished still of the subject | The person whose film it is says yes to the still |
| 2. Place | One finished still with a real place behind the subject | Yes to that still too |
| 3. Rough flight | The whole flight, small and grainy, one or two pictures a second | Every stop is framed well and no move feels rushed |
| 4. Layers | Subject, place and living animal in full quality | Single full-size pictures look right |
| 5. Mix | All layers, labels and blur put together | The checks in section 8 pass |
| 6. Show | The silent film | The person has watched it |
| 7. Sound | Voice, then sound | Only after the picture is approved |

Do not write a long plan first. Make something that moves, show it, then improve it.

Save every approved picture under its own name and never overwrite it. Later changes are measured against it.

**Words used in this guide**

| Word | Meaning |
|---|---|
| layer | one set of pictures (animal, river, bones) that is laid over the others |
| key | one stop of the camera, with its time |
| unit | 100 pixels of the flat drawing |
| mask | a black and white picture. White marks the part that counts |
| samples | how long the program works on each point of a 3D picture. More is cleaner and slower |
| seed | a number for the painter. The same seed gives the same painting |
| guide picture | a rough picture the painter paints over |
| block model | a place built from plain shapes in true sizes |

## 3. Make the Spinosaurus film again

**You need:** Python 3.12, [Blender](https://www.blender.org) 5.2, [ffmpeg](https://ffmpeg.org) on the search path, and a graphics card Blender can use. The film was made with an NVIDIA RTX 3060 (12 GB) and 24 processor threads. A full film needs about 6 GB of free disk space.

Open a terminal in the folder of this kit (Windows: right-click in the folder, "Open in Terminal"). All commands in this guide are typed there. For the film alone, four packages are enough:

```
pip install numpy==2.5.5 opencv-python-headless==5.1.0.95 skia-python==144.1 psutil==7.2.2
```

`requirements.txt` holds these and the ones for making new parts. If Blender is in an unusual place, name it first, for example `$env:BLENDER = "D:/Blender/blender.exe"` in PowerShell.

**A quick look first** (12 pictures, 1 to 2 minutes):

```
python make.py spinosaurus all --every 96
```

Open `films/spinosaurus/out/sheet.jpg`. If it looks right, make the real one:

```
python make.py spinosaurus all
```

The result is `films/spinosaurus/out/spinosaurus.mp4`.

| Step | What it does | Time here |
|---|---|---|
| `film` | the 3D layers in Blender: 526 pictures of the animal, 277 of the bones | 19 minutes |
| `river` | 368 pictures of the living animal | 8 minutes with 3 programs, at the same time as `film` |
| `mix` | puts all 1152 pictures together | 4 minutes |
| `encode` | makes the mp4 | 15 seconds |
| `sheet` | small pictures of the whole film side by side | a few seconds |
| `check` | looks for faults, see section 8 | half a minute |

Each step can also run alone, for example `python make.py spinosaurus mix`. `film` and `river` can run at the same time. `python make.py -h` lists the options.

**Pictures that exist are skipped.** A stopped run goes on where it was. It also means that after a change you must delete the pictures it touches, or they stay old:

| You changed | Delete in `films/<film>/out/` |
|---|---|
| a label, a crossing, a painted place | the changed pictures in `final/` |
| a camera file, the animal or the bones | `tour/` or `pair/`, and `final/` |
| `--height` or `--samples` | `tour/`, `pair/` and `final/` |
| the river | `riverA/`, `riverD/` and `final/` |

A picture's number is the second of the film times 24. When you are not sure, delete all of `final/`. The 3D step notices most changes by itself and stops with a message. The other steps do not.

## 4. Make a new film

**Same animal, new flight?** Do steps 1, 8, 9 and 10 only. The animal, its depth map and the places are in the folder you copy. This is also the best first film: a newcomer made 8 seconds this way with the guide alone.

**New animal?** Do all steps. The example here is a Mosasaurus. Replace the name with yours.

### Step 1. Copy the film folder

Copy `films/spinosaurus` to `films/mosasaurus`, without `out/`. In its `film.py` change `NAME`. Everything special to one film is in that folder. `engine/` is shared: change it only when every film should change.

The copy still holds the Spinosaurus: its parts, depth map, labels, paintings and cut bones. The steps below replace them one by one.

### Step 2. Collect the facts

Write down length, shape, and what is odd about this animal, each number with its source. The outlines come from these numbers. Do not trace somebody else's drawing.

### Step 3. Draw the animal flat

`recipe/animal/anatomy.py` holds the animal as outlines and tables of numbers, seen from the side, facing left, in a picture of 1920 x 1080:

- **Backbone:** one smooth line, then a table of regions with the number and size of the vertebrae.
- **Skull and jaw** with their holes, and a table of teeth.
- **Limbs:** the joints. Functions return the bones and the skin around them.
- **Organs** as closed outlines. **Vessels** as middle lines that start at the heart.
- **Three masks**, white on black: body with the near limbs, far limbs, and thin skin (sail, fins, flippers). They are 3840 x 2160, twice the picture. `mask(...)` from `engine/drawing.py` makes them in that size.

Besides the tables, change the numbers inside `_vertebrae` (heights), `rib` (lengths), `skull_to_picture` and `jaw_to_picture` (place, size and tilt of the head), `_teeth`, `_sail_and_fin` and `belly_rib`.

Look at it before you make anything solid:

```
python films/mosasaurus/recipe/animal/anatomy.py plan.png
```

For a Mosasaurus: no hip that carries weight, no feet, many more tail vertebrae, short spines instead of the sail, and a tail fluke. `flipper(...)` in `engine/drawing.py` draws a paddle with all its bones. A flipper belongs in the body mask, which gives it its outline, **and** in the thin mask, or it comes out hollow like the trunk.

### Step 4. Make it solid

`recipe/animal/make_animal.py` gives every flat part a depth and blows it up into a solid. It is written for this one animal. Expect to replace about half of it:

| Functions | For a new animal |
|---|---|
| `vertebra`, `cushion_between`, `sail_and_tail_spines`, `skull`, `dark_plate`, `organs`, `pull_inside`, `vessel`, `vessel_lines` | keep. They follow the tables in `anatomy.py` |
| `near_ribs`, `far_ribs`, and `rib` in `anatomy.py` | keep, but they count 13 back vertebrae (0 to 12) |
| `heart` | keep, but move its middle and the three points of the artery branch |
| `neck_and_tail_muscles`, `leg_muscles`, `arm_muscles` | keep the calls, type in new paths. In `arm_muscles` write plain depths such as -.30 instead of `on(...)`, and take the word `blade` out of its brackets, here and in `build` |
| `far_limbs`, `lower_leg`, `near_arm`, `hip_bone` | write new ones. One `inflate` for each bone is enough |
| `near_thigh_bone`, `shoulder_blade`, `on_blade`, `fit_blade_to_ribs`, `shade_under`, `upper_arm_in_cup`, and the lines that start with `HIP, KNEE`, `THIGH_`, `JOINT` and `BLADE_` | delete, unless the film flies into that bone. The old `near_arm` uses `upper_arm_in_cup`, so write the new `near_arm` first |
| `build` | the list of everything, from back to front. Take out what you deleted. Every `vessel(...)` name must exist in `VESSELS` |
| `LOOK_AT` | new pixels |

`skin_colours.png` beside it holds the colours of the Spinosaurus. Delete it in your copy: then the skin is plain, dark above and pale below. After step 7 you can put a small copy of your own painting there.

The solids come from `engine/solids.py`:

| Call | Makes |
|---|---|
| `shell` | the body as a bowl open to the viewer: skin, cream cut edge, dark hollow inside |
| `inflate` | any flat shape as a cushion: skull, vertebrae, organs, large bones |
| `loft` | long things with an oval section: ribs, spines, gut |
| `muscle` | a belly of red fibre bundles with pale tendons at both ends |
| `lay` | a vessel that lies on whatever is under it, and remembers its line for the running lights |

```python
import numpy as np
from engine import packed
from engine.drawing import spline
from engine.solids import Solids, evenly, ivory, ivory_lines, spotted

s = Solids(body_mask, far_limb_mask, thin_skin_mask, skin_picture, slim_snout=(330, 200))
s.shell("body", s.body)
s.inflate("lung", [LUNG], .06, 3, 1., .22, "organ", spotted("EE8E92", "F9BDB4", 9, 54), line=.015)
rib = spline([(700, 470), (690, 560), (720, 640)], 12)
s.loft("near rib", rib, [3.4, 2], [.03, .016], [-.2, -.44, -.24], colour=ivory_lines(), line=.012, margin=7)
line = evenly(spline(VESSELS["red", "main"], 30), spacing=2.)[0]      # a point every 2 pixels
s.lay("red main", line, np.linspace(4.7, 3.1, len(line)), "artery", save_as=("red", "main"))
packed.save_parts("animal_parts.npz", s.finished_parts())
```

`slim_snout=(330, 200)` means: from column 330 to column 200 the cut edge gets narrow, so that it does not fill the snout. The words for materials ("organ", "artery" and so on) are explained in `scenes/animal.py`.

**Rules that make it work**

- 100 picture pixels are 1 unit. Depth 0 is the plane where the body is cut open. Minus is towards the viewer.
- **Build from the back to the front**: far limbs, body, far ribs, organs, backbone, muscles, vessels, near ribs, near limbs, skull. `lay` puts a vessel on the nearest surface made so far.
- **Depths of this film**, a good start for any animal: far limbs +0.8, organs 0 to +0.16, heart -0.08, backbone about 0, near ribs -0.2 to -0.46, hip bone -0.42, thigh bone -0.6.
- Every point is moved along its own line of sight. So you can change a depth freely, and the first picture of the flight still covers the drawing. Never move a part sideways to fake depth.
- Give ribs and body bones a margin of about 7 pixels to the skin, or they stick out through the belly. Do not use `margin` for far limbs or thin finger bones. Use `pull_inside` there.
- Let muscles end at a half width of 2 pixels or less, or tuck the end under a bone. Otherwise you see a pale square cut.
- `muscle` smooths its path by itself. `loft` and `lay` do not, so give them a path from `spline`.

This step needs one more package:

```
pip install scipy==1.18.1
```

```
python films/mosasaurus/recipe/animal/make_animal.py
python engine/depth.py films/mosasaurus/scenes/animal_parts.npz films/mosasaurus/depth.npz
```

`make_animal.py` takes about a minute and writes into `scenes/`. `depth.py` makes the depth map that pins labels to the animal. Run both after every change of the animal.

`make_animal.py` also prints the 3D point of every pixel listed in its `LOOK_AT`. Those points are what the camera aims at.

`scenes/animal.py` needs no change. It loads the parts, gives them their materials, a dark outline and warm light from the upper left.

### Step 5. Film one still and show it

```
python engine/run3d.py mosasaurus films/mosasaurus/tour.json films/mosasaurus/out/still 1080 16 0 0
```

The arguments are film, camera file, folder, height, samples, first and last picture. The still has nothing behind it. This lays it over the boathouse, only to look at it (the shadow on the floor is the Spinosaurus's):

```
python -c "import cv2; from engine import places as p; f='films/mosasaurus/'; k=[[0,[0,0,0],0,0,68.61,9]]; cv2.imwrite(f+'out/still.png', (255*p.lay(p.folded_place(p.read_place(f+'assets/boathouse.png'),k,0,-3.17,27), p.read_layer(f+'out/still/0000.png'))).astype('uint8'))"
```

Fix the outlines and colours now. Before you film the still again, delete the folder `out/still`. When it looks right, show it. This is the first step of section 2.

### Step 6. Paint the place

The painter is FLUX.2 klein 4B. It is free, runs on this computer and has an open licence (Apache 2.0). It is not in this repo. Get exactly `black-forest-labs/FLUX.2-klein-4B` from huggingface.co and read the licence shown there: the larger klein 9B has another one. Then:

```
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
$env:KLEIN_MODEL = "D:/models/klein"
```

The first line brings the version for NVIDIA cards. The folder in the last line is yours: the one that holds `model_index.json`.

The way is the same for every place:

1. A small painting from words, or a block model of the place seen by the film's camera. Use a block model for buildings, because words cannot give sizes.
2. Code corrects it into a guide picture: wrong sizes, invented things and black lines go out, the lighting is set.
3. The painter paints it again at 1920 x 1088, with the guide picture and the words "the same picture at higher quality, every shape, size, colour, light and place exactly the same".
4. Light finishing: brightest part about 212 of 255, blur of 1.5 to 3 pixels.
5. Measure it against the subject:

```
python films/mosasaurus/recipe/pictures/boathouse_model.py
python engine/paint.py films/mosasaurus/recipe/pictures/prompts/boathouse.json films/mosasaurus/out/pictures --only boathouse_draft --seeds "1,2,3"
python films/mosasaurus/recipe/pictures/check_background.py films/mosasaurus/assets/boathouse.png films/mosasaurus/out/still/0000.png
```

The first line draws the block model, the second paints three versions over it with the words from the file. The third measures the empty place behind the still from step 5: only the outline of the still is used.

After step 10 measure a finished picture too. The second name is the 3D picture from the same moment, in this film picture 213 and flight picture 4:

```
python films/mosasaurus/recipe/pictures/check_edge.py films/mosasaurus/out/final/0213.png films/mosasaurus/out/tour/0004.png
```

Paint two or three seeds small, choose the best one, and then leave it nearly alone. Keep words, seed, size and guide picture beside every painting: the same four gave the same painting in 8 of 8 tries.

All commands for the three places of this film are in [recipe/pictures/README.md](films/spinosaurus/recipe/pictures/README.md). The pixel positions in those scripts fit only these paintings. Copy the order of steps, not the numbers.

**Where the painting folds.** The floor and the wall meet in one row of the painting:

```
row = 540 + 6861 x (-floor) / (68.61 + wall)
```

For the boathouse: floor -3.17, wall 27, so row 767. That row must be where the ground ends in your painting. The floor is just under the feet: (540 - row of the soles) / 100. A wall much further away than 30 units shows the edge of the painting when the camera turns.

**The shadow on the floor** belongs to the painting. `boathouse.png` has the shadow of the Spinosaurus in it. For another animal save the outline of the still first:

```
python -c "import cv2; f='films/mosasaurus/'; cv2.imwrite(f+'recipe/pictures/masks/opened_animal_alpha.png', cv2.imread(f+'out/still/0000.png', -1)[..., 3])"
```

Then set `FLOOR_ROW` and the rows of the feet in `boathouse_finish.py`, run `boathouse_finish.py shadow`, and copy the result to `assets/boathouse.png`.

### Step 7. The living animal

**You can leave this shot out.** The film then starts with the flight. The table in step 8 says what to write in `film.py`.

The skin is painted over the outline of the opened animal and then pushed onto it, so that both match to the pixel. You first need three pictures in `recipe/river/pictures`: `outline.png`, `parts.png` and `first_guide.png`. The top of [skin.py](films/spinosaurus/recipe/river/skin.py) says what each must show. The last two have to be drawn, by hand or by your own code. Where the scripts say `out/tour/0000.png`, take `out/still/0000.png` from step 5: it is the same picture. All commands are at the top of [make_layers.py](films/spinosaurus/recipe/river/make_layers.py), all numbers of the animal in `measures.py`.

The person beside the animal shows the size: 1 metre is the animal's length in pixels divided by its length in metres. `make_layers.py` measures the finished layers and prints both sizes.

Then change the table at the top of `river/river.py`: where the tail, head, belly and eye are, how strongly they move, and when the skin slides away.

### Step 8. Write the flight

Change the keys in `tour.json` (section 5; start with "How to aim" there). When the river comes before the flight, the first key must stay the drawing's own view: `[0, [0, 0, 0], 0, 0, 68.61, 9]`. Without the river the flight may start anywhere.

In `film.py`:

- Set `TOUR_LABELS = []` and `TITLE = None` for now. The old labels point at the old places, and the program refuses a label that is not on the animal.
- Leave out what you do not need, and move the shots after it, or the film is black in between. L is the time of the last key in `tour.json`:

  | Leave out | Write |
  |---|---|
  | the river | `RIVER = {}`, `TOUR = 0.`, `PAIR = L - .25`, `END = PAIR + 11.5` |
  | the cut bones | `SHOTS_3D` without `"pair"`, `RETURN = TOUR + L`, `END = RETURN + 6.65`. The flight then cuts straight to the river |
  | both | `RIVER = {}`, `TOUR = 0.`, `SHOTS_3D` without `"pair"`, `END = L` |

- When a flight gets longer or shorter, move `PAIR`, `RETURN` and `END` by the same number of seconds.
- Write the new times into `CROSSINGS` too. The old ones hide faults. The film always fades to black in its last 0.85 seconds: `(END - .9, END, "fade to black")`.

Look at it rough. Leave out the second line if there is no river:

```
python make.py mosasaurus film --every 12 --height 540 --samples 8
python make.py mosasaurus river --every 12
python make.py mosasaurus mix --every 12
python make.py mosasaurus sheet --every 12
```

Delete `out/tour`, `out/pair` and `out/final` before you film it in full quality.

### Step 9. Labels, crossings, timeline

All of it is in `film.py`:

- `TITLE`: the big word at the start and its seconds, or `None`. It stands at (960, 120), set in `_draw_words`. Without a river it touches the top of the sail there. In the first view (960, 965) is free.
- `TOUR_LABELS`: one label is `(words, (x, y) of the spot, (x, y) of the plate, side, on, off)`. With side `"l"` the plate's x is its left edge, with `"r"` its right edge. y is its middle. On and off are seconds of the flight, not of the film. Good places for plates are (110, 900), (1810, 900) and (110, 110).
- Switch a label on at most 0.2 seconds before the camera reaches its stop, and off at most 0.2 seconds after it leaves. Earlier, the spot may still be outside the picture.
- The spot is a pixel of the flat drawing. It must lie **on** the animal, or the program stops. It belongs to the nearest thing at that pixel, so for an organ behind the ribs choose a pixel between two ribs, and look at one full-size picture.
- `TOUR`, `PAIR`, `RETURN`, `END`: the second at which each shot starts, and the end. Start every shot on a whole picture, for example 209 / 24. This film does not do that, so its labels run a fraction of a picture beside the 3D.
- `SWEEP` and `SWEPT`: the river turns into the boathouse between these seconds. Move them together with `TOUR`.
- `MATCH`, `BOATHOUSE_FLOOR` and `BOATHOUSE_WALL`: follow from the animal's size and from the painting. The formulas stand beside them.
- `HEAD` and `CLOSE_AFTER`: the close views of the river shot, as (zoom, middle column, middle row). Set them to the head and body of your animal.
- `water_at_the_door`: moves the water at the left of the boathouse (columns 0 to 455, rows 655 to 880). For another painting change these numbers, or write `return painting` as its first line.
- `CROSSINGS`: the seconds where the picture changes on purpose, so that the check does not call them faults.
- `_draw_words`: the words of the cut bones.

### Step 10. Make all of it, check it, show it

```
python make.py mosasaurus all
```

Look through `out/sheet.jpg`, read what `check` says, and go through section 8.

## 5. The camera

A flight is a list of stops in a small text file (`tour.json`, `pair.json`). One stop is:

```
[time, [x, y, z], turn, height, distance, lens]
```

| Part | Meaning |
|---|---|
| time | seconds from the start of this flight |
| x, y, z | the point the camera looks at. x = right, y = away from the viewer, z = up |
| turn | degrees around that point. 0 = straight from the front, plus = to the right |
| height | degrees above (plus) or below (minus) that point |
| distance | from the camera to that point, in units |
| lens | height of the view in degrees. Small looks like a long lens: 9 for the animal, 15.9 for the bones |

The path passes through every stop, never swings past one, and starts and ends at rest. Distance is blended by ratio, so a zoom feels even all the way in.

The same file names the 3D scene (`"scene": "animal"`), a part to move (`"move"`) and the vessels for the running lights (`"blood"`). `none_left_of` is the x where those lights stop, so that they do not shine through the open mouth. Set it to the back corner of your animal's mouth.

**How to aim.** Film the first view once in full size, before you change the first key. It takes about 20 seconds. If you have the still from step 5, use that:

```
python engine/run3d.py mosasaurus films/mosasaurus/tour.json films/mosasaurus/out/still 1080 16 0 0
```

Read the pixel of a body part from `films/mosasaurus/out/still/0000.png` and ask for its point:

```
python -c "from films.mosasaurus.film import on_animal; print(on_animal(872, 537))"
```

Pixels always count in the full 1920 x 1080 picture, never in a rough smaller one. The same pixels are the spots of the labels in step 9.

With lens 9 the picture shows 0.28 x distance in width and 0.157 x distance in height. At distance 20 that is 5.6 x 3.1 units, or 560 x 310 pixels of the drawing.

**How far it may turn.** The painting ends somewhere. Past its edge you see it mirrored. For the boathouse, keep x - 27 x tan(turn), plus and minus 0.14 x (distance + 27), between -13.4 and +13.4. For the sail that allows a turn of about 6 (from distance 29) to 10 (from distance 26), for the tail about 17 (from distance 33) to 22 (from distance 25). Looking up by more than about 3 degrees shows the mirrored roof.

**What worked for timing**

- 1.3 to 1.7 seconds to travel to the next stop, then 1.5 to 2 seconds there.
- Never stand still at a stop. Let the camera drift a little: at the snout, distance 20 to 17.5 and turn -15 to -22 in two seconds.
- Turn the camera by 6 to 20 degrees between stops. That is what shows that it is 3D.
- Alternate close and wide: head, hands, whole sail, tail, legs, bone.
- A dive takes 0.8 to 0.9 seconds and ends so close that the surface fills the picture. Change the scene there.
- The first stop must match the last picture of the scene before it.

## 6. The parts of the picture

From back to front, for every single picture of the film:

| Part | How it is done | Where |
|---|---|---|
| **Place** | The painting is folded into a floor just under the feet (height -3.17) and a wall 27 units behind the animal. For every pixel the program finds where its line of sight hits floor or wall, and takes the colour that the first camera saw there. The closer the camera, the softer the place (up to 18 pixels) | `engine/places.py`, `folded_place` |
| **Place behind the bones** | The painting hangs as one wall 8 units behind them | `hung_wall` |
| **Shadow of the bones** | One tight and one wide shadow on that wall | `lay`, with `shade` |
| **Subject** | The 3D picture has a see-through background. Edges are mixed as amounts of light, not as screen values, or they turn dark | `lay` |
| **Camera blur** | The finished picture is moved to where it was and will be during half a frame, 3 to 17 times, and averaged | `engine/blur.py` |
| **Crossing** | River to boathouse: a soft slanting edge, 560 pixels wide, in 1.1 s. Into the bone: a melt of 0.36 s under a pale flash. Out of the hole: an uneven opening with a glowing rim in 1.3 s | `film.py` |
| **Labels and ring** | Drawn last, always sharp. Order: dot on the thing, line, plate, all within half a second | `engine/labels.py` |

**The river shot** is not 3D. It is one painting, one living animal, one opened animal and one person. Code adds up all the small movements, bends each picture once, and stands the figures in the water with a mirror image, ripple rings and wet legs. The strengths are in one table at the top of `river/river.py`: the tail swings 15 pixels in 3.6 s, the head 8 pixels in 4.4 s, the belly 5.5 pixels in 3 s. All of it dies away before the 3D flight takes over, because the opened animal stands still there.

**The cut bones** are flat sheets with real height: grain, growth rings and pores up to 0.035 units deep, so holes go dark by themselves. The spongy middle of the T. rex bone is made of struts whose thickness is tuned until 65.6 % of the slice is bone, the published number. To add a bone, change `recipe/bones/make_slices.py` in three places: its outline in `OUTLINES`, a line in `SLICES`, and a line `make(...)` at the end. `scenes/bones.py` is written for these two bones, so another one needs its own short function there.

## 7. Look rules

- Bone is white to ivory with real grain: pores, fine ridges, tiny openings. Dark accents come from real holes in shadow, never from brown dirt.
- Everything inside keeps its own colour: red muscle with visible fibres, bright red and bright blue vessels, pink and brown organs.
- Every scene has a real place behind it, also close-ups. No plain colour, no black void, no neon outlines, no see-through x-ray look. Small lights are fine where something happens: in the vessels, on the edge of the sliding skin, on the rim of the hole.
- The place stays calmer than the subject: softer, less contrast, never the same colour as the subject's edge.
- One clear subject at a time. It has to read on a phone.
- At most two labels at once, plus one small note. A few words each, on screen for about two seconds or longer.
- A label says only what is known. "This T. rex", not "every T. rex", when the number comes from one bone.
- Things drawn at different sizes get a "not to same scale" note.
- No suffering, no blood.

## 8. Checks before anyone sees it

```
python make.py spinosaurus check
```

Put the folder name of your own film in place of `spinosaurus`. It counts the pictures and looks for sudden jumps, repeated or frozen pictures, flicker, black gaps, and a last picture that is not black. It also follows the picture under every label with a line, and reports a pointer that slides off its spot (limit 10 pixels). On smooth, shiny organs the number can come close to 10 although the pointer is right, so look at the pictures before you move it. When it reports a slide or "cannot be followed", first look whether the label is on while the camera still travels. Then change its on and off times, delete `out/final` and run `all` again.

The program cannot see everything. A film is ready when all of these are true:

- [ ] `check` finds nothing, or you looked at each thing it names and know why it is right.
- [ ] Every label is spelled right and points at the thing it names.
- [ ] Every label can be read: about two seconds or longer.
- [ ] The first picture of each scene matches the last picture of the scene before.
- [ ] Approved pictures still match their approved files.
- [ ] The facts on the labels have a source written down.
- [ ] Somebody who did not make the film has gone through all of it and said what they saw.
- [ ] Somebody has watched it play. Still pictures do not tell you how the speed feels.

## 9. Mistakes already made

| What went wrong | Rule |
|---|---|
| A pointer aimed at an empty pixel just beside the leg. It looked right in one picture and slid away when the camera moved | A label's spot must lie on the subject. The program now refuses one that does not |
| "no hole" was on screen for 1.4 seconds | Work out every label's time from the finished timeline: about two seconds or longer |
| The shoulder blade had one shape in the river and another in the flight | When a part changes, change it in every scene that shows it |
| A light in a blood vessel behind the skull shone through the open mouth | Lights ignore what is in front of them. End them before they go behind something you can see through |
| Old pictures stayed after a change, because pictures that exist are skipped | Delete what a change touches (section 3) |
| One river picture out of 370 had its ripples half a pixel off. A test with 18 pictures missed it | Compare all pictures when a layer is rebuilt |
| A whole version was animated before the look was settled | One approved still before anything moves |
| Seven small corrections in a row made a good painting worse | Choose the best painting, then leave it nearly alone |
| Pictures from before and after a change of light were mixed in one shot, and the grain jumped | Film a whole shot again when light, sky or points change |

More of them, about painting, 3D and programs, are in [docs/LESSONS.md](docs/LESSONS.md).

## 10. Weak spots and limits

- **A new animal is real work.** The outlines and about half of `make_animal.py` have to be written new (section 4, step 4). It was tried once, by an AI helper that had never seen the project: a rough Mosasaurus of 750 parts, one good still and a short camera move, in about 25 minutes with waiting. Steps 6 and 7 have not been tried for a new animal.
- **The paintings' scripts fit only these paintings.** On another graphics card the painter may paint slightly differently.
- **Two small repairs of the living skin were done by hand** (nostril, neck fold). They are in `living_skin.png`, not in a script.
- **Made and tested only on Windows with an NVIDIA card and Blender 5.2.** The font is Segoe UI, which comes with Windows. Elsewhere another bold font is used and the plates get another width.
- **A film made with this kit looks the same as the original, but is not identical in every pixel.** All 1152 pictures were made again from an empty folder and compared: 0.2 steps of 255 apart on average, and about 1 pixel in 1000 differs by more than 8 steps. That is fine grain, and small dark speckles along the cut edge of the body which the original has too.
- **The thigh bone is drawn too long.** It is about 1.3 m at the scale of the film. The measured one is 61 cm, from an animal that was not fully grown. Correct it before a film makes a point of leg length.
- **Known small faults of the film:**
  - The boathouse is mirrored at the left and top edge during the sail and tail stops.
  - The rowing boat stretches when the camera dives from the river into the boathouse.
  - The place behind the hands is very soft.
  - Both cut legs share the same muscles.
  - The inside of the hole is plain dark for about a second.
  - The label "thigh bone" is on screen for only 1.75 seconds.
- **There is no step for sound yet.** The film is silent.
