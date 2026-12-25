# Lessons

What went wrong while the film was made, and the rule that came out of it. Each rule has its reason. Numbers were
measured on this film; for another film take them as a starting point.

## Order of work

- **Settle the look with one finished still before anything moves.** Changing a still costs minutes, changing a scene
  costs hours.
- **If nobody can say yet which look is right, make three clearly different quick drafts**, not one polished guess.
- **Freeze an approved picture.** Save it under its own name at once. Later, change only the named fault, save the
  result under a new name, and measure it against the approved file before it takes its place. A picture that is
  "improved" after approval no longer is what was approved.
- **Build every scene so that it works alone**, and build the joins last. Joins made before the order of scenes is
  settled are thrown away.
- **Freeze a file before somebody checks it.** Otherwise the checker judges a picture that is changing.
- **Let someone who did not make a picture check it**, and give each person or agent one result to own. Vague tasks
  make several workers repeat each other.

## What a picture needs

- **Something real behind the subject.** A plain colour looks unfinished. Put a warm place there: a room, a river bank.
- **One clear subject**, readable on a phone. At most two labels at once, plus one small note.
- **Bone is white to ivory, with real grain**, lit like a solid thing. Most bone tutorials make old, brown, buried
  bone. Fresh bone gets its dark accents from shadow in real holes, not from brown paint.
- **Living colours around it:** red muscle, red and blue vessels. No blue-black void, no neon outlines, no x-ray glass,
  no scene in a single colour.
- **Measure colour along the whole edge, not only brightness.** Red muscle melted into a red-brown wall although the
  bones passed every brightness test. In LAB the distance between just inside and just outside should not fall below
  25 (`films/spinosaurus/recipe/pictures/check_edge.py`). The finished film has a few places between 15 and 25. Look at
  every place below 25 and repair it when the edge really gets lost.
- **Nothing in the background may be brighter than the bones.** Here the background is held below about 212 of 255.
- **Lower a glare towards warm gold.** White sky that is only made darker turns grey, and the evening is gone.
- **Blur a background by 1.5 to 3 pixels, not more.** Measured sharpness (variance of the Laplacian) of the two rooms
  in the film: 34 and 38. Stronger blur makes a painting look dead.
- **A subject needs a shadow and a dark contact line under its feet.** Without them it floats.
- **Things near the eye give depth.** That is why an oar and a coil of rope lie in front in the boathouse.

## The painter (FLUX.2 klein 4B)

- **It keeps places from a picture better than from words.** The window of the workroom went to the far left only after
  it was moved there in the guide picture. So: small painting, correct it in code, paint it again.
- **It keeps mistakes from a guide too.** Take out black lines, wrong sizes and invented things before the large
  painting.
- **For a building, make a block model in metres with the film's camera first.** Words cannot tell it sizes, and boats,
  doors and beams have to fit the animal.
- **Say at the large size that it is the same picture:** "The same picture at higher quality, every shape, size,
  colour, light and place exactly the same", then describe it once more.
- **It gets unusual anatomy wrong**, above all a paddle tail. Give it a correct outline and check the result.
- **It must be told what a close-up shows.** Otherwise it invents legs and heads for a piece of skin.
- **It shrinks a guide by 1 to 2 % at 1920 x 1088.** Fit the painting back onto the guide before layers are combined.
- **It bleaches fine grain out of white bone.** Paint the form and lay the grain over it in code, or build the bone in 3D.
- **Real 3D beats painted holes.** Painted pores look printed on. Real holes go dark and hold up close.
- **Choose the best painting and leave it nearly alone.** Seven small corrections in a row made a good room worse.
  Only calm the places that compete with the subject.
- **Same words, guide, size and seed give the same picture** on the same computer and program versions. Keep all four
  beside every picture. On another graphics card small differences are possible.
- **Keep the offline settings inside `engine/paint.py`.** The painter was started once without them and fetched a
  package by itself.
- **12 GB is enough only in two steps:** read the words, throw that part out, then load the painting part.

## 3D in Blender (5.2)

- **A new Bump node has the distance 0.001**, which is almost flat. Set it by hand.
- **Musgrave nodes are gone.** Old scripts crash on them.
- **Adaptive subdivision is `modifier.use_adaptive_subdivision`.** The Experimental switch from older tutorials is gone.
- **Light scatter inside a material (subsurface) reaches about ten times further** than the same number did in older
  tutorials. Start small.

## Layers and movement

- **Test layers by shifting them, not only by stacking them.** Layers that rebuild a still perfectly can break in
  motion: ripples sat in both the animal and the river and showed double when the animal moved 10 pixels.
- **Use real cut-out masks.** See-through by brightness works for glowing things on black and ruins pictures in daylight.
- **A flat zoom shows its edge.** Do not start the next picture while its window is still small on the screen.
- **A label must end on the thing itself.** Look at the frame and check; do not trust the numbers.

## Facts

- **Write the exact source beside every number when it is first used**, down to table and row. A right number without
  a source cannot be used.
- **Separate what is measured from what is drawn.** Lengths and the share of bone in a slice come from papers. Skin
  colour, muscle form and the place are choices, and should be called that.
- **Do not draw what the finds do not show.** This Spinosaurus had no open or spongy middle in its thigh bone; a slice
  with a hole would be wrong, however good it looks. One slice is one animal: say "this one", not "every one".
- **Say on the picture when two things are not to the same scale.** Side by side, viewers take sizes for real.

## Programs

- **Have a newcomer follow the guide in an empty copy.** That found 15 places where the guide was wrong or stopped, after
  its own writers had called it finished.
- **`skia.Image.MakeRasterData` crashes helper processes.** Use `skia.Image.fromarray(..., kPremul_AlphaType)`.
- **Use `ProcessPoolExecutor`, not `multiprocessing.Pool`,** which can hang.
- **One program at a time on the graphics card.** Everything here waits its turn through `engine/paths.py`, `gpu()`.
- **Git Bash paths such as `/c/folder` do not work inside Python on Windows.** Write `C:/folder`.
