# How the painted places were made

The film only needs the finished pictures in `films/spinosaurus/assets`. This folder is for painting them again, or as
a pattern for a new place. Everything lands in `films/spinosaurus/out/pictures`.

The way is the same for every place: a small painting or a block model, corrected by code into a guide picture, painted
again at full size, then finished lightly by code.

Painting needs the model FLUX.2 klein 4B in the folder named by the environment variable `KLEIN_MODEL`, and about 12 GB
on the graphics card. Type everything in the kit folder. First give the two folders short names (PowerShell):

    $P = "films/spinosaurus/recipe/pictures"
    $O = "films/spinosaurus/out/pictures"

## Workroom

    python engine/paint.py $P/prompts/workroom.json $O --only room_draft              # about 25 s for the painting
    python $P/workroom.py guide
    python engine/paint.py $P/prompts/workroom.json $O --only room_fossils            # 19 s
    python engine/paint.py $P/prompts/workroom.json $O --only room_large              # 75 s
    python $P/workroom.py finish                                                      # makes workroom.png
    python $P/workroom.py small                                                       # makes workroom_small.png, the example of style for the boathouse
    python $P/note_scale.py                                                           # makes note_scale.png, the plate "not to same scale"

## Boathouse

    python $P/boathouse_model.py                                                      # block model in metres, makes boathouse_model.png
    python engine/paint.py $P/prompts/boathouse.json $O --only boathouse_draft        # 10 s
    python $P/boathouse_guide.py                                                      # makes boathouse_guide.png, boathouse_depth.npy
    python engine/paint.py $P/prompts/boathouse.json $O --only boathouse_large        # 2 to 5 minutes
    python $P/boathouse_finish.py light
    python $P/boathouse_finish.py repair
    python $P/boathouse_finish.py shadow                                              # makes boathouse.png

## River

    python engine/paint.py $P/prompts/river.json $O --only bank_draft                 # 5 s
    python $P/river_guides.py bank
    python engine/paint.py $P/prompts/river.json $O --only bank_large                 # 72 s
    python $P/river_guides.py repair
    python $P/river_guides.py gold
    python engine/paint.py $P/prompts/river.json $O --only bank_gold                  # about 75 s
    python $P/river_finish.py                                                         # makes river.png, the empty river

Loading the painter takes about 20 s more each time. The scripts without `paint.py` take 1 to 10 s and no graphics card.

## Into the film

Look at the finished pictures. Then copy them into `films/spinosaurus/assets`: `workroom.png`, `boathouse.png`,
`note_scale.png`, and `river.png` under the new name `river_place.png`. Then delete the pictures of the film they touch
(ANIMATION.md, section 3).

## Other files

- `boathouse_place.png` is the finished boathouse without a shadow, so that `boathouse_finish.py shadow` can put another
  animal's shadow in.
- `note_scale.py` draws the plate "not to same scale".
- `check_edge.py` and `check_background.py` measure whether a subject stands clear of its place.
- `masks/` holds two outlines of 3D pictures from this film: the pair of thigh bones and the opened animal. The
  finishing steps use them for shadows.

The guide and finishing scripts work with fixed pixel positions. They fit these exact paintings and no others. For a new
place, copy the order of the steps, not the numbers. With another graphics card or other program versions the painter
may paint slightly differently; then the positions may be a little off.
