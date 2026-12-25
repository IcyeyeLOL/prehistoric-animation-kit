# Prehistoric animation kit

Everything needed to make animated films that fly around, into and out of a prehistoric animal: 3D bodies you can look inside, painted places behind them, and labels that stick to what they name. One command makes the whole film, on one home computer, with free tools.

![Moments from the Spinosaurus film: the skin slides away, a flight along the opened body, a dive into the thigh bone, and two cut bones side by side](media/preview.gif)

**[Watch the 48-second film](media/spinosaurus-first-video.mp4)** (silent for now)

## Start here

**[ANIMATION.md](ANIMATION.md) is the guide.** It explains how the look is made, how to make this film again, how to make one about another animal, and which mistakes to avoid.

To make the film again you need Python 3.12, Blender 5.2, ffmpeg and a graphics card. Open a terminal in this folder:

```
pip install numpy==2.5.5 opencv-python-headless==5.1.0.95 skia-python==144.1 psutil==7.2.2
```

A quick look, 12 pictures in 1 to 2 minutes:

```
python make.py spinosaurus all --every 96
```

The whole film, about half an hour:

```
python make.py spinosaurus all
```

**You do not program?** The top of [ANIMATION.md](ANIMATION.md) has a sentence to give to an AI helper, which then does the work with this kit.

## What is where

| Folder | What it holds |
|---|---|
| `make.py` | the one command |
| `engine/` | the shared tools: camera, places, blur, labels, 3D materials, turning flat shapes into solids, the picture painter, checks |
| `films/spinosaurus/` | everything special to this film: timeline, labels, camera paths, 3D scenes, paintings |
| `films/spinosaurus/recipe/` | how its animal, bones and paintings were made, for making new ones |
| `docs/LESSONS.md` | what went wrong on the way, and the rule that came out of it |
| `media/` | the finished film and the preview above |

Where every picture and number comes from is listed in [SOURCES.md](films/spinosaurus/assets/SOURCES.md). The places and the living animal's skin are AI paintings. The 3D animal and bones are built by code. Their main sizes follow published measurements, the rest is drawn, and the thigh bone is drawn too long.

## Licence

The kit is free to use, change and share, also for money, under the [MIT licence](LICENSE). Keep the licence text with every copy. The programs it uses are not in the kit and have their own licences, see [SOURCES.md](films/spinosaurus/assets/SOURCES.md).
