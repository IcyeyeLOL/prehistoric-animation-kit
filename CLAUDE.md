# For an AI working in this repo

1. Read [ANIMATION.md](ANIMATION.md) to the end first. It is the method. [docs/LESSONS.md](docs/LESSONS.md) holds the traps.
2. Show one finished still before anything moves, and a rough flight before the full film (ANIMATION.md, section 2).
3. Everything special to one film is in `films/<film>/`. Change `engine/` only when every film should change.
4. Pictures that exist are skipped. After a change, delete the pictures it touches in `films/<film>/out/`.
5. Run anything longer than a minute in the background. Work on the graphics card waits its turn through `paths.gpu()`.
6. Before you say a film is done: `python make.py <film> check`, then the list in ANIMATION.md, section 8.
7. A new film starts with section 4 of ANIMATION.md. Same animal, new flight: only steps 1, 8, 9 and 10.
8. No fixed paths, names, keys or passwords in any file. `out/` never goes into git.
9. Publish with `git push`, not by dragging files onto the GitHub page: `animal_parts.npz` (33 MB) is too large for that, and dragging ignores `.gitignore`. Commit new `scenes/*.npz` files only when they are final. Every version stays in the history and adds up to 80 MB.
