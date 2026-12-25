"""Small files for large tables of numbers: the points, faces and colours of 3D shapes, and maps of heights.

Every table is rounded to a step that is finer than anyone can see, and saved as the difference from one row to the
next. Neighbouring points lie close together, so those differences are small numbers that shrink well: the animal
takes 330 MB as plain numbers and 33 MB this way (GitHub takes no file above 100 MB).
Only numpy is needed, so this works inside Blender as well as in normal Python.
"""
import numpy as np

STEPS = {
    "points": 1e-5,          # scene units; 0.001 of a picture pixel
    "faces": 1,
    "colours": .0005,        # linear light, 0 to 1
    "fibres": 1e-5,          # place across and along the fibres of a muscle
}
WORDS = ("name", "material", "line")


def _pack(tables):
    out = {}
    for name, (numbers, step) in tables.items():
        whole = np.round(np.asarray(numbers, float) / step).astype(np.int32)
        out[name] = np.diff(whole, axis=0, prepend=np.zeros_like(whole[:1]))
        out[name + "/step"] = np.array(step)
    return out


def _unpack(file):
    tables = {}
    for name in file.files:
        if name + "/step" in file.files:
            step = file[name + "/step"]
            whole = np.cumsum(file[name], axis=0, dtype=np.int32)
            tables[name] = whole if step.dtype.kind == "i" else (whole * step).astype(np.float32)
    return tables


def save(path, tables):
    """tables: {name: (numbers, step)}. A step of 1 keeps whole numbers exactly as they are."""
    np.savez_compressed(path, **_pack(tables))


def load(path):
    """-> {name: numbers}"""
    with np.load(path) as file:
        return _unpack(file)


def save_parts(path, parts):
    """parts: a list of dicts with name, material, line (width of the outline), points, faces, colours, fibres.
    colours and fibres may be None."""
    tables = {f"{i}/{kind}": (part[kind], step) for i, part in enumerate(parts)
              for kind, step in STEPS.items() if part[kind] is not None}
    words = {word: np.array([part[word] for part in parts]) for word in WORDS}
    np.savez_compressed(path, **_pack(tables), **words)


def load_parts(path):
    """-> the list that save_parts was given"""
    with np.load(path) as file:
        tables = _unpack(file)
        names, materials, lines = (file[word] for word in WORDS)
    parts = []
    for i, name in enumerate(names):
        part = {kind: tables.get(f"{i}/{kind}") for kind in STEPS}
        part.update(name=str(name), material=str(materials[i]), line=float(lines[i]))
        parts.append(part)
    return parts
