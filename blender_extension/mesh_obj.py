"""Index-preserving OBJ geometry reader."""

import math
from pathlib import Path


def read_obj(path):
    vertices, faces = [], []
    with Path(path).open(encoding="utf-8") as stream:
        for raw in stream:
            fields = raw.split("#", 1)[0].split()
            if not fields:
                continue
            if fields[0] == "v":
                vertex = tuple(float(value) for value in fields[1:4])
                if len(vertex) != 3 or not all(math.isfinite(value) for value in vertex):
                    raise ValueError("OBJ contains an invalid vertex.")
                vertices.append(vertex)
            elif fields[0] == "f":
                face = []
                for value in fields[1:]:
                    index = int(value.split("/", 1)[0])
                    if index == 0:
                        raise ValueError("OBJ index zero is invalid.")
                    resolved = index - 1 if index > 0 else len(vertices) + index
                    if resolved < 0:
                        raise ValueError("OBJ negative index is out of range.")
                    face.append(resolved)
                if len(face) < 3 or len(set(face)) != len(face):
                    raise ValueError("OBJ contains an invalid face.")
                faces.append(face)
    if not vertices or not faces or any(index >= len(vertices) for face in faces for index in face):
        raise ValueError("OBJ geometry is empty or has invalid indices.")
    return vertices, faces
