"""Capture immutable, triangulated source geometry for task submission."""

from pathlib import Path
from io import StringIO


def capture_source(context, obj_path: str = "", source_object=None) -> dict:
    """Capture an explicit scene mesh, one selected mesh, or an OBJ before HTTP I/O."""
    if obj_path:
        source = Path(obj_path)
        if source.suffix.lower() != ".obj" or not source.is_file():
            raise ValueError("Select an existing OBJ file.")
        return {"content": source.read_bytes(), "name": source.stem, "transform": None}
    if source_object is None:
        selected = context.selected_objects
        if len(selected) != 1 or selected[0].type != "MESH":
            raise ValueError("Choose a scene mesh, select exactly one mesh, or choose an OBJ file.")
        source = selected[0]
    else:
        source = source_object
        if source.type != "MESH":
            raise ValueError("The scene source must be a mesh object.")
    evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles:
            raise ValueError("The selected mesh contains no triangles.")
        with StringIO() as stream:
            for vertex in mesh.vertices:
                stream.write("v {:.9g} {:.9g} {:.9g}\n".format(*vertex.co))
            for triangle in mesh.loop_triangles:
                stream.write("f {} {} {}\n".format(*(i + 1 for i in triangle.vertices)))
            content = stream.getvalue().encode("ascii")
    finally:
        evaluated.to_mesh_clear()
    return {
        "content": content,
        "name": source.name,
        "transform": [list(row) for row in source.matrix_world],
    }
