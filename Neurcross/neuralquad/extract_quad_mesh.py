"""Local .vec/.rosy to pyquadwild extraction entry points."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
import sys

from .field_conversion import convert_crossfield_to_rosy, load_rosy


def _load_triangle_mesh(mesh_path: str | Path):
    import trimesh

    mesh = trimesh.load_mesh(
        mesh_path,

        process=False,
        maintain_order=True,
        skip_materials=True,
    )
    if Path(mesh_path).suffix.lower() == ".obj":
        import numpy as np

        candidate = trimesh.load_mesh(mesh_path, process=False, maintain_order=True, skip_materials=True)
        if (isinstance(mesh, trimesh.Trimesh) and isinstance(candidate, trimesh.Trimesh)
                and mesh.faces.shape == candidate.faces.shape
                and np.array_equal(mesh.triangles, candidate.triangles)
                and not mesh.is_watertight and candidate.is_watertight):
            logging.info("Preserved OBJ position indices: %d -> %d vertices", len(mesh.vertices), len(candidate.vertices))
            mesh = candidate
    if isinstance(mesh, trimesh.Scene):
        meshes = tuple(g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh))
        mesh = trimesh.util.concatenate(meshes)
    if not isinstance(mesh, trimesh.Trimesh) or mesh.faces.shape[1] != 3:
        raise ValueError("Quad extraction requires one triangular mesh.")
    return mesh


def _estimate_target_quad_count(triangle_count: int) -> int:
    return max(1, math.ceil(triangle_count / 2))


def _resolve_output_path(mesh_path: Path, field_path: Path, output_path: str | Path | None) -> Path:
    if output_path:
        return Path(output_path)
    return mesh_path.with_name(f"{mesh_path.stem}_{field_path.stem}_quad.obj")


def _extract_quad_mesh_from_rosy(mesh_path, rosy_path, output_path, *, target_quad_count=None,
                                smooth=True, verbose=False) -> Path:
    extractor_root = Path(__file__).resolve().parents[1] / "pyquadwild" / "pyquadwild"
    if not (extractor_root / "pyquadwild" / "quadwild.py").is_file():
        raise FileNotFoundError(f"Required local pyquadwild extractor is missing: {extractor_root}")
    sys.path.insert(0, str(extractor_root))
    import pyquadwild
    import numpy as np

    loaded_root = Path(pyquadwild.__file__).resolve().parent
    if loaded_root != extractor_root / "pyquadwild":
        raise RuntimeError(f"Wrong pyquadwild extractor loaded: {loaded_root}; expected {extractor_root / 'pyquadwild'}")
    print(f"Using pyquadwild extractor: {loaded_root}", flush=True)

    mesh = _load_triangle_mesh(mesh_path)
    # The field is indexed by triangles in the original proxy order.
    if len(load_rosy(Path(rosy_path))) != len(mesh.faces):
        raise ValueError("Direction field rows must match the source proxy triangles.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    target = _estimate_target_quad_count(len(mesh.faces)) if target_quad_count is None else int(target_quad_count)
    if target < 1:
        raise ValueError("target_quad_count must be greater than zero.")
    # TODO: forward local density when QuadWild.remesh exposes a per-face scale.
    vertices, faces = pyquadwild.QuadWild().remesh(
        mesh,
        enable_preprocess=False,
        enable_sharp=True,
        enable_smoothing=smooth,
        sharp_angle=35.0,
        field_path=str(rosy_path),
        target_quad_count=target,
        output_format="arrays",
        debug_dir=str(output.parent / "pyquadwild_debug"),
    )
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("pyquadwild returned invalid vertices.")
    if (faces.ndim != 2 or faces.shape[1] != 4 or np.any(faces < 0)
            or np.any(faces >= len(vertices))
            or any(len(set(face)) != 4 for face in faces)):
        raise ValueError("pyquadwild did not return four-sided faces.")
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for vertex in vertices:
            stream.write("v {:.9g} {:.9g} {:.9g}\n".format(*vertex))
        for face in faces:
            stream.write("f {} {} {} {}\n".format(*(int(index) + 1 for index in face)))
    try:
        from .quad_quality import write_quality
        report = write_quality(mesh.vertices, mesh.faces, vertices, faces, output, target)
        logging.info("Quality report %s", report)
    except Exception:
        logging.exception("Quality audit failed for %s", output)
    if verbose:
        print(f"pyquadwild wrote {output}")
    return output


def extract_quad_mesh(
    mesh_path: str | Path,
    field_path: str | Path,
    output_path: str | Path | None = None,
    *,
    target_quad_count: int | None = None,
    smooth: bool = True,
    verbose: bool = False,
) -> Path:
    mesh = Path(mesh_path)
    field = Path(field_path)
    output = _resolve_output_path(mesh, field, output_path)
    if not mesh.is_file() or not field.is_file():
        raise FileNotFoundError("Both the source mesh and field file must exist.")
    if field.suffix.lower() == ".rosy":
        rosy_path = field
    elif field.suffix.lower() in {".vec", ".txt"}:
        rosy_path = output.with_suffix(".rosy")
        convert_crossfield_to_rosy(field, rosy_path)
    else:
        raise ValueError("Field input must be a .vec, .txt, or .rosy file.")
    return _extract_quad_mesh_from_rosy(mesh, rosy_path, output, target_quad_count=target_quad_count,
                                      smooth=smooth, verbose=verbose)


def extract_quad_mesh_from_field(
    mesh_path: str | Path,
    alpha,
    beta,
    output_path: str | Path,
    *,
    target_quad_count: int | None = None,
    verbose: bool = False,
) -> Path:
    import numpy as np

    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if alpha.shape != beta.shape or alpha.ndim != 2 or alpha.shape[1] != 3:
        raise ValueError("alpha and beta must both have shape (num_faces, 3).")
    crossfield = Path(output_path).with_suffix(".vec")
    np.savetxt(crossfield, np.concatenate((alpha, beta), axis=1))
    return extract_quad_mesh(mesh_path, crossfield, output_path, target_quad_count=target_quad_count, verbose=verbose)


def extract_quad_mesh_from_saved_crossfields(
    mesh_path: str | Path,
    field_directory: str | Path,
    output_path: str | Path,
    *,
    target_quad_count: int | None = None,
    verbose: bool = False,
) -> Path:
    fields = sorted(Path(field_directory).glob("*.vec"))
    if not fields:
        raise FileNotFoundError("No .vec field snapshots were found.")
    return extract_quad_mesh(mesh_path, fields[-1], output_path, target_quad_count=target_quad_count, verbose=verbose)


def build_extract_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract a quad mesh through .vec/.rosy and pyquadwild.")
    parser.add_argument("mesh_path", type=Path)
    parser.add_argument("field_path", type=Path)
    parser.add_argument("output_path", nargs="?", type=Path)
    parser.add_argument("--target-quad-count", type=int)
    parser.add_argument("--smooth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verbose", action="store_true")
    return parser


def extract_main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    args = build_extract_parser().parse_args()
    output = extract_quad_mesh(args.mesh_path, args.field_path, args.output_path,
                               target_quad_count=args.target_quad_count, smooth=args.smooth, verbose=args.verbose)
    print(f"Wrote {output}")


__all__ = ["build_extract_parser", "extract_main", "extract_quad_mesh", "extract_quad_mesh_from_field", "extract_quad_mesh_from_saved_crossfields"]
