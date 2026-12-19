"""Run the bundled trainer and publish a verified source.obj / field.vec pair."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .extract_quad_mesh import _load_triangle_mesh


NEURCROSS_ROOT = Path(__file__).resolve().parents[1] / "NeurCross"


def validate_training_pair(source, normalized, field):
    """Check ordered triangle geometry and the two tangent directions per face."""
    original = _load_triangle_mesh(source)
    trained = _load_triangle_mesh(normalized)
    low, high = original.bounds
    extent = float(max(high - low))
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Source proxy has invalid spatial extent.")
    expected = (original.triangles - (low + high) / 2) / extent
    if trained.triangles.shape != expected.shape or not np.allclose(
        trained.triangles, expected, rtol=0, atol=2e-8
    ):
        raise ValueError("Training changed triangle geometry, order or winding. "
                         "Repair the input proxy and train again.")
    rows = np.loadtxt(field, ndmin=2)
    if rows.shape != (len(expected), 6) or not np.isfinite(rows).all():
        raise ValueError("Expected six finite NeurCross values per source triangle.")
    normals = np.cross(expected[:, 1] - expected[:, 0], expected[:, 2] - expected[:, 0])
    normal_lengths = np.linalg.norm(normals, axis=1)
    lengths = np.linalg.norm(rows.reshape(-1, 2, 3), axis=2)
    if np.any(normal_lengths <= 1e-15) or np.any(lengths <= 1e-12) or not np.isfinite(lengths).all():
        raise ValueError("Training pair contains a degenerate triangle or direction.")
    unit = rows.reshape(-1, 2, 3) / lengths[:, :, None]
    tangent_error = np.abs(np.einsum("nki,ni->nk", unit, normals / normal_lengths[:, None]))
    orthogonal_error = np.abs(np.einsum("ni,ni->n", unit[:, 0], unit[:, 1]))
    if np.any(tangent_error > 1e-3) or np.any(orthogonal_error > 1e-3):
        raise ValueError("NeurCross directions are not a tangent cross on the paired triangles.")


def train_crossfield(mesh_path, output_dir, *, python=sys.executable,
                     device="auto", steps=None, points=None, checkpoint=None,
                     run_command=subprocess.run):
    if not (NEURCROSS_ROOT / "neurcross" / "__main__.py").is_file():
        raise FileNotFoundError(f"Missing bundled NeurCross trainer: {NEURCROSS_ROOT}")
    mesh_path = Path(mesh_path).resolve(strict=True)
    original = _load_triangle_mesh(mesh_path)
    if not len(original.faces) or not np.isfinite(original.vertices).all():
        raise ValueError("Training requires a nonempty mesh with finite vertices.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    source = output_dir / "source.obj"
    # A simple OBJ keeps both trimesh loaders on the same face sequence.
    with source.open("w", encoding="ascii", newline="\n") as stream:
        for vertex in original.vertices:
            stream.write("v {:.17g} {:.17g} {:.17g}\n".format(*vertex))
        for face in original.faces:
            stream.write("f {} {} {}\n".format(*(int(i) + 1 for i in face)))
    source_digest = sha256(source.read_bytes()).digest()
    command = [
        str(python), "-B", "-m", "neurcross", "train-quad-mesh",
        "--data_path", str(source), "--out_dir", str(output_dir / "training"),
        "--device", device, "--num_workers", "0",
    ]
    if steps is not None:
        command.extend(("--total_steps", str(steps)))
    if points is not None:
        command.extend(("--n_points", str(points)))
    if checkpoint is not None:
        command.extend(("--load_checkpoint", str(checkpoint)))
    run_command(command, cwd=NEURCROSS_ROOT, check=True)
    run = output_dir / "training" / source.stem
    field = run / "save_crossField" / f"{source.stem}_final.vec"
    if not field.is_file():
        report = run / "mesh_quality_report.json"
        reason = json.loads(report.read_text(encoding="utf-8")).get("skip_reason") if report.is_file() else None
        raise ValueError(reason or f"NeurCross did not finish exporting a field. See {run}")
    if sha256(source.read_bytes()).digest() != source_digest:
        raise ValueError("The source snapshot changed during training.")
    validate_training_pair(source, run / "input" / "normalized_mesh.obj", field)
    metadata_path = mesh_path.with_suffix(".snapshot.json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("Invalid source snapshot metadata.")
        source.with_suffix(".snapshot.json").write_text(json.dumps({
            key: metadata[key] for key in ("transform", "isolation", "body_target_quad_count")
            if key in metadata
        }), encoding="utf-8")
    published = output_dir / "field.vec"
    shutil.copyfile(field, published)
    return source, published


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than zero")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m neuralquad train-crossfield")
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for the training run and verified pair")
    parser.add_argument("--train-python", default=sys.executable, help="Python 3.10+ with NeurCross dependencies")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--steps", type=_positive)
    parser.add_argument("--points", type=_positive, help="Number of off-surface samples per batch")
    args = parser.parse_args(argv)
    try:
        source, field = train_crossfield(
            args.mesh, args.output_dir, python=args.train_python,
            device=args.device, steps=args.steps, points=args.points,
        )
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"NeurCross training failed: {exc}\n")
    print(f"Source: {source}\nField:  {field}", flush=True)
