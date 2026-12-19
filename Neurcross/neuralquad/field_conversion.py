"""Conversion helpers for the supported .vec and .rosy artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

FIELD_FORMATS = {"crossfield", "rosy"}
FIELD_SUFFIXES = {".vec", ".txt", ".rosy"}


def infer_rosy_output_path(input_path: Path) -> Path:
    return Path(input_path).with_suffix(".rosy")


def infer_crossfield_output_path(input_path: Path) -> Path:
    return Path(input_path).with_suffix(".vec")


def infer_input_format(input_path: Path, input_format: str = "auto") -> str:
    if input_format != "auto":
        if input_format not in FIELD_FORMATS:
            raise ValueError(f"Unsupported field format: {input_format}")
        return input_format
    suffix = Path(input_path).suffix.lower()
    if suffix in {".vec", ".txt"}:
        return "crossfield"
    if suffix == ".rosy":
        return "rosy"
    raise ValueError(f"Unsupported field suffix: {suffix}")


def is_field_artifact_path(input_path: Path) -> bool:
    return Path(input_path).suffix.lower() in FIELD_SUFFIXES


def _normalize(vector) -> tuple[float, float, float]:
    values = np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(values))
    if values.shape != (3,) or not np.isfinite(length) or length <= 1e-12:
        raise ValueError("Field direction must have three finite components and nonzero length.")
    return tuple((values / length).tolist())


def _load_tokens(input_path: Path) -> list[list[str]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Field file was not found: {input_path}")
    rows: list[list[str]] = []
    for line in input_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            rows.append(stripped.split())
    if not rows:
        raise ValueError(f"Field file is empty: {input_path}")
    return rows


def load_crossfield_vec(input_path: Path) -> np.ndarray:
    rows = _load_tokens(Path(input_path))
    if any(len(row) < 3 for row in rows):
        raise ValueError("Each .vec row must contain at least three values.")
    return np.asarray([_normalize(row[:3]) for row in rows], dtype=np.float64)


def load_rosy(input_path: Path) -> np.ndarray:
    rows = _load_tokens(Path(input_path))
    if (len(rows) < 3 or rows[0] != ["4"] or rows[1] != [str(len(rows) - 2)]
            or any(len(row) != 3 for row in rows[2:])):
        raise ValueError("Invalid 4-RoSy header, face count or direction row.")
    return np.asarray([_normalize(row) for row in rows[2:]], dtype=np.float64)


def _write_rosy_rows(output_path: Path, vectors: list[tuple[float, float, float]]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("4\n")
        handle.write(f"{len(vectors)}\n")
        for vector in vectors:
            handle.write(" ".join(f"{value:.9g}" for value in vector) + "\n")
    return output_path


def write_rosy_from_alpha(alpha, output_path: Path) -> Path:
    vectors = [_normalize(row) for row in np.asarray(alpha, dtype=float).reshape(-1, 3)]
    return _write_rosy_rows(Path(output_path), vectors)


def convert_crossfield_to_rosy(input_path: Path, output_path: Path | None = None, *, alpha=None) -> Path:
    destination = infer_rosy_output_path(Path(input_path)) if output_path is None else Path(output_path)
    if alpha is not None:
        return write_rosy_from_alpha(alpha, destination)
    return write_rosy_from_alpha(load_crossfield_vec(Path(input_path)), destination)


def convert_rosy_to_crossfield(input_path: Path, output_path: Path | None = None) -> Path:
    destination = infer_crossfield_output_path(Path(input_path)) if output_path is None else Path(output_path)
    np.savetxt(destination, load_rosy(Path(input_path)))
    return destination


def convert_field(
    input_path: Path,
    output_path: Path | None = None,
    *,
    input_format: str = "auto",
    output_format: str = "rosy",
) -> Path:
    source_format = infer_input_format(Path(input_path), input_format)
    if output_format not in FIELD_FORMATS:
        raise ValueError(f"Unsupported output field format: {output_format}")
    if source_format == output_format:
        raise ValueError("Input and output field formats must differ.")
    if source_format == "crossfield" and output_format == "rosy":
        return convert_crossfield_to_rosy(Path(input_path), output_path)
    return convert_rosy_to_crossfield(Path(input_path), output_path)


__all__ = [
    "FIELD_FORMATS",
    "FIELD_SUFFIXES",
    "convert_crossfield_to_rosy",
    "convert_field",
    "convert_rosy_to_crossfield",
    "infer_input_format",
    "is_field_artifact_path",
    "load_crossfield_vec",
    "load_rosy",
    "write_rosy_from_alpha",
]
