"""Download and validate cloud field artifacts."""

import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import threading
from urllib.parse import quote, urlsplit
import urllib.request

from .mesh_obj import read_obj


def validate_pair(mesh, field):
    vertices, faces = read_obj(mesh)
    if any(len(face) != 3 for face in faces):
        raise ValueError("Source mesh must contain triangles only.")
    rows = []
    with Path(field).open(encoding="utf-8") as stream:
        for line in stream:
            values = line.split()
            if not values:
                continue
            row = [float(value) for value in values]
            if len(row) != 6 or not all(math.isfinite(value) for value in row):
                raise ValueError("Each field row must contain six finite numbers.")
            if any(sum(value * value for value in row[offset:offset+3]) == 0 for offset in (0, 3)):
                raise ValueError("Field direction cannot be zero.")
            rows.append(row)
    if len(rows) != len(faces):
        raise ValueError("Field rows and source triangles do not match.")
    return vertices, faces, rows


def _download(url, headers, artifact, destination):
    digest = hashlib.sha256()
    count = 0
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response, destination.open("wb") as output:
        while block := response.read(1024 * 1024):
            output.write(block)
            digest.update(block)
            count += len(block)
    if count != artifact["size"] or digest.hexdigest() != artifact["sha256"]:
        raise ValueError("Artifact size or digest mismatch.")


def download_pair(base_url, token, task_id, mesh, callback, *, metadata=None):
    """Save a validated pair at the requested paths without replacing existing files."""
    field = mesh.with_suffix(".vec")

    def worker():
        created = []
        try:
            if mesh.exists() or field.exists():
                raise FileExistsError("Choose a filename without an existing OBJ or VEC.")
            service = base_url.rstrip("/")
            headers = {"Authorization": "Bearer " + token}
            manifest_url = service + "/tasks/" + quote(task_id, safe="") + "/artifacts"
            request = urllib.request.Request(manifest_url, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as response:
                manifest = json.load(response)
            if metadata is not None:
                if str(manifest["task_id"]) != task_id:
                    raise ValueError("Artifact task ID mismatch.")
                target = manifest["body_target_quad_count"]
                if type(target) is not int or not 1 <= target <= 2_000_000:
                    raise ValueError("Invalid target quad count.")
                matrix = manifest.get("source_transform")
                if matrix is None:
                    matrix = [[int(i == j) for j in range(4)] for i in range(4)]
                if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
                    raise ValueError("Invalid source transform.")
                transform = tuple(float(x) for row in matrix for x in row)
                if not all(math.isfinite(x) and abs(x) <= 3.4e38 for x in transform):
                    raise ValueError("Invalid source transform.")
                metadata.update(target=target, transform=transform, smooth=bool(manifest.get("smooth", True)))
            with TemporaryDirectory(prefix="neuralquad-download-") as temporary:
                staged_mesh = Path(temporary) / "source.obj"
                staged_field = Path(temporary) / "field.vec"
                staged = (("source", staged_mesh, mesh), ("field", staged_field, field))
                for key, source, _ in staged:
                    artifact = manifest[key]
                    url = service + "/" + artifact["path"].lstrip("/")
                    if urlsplit(url).netloc != urlsplit(service).netloc:
                        raise ValueError("Artifact host does not match service.")
                    _download(url, headers, artifact, source)
                validate_pair(staged_mesh, staged_field)
                for _, source, destination in staged:
                    with source.open("rb") as data, destination.open("xb") as output:
                        created.append(destination)
                        shutil.copyfileobj(data, output)
        except Exception as exc:
            for destination in created:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    pass
            callback(None, f"Artifact download failed: {exc}")
        else:
            callback((str(mesh), str(field)), "")

    threading.Thread(target=worker, name="neuralquad-artifacts", daemon=True).start()
