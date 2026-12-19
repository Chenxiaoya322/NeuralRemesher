"""Quality sidecar for NeuralQuad. Reimplements backend/evaluate_3d metrics (b1c828ed).
Fast: NumPy. Full: also requires scipy, trimesh, rtree. All indices zero-based.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def norm(a):
    return np.linalg.norm(a, axis=-1)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def divide(x, d):
    return np.divide(x, d, out=np.zeros_like(x), where=d >= 1e-14)


def checked(v, f, width):
    v, f = np.asarray(v, float), np.asarray(f)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Invalid positions")
    if (f.ndim != 2 or f.shape[1] != width or not len(f)
            or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v)):
        raise ValueError(f"Expected nonempty {width}-sided mesh with valid indices")
    return v, f


def topology(v, f):
    e = np.stack((f, np.roll(f, -1, 1)), axis=-1).reshape(-1, 2)
    _, counts = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    return dict(vertices=len(v), faces=len(f), boundary_edge_count=int((counts == 1).sum()),
                non_manifold_edge_count=int((counts > 2).sum()),
                coincident_vertex_excess=len(v)-len(np.unique(v, axis=0)),
                euler_used=len(np.unique(f))-len(counts)+len(f))


def metrics(v, f):
    p = v[f]
    a, b = np.roll(p, -1, 1)-p, np.roll(p, 1, 1)-p
    n = np.cross(p[:, 2]-p[:, 0], p[:, 3]-p[:, 1])
    n = divide(n, norm(n)[:, None])
    lengths = norm(a)
    mean = float(lengths.mean())
    s = divide(dot(np.cross(a, b), n[:, None]), lengths*norm(b))
    sj = np.clip(s.min(axis=1), -1, 1)
    base = np.roll(p, -1, 1)
    normal = np.cross(np.roll(p, -2, 1)-base, np.roll(p, -3, 1)-base)
    pl = divide(abs(dot(p-base, normal)), norm(normal)).max(axis=1)/max(mean, 1e-14)
    return dict(quad_count=len(f), mean_edge_length=mean,
                sj_min=float(sj.min()), sj_mean=float(sj.mean()), sj_median=float(np.median(sj)),
                sj_le_0_count=int((sj <= 0).sum()), sj_le_0_25_count=int((sj <= .25).sum()),
                sj_gt_0_25_ratio=float((sj > .25).mean()),
                planarity_mean=float(pl.mean()), planarity_p95=float(np.percentile(pl, 95)),
                planarity_max=float(pl.max()), planarity_gt_0_05_count=int((pl > .05).sum()),
                planarity_gt_0_05_ratio=float((pl > .05).mean()),
                worst_face_ids=np.argsort(sj)[:20].tolist())


def detailed(v, f, w, q, angle):
    import trimesh
    from scipy.spatial import cKDTree
    m = trimesh.Trimesh(v, f, process=False)
    d = np.concatenate([trimesh.proximity.closest_point(m, w[i:i+2048])[1]
                        for i in range(0, len(w), 2048)])
    scale = max(float(np.ptp(v, axis=0).max()), 1e-12)
    surface = dict(mean=float(d.mean()), p95=float(np.percentile(d, 95)),
                   max=float(d.max()), relative_max=float(d.max()/scale))
    features = m.face_adjacency_edges[m.face_adjacency_angles > np.radians(angle)]
    p = w[q]
    delta = np.roll(p, -1, 1)-p
    tol = max(.005*scale, .05*norm(delta[:200, 0]).mean())
    mid = (p+delta*.5).reshape(-1, 3)
    delta = delta.reshape(-1, 3)
    good = norm(delta) >= 1e-12
    mid, delta = mid[good], delta[good]
    tree = cKDTree(mid)
    directions = delta/norm(delta)[:, None]
    hits = 0
    for a, b in v[features]:
        length = norm(b-a)
        if length < 1e-12:
            continue
        ids = tree.query_ball_point((a+b)*.5, length*.5+tol, return_sorted=True)
        if not ids:
            continue
        u = (b-a)/length
        r = mid[ids]-a
        dist = norm(r-np.clip(dot(r, u), 0, length)[:, None]*u)
        k = dist.argmin()
        if dist[k] <= tol and abs(directions[ids[k]] @ u) >= np.cos(np.radians(8)):
            hits += 1
    return surface, dict(angle_deg=angle, feature_edge_count=len(features),
                         feature_aligned_count=hits,
                         feature_aligned_ratio=hits/len(features) if len(features) else None)


def write_quality(v, f, w, q, output, target=None, full=False, angle=35.0):
    v, f = checked(v, f, 3)
    w, q = checked(w, q, 4)
    data = dict(schema="neurquad.quality.v1", input=topology(v, f), topology=topology(w, q),
                quality=metrics(w, q), target=target, actual_over_target=len(q)/target if target else None,
                surface_output_vertices_to_input=None, feature=None)
    if full:
        data["surface_output_vertices_to_input"], data["feature"] = detailed(v, f, w, q, angle)
    path = Path(output).with_suffix(".quality.json")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)
    return path


def load_obj(path):
    v, f = [], []
    with open(path, encoding="utf-8-sig") as stream:
        for line in stream:
            row = line.partition("#")[0].split()
            if row and row[0] == "v":
                v.append(list(map(float, row[1:4])))
            elif row and row[0] == "f":
                indices = [int(x.split("/")[0]) for x in row[1:]]
                if 0 in indices:
                    raise ValueError("OBJ index 0")
                f.append([i-1 if i > 0 else len(v)+i for i in indices])
    return np.asarray(v), np.asarray(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("triangle_obj")
    parser.add_argument("quad_obj")
    parser.add_argument("--target", type=int)
    parser.add_argument("--angle", type=float, default=35)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print(write_quality(*load_obj(args.triangle_obj), *load_obj(args.quad_obj),
                        args.quad_obj, args.target, args.full, args.angle))
