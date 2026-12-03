"""Turn the flat outline into a puffy 3D whale made of surface points.

Front and back faces are a height field that swells away from the outline;
a side wall closes the gap so the whale stays solid when it turns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import shape

SPACING = 0.0092        # distance between surface samples, model units
THICKNESS = 0.27        # half-depth of the fattest part of the body
ROUNDING = 0.24         # distance from the edge at which the body is fully fat
RIM = 0.075                 # half-depth right at the outline


@dataclass(frozen=True)
class Mesh:
    """Surface points of the whale."""

    points: np.ndarray    # (N, 3) float32
    normals: np.ndarray   # (N, 3) float32
    tail: np.ndarray      # (N,) float32, 0..1 how strongly the point follows the tail
    flipper: np.ndarray   # (N,) float32, 0..1 same for the little flipper
    emissive: np.ndarray  # (N,) bool, the eye


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _edges(contours: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    starts = np.vstack(contours)
    ends = np.vstack([np.roll(c, -1, axis=0) for c in contours])
    return starts, ends


def inside_mask(points: np.ndarray, contours: list[np.ndarray]) -> np.ndarray:
    """Even-odd point-in-polygon test for many points at once."""
    a, b = _edges(contours)
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    for (ax, ay), (bx, by) in zip(a, b):
        if ay == by:
            continue
        crosses = (ay > y) != (by > y)
        inside ^= crosses & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
    return inside


def edge_distance(points: np.ndarray, contours: list[np.ndarray]) -> np.ndarray:
    """Distance from each point to the nearest outline segment."""
    a, b = _edges(contours)
    best = np.full(len(points), np.inf)
    x, y = points[:, 0], points[:, 1]
    for (ax, ay), (bx, by) in zip(a, b):
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2 < 1e-12:
            continue
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / length2, 0.0, 1.0)
        ex, ey = x - (ax + t * dx), y - (ay + t * dy)
        np.minimum(best, ex * ex + ey * ey, out=best)
    return np.sqrt(best)


def _depth_profile(distance: np.ndarray) -> np.ndarray:
    t = np.clip(distance / ROUNDING, 0.0, 1.0)
    return RIM + (THICKNESS - RIM) * np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, 1.0))


def _faces(contours: list[np.ndarray], spacing: float) -> tuple[np.ndarray, np.ndarray]:
    outer = contours[0]
    lo, hi = outer.min(axis=0) - spacing * 2, outer.max(axis=0) + spacing * 2
    xs = np.arange(lo[0], hi[0], spacing)
    ys = np.arange(lo[1], hi[1], spacing)
    gx, gy = np.meshgrid(xs, ys)
    flat = np.column_stack([gx.ravel(), gy.ravel()])

    mask = inside_mask(flat, contours)
    height = np.zeros(len(flat))
    height[mask] = _depth_profile(edge_distance(flat[mask], contours))
    field = height.reshape(gx.shape)

    # Blur before differentiating so the shading has no facets.
    smooth = field.copy()
    for _ in range(4):
        smooth[1:-1, 1:-1] = (
            smooth[1:-1, 1:-1] * 4
            + smooth[:-2, 1:-1] + smooth[2:, 1:-1]
            + smooth[1:-1, :-2] + smooth[1:-1, 2:]
        ) / 8.0
    dz_dy, dz_dx = np.gradient(smooth, spacing)

    px, py = gx.ravel()[mask], gy.ravel()[mask]
    pz = field.ravel()[mask]
    normal = np.column_stack([-dz_dx.ravel()[mask], -dz_dy.ravel()[mask], np.ones(mask.sum())])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)

    front = np.column_stack([px, py, pz])
    back = np.column_stack([px, py, -pz])
    return np.vstack([front, back]), np.vstack([normal, normal * np.array([1.0, 1.0, -1.0])])


def _walls(contours: list[np.ndarray], spacing: float) -> tuple[np.ndarray, np.ndarray]:
    points: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    depth_steps = np.linspace(-RIM, RIM, max(2, int(2 * RIM / (spacing * 1.3)) + 1))
    for poly in contours:
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            direction = b - a
            length = float(np.hypot(*direction))
            if length < 1e-9:
                continue
            outward = np.array([-direction[1], direction[0]]) / length
            # Flip if the normal points into the solid.
            probe = ((a + b) / 2 + outward * 0.004)[None, :]
            if inside_mask(probe, contours)[0]:
                outward = -outward
            count = max(1, int(length / (spacing * 1.1)))
            for t in np.arange(count) / count:
                p = a + direction * t
                points.append(np.column_stack([
                    np.full(len(depth_steps), p[0]),
                    np.full(len(depth_steps), p[1]),
                    depth_steps,
                ]))
                normals.append(np.tile([outward[0], outward[1], 0.0], (len(depth_steps), 1)))
    return np.vstack(points), np.vstack(normals)


def _eye() -> tuple[np.ndarray, np.ndarray]:
    cx, cy = shape.point_to_model(shape.EYE_CENTER)
    radius = shape.EYE_RADIUS / shape.BOARD_SCALE
    axis = np.arange(-radius, radius + 1e-9, SPACING * 0.7)
    gx, gy = np.meshgrid(axis, axis)
    keep = gx**2 + gy**2 <= radius**2
    x, y = gx[keep] + cx, gy[keep] + cy
    front = np.column_stack([x, y, np.full(len(x), THICKNESS * 0.9)])
    back = np.column_stack([x, y, np.full(len(x), -THICKNESS * 0.9)])
    up = np.tile([0.0, 0.0, 1.0], (len(x), 1))
    return np.vstack([front, back]), np.vstack([up, -up])


def tail_weight(points: np.ndarray) -> np.ndarray:
    px, py = shape.point_to_model(shape.TAIL_PIVOT)
    along = (points[:, 0] - px) * 0.42 + (points[:, 1] - py) * 0.91
    return smoothstep(-0.14, 0.22, along) * smoothstep(0.18, 0.42, points[:, 0])


def flipper_weight(points: np.ndarray) -> np.ndarray:
    return smoothstep(0.38, 0.56, points[:, 0]) * smoothstep(0.42, 0.52, -points[:, 1])


def build(spacing: float = SPACING) -> Mesh:
    contours = shape.all_contours()
    face_p, face_n = _faces(contours, spacing)
    wall_p, wall_n = _walls(contours, spacing)
    eye_p, eye_n = _eye()

    points = np.vstack([face_p, wall_p, eye_p])
    normals = np.vstack([face_n, wall_n, eye_n])
    emissive = np.zeros(len(points), dtype=bool)
    emissive[-len(eye_p):] = True

    return Mesh(
        points=points.astype(np.float32),
        normals=normals.astype(np.float32),
        tail=tail_weight(points).astype(np.float32),
        flipper=flipper_weight(points).astype(np.float32),
        emissive=emissive,
    )
