"""Animation and the 3D-to-glyph-grid renderer (pure numpy, no pygame).

`Scene.update(dt)` advances time, `Scene.frame()` returns two arrays of the
grid size: which glyph and which colour goes in every cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import glyphs as g
from . import model, shape

WIDTH, HEIGHT = 1280, 800
DENSITIES: tuple[int, ...] = (14, 11, 9)   # cell size in pixels
SUB = 2                                    # sub-samples per cell side (blocks() assumes 2)
CAMERA_DISTANCE = 4.6
PIXELS_PER_UNIT = 352.0
CENTER = (640.0, 346.0)
HORIZON_Y = 548.0
WATERLINE_Y = 668.0
INTRO_SECONDS = 2.4
BREACH_SECONDS = 3.6
AUTO_BREACH_EVERY = 17.0
MAX_PARTICLES = 1400

KIND_DROP, KIND_BUBBLE, KIND_SPARK = 0, 1, 2


def ease_out(t: np.ndarray | float) -> np.ndarray | float:
    return 1.0 - (1.0 - np.clip(t, 0.0, 1.0)) ** 3


def ease_in_out(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return (rz @ rx @ ry).astype(np.float32)


def breach_offset(progress: float) -> tuple[float, float]:
    """(height offset, roll) during a breach: dive, burst out, settle."""
    if progress < 0.28:
        k = ease_in_out(progress / 0.28)
        return -2.15 * k, 0.55 * k
    if progress < 0.38:
        return -2.15, 0.55 - 1.05 * ease_in_out((progress - 0.28) / 0.10)
    if progress < 0.68:
        k = float(ease_out((progress - 0.38) / 0.30))
        return -2.15 + 2.29 * k, -0.50 + 0.35 * k
    k = ease_in_out((progress - 0.68) / 0.32)
    return 0.14 * (1.0 - k), -0.15 * (1.0 - k)


@dataclass
class Pose:
    matrix: np.ndarray
    offset: np.ndarray


class Particles:
    """Screen-space droplets, bubbles and sparks."""

    def __init__(self) -> None:
        self.pos = np.zeros((MAX_PARTICLES, 2), dtype=np.float32)
        self.vel = np.zeros((MAX_PARTICLES, 2), dtype=np.float32)
        self.life = np.zeros(MAX_PARTICLES, dtype=np.float32)
        self.kind = np.zeros(MAX_PARTICLES, dtype=np.uint8)
        self._next = 0

    def emit(self, pos: np.ndarray, vel: np.ndarray, life: np.ndarray, kind: int) -> None:
        n = min(len(pos), MAX_PARTICLES)
        idx = (self._next + np.arange(n)) % MAX_PARTICLES
        self.pos[idx] = pos[:n]
        self.vel[idx] = vel[:n]
        self.life[idx] = life[:n]
        self.kind[idx] = kind
        self._next = int((self._next + n) % MAX_PARTICLES)

    def update(self, dt: float) -> None:
        alive = self.life > 0
        falling = alive & (self.kind != KIND_BUBBLE)
        rising = alive & (self.kind == KIND_BUBBLE)
        self.vel[falling, 1] += 620.0 * dt
        self.vel[rising, 1] -= 40.0 * dt
        self.pos[alive] += self.vel[alive] * dt
        self.life[alive] -= dt
        # Droplets vanish once they fall back into the sea.
        self.life[falling & (self.vel[:, 1] > 0) & (self.pos[:, 1] > WATERLINE_Y + 20)] = 0


class Scene:
    def __init__(self, mesh: model.Mesh | None = None, seed: int = 7) -> None:
        self.mesh = mesh or model.build()
        self.rng = np.random.default_rng(seed)
        self.particles = Particles()

        self._spark_ids = np.arange(0, len(self.mesh.points), 90)
        count = len(self._spark_ids)
        angle = self.rng.uniform(0, 2 * np.pi, count)
        radius = self.rng.uniform(1.6, 3.2, count)
        self._scatter = np.column_stack([
            np.cos(angle) * radius,
            np.sin(angle) * radius * 0.7,
            self.rng.uniform(-1.2, 1.2, count),
        ]).astype(np.float32)
        self._delay = self.rng.uniform(0.0, 0.35, count).astype(np.float32)

        self._plankton = self.rng.uniform((0, 0), (WIDTH, HORIZON_Y + 40), (150, 2))
        self._plankton_speed = self.rng.uniform(4, 26, 150)
        self._plankton_phase = self.rng.uniform(0, 2 * np.pi, 150)

        self.time = 0.0
        self.mode = "SWIM"
        self.paused = False
        self.zoom = 1.0
        self.user_yaw = 0.0
        self.user_pitch = 0.0
        self.breach_start: float | None = None
        self.next_auto_breach = AUTO_BREACH_EVERY * 0.6
        self.spout_until = 0.0
        self.next_auto_spout = INTRO_SECONDS + 0.6
        self.set_density(1)

    # ---- controls ----------------------------------------------------------
    def set_density(self, index: int) -> None:
        self.density = index % len(DENSITIES)
        self.cell = DENSITIES[self.density]
        self.cols = (WIDTH + self.cell - 1) // self.cell
        self.rows = (HEIGHT + self.cell - 1) // self.cell

    def breach(self) -> None:
        if self.breach_start is None and self.time >= INTRO_SECONDS * 0.8:
            self.breach_start = self.time
            self.next_auto_breach = self.time + AUTO_BREACH_EVERY

    def spout(self) -> None:
        self.spout_until = self.time + 1.1

    def toggle_mode(self) -> None:
        self.mode = "SPIN" if self.mode == "SWIM" else "SWIM"

    def rotate(self, yaw: float, pitch: float) -> None:
        self.user_yaw = float((self.user_yaw + yaw + np.pi) % (2 * np.pi) - np.pi)
        self.user_pitch = float(np.clip(self.user_pitch + pitch, -1.1, 1.1))

    def zoom_by(self, factor: float) -> None:
        self.zoom = float(np.clip(self.zoom * factor, 0.55, 1.3))

    def reset_view(self) -> None:
        self.zoom, self.user_yaw, self.user_pitch = 1.0, 0.0, 0.0

    # ---- simulation --------------------------------------------------------
    def pose(self) -> Pose:
        t = self.time
        if self.mode == "SPIN":
            yaw, pitch, roll = t * 0.9, 0.10 * np.sin(t * 0.7), 0.0
        else:
            yaw = 0.56 * np.sin(t * 0.62) + 0.08 * np.sin(t * 1.7)
            pitch = 0.11 * np.sin(t * 0.83 + 1.0)
            roll = 0.085 * np.sin(t * 1.25)
        offset = np.array([0.055 * np.sin(t * 0.5), 0.055 * np.sin(t * 1.25 + 1.3), 0.0])
        if self.breach_start is not None:
            progress = (t - self.breach_start) / BREACH_SECONDS
            height, extra_roll = breach_offset(progress)
            offset[1] += height
            roll += extra_roll
        matrix = rotation(yaw + self.user_yaw, pitch + self.user_pitch, roll)
        return Pose(matrix, offset.astype(np.float32))

    def deform(self) -> tuple[np.ndarray, np.ndarray]:
        """Swimming: tail beat, flipper paddle, body ripple. Model space."""
        mesh, t = self.mesh, self.time
        p = mesh.points.copy()
        n = mesh.normals.copy()
        speed = 6.5 if self.breach_start is not None else 3.4

        for weight, pivot_board, amp, twist_amp, lag in (
            (mesh.tail, shape.TAIL_PIVOT, 0.30, 0.55, 0.0),
            (mesh.flipper, (500.0, 540.0), 0.20, 0.30, 1.4),
        ):
            idx = np.nonzero(weight > 0)[0]
            w = weight[idx]
            px, py = shape.point_to_model(pivot_board)
            a = w * np.float32(amp * np.sin(t * speed - lag))
            b = w * np.float32(twist_amp * np.sin(t * speed - lag - 1.1))
            ca, sa = np.cos(a), np.sin(a)
            cb, sb = np.cos(b), np.sin(b)
            for arr, ox, oy in ((p, px, py), (n, 0.0, 0.0)):
                x, y, z = arr[idx, 0] - ox, arr[idx, 1] - oy, arr[idx, 2]
                x, y = x * ca - y * sa, x * sa + y * ca
                y, z = y * cb - z * sb, y * sb + z * cb
                arr[idx, 0], arr[idx, 1], arr[idx, 2] = x + ox, y + oy, z

        # A slow wave rolling from head to tail, and breathing.
        p[:, 2] += 0.06 * np.sin(2.6 * p[:, 0] - t * 2.4) * (0.35 + np.abs(p[:, 0]))
        p[:, 1] *= 1.0 + 0.014 * np.sin(t * 1.9)
        return p, n

    def _project(self, points: np.ndarray, pose: Pose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        world = points @ pose.matrix.T + pose.offset
        depth = world[:, 2]
        scale = PIXELS_PER_UNIT * self.zoom * CAMERA_DISTANCE / (CAMERA_DISTANCE - depth)
        sx = CENTER[0] + world[:, 0] * scale
        sy = CENTER[1] - world[:, 1] * scale
        return sx, sy, depth

    def _anchor(self, board: shape.Point) -> np.ndarray:
        x, y = shape.point_to_model(board)
        sx, sy, _ = self._project(np.array([[x, y, 0.0]], dtype=np.float32), self.pose())
        return np.array([sx[0], sy[0]], dtype=np.float32)

    def update(self, dt: float) -> None:
        if self.paused:
            return
        dt = min(dt, 0.1)
        before_y = self.pose().offset[1]
        self.time += dt
        t = self.time

        if self.breach_start is None and t >= self.next_auto_breach:
            self.breach()
        if self.breach_start is not None and t - self.breach_start >= BREACH_SECONDS:
            self.breach_start = None

        if t >= self.next_auto_spout and self.breach_start is None:
            self.spout()
            self.next_auto_spout = t + 5.5

        pose_y = self.pose().offset[1]
        if self.breach_start is not None and (before_y > -0.55) != (pose_y > -0.55):
            self._splash(rising=pose_y > before_y)

        underwater = pose_y < -1.2
        if t < self.spout_until and not underwater:
            self._emit_spout()
        if t > INTRO_SECONDS and not underwater and self.rng.random() < dt * 7:
            origin = self._anchor(shape.MOUTH_TIP)
            self.particles.emit(
                origin[None, :] + self.rng.normal(0, 14, (1, 2)),
                np.array([[self.rng.uniform(-85, -35), self.rng.uniform(-45, -10)]]),
                self.rng.uniform(1.2, 2.6, 1), KIND_BUBBLE)
        self.particles.update(dt)

    def _emit_spout(self) -> None:
        origin = self._anchor(shape.BLOWHOLE)
        n = 9
        vel = np.column_stack([
            self.rng.normal(-35, 90, n),
            self.rng.uniform(-350, -190, n),
        ])
        kinds_life = self.rng.uniform(0.55, 1.25, n)
        self.particles.emit(origin[None, :] + self.rng.normal(0, 4, (n, 2)), vel, kinds_life, KIND_DROP)

    def _splash(self, rising: bool) -> None:
        n = 460 if rising else 300
        x = self.rng.normal(CENTER[0], 175, n)
        pos = np.column_stack([x, np.full(n, WATERLINE_Y) + self.rng.normal(0, 8, n)])
        vel = np.column_stack([
            (x - CENTER[0]) * self.rng.uniform(0.4, 1.8, n),
            -np.abs(self.rng.normal(380 if rising else 290, 170, n)),
        ])
        life = self.rng.uniform(0.6, 1.7, n)
        split = n * 3 // 4
        self.particles.emit(pos[:split], vel[:split], life[:split], KIND_DROP)
        self.particles.emit(pos[split:], vel[split:], life[split:], KIND_SPARK)

    # ---- rendering ---------------------------------------------------------
    def frame(self) -> tuple[np.ndarray, np.ndarray]:
        glyph = np.zeros((self.rows, self.cols), dtype=np.uint8)
        color = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self._draw_plankton(glyph, color)
        self._draw_water(glyph, color, near=False)
        self._draw_whale(glyph, color)
        self._draw_water(glyph, color, near=True)
        self._draw_particles(glyph, color)
        return glyph, color

    def _plot(self, glyph: np.ndarray, color: np.ndarray, x: np.ndarray, y: np.ndarray,
              glyph_id: np.ndarray | int, color_id: np.ndarray | int) -> None:
        col = np.floor(x / self.cell).astype(np.int64)
        row = np.floor(y / self.cell).astype(np.int64)
        keep = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        glyph[row[keep], col[keep]] = np.broadcast_to(glyph_id, x.shape)[keep]
        color[row[keep], col[keep]] = np.broadcast_to(color_id, x.shape)[keep]

    def _draw_plankton(self, glyph: np.ndarray, color: np.ndarray) -> None:
        x = (self._plankton[:, 0] - self._plankton_speed * self.time) % WIDTH
        y = self._plankton[:, 1] + 6 * np.sin(self.time + self._plankton_phase)
        twinkle = 0.5 + 0.5 * np.sin(self.time * 2.2 + self._plankton_phase * 3)
        ids = g.PLANKTON_FIRST + (twinkle * (g.PLANKTON_COUNT - 1.01)).astype(np.int64)
        kind = np.where(twinkle > 0.93, g.SPARK, g.DOT)
        self._plot(glyph, color, x, y, kind, ids)

    def _draw_water(self, glyph: np.ndarray, color: np.ndarray, near: bool) -> None:
        """A sea in perspective. Far waves sit behind the whale, near ones in front."""
        t = self.time
        lines = 15
        x = (np.arange(self.cols) + 0.5) * self.cell
        for i in range(lines):
            k = i / (lines - 1)                      # 0 = horizon, 1 = closest
            base = HORIZON_Y + (HEIGHT + 6 - HORIZON_Y) * k ** 1.45
            if (base >= WATERLINE_Y) != near:
                continue
            spread = 0.35 + k
            wx = (x - WIDTH / 2) / spread
            wave = (np.sin(wx * 0.017 + t * 1.7 + i * 0.9)
                    + 0.55 * np.sin(wx * 0.041 - t * 2.6 + i * 2.1)
                    + 0.30 * np.sin(wx * 0.089 + t * 3.8 + i * 0.4))
            y = base - wave * (2.0 + 9.0 * k)
            crest = np.clip((wave + 1.2) / 2.8, 0.0, 1.0)
            glyph_id = np.where(crest > 0.80, g.WATER_CREST,
                                np.where(crest > 0.45, g.WATER_MID, g.WATER_LOW))
            level = np.clip(crest * 0.75 + k * 0.30 - 0.08, 0.0, 1.0)
            color_id = g.WATER_FIRST + (level * (g.WATER_COUNT - 1)).astype(np.int64)
            if near and i > 0 and base - WATERLINE_Y < 30:
                # The front surface hides whatever has sunk beneath it.
                rows = np.floor(y / self.cell).astype(np.int64)
                below = np.arange(self.rows)[:, None] > rows[None, :]
                glyph[below] = g.EMPTY
            self._plot(glyph, color, x, y, glyph_id, color_id)

    def _draw_whale(self, glyph: np.ndarray, color: np.ndarray) -> None:
        points, normals = self.deform()
        pose = self.pose()
        n = normals @ pose.matrix.T
        visible = n[:, 2] > -0.12
        if self.time < INTRO_SECONDS:
            # A scan line sweeps across and builds the whale behind it.
            scan = -1.25 + 2.5 * ease_in_out((self.time - 0.8) / (INTRO_SECONDS - 0.9))
            visible &= self.mesh.points[:, 0] < scan
            self._draw_intro_sparks(glyph, color, points, pose, scan)
        idx = np.nonzero(visible)[0]
        sx, sy, depth = self._project(points[idx], pose)
        n = n[idx]

        sub = self.cell / SUB
        width, height = self.cols * SUB, self.rows * SUB
        col = np.floor(sx / sub).astype(np.int64)
        row = np.floor(sy / sub).astype(np.int64)
        keep = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        if not keep.any():
            return
        idx, col, row, depth, n = idx[keep], col[keep], row[keep], depth[keep], n[keep]

        # Painter's z-buffer: write far to near, the nearest point wins.
        # 16-bit keys let numpy use a radix sort, several times faster than floats.
        keys = np.clip(depth * 8000.0, -32000, 32000).astype(np.int16)
        order = np.argsort(keys, kind="stable")
        cells = row[order] * width + col[order]
        buffer = np.full(width * height, -1, dtype=np.int64)
        buffer[cells] = order
        buffer = buffer.reshape(height, width)
        hit = buffer >= 0

        lum = np.zeros(buffer.shape, dtype=np.float32)
        eye = np.zeros(buffer.shape, dtype=bool)
        source = buffer[hit]
        picked = idx[source]
        lum[hit] = self._light(n[source], self.mesh.points[picked], depth[source])
        wall = np.zeros(buffer.shape, dtype=bool)
        wall[hit] = self.mesh.normals[picked, 2] == 0.0
        eye[hit] = self.mesh.emissive[picked]

        def blocks(a: np.ndarray) -> np.ndarray:
            # 2 x 2 sum by slicing: far quicker than reshape(...).sum(axis=(1, 3)).
            pairs = a[0::2] + a[1::2]
            return pairs[:, 0::2] + pairs[:, 1::2]

        count = blocks(hit.astype(np.float32))
        face_count = blocks((hit & ~wall).astype(np.float32))
        mean = blocks(np.where(wall, 0.0, lum)) / np.maximum(face_count, 1)
        side_mean = blocks(np.where(wall, lum, 0.0)) / np.maximum(count - face_count, 1)
        eye_count = blocks(eye.astype(np.float32))
        face = face_count >= 2
        side = (count >= 2) & ~face

        # Outline: face cells that touch anything that is not face. Following the
        # face (not the silhouette) keeps the logo readable while it turns.
        padded = np.pad(face, 1)
        border = face & ~(padded[:-2, 1:-1] & padded[2:, 1:-1]
                          & padded[1:-1, :-2] & padded[1:-1, 2:])

        cover = np.pad(face_count / (SUB * SUB), 2, mode="constant")
        blur = sum(cover[1 + dy:1 + dy + self.rows + 2, 1 + dx:1 + dx + self.cols + 2]
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
        gx = blur[1:-1, 2:] - blur[1:-1, :-2]
        gy = blur[2:, 1:-1] - blur[:-2, 1:-1]
        direction = np.arctan2(gx, -gy) % np.pi
        slot = np.round(direction / (np.pi / 4)).astype(np.int64) % 4
        edge_glyph = np.array([g.EDGE_H, g.EDGE_BACK, g.EDGE_V, g.EDGE_FWD])[slot]

        ramp = g.RAMP_FIRST + np.clip((mean * g.RAMP_COUNT).astype(np.int64), 0, g.RAMP_COUNT - 1)
        shade = np.clip((mean * (g.BODY_COUNT - 1)).astype(np.int64), 0, g.BODY_COUNT - 1)
        rim = np.clip(((mean * 0.45 + 0.52) * (g.BODY_COUNT - 1)).astype(np.int64),
                      0, g.BODY_COUNT - 1)

        # Extruded sides: small, dim glyphs, so they read as depth behind the face.
        glyph[side] = np.where(side_mean > 0.42, g.RAMP_FIRST + 1, g.RAMP_FIRST)[side]
        color[side] = np.clip((side_mean * 0.44 * (g.BODY_COUNT - 1)).astype(np.int64),
                              3, g.BODY_COUNT - 1)[side]

        glyph[face] = ramp[face]
        color[face] = shade[face]
        glyph[border] = edge_glyph[border]
        color[border] = rim[border]

        blink = (self.time % 4.3) > 4.16
        eyes = (eye_count >= 2) & face
        if not eyes.any():
            eyes = (eye_count >= 1) & face
        if eyes.any():
            glyph[eyes] = g.EDGE_H if blink else g.EYE
            color[eyes] = g.BODY_FIRST + 22 if blink else g.EYE_COLOR

    def _draw_intro_sparks(self, glyph: np.ndarray, color: np.ndarray, points: np.ndarray,
                           pose: Pose, scan: float) -> None:
        ids = self._spark_ids
        progress = (self.time / (INTRO_SECONDS * 0.6) - self._delay) / (1.0 - self._delay)
        k = ease_out(progress).astype(np.float32)[:, None]
        flying = self._scatter + (points[ids] - self._scatter) * k
        waiting = self.mesh.points[ids, 0] >= scan
        sx, sy, _ = self._project(flying[waiting], pose)
        bright = (ids[waiting] // 90) % 7 == 0
        self._plot(glyph, color, sx, sy, np.where(bright, g.SPARK, g.DOT),
                   np.where(bright, g.FOAM, g.SPRAY))

    def _light(self, n: np.ndarray, p: np.ndarray, depth: np.ndarray) -> np.ndarray:
        t = self.time
        key = np.array([-0.55 + 0.15 * np.sin(t * 0.4), 0.62, 0.56], dtype=np.float32)
        key /= np.linalg.norm(key)
        diffuse = np.clip(n @ key, 0.0, 1.0)
        half = key + np.array([0.0, 0.0, 1.0], dtype=np.float32)
        half /= np.linalg.norm(half)
        specular = np.clip(n @ half, 0.0, 1.0) ** 32
        rim = (1.0 - np.clip(np.abs(n[:, 2]), 0.0, 1.0)) ** 2

        x, y = p[:, 0], p[:, 1]
        caustic = np.sin(9 * x + 5 * y - 2.7 * t) * np.sin(11 * y - 4 * x + 1.9 * t)
        sweep_at = (t * 0.9) % 5.0 - 2.0
        sweep = np.exp(-(((x + 0.55 * y - sweep_at) / 0.08) ** 2))

        lum = (0.27 + 0.32 * diffuse + 0.18 * specular + 0.18 * rim
               + 0.17 * y + 0.08 * depth
               + 0.065 * caustic + 0.22 * sweep)
        return np.clip(lum, 0.04, 0.999).astype(np.float32)

    def _draw_particles(self, glyph: np.ndarray, color: np.ndarray) -> None:
        p = self.particles
        alive = p.life > 0
        if not alive.any():
            return
        pos, life, kind = p.pos[alive], p.life[alive], p.kind[alive]
        glyph_id = np.select([kind == KIND_DROP, kind == KIND_BUBBLE], [g.DROP, g.BUBBLE], g.SPARK)
        color_id = np.where(life > 0.55, g.FOAM, g.SPRAY)
        color_id = np.where(kind == KIND_BUBBLE, g.SPRAY, color_id)
        self._plot(glyph, color, pos[:, 0], pos[:, 1], glyph_id, color_id)
