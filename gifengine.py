"""
gifengine: the shared machinery behind the animated GitHub-profile GIFs.

- GitHub contribution calendar fetching and stats
- geometry: smooth-shaded primitives, materials and transforms (drawn by glrender)
- a delta-encoding GIF writer with per-shot palettes that keeps the result small enough
  for a README
- a CLI wrapper, so a scene only has to provide a Story class
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import GifImagePlugin, Image, ImageFont

# ════════════════════════════════════════════════════════════════════════════
# GitHub contribution calendar
# ════════════════════════════════════════════════════════════════════════════

GQL = """
query($login: String!) {
  user(login: $login) {
    login
    name
    contributionsCollection {
      contributionCalendar {
        totalContributions
        weeks { contributionDays { date contributionCount weekday } }
      }
    }
  }
}"""


@dataclass
class Day:
    date: dt.date
    count: int
    col: int  # week index in the calendar
    row: int  # weekday, 0 = Sunday


@dataclass
class Calendar:
    login: str
    name: str
    total: int
    days: list[Day]
    cols: int


@dataclass
class Stats:
    total: int
    busiest: Day | None
    max_count: int
    days_off: int
    active_days: int
    longest_streak: int
    longest_streak_end: Day | None
    current_streak: int
    first: dt.date
    last: dt.date


def resolve_token(explicit: str | None) -> str:
    for value in (explicit, os.environ.get("GITHUB_TOKEN"), os.environ.get("GH_TOKEN")):
        if value:
            return value
    try:
        out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=15)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    sys.exit("error: no GitHub token. Pass --token, set GITHUB_TOKEN, or run `gh auth login`.")


def fetch_calendar_json(login: str, token: str) -> dict:
    body = json.dumps({"query": GQL, "variables": {"login": login}}).encode()
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=body,
        headers={"Authorization": f"bearer {token}", "Content-Type": "application/json", "User-Agent": "profile-gif"},
    )
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.load(resp)
            break
        except OSError as err:  # a network hiccup at midnight: retry a couple of times
            last_err = err
            time.sleep(5 * (attempt + 1))
    else:
        sys.exit(f"error: could not reach the GitHub API: {last_err}")
    if payload.get("errors"):
        sys.exit(f"error: GitHub API: {payload['errors'][0].get('message')}")
    if not payload.get("data", {}).get("user"):
        sys.exit(f"error: GitHub user {login!r} not found")
    return payload


def parse_calendar(payload: dict) -> Calendar:
    user = payload["data"]["user"]
    cal = user["contributionsCollection"]["contributionCalendar"]
    days = [
        Day(dt.date.fromisoformat(d["date"]), d["contributionCount"], col, d["weekday"])
        for col, week in enumerate(cal["weeks"])
        for d in week["contributionDays"]
    ]
    return Calendar(user["login"], user.get("name") or user["login"], cal["totalContributions"], days, len(cal["weeks"]))


def compute_stats(cal: Calendar) -> Stats:
    days = sorted(cal.days, key=lambda d: d.date)
    active = [d for d in days if d.count > 0]
    busiest = max(active, key=lambda d: (d.count, d.date)) if active else None

    longest, longest_end, run = 0, None, 0
    for d in days:
        run = run + 1 if d.count else 0
        if run > longest:
            longest, longest_end = run, d
    # Today does not break the current streak (or count as a day off): it is not over yet.
    i = len(days) - 1
    if i >= 0 and days[i].count == 0:
        i -= 1
    current = 0
    while i >= 0 and days[i].count > 0:
        current += 1
        i -= 1
    return Stats(
        total=cal.total,
        busiest=busiest,
        max_count=busiest.count if busiest else 0,
        days_off=sum(1 for d in days[:-1] if d.count == 0),
        active_days=len(active),
        longest_streak=longest,
        longest_streak_end=longest_end,
        current_streak=current,
        first=days[0].date,
        last=days[-1].date,
    )


def level_of(count: int, mx: int) -> int:
    """GitHub-style intensity level 0..4."""
    if count <= 0 or mx <= 0:
        return 0
    q = count / mx
    return 1 if q <= 0.25 else 2 if q <= 0.5 else 3 if q <= 0.75 else 4


# ════════════════════════════════════════════════════════════════════════════
# Math and animation helpers
# ════════════════════════════════════════════════════════════════════════════

def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def rot_axis(axis, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix."""
    x, y, z = unit(axis)
    c, s, C = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def rot_x(a: float) -> np.ndarray:
    return rot_axis((1, 0, 0), a)


def rot_y(a: float) -> np.ndarray:
    return rot_axis((0, 1, 0), a)


def rot_z(a: float) -> np.ndarray:
    return rot_axis((0, 0, 1), a)


def orient(direction) -> np.ndarray:
    """Rotation that maps local +y onto `direction` (keeping local +z roughly up)."""
    y = unit(direction)
    x = np.cross(y, (0, 0, 1))
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x = unit(x)
    return np.column_stack([x, y, np.cross(x, y)])


def clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def seg(t: float, a: float, b: float) -> float:
    return clamp01((t - a) / (b - a)) if b > a else float(t >= b)


def smooth(x: float) -> float:
    x = clamp01(x)
    return x * x * x * (x * (6 * x - 15) + 10)


def ease_out(x: float) -> float:
    return 1 - (1 - clamp01(x)) ** 3


def ease_in(x: float) -> float:
    return clamp01(x) ** 3


def lerp(a, b, s):
    return np.asarray(a, float) * (1 - s) + np.asarray(b, float) * s


# ════════════════════════════════════════════════════════════════════════════
# 3D: camera and geometry (drawn by glrender)
# ════════════════════════════════════════════════════════════════════════════

# polygon flags: how a surface is shaded
EMISSIVE = 1   # glows, ignores light
METAL = 4      # sun glints and sky reflections
SAND = 8       # procedural sand with wind ripples
WOOD = 16      # weathered wood grain
WALL = 32      # painted with the wall texture through per-vertex uv, alpha-tested
FOLIAGE = 64   # light wraps around a little


class Camera:
    def __init__(self, eye, target, fov_deg: float, width: int, height: int):
        self.eye = np.asarray(eye, np.float64)
        self.f = unit(np.asarray(target, np.float64) - self.eye)
        self.r = unit(np.cross(self.f, (0, 0, 1)))
        self.u = np.cross(self.r, self.f)
        self.focal = (height / 2) / math.tan(math.radians(fov_deg) / 2)
        self.w, self.h = width, height

    def project(self, pts: np.ndarray):
        d = np.asarray(pts, np.float64) - self.eye
        x, y, z = d @ self.r, d @ self.u, d @ self.f
        zc = np.maximum(z, 1e-3)
        return self.w / 2 + self.focal * x / zc, self.h / 2 - self.focal * y / zc, z

    def point(self, p) -> tuple[float, float, float]:
        sx, sy, z = self.project(np.asarray(p, np.float64)[None])
        return float(sx[0]), float(sy[0]), float(z[0])


NEAR = 0.3
Poly = tuple  # (points (n,3), normal (3,) or per-vertex (n,3), sRGB color, level, flags[, uv (n,2)])
Part = tuple  # (anchor (3,), [Poly, ...])


def unit_rows(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def outward_normal(pts: np.ndarray, inside) -> np.ndarray:
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    if np.linalg.norm(n) < 1e-9 and len(pts) > 3:
        n = np.cross(pts[2] - pts[0], pts[3] - pts[0])
    n = unit(n)
    return -n if np.dot(n, pts.mean(0) - np.asarray(inside)) < 0 else n


def box(lo, hi, color, top=None, flags=0, skip=("bottom",)) -> list[Poly]:
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    faces = {
        "top": [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        "bottom": [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
        "front": [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
        "back": [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
        "left": [[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]],
        "right": [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
    }
    center = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    out = []
    for name, pts in faces.items():
        if name in skip:
            continue
        pts = np.array(pts, np.float64)
        col = top if (name == "top" and top is not None) else color
        out.append((pts, outward_normal(pts, center), col, 0, flags))
    return out


def tube(a, b, r0, r1, color, n=10, flags=0, caps=(True, True), squash=1.0, ribs=False, rib_depth=0.08,
         phase=0.0) -> list[Poly]:
    """Smooth-shaded truncated cone from a to b (per-vertex normals). With `ribs`, the radius
    alternates around the ring, like a saguaro. `squash` flattens the cross-section."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return []
    R = orient(axis)  # local +y runs along the axis
    k = n * 2 if ribs else n
    ang = phase + 2 * math.pi * np.arange(k) / k
    m = 1 - rib_depth * (np.arange(k) % 2) if ribs else np.ones(k)
    ring = np.stack([np.cos(ang) * m, np.zeros(k), np.sin(ang) * squash * m], 1)
    radial = unit_rows(np.stack([np.cos(ang), np.zeros(k), np.sin(ang) / squash], 1))
    nl = unit_rows(radial + np.array([0, (r0 - r1) / length, 0]))
    ring0, ring1 = a + (ring * r0) @ R.T, b + (ring * r1) @ R.T
    normals = nl @ R.T
    out = []
    for i in range(k):
        j = (i + 1) % k
        out.append((np.array([ring0[i], ring0[j], ring1[j], ring1[i]]),
                    np.array([normals[i], normals[j], normals[j], normals[i]]), color, 0, flags))
    if caps[1] and r1 > 1e-6:
        out.append((ring1, unit(axis), color, 0, flags))
    if caps[0] and r0 > 1e-6:
        out.append((ring0[::-1], -unit(axis), color, 0, flags))
    return out


def ellipsoid(center, radii, color, n=12, m=8, flags=0, R=None, lat=(-math.pi / 2, math.pi / 2)) -> list[Poly]:
    """Smooth-shaded ellipsoid (or a band of one, between two latitudes)."""
    c = np.asarray(center, float)
    R = np.eye(3) if R is None else R
    r = np.asarray(radii, float)
    la = np.linspace(lat[0], lat[1], m + 1)
    lo = 2 * math.pi * np.arange(n) / n
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    unit_pts = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1)
    pts = (unit_pts * r) @ R.T + c
    nrm = unit_rows(unit_pts / r) @ R.T
    out = []
    for j in range(m):
        for i in range(n):
            i2 = (i + 1) % n
            idx = [(j, i), (j, i2), (j + 1, i2), (j + 1, i)]
            out.append((np.array([pts[q] for q in idx]), np.array([nrm[q] for q in idx]), color, 0, flags))
    if lat[0] > -math.pi / 2 + 1e-3:
        out.append((pts[0][::-1], -(R @ np.array([0, 0, 1.0])), color, 0, flags))
    return out


def rock(center, size, color, rng, flags=0) -> list[Poly]:
    """A faceted boulder sitting on the ground."""
    n, m = 7, 4
    c = np.asarray(center, float)
    stretch = np.array([size, size * rng.uniform(0.7, 1.1), size * rng.uniform(0.5, 0.8)])
    la = np.linspace(-0.15, math.pi / 2, m + 1)
    lo = rng.uniform(0, 1) + 2 * math.pi * np.arange(n) / n
    pts = np.zeros((m + 1, n, 3))
    for j in range(m + 1):
        for i in range(n):
            jit = rng.uniform(0.78, 1.18) if j < m else 1.0
            pts[j, i] = c + stretch * jit * np.array([math.cos(la[j]) * math.cos(lo[i]), math.cos(la[j]) * math.sin(lo[i]), math.sin(la[j])])
    pts[m] = pts[m].mean(0)
    pts[:, :, 2] = np.maximum(pts[:, :, 2], 0.0)
    out = []
    inside = c + [0, 0, stretch[2] * 0.3]
    for j in range(m):
        for i in range(n):
            i2 = (i + 1) % n
            quad = np.array([pts[j, i], pts[j, i2], pts[j + 1, i2], pts[j + 1, i]])
            for tri in (quad[[0, 1, 2]], quad[[0, 2, 3]]):
                if np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0])) > 1e-8:
                    out.append((tri, outward_normal(tri, inside), color, 0, flags))
    return out


def frustum(r0, z0, r1, z1, n, color, cap_top=None, cap_bottom=None, phase=0.0, flags=0) -> list[Poly]:
    """Faceted truncated cone (or cylinder) around the z axis, optionally capped."""
    angles = [phase + 2 * math.pi * i / n for i in range(n)]
    ring0 = [(r0 * math.cos(a), r0 * math.sin(a), z0) for a in angles]
    ring1 = [(r1 * math.cos(a), r1 * math.sin(a), z1) for a in angles]
    inside = (0, 0, (z0 + z1) / 2)
    out = []
    for i in range(n):
        j = (i + 1) % n
        pts = np.array([ring0[i], ring0[j], ring1[j], ring1[i]] if r1 > 1e-6 else [ring0[i], ring0[j], ring1[i]])
        out.append((pts, outward_normal(pts, inside), color, 0, flags))
    if cap_top is not None and r1 > 1e-6:
        out.append((np.array(ring1), np.array([0, 0, 1.0 if z1 > z0 else -1.0]), cap_top, 0, flags))
    if cap_bottom is not None and r0 > 1e-6:
        out.append((np.array(ring0), np.array([0, 0, -1.0 if z1 > z0 else 1.0]), cap_bottom, 0, flags))
    return out


def pyramid(half, z0, z1, color, flags=0) -> list[Poly]:
    base = [(-half, -half, z0), (half, -half, z0), (half, half, z0), (-half, half, z0)]
    inside = (0, 0, z0 + (z1 - z0) / 4)
    out = []
    for i in range(4):
        pts = np.array([base[i], base[(i + 1) % 4], (0, 0, z1)])
        out.append((pts, outward_normal(pts, inside), color, 0, flags))
    return out


def transform(parts: list[Part], R=None, t=(0, 0, 0), scale=(1, 1, 1), pivot=(0, 0, 0)) -> list[Part]:
    """p' = R @ ((p - pivot) * scale) + pivot + t, applied to points, normals and anchors."""
    R = np.eye(3) if R is None else np.asarray(R, float)
    s, pv, tr = np.asarray(scale, float), np.asarray(pivot, float), np.asarray(t, float)

    def P(p):
        return ((np.asarray(p, float) - pv) * s) @ R.T + pv + tr

    def N(n):
        n = (np.asarray(n, float) / s) @ R.T
        return unit(n) if n.ndim == 1 else unit_rows(n)

    return [(P(anchor), [(P(p[0]), N(p[1]), *p[2:]) for p in polys]) for anchor, polys in parts]


# ════════════════════════════════════════════════════════════════════════════
# Fonts
# ════════════════════════════════════════════════════════════════════════════

_font_index: dict[str, str] | None = None


def find_font(candidates: list[str], size: int) -> ImageFont.ImageFont:
    """First font file found by name in ./fonts or the usual system folders."""
    global _font_index
    if _font_index is None:
        _font_index = {}
        dirs = [Path(__file__).resolve().parent / "fonts", Path.home() / ".local/share/fonts", Path.home() / ".fonts",
                Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path("/Library/Fonts"),
                Path("/System/Library/Fonts"), Path("C:/Windows/Fonts")]
        for d in dirs:
            if d.is_dir():
                for root, _, files in os.walk(d):
                    for f in files:
                        _font_index.setdefault(f, os.path.join(root, f))
    for name in candidates:
        if name in _font_index:
            return ImageFont.truetype(_font_index[name], size)
    return ImageFont.load_default(size)


# ════════════════════════════════════════════════════════════════════════════
# GIF output
# ════════════════════════════════════════════════════════════════════════════

CLEAR_INDEX = 255  # palette slot reserved for "unchanged since the previous frame"
_W = np.array([1.0, 1.25, 0.8], np.float32)  # rough perceptual weights for palette building


def build_palette(frames: list[Image.Image], key_colors=()) -> list[int]:
    """255 colors for these frames (median cut refined by k-means) incl. exact key colors.
    Slot 255 mirrors 254: it is the transparent slot of the delta frames."""
    keys = sorted(set(map(tuple, key_colors)))
    k = CLEAR_INDEX - len(keys)
    rng = np.random.default_rng(0)
    px = np.concatenate([np.asarray(f.convert("RGB"), np.uint8).reshape(-1, 3) for f in frames])
    if len(px) > 180_000:
        px = px[rng.choice(len(px), 180_000, replace=False)]
    seed = Image.fromarray(px.reshape(1, -1, 3)).quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    C = np.array(seed.getpalette()[: 3 * k], np.float32).reshape(-1, 3) * _W
    X = px.astype(np.float32) * _W
    x2 = (X * X).sum(1)
    for _ in range(10):
        idx = np.empty(len(X), np.int64)
        best = np.empty(len(X), np.float32)
        c2 = (C * C).sum(1)
        for s in range(0, len(X), 30_000):
            d = c2[None, :] - 2 * X[s:s + 30_000] @ C.T
            idx[s:s + 30_000] = d.argmin(1)
            best[s:s + 30_000] = d.min(1) + x2[s:s + 30_000]
        counts = np.bincount(idx, minlength=len(C))
        sums = np.stack([np.bincount(idx, weights=X[:, ch], minlength=len(C)) for ch in range(3)], 1)
        live = counts > 0
        C[live] = (sums[live] / counts[live, None]).astype(np.float32)
        dead = np.nonzero(~live)[0]
        if len(dead):  # unused entries move to the worst-served pixels
            C[dead] = X[np.argsort(best)[-len(dead):]]
    C = np.clip(np.round(C / _W), 0, 255).astype(int)
    pal = C.ravel().tolist()[: 3 * k]
    pal += [0, 0, 0] * (k - len(pal) // 3)
    pal += [c for rgb in keys for c in rgb]
    pal += pal[-3:]
    return pal


SETTLED_ERROR = 16  # largest lossy error left on a pixel that has stopped changing


class GifEncoder:
    """Quantizes once (one palette per group of frames, e.g. per camera shot), then writes
    delta-encoded GIFs: each frame stores only what changed, cropped to its bounding box.
    `lossy` > 0 ignores changes smaller than that (weighted RGB distance), which keeps
    subtle shimmer out of the file. Pixels that have come to rest are always corrected, so no
    ghosts of earlier frames stay behind."""

    def __init__(self, frames: list[Image.Image], key_colors=(), groups: list[list[int]] | None = None):
        n = len(frames)
        self.size = frames[0].size
        groups = [g for g in (groups or [list(range(n))]) if g]
        self.palettes = [build_palette([frames[i] for i in g[:: max(1, len(g) // 14)]], key_colors) for g in groups]
        self.main = max(range(len(groups)), key=lambda g: len(groups[g]))
        self.which = np.zeros(n, np.int32)
        for gi, g in enumerate(groups):
            self.which[g] = gi
        pal_imgs = []
        for pal in self.palettes:
            im = Image.new("P", (1, 1))
            im.putpalette(pal)
            pal_imgs.append(im)
        self.indices = []
        for i, f in enumerate(frames):
            idx = np.array(f.convert("RGB").quantize(palette=pal_imgs[self.which[i]], dither=Image.Dither.NONE), np.uint8)
            idx[idx == CLEAR_INDEX] = CLEAR_INDEX - 1
            self.indices.append(idx)
        self.rgb = [np.array(p, np.int16).reshape(256, 3) for p in self.palettes]

    def write(self, path: Path, fps: int, lossy: int = 0):
        w, h = self.size
        weights = np.array([2, 4, 3], np.int16)
        out = []
        shown = prev = still = None
        for i, idx in enumerate(self.indices):
            gi = int(self.which[i])
            rgb = self.rgb[gi][idx]
            if shown is None:
                changed = np.ones(idx.shape, bool)
                still = np.zeros(idx.shape, np.int32)
                shown = rgb
            else:
                diff = (np.abs(rgb - shown) * weights).sum(-1)
                still = np.where((rgb == prev).all(-1), still + 1, 0)
                changed = (diff > lossy) | ((still >= fps // 3) & (diff > min(lossy, SETTLED_ERROR)))
                if not changed.any():
                    changed[0, 0] = True  # keep one pixel so the frame timing survives
                shown = np.where(changed[..., None], rgb, shown)
            prev = rgb
            ys, xs = np.nonzero(changed)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            region = np.ascontiguousarray(np.where(changed, idx, CLEAR_INDEX)[y0:y1, x0:x1].astype(np.uint8))
            crop = Image.frombytes("P", (x1 - x0, y1 - y0), region.tobytes())
            crop.putpalette(self.palettes[gi])
            out.append((crop, (x0, y0), gi != self.main))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.gif")
        write_gif(tmp, out, (w, h), self.palettes[self.main], round(1000 / fps))
        os.replace(tmp, path)  # never leave a half-written GIF where GitHub can see it


def write_gif(path: Path, frames: list[tuple[Image.Image, tuple[int, int], bool]], size, palette: list[int], duration_ms: int):
    """Minimal GIF89a writer: global palette, optional local palettes, endless loop, frames at
    their own offsets. Pillow's encoder does the LZW compression of each frame."""
    w, h = size
    with open(path, "wb") as fp:
        fp.write(b"GIF89a" + struct.pack("<HHBBB", w, h, 0xF7, 0, 0))  # 256-color global table
        fp.write(bytes(palette[:768]))
        fp.write(b"!\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")  # loop forever
        for i, (im, offset, local) in enumerate(frames):
            params = {"duration": duration_ms, "disposal": 1}
            if i:
                params["transparency"] = CLEAR_INDEX
            if local:
                params["include_color_table"] = True
            for chunk in GifImagePlugin.getdata(im, offset=offset, **params):
                fp.write(chunk)
        fp.write(b";")


# ════════════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════════════

LOSSY_LADDER = (0, 18, 36, 48, 60, 72)


def main(story_cls, description: str, default_out: str, argv=None):
    """Shared command line: fetch the calendar, build the story, render, encode within a size budget.

    `story_cls(cal, stats, rng, today, width, supersample)` must provide LENGTH (seconds),
    KEY_COLORS and render(t) -> PIL image; optionally palette_groups(times) -> [[frame index]].
    """
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--user", default=os.environ.get("PROFILE_GIF_USER"), help="GitHub login (default: the gh user)")
    ap.add_argument("--out", default=default_out, help="output GIF path")
    ap.add_argument("--token", help="GitHub token (default: $GITHUB_TOKEN, $GH_TOKEN or `gh auth token`)")
    ap.add_argument("--width", type=int, default=800, help="output width in px (height is half)")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--max-mb", type=float, default=4.8, help="GitHub's image proxy refuses files over 5 MB")
    ap.add_argument("--supersample", type=int, default=2, help="render at N× and downscale for anti-aliasing")
    ap.add_argument("--seed", type=int, help="joke/layout seed (default: today's date, so it changes nightly)")
    ap.add_argument("--date", help="pretend today is YYYY-MM-DD")
    ap.add_argument("--data", help="read the calendar from a JSON file instead of the API")
    ap.add_argument("--save-data", help="also write the fetched calendar JSON here")
    ap.add_argument("--frames", help="write PNG frames to this directory instead of a GIF (debugging)")
    ap.add_argument("--only", help="with --frames: render only these times, e.g. 0,4.5,7.8")
    args = ap.parse_args(argv)

    today = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    if args.data:
        payload = json.loads(Path(args.data).read_text())
    else:
        token = resolve_token(args.token)
        login = args.user
        if not login:
            out = subprocess.run(["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True)
            login = out.stdout.strip() or sys.exit("error: pass --user")
        payload = fetch_calendar_json(login, token)
        if args.save_data:
            Path(args.save_data).write_text(json.dumps(payload))
    cal = parse_calendar(payload)
    stats = compute_stats(cal)
    seed = args.seed if args.seed is not None else int(today.strftime("%Y%m%d"))
    story = story_cls(cal, stats, random.Random(seed), today, args.width, args.supersample)

    started = time.time()
    if args.frames:
        Path(args.frames).mkdir(parents=True, exist_ok=True)
        times = [float(x) for x in args.only.split(",")] if args.only else [i / args.fps for i in range(round(story.LENGTH * args.fps))]
        for i, t in enumerate(times):
            story.render(t).save(Path(args.frames) / f"frame_{i:03d}_{t:05.2f}.png")
        print(f"rendered {len(times)} frames in {time.time() - started:.1f}s")
        return

    out = Path(args.out)
    for fps in [f for f in sorted({args.fps, 15, 12}, reverse=True) if f <= args.fps]:
        times = [i / fps for i in range(round(story.LENGTH * fps))]
        frames = [story.render(t) for t in times]
        rendered = time.time()
        groups = story.palette_groups(times) if hasattr(story, "palette_groups") else None
        encoder = GifEncoder(frames, story.KEY_COLORS, groups)
        for lossy in LOSSY_LADDER:
            encoder.write(out, fps, lossy)
            size = out.stat().st_size / 1e6
            print(f"wrote {out} ({len(frames)} frames @ {fps} fps, lossy {lossy}, {size:.2f} MB); "
                  f"render {rendered - started:.0f}s, total {time.time() - started:.0f}s")
            if size <= args.max_mb:
                return
        print(f"  still over the {args.max_mb} MB budget, trying a lower frame rate")
