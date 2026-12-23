#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pillow>=10.1", "moderngl>=5.10"]
# ///
"""
HIGH NOON: a western shootout starring your GitHub contribution calendar.

A barn wall at sunset is your contribution graph: one plank per weekday, one column
per week. A cowboy shoots every day you committed. Each hit punches a hole sized by
that day's commits and the low sun blazes through it: shafts of light in the dusty air,
streaks of light on the sand. A few revolver shots in, he gives up and calls in a
gatling gun. Your busiest day gets bullet time. The loop ends on a WANTED poster.

Rendered with OpenGL (glrender.py): an HDRI sky that also lights the scene, soft sun
shadows, ambient occlusion, volumetric light, bloom and filmic tonemapping. Without a
GPU it runs on Mesa's software rasterizer, as on GitHub's runners.

    uv run high_noon.py --user forsrobin --out dist/high-noon.gif

The GitHub token comes from --token, $GITHUB_TOKEN / $GH_TOKEN, or `gh auth token`.
"""

from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import gifengine as ge
import glrender as glr
from gifengine import (
    Camera, box, clamp01, ease_in, ease_out, ellipsoid, lerp, orient, pyramid, rot_axis, rot_x, rot_z, seg, smooth,
    transform, tube, unit,
)
from glrender import Particle, billboard_axes, flatten

# ════════════════════════════════════════════════════════════════════════════
# World layout
# ════════════════════════════════════════════════════════════════════════════

P = 0.72                      # spacing of the calendar cells on the wall
ROWS = 7
Z0 = 0.95                     # bottom of the calendar grid (the trim board is below)
GRID_TOP = Z0 + ROWS * P
WALL_TOP = GRID_TOP + 0.66    # a painted sign plank runs along the top
WALL_THICK = 0.06
X_LEFT = -1.4                 # room for the weekday labels
TEX_PX = 80                   # wall texture resolution, pixels per world unit
SLOW = 0.07                   # bullet-time speed
SUN_AZ = 32.0                 # degrees; the sun sits low behind the wall (its height comes from the HDRI)
ASSETS = Path(__file__).resolve().parent / "assets"

SAND = (206, 158, 114)
PLANKS = [(150, 104, 78), (160, 112, 82), (142, 98, 74), (166, 118, 86), (148, 102, 78)]
WOOD_3D, GAP, GRAIN, NAIL, PAINT, CHAR = (150, 106, 78), (44, 28, 24), (100, 66, 50), (70, 60, 62), (238, 226, 202), (26, 14, 10)
CACTUS, ROCK = (96, 126, 76), (168, 122, 96)
SHRUBS = [(128, 126, 86), (148, 136, 92), (112, 116, 80), (160, 146, 104)]
SKIN, HAT, HAT_BAND, SHIRT, VEST = (224, 162, 124), (140, 98, 62), (56, 36, 28), (180, 58, 46), (64, 46, 40)
JEANS, BOOTS, BANDANA, BELT = (66, 90, 134), (92, 58, 40), (204, 46, 44), (52, 36, 28)
GUNMETAL, GRIP, BRASS, WHEEL = (90, 92, 100), (128, 78, 46), (220, 176, 92), (140, 96, 60)
WEED = (176, 136, 90)
DUST = (0.55, 0.42, 0.32)     # linear albedo of the dust clouds
GOLD, INK, CREAM, PAPER = (255, 206, 84), (58, 34, 24), (250, 236, 206), (234, 214, 168)

HAZE_AREA = 13.0  # open hole area (square units) up to which the light shafts keep full strength
GRADE = glr.Grade(exposure=0.46, sky_view=(0.42, 0.36, 0.34), glow=0.2, sun=1.35, ambient=0.95, bloom=0.025, bloom_threshold=3.0, saturation=1.08,
                  contrast=1.06, vignette=0.22, lift=(0.02, 0.01, 0.0), gain=(1.03, 0.99, 0.92),
                  sky_tint=(0.95, 0.8, 0.64), fog_start=60.0, fog_density=0.003, fog_max=0.75,
                  haze_density=0.0035, haze_g=0.75, haze_height=5.0, penumbra=0.02)

RYE = ["Rye-Regular.ttf", "Arvo-Bold.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf"]
ARVO = ["Arvo-Bold.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf", "DejaVuSans-Bold.ttf"]

LOOK_LINES = ["...that's a lotta commits.", "reckon I need a bigger gun.", "this could take all year.", "well, I'll be darned."]
END_LINES = ["same time tomorrow, partner.", "yeehaw. ship it.", "this town ain't big enough for two branches.", "git push --force. yeehaw."]
CRIMES = ["pushing to main on a friday", "force-pushing without a warrant", "commit messages like 'fix stuff'",
          "merging their own pull requests", "{off} days of suspicious loitering", "leaving TODOs in production"]


def star(draw: ImageDraw.ImageDraw, center, r: float, fill):
    cx, cy = center
    pts = [(cx + (r if k % 2 == 0 else r * 0.42) * math.sin(k * math.pi / 5),
            cy - (r if k % 2 == 0 else r * 0.42) * math.cos(k * math.pi / 5)) for k in range(10)]
    draw.polygon(pts, fill=fill)


def cell_xz(col: int, row: int) -> tuple[float, float]:
    """Calendar cell centre on the wall. Sunday is the top plank, like GitHub's graph."""
    return (col + 0.5) * P, Z0 + (ROWS - 1 - row + 0.5) * P


@dataclass
class Hole:
    day: ge.Day
    x: float
    z: float
    level: int
    r: float
    shape: list
    phase: float
    hit: float = 0.0   # real time of impact
    hit_w: float = 0.0  # world time of impact (bullet-time slows the world down)
    kind: str = "gatling"

    def outline(self, scale=1.0):
        k = len(self.shape)
        return [(self.x + self.r * scale * m * math.cos(self.phase + 2 * math.pi * i / k),
                 self.z + self.r * scale * m * math.sin(self.phase + 2 * math.pi * i / k)) for i, m in enumerate(self.shape)]



# ════════════════════════════════════════════════════════════════════════════
# Models (local coordinates, z up)
# ════════════════════════════════════════════════════════════════════════════

def arm_parts(shoulder, hand, bend_hint, color) -> list:
    """Two-bone arm: shoulder to elbow to hand, bending towards `bend_hint`."""
    shoulder, hand = np.asarray(shoulder, float), np.asarray(hand, float)
    seg_len = 0.3
    d = hand - shoulder
    dist = float(np.linalg.norm(d))
    if dist > 2 * seg_len - 0.005:
        hand = shoulder + d / dist * (2 * seg_len - 0.005)
        dist = 2 * seg_len - 0.005
    axis = unit(d)
    hint = np.asarray(bend_hint, float)
    perp = unit(hint - axis * float(hint @ axis))
    elbow = shoulder + axis * dist / 2 + perp * math.sqrt(max(seg_len ** 2 - (dist / 2) ** 2, 0.0))
    polys = tube(shoulder, elbow, 0.065, 0.056, color, n=9, caps=(False, False))
    polys += ellipsoid(elbow, (0.057, 0.057, 0.057), color, n=8, m=5)
    polys += tube(elbow, hand, 0.055, 0.045, color, n=9, caps=(False, False))
    polys += ellipsoid(hand, (0.05, 0.055, 0.055), SKIN, n=8, m=5)
    return [(elbow, polys)], hand


def revolver_parts(grip_at, direction, spin=0.0) -> list:
    """A six-shooter held at `grip_at`, barrel along `direction` (local +y of the gun)."""
    m = ge.METAL
    polys = tube((0, 0.04, 0.035), (0, 0.27, 0.035), 0.017, 0.016, GUNMETAL, n=8, flags=m)
    polys += tube((0, 0.03, 0.03), (0, 0.09, 0.03), 0.036, 0.036, GUNMETAL, n=10, flags=m)
    polys += box((-0.018, -0.03, 0.0), (0.018, 0.04, 0.06), GUNMETAL, flags=m, skip=())
    polys += tube((0, -0.01, 0.0), (0, -0.05, -0.13), 0.026, 0.03, GRIP, n=8, flags=ge.WOOD, squash=0.6)
    R = orient(direction) @ rot_x(spin)
    return transform([((0, 0.1, 0.02), polys)], R=R, t=grip_at)


def hat_brim(z: float) -> list:
    """An oval brim with the sides curled up: a top and a bottom surface."""
    n, rings = 24, 3
    out = []
    for dz, sign in ((0.0, 1.0), (-0.014, -1.0)):
        pts = np.zeros((rings + 1, n, 3))
        for j in range(rings + 1):
            r = 0.14 + (0.37 - 0.14) * j / rings
            for i in range(n):
                a = 2 * math.pi * i / n
                curl = 0.085 * abs(math.cos(a)) ** 3 * (j / rings) ** 2 - 0.02 * abs(math.sin(a)) * (j / rings)
                pts[j, i] = (r * math.cos(a), r * 1.12 * math.sin(a), z + dz + curl)
        for j in range(rings):
            for i in range(n):
                i2 = (i + 1) % n
                quad = np.array([pts[j, i], pts[j, i2], pts[j + 1, i2], pts[j + 1, i]])
                nrm = unit(np.cross(quad[1] - quad[0], quad[3] - quad[0]))
                if nrm[2] * sign < 0:
                    nrm = -nrm
                out.append((quad, nrm, HAT, 0, 0))
    return out


def cowboy_parts(pose: dict) -> list:
    """Cowboy in local coordinates: feet at the origin, facing +y (towards the wall)."""
    parts = []
    for sx in (-1, 1):
        foot = np.array([sx * 0.13, 0.0, 0.0])
        knee = np.array([sx * 0.12, 0.02, 0.5])
        hip = np.array([sx * 0.1, 0.0, 0.92])
        leg = tube(foot + (0, 0, 0.16), knee, 0.072, 0.074, JEANS, n=10, caps=(False, False))
        leg += ellipsoid(knee, (0.074, 0.074, 0.06), JEANS, n=10, m=5)
        leg += tube(knee, hip, 0.076, 0.092, JEANS, n=10, caps=(False, False))
        boot = tube(foot, foot + (0, 0, 0.24), 0.085, 0.078, BOOTS, n=10)
        boot += ellipsoid(foot + (0, 0.1, 0.05), (0.07, 0.11, 0.055), BOOTS, n=10, m=5, lat=(0, math.pi / 2))
        boot += box(foot + (-0.06, -0.09, 0), foot + (0.06, 0.2, 0.025), (60, 40, 30), skip=())  # sole
        parts.append((knee, leg + boot))
    torso = tube((0, 0, 0.84), (0, 0, 0.95), 0.18, 0.185, JEANS, n=14, squash=0.72, caps=(True, False))
    torso += tube((0, 0, 0.93), (0, 0, 1.0), 0.194, 0.194, BELT, n=14, squash=0.72, caps=(False, False))
    torso += box((-0.045, 0.125, 0.935), (0.045, 0.15, 0.995), BRASS, flags=ge.METAL, skip=())  # buckle
    torso += tube((0, 0, 0.99), (0, 0, 1.47), 0.19, 0.232, SHIRT, n=14, squash=0.66)
    torso += tube((0, 0, 1.0), (0, 0, 1.41), 0.198, 0.238, VEST, n=14, squash=0.68, caps=(False, False))
    for sx in (-1, 1):
        torso += ellipsoid((sx * 0.235, 0, 1.4), (0.085, 0.08, 0.08), SHIRT, n=10, m=6)
    parts.append(((0, 0, 1.2), torso))
    parts.append(((0.24, 0, 0.88), box((0.2, -0.05, 0.74), (0.27, 0.07, 0.97), BELT, skip=())))  # holster

    head = tube((0, 0, 1.45), (0, 0, 1.58), 0.058, 0.055, SKIN, n=10, caps=(False, False))
    head += tube((0, 0, 1.46), (0, 0, 1.54), 0.092, 0.078, BANDANA, n=12, caps=(False, False))
    head.append((np.array([[-0.07, 0.06, 1.52], [0.07, 0.06, 1.52], [0.0, 0.1, 1.41]]), unit((0, 1, -0.3)), BANDANA, 0, 0))
    head += ellipsoid((0, 0.01, 1.68), (0.112, 0.122, 0.135), SKIN, n=14, m=9)
    head += ellipsoid((0, 0.125, 1.665), (0.024, 0.03, 0.034), SKIN, n=8, m=5)  # nose
    hat = tube((0, 0, 1.775), (0, 0, 1.99), 0.152, 0.128, HAT, n=16, squash=1.1)
    hat += tube((0, 0, 1.775), (0, 0, 1.83), 0.156, 0.152, HAT_BAND, n=16, squash=1.1, caps=(False, False))
    hat += ellipsoid((0, 0, 1.985), (0.128, 0.14, 0.03), HAT, n=14, m=4, lat=(0, math.pi / 2))
    hat += hat_brim(1.78)
    hat_parts = transform([((0, 0, 1.85), hat)], R=rot_x(pose.get("hat_tilt", 0.0)), pivot=(0, 0, 1.78))
    parts += transform([((0, 0, 1.68), head)] + hat_parts, R=rot_z(pose.get("head_yaw", 0.0)), pivot=(0, 0, 1.56))

    shoulder_l, shoulder_r = np.array([-0.25, 0, 1.41]), np.array([0.25, 0, 1.41])
    arm, _ = arm_parts(shoulder_l, pose.get("hand_l", (-0.3, 0.06, 0.88)), (-0.4, -0.3, -1), SHIRT)
    parts += arm
    aim = pose.get("aim")
    if aim is not None:  # right arm straight out, revolver in hand
        direction = unit(np.asarray(aim, float) - shoulder_r)
        direction = unit(direction + np.array([0, 0, pose.get("recoil", 0.0)]))
        arm, hand_r = arm_parts(shoulder_r, shoulder_r + direction * 0.59, (0.5, 0, -1), SHIRT)
        parts += arm
        parts += revolver_parts(hand_r + direction * 0.01, direction, pose.get("spin", 0.0))
    else:
        arm, _ = arm_parts(shoulder_r, pose.get("hand_r", (0.3, 0.06, 0.88)), (0.4, -0.3, -1), SHIRT)
        parts += arm
        if pose.get("holstered", True):
            parts += revolver_parts((0.235, 0.0, 0.93), (0, 0.15, -1))
    return parts


def wheel_parts(radius: float) -> list[tuple]:
    """A spoked wooden wheel in the y-z plane (axle along x)."""
    polys = []
    k = 18
    rim = [np.array([0, radius * math.cos(2 * math.pi * i / k), radius * math.sin(2 * math.pi * i / k)]) for i in range(k)]
    for i in range(k):
        polys += tube(rim[i], rim[(i + 1) % k], 0.034, 0.034, WHEEL, n=6, flags=ge.WOOD, caps=(False, False))
    for i in range(0, k, 2):
        polys += tube((0, 0, 0), rim[i] * 0.97, 0.017, 0.015, WHEEL, n=5, flags=ge.WOOD, caps=(False, False))
    polys += tube((-0.06, 0, 0), (0.06, 0, 0), 0.07, 0.07, GUNMETAL, n=10, flags=ge.METAL)
    return polys


def gatling_parts(aim_dir_local, spin: float, heat: float, crank: float):
    """Gatling gun on a two-wheeled carriage, local coordinates facing +y.
    Returns the parts plus local muzzle, crank-handle and grip positions."""
    m = ge.METAL
    parts = []
    for sx in (-1, 1):
        parts.append(((sx * 0.5, 0, 0.42), [(p[0] + (sx * 0.5, 0, 0.42), *p[1:]) for p in wheel_parts(0.42)]))
    carriage = tube((-0.5, 0, 0.42), (0.5, 0, 0.42), 0.035, 0.035, GUNMETAL, n=8, flags=m)
    carriage += tube((0, -0.05, 0.42), (0, -1.15, 0.06), 0.06, 0.05, WHEEL, n=8, flags=ge.WOOD)
    carriage += tube((0, 0, 0.42), (0, 0, 0.92), 0.055, 0.05, GUNMETAL, n=8, flags=m)
    parts.append(((0, 0, 0.6), carriage))

    hot = clamp01(heat)
    barrel_col = tuple(int(c) for c in lerp(GUNMETAL, (255, 120, 50), hot))
    barrel_flags = ge.EMISSIVE if heat > 0.55 else m
    gun = tube((0, -0.5, 0), (0, 0.06, 0), 0.15, 0.15, BRASS, n=16, flags=m)
    gun += box((-0.07, -0.33, 0.12), (0.07, -0.06, 0.36), (176, 136, 70), flags=m, skip=())  # magazine
    for k in range(6):
        a = spin + k * math.pi / 3
        ox, oz = 0.085 * math.cos(a), 0.085 * math.sin(a)
        gun += tube((ox, 0.05, oz), (ox, 1.1, oz), 0.024, 0.022, barrel_col, n=7, flags=barrel_flags)
    for y in (0.36, 1.0):
        gun += tube((0, y - 0.03, 0), (0, y + 0.03, 0), 0.135, 0.135, BRASS, n=16, flags=m)
    crank_hub = np.array([0.18, -0.3, 0.0])
    handle = crank_hub + 0.16 * np.array([0, math.cos(crank), math.sin(crank)])
    gun += tube(crank_hub, handle, 0.02, 0.02, GUNMETAL, n=6, flags=m)
    gun += tube(handle, handle + (0.14, 0, 0), 0.026, 0.026, GRIP, n=8, flags=ge.WOOD)

    R = orient(aim_dir_local)
    pivot = np.array([0, 0.05, 0.98])
    parts += transform([((0, 0, 0), gun)], R=R, t=pivot)
    muzzle = R @ np.array([0, 1.15, 0]) + pivot
    return parts, muzzle, R @ (handle + (0.14, 0, 0)) + pivot, R @ np.array([-0.12, -0.45, 0.1]) + pivot


def saguaro(h, arms, r=0.2) -> list:
    f = ge.FOLIAGE
    polys = tube((0, 0, -0.05), (0, 0, h - r * 0.5), r, r * 0.96, CACTUS, n=11, flags=f, caps=(False, False), ribs=True)
    polys += ellipsoid((0, 0, h - r * 0.5), (r * 0.96, r * 0.96, r * 0.95), CACTUS, n=14, m=5, flags=f, lat=(0, math.pi / 2))
    for side, z, out, up in arms:
        ra = r * 0.62
        x1 = side * (r + out)
        polys += tube((0, 0, z), (x1, 0, z), ra, ra, CACTUS, n=8, flags=f, caps=(False, False), ribs=True)
        polys += ellipsoid((x1, 0, z), (ra, ra, ra), CACTUS, n=10, m=6, flags=f)
        polys += tube((x1, 0, z), (x1, 0, z + up), ra, ra * 0.96, CACTUS, n=8, flags=f, caps=(False, False), ribs=True)
        polys += ellipsoid((x1, 0, z + up), (ra * 0.96, ra * 0.96, ra * 0.95), CACTUS, n=10, m=4, flags=f, lat=(0, math.pi / 2))
    return [((0, 0, h / 2), polys)]


def shrub(rng: random.Random, size: float) -> list:
    polys = []
    for _ in range(rng.randint(4, 7)):
        cx, cy = rng.uniform(-0.5, 0.5) * size, rng.uniform(-0.5, 0.5) * size
        r = rng.uniform(0.28, 0.45) * size
        polys += ellipsoid((cx, cy, r * 0.55), (r, r, r * 0.72), rng.choice(SHRUBS), n=8, m=5, flags=ge.FOLIAGE, lat=(-0.7, math.pi / 2))
    return polys


def tumbleweed_polys(radius: float) -> list:
    """A wiry ball of dry twigs."""
    rng = np.random.default_rng(4)
    polys = []
    for _ in range(26):
        a = unit(rng.normal(size=3))
        b = unit(np.cross(a, rng.normal(size=3)))
        a0, span = rng.uniform(0, 2 * math.pi), rng.uniform(1.6, 3.4)
        rr = radius * rng.uniform(0.7, 1.0)
        pts = [rr * (math.cos(th) * a + math.sin(th) * b) for th in np.linspace(a0, a0 + span, 7)]
        for p, q in zip(pts, pts[1:]):
            polys += tube(p, q, 0.016, 0.014, WEED, n=4, flags=ge.WOOD, caps=(False, False))
    return polys


# ════════════════════════════════════════════════════════════════════════════
# The story
# ════════════════════════════════════════════════════════════════════════════

class Story:
    LENGTH = 13.0
    CARD_OUT0, CARD_OUT1 = 0.55, 1.0
    DRAW0, DRAW1 = 1.35, 1.85
    REV_SHOTS = [2.15, 2.55, 2.95]
    LOOK0, LOOK1 = 3.3, 4.3
    DROP0, LAND = 4.05, 4.45
    GAT0, GAT1 = 4.95, 10.2
    BT_LEN = 1.6
    CARD_IN0, CARD_IN1 = 11.75, 12.0
    KEY_COLORS = [GOLD, INK, CREAM, PAPER, (255, 236, 120), (255, 214, 90), (255, 160, 60), (150, 30, 26),
                  (196, 40, 40), (255, 250, 238), (12, 8, 10)]

    def __init__(self, cal: ge.Calendar, stats: ge.Stats, rng: random.Random, today, width: int, ss: int):
        self.cal, self.stats, self.rng = cal, stats, rng
        self.W, self.H, self.ss = width, width // 2, ss
        self.RW, self.RH = self.W * ss, self.H * ss
        self.s = self.W / 800
        self.x_right = cal.cols * P + 0.45
        self.wall_len = cal.cols * P

        self.cowboy_pos = np.array([self.wall_len + 6.0, -8.0, 0.0])
        to_wall = np.array([self.wall_len * 0.55, 0, 0]) - self.cowboy_pos
        self.cowboy_R = rot_z(math.atan2(-to_wall[0], to_wall[1]))  # local +y faces the wall
        self.gun_pos = self.cowboy_pos + self.cowboy_R @ np.array([-0.75, 1.05, 0])

        self._schedule()
        self._cameras()
        self._build_static()
        self._build_texture()
        self._build_card()
        self.sky = glr.Sky.load(ASSETS, SUN_AZ)
        xr = self.x_right
        self.gl = glr.Renderer(self.RW, self.RH, self.sky, shadow_box=((X_LEFT - 25, -62, 0), (xr + 32, 16, 9.5)),
                               volume_box=((X_LEFT - 8, -60, 0), (xr + 16, 1.5, 8.0)), grade=GRADE,
                               ground_albedo=glr.srgb_to_linear(SAND), occluder=(X_LEFT, xr, WALL_TOP + 0.16))
        # very busy years punch so many holes that full-strength haze would white out the wall
        open_area = sum(math.pi * h.r ** 2 for h in self.holes)
        self.gl.grade = dataclasses.replace(GRADE, haze_density=GRADE.haze_density * min(1.0, HAZE_AREA / max(open_area, 1e-6)))
        self.gl.set_static(self.static_polys)
        self._wall_key = None
        self.weed = tumbleweed_polys(0.42)

        self.look_line = rng.choice(LOOK_LINES)
        self.end_line = rng.choice(END_LINES)
        self.f_counter = ge.find_font(RYE, round(34 * self.s))
        self.f_label = ge.find_font(ARVO, round(11 * self.s))
        self.f_small = ge.find_font(ARVO, round(10 * self.s))
        self.f_sfx = ge.find_font(RYE, round(30 * self.s))
        self.f_sfx_big = ge.find_font(RYE, round(54 * self.s))
        self.f_pop = [ge.find_font(RYE, round(sz * self.s)) for sz in (13, 15, 18, 22, 26)]
        self.f_bubble = ge.find_font(ARVO, round(13 * self.s))
        self.f_banner = ge.find_font(RYE, round(22 * self.s))
        self.f_big = ge.find_font(RYE, round(46 * self.s))

    # ── schedule: who gets shot when ───────────────────────────────────────
    def _schedule(self):
        rng = random.Random(self.rng.random())
        mx = self.stats.max_count
        active = sorted((d for d in self.cal.days if d.count > 0), key=lambda d: d.date)
        busiest = self.stats.busiest

        def hole(d: ge.Day, kind: str) -> Hole:
            x, z = cell_xz(d.col, d.row)
            lvl = ge.level_of(d.count, mx)
            shape = [rng.uniform(0.78, 1.12) for _ in range(11)]
            return Hole(d, x, z, lvl, [0, 0.12, 0.17, 0.23, 0.3][lvl], shape, rng.uniform(0, 6.3), kind=kind)

        rev = [d for d in active if d is not busiest][:3]
        rest = [d for d in active if all(d is not r for r in rev)]
        self.holes: list[Hole] = []
        self.aims: list[tuple[float, np.ndarray]] = []
        for d, t in zip(rev, self.REV_SHOTS):
            h = hole(d, "revolver")
            h.hit = t
            self.holes.append(h)
            self.aims.append((t - 0.25, np.array([h.x, 0, h.z])))
            self.aims.append((t, np.array([h.x, 0, h.z])))

        self.bt0 = self.bt1 = None
        self.gat_end = self.GAT0
        if rest:
            by_col: dict[int, list[ge.Day]] = {}
            for d in rest:
                by_col.setdefault(d.col, []).append(d)
            first, last = min(by_col), max(by_col)
            has_bt = any(d is busiest for d in rest)
            units = sum(len(by_col.get(c, [])) + 0.35 for c in range(first, last + 1))
            tau = min(0.12, (self.GAT1 - self.GAT0 - (self.BT_LEN + 0.3 if has_bt else 0)) / units)
            t = self.GAT0
            for c in range(first, last + 1):
                days = sorted(by_col.get(c, []), key=lambda d: d.row, reverse=c % 2 == 1)
                days.sort(key=lambda d: d is busiest)  # the big one goes last in its week
                for d in days:
                    h = hole(d, "gatling")
                    if d is busiest:
                        self.bt0 = t + 0.12
                        self.bt1 = self.bt0 + self.BT_LEN
                        h.kind, h.hit = "bullet", self.bt1
                        self.aims.append((self.bt0, np.array([h.x, 0, h.z])))
                        t = self.bt1 + 0.18
                    else:
                        t += tau
                        h.hit = t
                        self.aims.append((t - 0.05, np.array([h.x, 0, h.z])))
                    self.holes.append(h)
                t += 0.35 * tau
            self.gat_end = t
        for h in self.holes:
            h.hit_w = self.world(h.hit)
        self.holes.sort(key=lambda h: h.hit)
        self.hit_times = np.array([h.hit for h in self.holes])
        self.hit_w = np.array([h.hit_w for h in self.holes])
        self.counts = np.cumsum([h.day.count for h in self.holes]) if self.holes else np.zeros(0)
        self.popups = set()
        last = -9.0
        for i, h in enumerate(self.holes):
            if h.kind != "gatling" or (h.level >= 3 and h.hit - last >= 0.15):
                self.popups.add(i)
                last = h.hit if h.kind == "gatling" else last
        streak_end = self.stats.longest_streak_end
        self.streak_hole = next((h for h in self.holes if streak_end is not None and h.day is streak_end), None)
        self.reveal0 = max(self.gat_end + 0.25, (self.bt1 or 0) + 0.7)
        self.reveal1 = self.reveal0 + 0.35

    def world(self, t: float) -> float:
        """World time: runs normally except during bullet-time."""
        if self.bt0 is None or t < self.bt0:
            return t
        if t < self.bt1:
            return self.bt0 + (t - self.bt0) * SLOW
        return self.bt0 + (self.bt1 - self.bt0) * SLOW + (t - self.bt1)

    # ── static scenery ──────────────────────────────────────────────────────
    def _build_static(self):
        rng = random.Random(7)
        polys: list = []
        ground = np.array([[-700, -700, 0], [800, -700, 0], [800, 1600, 0], [-700, 1600, 0]], float)
        polys.append((ground, np.array([0, 0, 1.0]), SAND, 0, ge.SAND))

        # The wall: both faces carry the painted texture, and the holes are cut out of it.
        xl, xr = X_LEFT, self.x_right
        uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
        front = np.array([[xl, 0, 0], [xr, 0, 0], [xr, 0, WALL_TOP], [xl, 0, WALL_TOP]], float)
        polys.append((front, np.array([0, -1.0, 0]), (255, 255, 255), 0, ge.WALL, uv))
        polys.append((front + [0, WALL_THICK, 0], np.array([0, 1.0, 0]), (255, 255, 255), 0, ge.WALL, uv))
        polys += box((xl - 0.34, -0.12, WALL_TOP), (xr + 0.34, 0.22, WALL_TOP + 0.16), WOOD_3D, flags=ge.WOOD, skip=())
        for x0 in (xl - 0.34, xr):
            polys += box((x0, -0.16, 0), (x0 + 0.34, 0.26, WALL_TOP + 0.45), WOOD_3D, flags=ge.WOOD)
            cap = pyramid(0.21, WALL_TOP + 0.45, WALL_TOP + 0.62, WOOD_3D, flags=ge.WOOD)
            polys += flatten(transform([((0, 0, 0), cap)], t=(x0 + 0.17, 0.05, 0)))
        for z in (0.45, GRID_TOP + 0.33):  # braces behind the wall, where there are no holes
            polys += box((xl, WALL_THICK, z - 0.09), (xr, WALL_THICK + 0.1, z + 0.09), WOOD_3D, flags=ge.WOOD)

        c, L = self.cowboy_pos, self.wall_len
        keep_clear = [(c, 3.0), (self.gun_pos, 2.6), (self.OTS[0], 5.0), ((L + 4, -12, 0), 3.0)]

        def free(x, y, margin=0.0):
            if -3 < x < xr + 2 and -2.5 < y < 1.5:
                return False
            return all(math.hypot(x - p[0], y - p[1]) > r + margin for p, r in keep_clear)

        for x, y in [(-6, 14), (8, 26), (44, 10), (52, 30), (-14, 4), (30, 40), (20, 70), (-30, 55), (70, 60), (60, 120)]:
            arms = [(-1, 1.1, 0.35, 0.7), (1, 1.5, 0.3, 0.55)][: rng.randint(1, 2)]
            polys += flatten(transform(saguaro(rng.uniform(2.2, 3.4), arms), R=rot_z(rng.uniform(0, 6)), t=(x, y, 0)))
        fg = [(c[0] + 6.5, c[1] + 2.0, 3.0), (c[0] - 7, c[1] - 9.0, 3.4), (-4.0, -7.0, 2.6),
              (self.x_right + 6.5, 4.0, 3.1), (c[0] - 20, c[1] - 4, 2.8), (12.0, -22.0, 3.2)]
        for x, y, h in fg:
            parts = saguaro(h, [(-1, h * 0.42, 0.35, 0.8), (1, h * 0.58, 0.3, 0.6)])
            polys += flatten(transform(parts, R=rot_z(rng.uniform(-0.4, 0.4)), t=(x, y, 0)))
        for _ in range(34):
            x, y = rng.uniform(-16, xr + 20), rng.uniform(-40, 34)
            if free(x, y):
                polys += ge.rock((x, y, 0), rng.uniform(0.15, 0.6), ROCK, rng)
        for _ in range(60):
            x, y = rng.uniform(-34, xr + 34), rng.uniform(-55, 70)
            if free(x, y, 0.5):
                polys += flatten(transform([((0, 0, 0), shrub(rng, rng.uniform(0.5, 1.3)))], t=(x, y, 0)))
        self.static_polys = polys

    # ── the painted wall ────────────────────────────────────────────────────
    def tx(self, x: float) -> float:
        return (x - X_LEFT) * TEX_PX

    def tz(self, z: float) -> float:
        return (WALL_TOP - z) * TEX_PX

    def _build_texture(self):
        rng = random.Random(11)
        w, h = int(self.tx(self.x_right)), int(WALL_TOP * TEX_PX)
        tex = Image.new("RGBA", (w, h), (*GAP, 255))
        d = ImageDraw.Draw(tex)
        tx, tz = self.tx, self.tz

        def plank(z0, z1, color):
            d.rectangle((tx(X_LEFT) + 2, tz(z1) + 2, w - 2, tz(z0) - 2), fill=color)
            for _ in range(int(self.x_right * 1.4)):  # grain
                x0 = rng.uniform(X_LEFT, self.x_right)
                zz = rng.uniform(z0 + 0.05, z1 - 0.05)
                ln = rng.uniform(0.6, 3.0)
                d.line((tx(x0), tz(zz), tx(min(x0 + ln, self.x_right)), tz(zz + rng.uniform(-0.03, 0.03))),
                       fill=tuple(int(c * rng.uniform(0.78, 0.9)) for c in color), width=rng.choice((1, 1, 2)))
            x = X_LEFT + rng.uniform(4, 9)
            while x < self.x_right - 1:  # butt joints with nails
                d.line((tx(x), tz(z1) + 2, tx(x), tz(z0) - 2), fill=GAP, width=3)
                for dx in (-0.12, 0.12):
                    for zz in (z0 + 0.14, z1 - 0.14):
                        r = 0.035 * TEX_PX
                        d.ellipse((tx(x + dx) - r, tz(zz) - r, tx(x + dx) + r, tz(zz) + r), fill=NAIL)
                x += rng.uniform(6, 11)
            for _ in range(int(self.x_right / 6)):  # knots
                kx, kz = rng.uniform(X_LEFT, self.x_right), rng.uniform(z0 + 0.15, z1 - 0.15)
                rw, rh = rng.uniform(0.08, 0.16) * TEX_PX, rng.uniform(0.04, 0.07) * TEX_PX
                d.ellipse((tx(kx) - rw, tz(kz) - rh, tx(kx) + rw, tz(kz) + rh), fill=tuple(int(c * 0.7) for c in color))

        plank(0.05, Z0 - 0.02, (104, 64, 52))                         # bottom trim
        for r in range(ROWS):
            plank(GRID_TOP - (r + 1) * P, GRID_TOP - r * P, PLANKS[r % len(PLANKS)])
        plank(GRID_TOP, WALL_TOP - 0.02, (112, 70, 56))               # sign plank

        f_month = ge.find_font(ARVO, int(0.36 * TEX_PX))
        f_day = ge.find_font(ARVO, int(0.3 * TEX_PX))
        f_sign = ge.find_font(RYE, int(0.44 * TEX_PX))
        seen = set()
        for day in sorted(self.cal.days, key=lambda d: d.date):
            key = (day.date.year, day.date.month)
            if key not in seen and day.date.day <= 7:
                seen.add(key)
                d.text((tx(day.col * P + 0.05), tz(Z0 / 2 + 0.02)), day.date.strftime("%b").upper(), font=f_month, fill=(*PAINT, 225), anchor="lm")
        for row, name in ((1, "MON"), (3, "WED"), (5, "FRI")):
            _, z = cell_xz(0, row)
            d.text((tx(-0.2), tz(z)), name, font=f_day, fill=(*PAINT, 210), anchor="rm")
        words = [f"@{self.cal.login}", "COMMIT CORRAL", f"{self.stats.first:%b %Y} - {self.stats.last:%b %Y}"]
        words = [x.upper() for x in words]
        gap = 1.2 * TEX_PX
        widths = [d.textlength(x, font=f_sign) for x in words]
        x = (w - sum(widths) - gap * (len(words) + 1)) / 2
        zc = tz((GRID_TOP + WALL_TOP) / 2)
        for i, word in enumerate(words + [""]):
            star(d, (x + gap / 2, zc), 0.16 * TEX_PX, (*PAINT, 230))
            x += gap
            if word:
                d.text((x, zc), word, font=f_sign, fill=(*PAINT, 230), anchor="lm")
                x += widths[i]
        self.texture = tex

    def wall_texture(self, w: float) -> Image.Image:
        """The painted wall with every hole so far: splintered rims, cracks, and the hole
        itself fully transparent, so the renderer lets sunlight through."""
        tex = self.texture.copy()
        d = ImageDraw.Draw(tex)
        tx, tz = self.tx, self.tz
        for h in self.holes:
            age = w - h.hit_w
            if age < 0:
                break
            grow = ease_out(age / 0.06)
            d.polygon([(tx(x), tz(z)) for x, z in h.outline(1.55 * grow)], fill=(*CHAR, 255))
            d.polygon([(tx(x), tz(z)) for x, z in h.outline(1.3 * grow)], fill=(214, 172, 120, 255))
            if h.level >= 2:
                rr = random.Random(h.day.col * 7 + h.day.row)
                for _ in range(h.level + 1):
                    a = rr.uniform(0, 6.3)
                    d.line((tx(h.x + h.r * math.cos(a)), tz(h.z + h.r * math.sin(a)),
                            tx(h.x + h.r * 2.1 * grow * math.cos(a)), tz(h.z + h.r * 2.1 * grow * math.sin(a))),
                           fill=(*CHAR, 255), width=3)
            d.polygon([(tx(x), tz(z)) for x, z in h.outline(grow)], fill=(0, 0, 0, 0))
        return tex

    def _update_wall(self, w: float):
        n = int(np.searchsorted(self.hit_w, w, side="right"))
        growing = tuple(int(4 * ease_out((w - h.hit_w) / 0.06)) for h in self.holes[:n] if w - h.hit_w < 0.06)
        key = (n, growing)
        if key != self._wall_key:
            self.gl.set_wall(self.wall_texture(w))
            self._wall_key = key

    # ── choreography ────────────────────────────────────────────────────────
    def _cameras(self):
        c = self.cowboy_pos
        L = self.wall_len
        R = self.cowboy_R
        self.OTS = (np.array([L + 9.0, -18.0, 2.2]), np.array([L * 0.82, 0, 3.0]), 33.0)
        self.INTRO = (c + R @ np.array([1.1, -3.6, 1.75]), c + R @ np.array([-0.7, 6.0, 1.9]), 40.0)
        self.REVEAL = (np.array([L / 2 + 9.0, -42.0, 9.0]), np.array([L / 2 + 6.0, -4.0, 2.0]), 38.0)
        # All camera changes are hard cuts: they read as cinema, and a static camera
        # costs almost nothing in the GIF while a moving one re-encodes every pixel.
        cut = 1e-4
        keys = [(0.0, self.INTRO), (self.DRAW0, self.INTRO), (self.DRAW0 + cut, self.OTS)]
        if self.bt0 is not None:
            b = next(h for h in self.holes if h.kind == "bullet")
            cell = np.array([b.x, 0, b.z])
            lean = max(0.0, 7.0 - b.x) * 0.6  # keep the wall filling the frame near its left end
            bt_cam = (cell + [5.2 + lean, -4.6, 0.9], cell + [0.4 + lean, -1.6, 0.0], 34.0)
            keys += [(self.bt0, self.OTS), (self.bt0 + cut, bt_cam), (self.bt1 + 0.6, bt_cam)]
            if self.gat_end > self.bt1 + 0.6:
                keys += [(self.bt1 + 0.6 + cut, self.OTS)]
        keys += [(self.reveal0, keys[-1][1]), (self.reveal0 + cut, self.REVEAL), (self.LENGTH, self.REVEAL)]
        self.KEYS = keys

    def camera(self, t: float) -> Camera:
        a = b = self.KEYS[-1][1]
        s = 1.0
        for (t0, k0), (t1, k1) in zip(self.KEYS, self.KEYS[1:]):
            if t0 <= t <= t1:
                a, b, s = k0, k1, smooth(seg(t, t0, t1))
                break
        eye, target, fov = lerp(a[0], b[0], s), lerp(a[1], b[1], s), a[2] * (1 - s) + b[2] * s
        shake = 0.0
        for t_hit, amp in ((self.LAND, 0.12), (self.bt1 or -9, 0.2)):
            if t >= t_hit:
                shake += amp * math.exp(-18 * (t - t_hit))
        if shake > 0.005:
            target = target + np.array([math.sin(t * 97), math.sin(t * 73 + 1), math.sin(t * 89 + 2)]) * shake
        return Camera(eye, target, fov, self.RW, self.RH)

    def aim(self, t: float) -> np.ndarray:
        aims = self.aims
        if not aims:
            return np.array([self.wall_len / 2, 0, 3.0])
        if t <= aims[0][0]:
            return aims[0][1]
        for (t0, p0), (t1, p1) in zip(aims, aims[1:]):
            if t0 <= t <= t1:
                return lerp(p0, p1, seg(t, t0, t1))
        return aims[-1][1]

    def gatling_state(self, t: float):
        """Position of the gatling (it falls from the sky) or None before it arrives."""
        if t < self.DROP0:
            return None
        p = self.gun_pos.copy()
        if t < self.LAND:
            p[2] += 16 * (1 - ease_in(seg(t, self.DROP0, self.LAND)))
        elif t < self.LAND + 0.35:
            p[2] += 0.5 * abs(math.sin(math.pi * seg(t, self.LAND, self.LAND + 0.35))) * (1 - seg(t, self.LAND, self.LAND + 0.35))
        return p

    def heat(self, t: float) -> float:
        if t < self.GAT0 + 1.5:
            return 0.0
        hot = seg(t, self.GAT0 + 1.5, self.gat_end) * 0.95
        if t > self.gat_end:
            hot = 0.95 - 0.25 * seg(t, self.gat_end, self.LENGTH)
        return hot

    def cowboy_pose(self, t: float, gun_hands) -> dict:
        """Pose in the cowboy's local frame (feet at the origin, facing the wall along +y)."""
        def local(p):
            return self.cowboy_R.T @ (np.asarray(p, float) - self.cowboy_pos)

        pose: dict = {"head_yaw": 0.0, "hat_tilt": 0.0}
        if t < self.DRAW0:
            pose["head_yaw"] = 0.15 * math.sin(t * 2)
        elif t < self.LOOK0:
            aim = local(self.aim(t))
            if t < self.DRAW1:  # quick draw with a flourish
                s = smooth(seg(t, self.DRAW0, self.DRAW1))
                pose["aim"] = lerp((0.5, 0.5, 0.2), aim, s)
                pose["spin"] = 4 * math.pi * s
            else:
                pose["aim"] = aim
            for ts in self.REV_SHOTS:
                if 0 <= t - ts < 0.25:
                    pose["recoil"] = 0.35 * math.exp(-12 * (t - ts))
            pose["holstered"] = False
        elif gun_hands is None:  # "...that's a lotta commits"
            s = seg(t, self.LOOK0, self.LOOK1)
            pose["head_yaw"] = 0.55 * math.sin(2 * math.pi * s)
            pose["hat_tilt"] = -0.25 * math.sin(math.pi * s)
            if 0.25 < s < 0.85:
                pose["hand_r"] = (0.3, 0.1, 1.7)  # scratches his head
        else:  # behind the gatling: left hand on the gun, right hand on the crank
            pose["hand_l"], pose["hand_r"] = local(gun_hands[0]), local(gun_hands[1])
            if t > self.reveal0 + 0.3:
                pose["hat_tilt"] = -0.35 * smooth(seg(t, self.reveal0 + 0.3, self.reveal0 + 0.8))
        return pose

    # ── rendering ───────────────────────────────────────────────────────────
    def palette_groups(self, times: list[float]) -> list[list[int]]:
        """Frames that share a GIF palette: one per camera set-up."""
        spans = [(0.0, "card"), (self.CARD_OUT1, "ots")]
        if self.bt0 is not None:
            spans.append((self.bt0, "bt"))
            if self.gat_end > self.bt1 + 0.6:
                spans.append((self.bt1 + 0.6, "ots"))
        spans += [(self.reveal0, "reveal"), (self.CARD_IN0, "card")]
        groups: dict[str, list[int]] = {}
        for i, t in enumerate(times):
            label = [lab for t0, lab in spans if t >= t0][-1]
            groups.setdefault(label, []).append(i)
        return list(groups.values())

    def render(self, t: float) -> Image.Image:
        if t < self.CARD_OUT0 or t >= self.CARD_IN1 + 0.3:  # the poster covers everything
            img = Image.new("RGB", (self.W, self.H))
            self._card(img, t)
            return img
        w = self.world(t)
        cam = self.camera(t)
        self._update_wall(w)
        polys: list = []
        particles: list[Particle] = []

        gun_at = self.gatling_state(t)
        gun_hands, muzzle = None, None
        R = self.cowboy_R
        if gun_at is not None:
            aim_local = R.T @ (self.aim(t) - (gun_at + R @ np.array([0, 0.05, 0.98])))
            spin = 26 * max(0.0, self.world(t) - self.GAT0 + 0.4) if t > self.GAT0 - 0.4 else 0.0
            if t > self.gat_end:
                spin = 26 * (self.world(self.gat_end) - self.GAT0 + 0.4) + 6 * (1 - math.exp(-2 * (t - self.gat_end)))
            if t < self.GAT0 - 0.4:
                aim_local = np.array([0, 1, 0.12])
            parts, muzzle, handle, grip = gatling_parts(aim_local, spin, self.heat(t), spin * 0.5)
            polys += flatten(transform(parts, R=R, t=gun_at))
            muzzle = R @ muzzle + gun_at
            gun_hands = (R @ grip + gun_at, R @ handle + gun_at) if t >= self.LAND + 0.15 else None
        pose = self.cowboy_pose(t, gun_hands)
        polys += flatten(transform(cowboy_parts(pose), R=R, t=self.cowboy_pos))
        if pose.get("aim") is not None:  # the revolver is out: that is where bullets come from
            shoulder = np.array([0.25, 0, 1.41])
            muzzle = self.cowboy_pos + R @ (shoulder + unit(np.asarray(pose["aim"], float) - shoulder) * 0.86)
        self._tumbleweed(polys, t)
        self._effects(polys, particles, cam, t, w)
        if muzzle is not None:
            self._shots(polys, particles, cam, t, muzzle)

        img = self.gl.render(cam, polys, particles)
        img = img.reduce(self.ss) if self.ss > 1 else img
        draw = ImageDraw.Draw(img, "RGBA")
        self._sfx(img, draw, cam, t, w, muzzle)
        self._hud(draw, t)
        self._letterbox(draw, t)
        self._card(img, t)
        return img

    def _tumbleweed(self, polys: list, t: float):
        t0, t1 = 0.9, 3.9
        if not t0 <= t <= t1:
            return
        s = seg(t, t0, t1)
        across = self.cowboy_R @ np.array([1.0, 0, 0])
        mid = self.cowboy_pos + self.cowboy_R @ np.array([0, -3.2, 0])
        p = lerp(mid + across * 11, mid - across * 13, s)
        p[2] = 0.42 + 0.7 * abs(math.sin(s * math.pi * 5)) * (1 - 0.5 * s)
        R = rot_axis(np.cross((0, 0, 1), -across), s * 28)  # rolling
        polys += flatten(transform([((0, 0, 0), self.weed)], R=R, t=p))

    def _effects(self, polys: list, particles: list, cam: Camera, t: float, w: float):
        g = np.array([0, 0, -9.0])
        for i, h in enumerate(self.holes):
            age = w - h.hit_w
            if age < 0:
                break
            if age > 1.4:
                continue
            rr = random.Random(i)
            base = np.array([h.x, -0.06, h.z])
            for _ in range(2 + h.level * 2):  # splinters
                v = np.array([rr.uniform(-1.8, 1.8), rr.uniform(-4.5, -1.5), rr.uniform(0.0, 3.0)])
                p = base + v * age + 0.5 * g * age * age
                sz, axis, rate = rr.uniform(0.03, 0.06), unit((rr.uniform(-1, 1), rr.uniform(-1, 1), rr.uniform(-1, 1))), rr.uniform(10, 25)
                if p[2] > 0.03 and age < 0.9:
                    chip = box((-sz, -sz * 0.3, -sz * 0.5), (sz, sz * 0.3, sz * 0.5), rr.choice(PLANKS), flags=ge.WOOD, skip=())
                    polys += flatten(transform([((0, 0, 0), chip)], R=rot_axis(axis, age * rate), t=p))
            if h.level >= 3 or h.kind != "gatling":  # dust drifting out of the hole
                # thin the frozen dust during bullet time: it would hide the holes
                frozen = self.bt0 is not None and self.bt0 <= t < self.bt1
                thick = 0.2 if frozen else 0.55
                for k in range(3):
                    v = np.array([rr.uniform(-0.5, 0.5), rr.uniform(-1.1, -0.5), rr.uniform(0.0, 0.35)])
                    p = base + v * (1 - math.exp(-2.5 * age)) * (1 + 0.3 * k)
                    rad = 0.1 + 0.5 * (1 - math.exp(-2.2 * age)) * (0.7 + 0.15 * h.level)
                    u, vv = billboard_axes(cam, rad, rr.uniform(0, 6))
                    particles.append(Particle(p, u, vv, DUST, alpha=thick * (1 - seg(age, 0.25, 1.4)), lit=True))
            flash = t - h.hit  # real time, so flashes do not freeze during bullet time
            if flash < 0.08:  # impact flash and sparks
                k = 1 - flash / 0.08
                u, vv = billboard_axes(cam, (0.2 + 0.06 * h.level) * (0.7 + 0.5 * k), rr.uniform(0, 3))
                particles.append(Particle(base + (0, -0.04, 0), u, vv, (40 * k, 28 * k, 12 * k), shape=2, additive=True))
                for _ in range(3 + h.level):
                    d = unit((rr.uniform(-1, 1), rr.uniform(-1.4, -0.3), rr.uniform(-0.6, 1.0)))
                    side = unit(np.cross(d, cam.f)) * 0.012
                    particles.append(Particle(base + d * (0.12 + 3.5 * age), d * 0.12, side, (60, 36, 12), shape=3, additive=True))
        if t >= self.GAT0:  # brass casings from the gatling
            eject = self.gun_pos + self.cowboy_R @ np.array([0.25, 0.4, 1.05])
            for i, h in enumerate(self.holes):
                if h.kind != "gatling":
                    continue
                age = w - (h.hit_w - 0.05)
                if 0 <= age < 0.55:
                    rr = random.Random(1000 + i)
                    v = np.array([rr.uniform(1.0, 2.2), rr.uniform(-1.2, 0.3), rr.uniform(1.8, 3.2)])
                    p = eject + v * age + 0.5 * g * age * age
                    if p[2] > 0.03:
                        d = unit((math.cos(age * 20), math.sin(age * 20), 0.4))
                        polys += tube(p - d * 0.03, p + d * 0.03, 0.013, 0.013, BRASS, n=6, flags=ge.METAL)
        if t > self.gat_end:  # steam from the hot barrels
            base = self.gun_pos + self.cowboy_R @ np.array([0, 1.6, 1.0])
            for k in range(7):
                age = ((t - self.gat_end) * 0.8 + k / 7) % 1.0
                p = base + [0.3 * math.sin(k * 2.1 + age * 3), 0.2 * age, 1.4 * age]
                u, vv = billboard_axes(cam, 0.12 + 0.35 * age, k)
                particles.append(Particle(p, u, vv, (0.8, 0.8, 0.82), alpha=0.4 * (1 - age), lit=True))

    def _shots(self, polys: list, particles: list, cam: Camera, t: float, muzzle: np.ndarray):
        firing = False
        for h in self.holes:
            if h.kind == "bullet":
                continue
            dt_ = h.hit - t
            if 0 <= dt_ < 0.06:
                firing = True
                s = 1 - dt_ / 0.06
                target = np.array([h.x, 0, h.z])
                a, b = lerp(muzzle, target, max(0.0, s - 0.45)), lerp(muzzle, target, s)
                side = unit(np.cross(b - a, cam.f)) * 0.03
                particles.append(Particle((a + b) / 2, (b - a) / 2, side, (70, 46, 18), shape=3, additive=True))
            elif h.hit > t + 0.06:
                break
        if self.bt0 is not None and self.bt0 <= t < self.bt1:  # the bullet-time slug with shock rings
            b = next(h for h in self.holes if h.kind == "bullet")
            target = np.array([b.x, -0.05, b.z])
            direction = unit(target - muzzle)
            start = target - direction * 6.0  # we only watch the last stretch of its flight
            s = seg(t, self.bt0, self.bt1)
            pos = lerp(start, target, s)
            polys += tube(pos - direction * 0.08, pos + direction * 0.03, 0.034, 0.034, BRASS, n=12, flags=ge.METAL)
            polys += tube(pos + direction * 0.03, pos + direction * 0.11, 0.034, 0.004, (196, 120, 70), n=12, flags=ge.METAL)
            ring_u = unit(np.cross(direction, (0, 0, 1)))
            ring_v = np.cross(direction, ring_u)
            for k in range(5):
                f = s - k * 0.08
                if f <= 0 or s - f >= 0.4:
                    continue
                rad = 0.08 + 0.5 * (s - f)
                fade = 1 - (s - f) * 2.5
                particles.append(Particle(lerp(start, target, f), ring_u * rad, ring_v * rad, (5 * fade,) * 3, shape=1, additive=True))
            tail = lerp(start, target, max(0.0, s - 0.25))
            side = unit(np.cross(direction, cam.f)) * 0.06
            particles.append(Particle((tail + pos) / 2, (pos - tail) / 2, side, (6, 4.5, 2.5), alpha=0.8, shape=3, additive=True))
            u, vv = billboard_axes(cam, 0.22)
            particles.append(Particle(pos, u, vv, (3, 2.2, 1.0), shape=0, additive=True))
        revolver = sum(1 for h in self.holes if h.kind == "revolver")
        if firing or any(0 <= t - ts < 0.07 for ts in self.REV_SHOTS[:revolver]) \
                or (self.bt0 is not None and 0 <= t - self.bt0 < 0.08):
            u, vv = billboard_axes(cam, 0.3 + 0.08 * math.sin(t * 90), t * 13)
            particles.append(Particle(muzzle, u, vv, (90, 60, 24), shape=2, additive=True))

    # ── 2D layers ───────────────────────────────────────────────────────────
    def _screen(self, cam: Camera, p) -> tuple[float, float, float]:
        x, y, z = cam.point(p)
        return x / self.ss, y / self.ss, z

    def _text(self, img, text, font, center, fill, stroke=INK, stroke_w=3, angle=0.0, scale=1.0, alpha=255):
        bbox = font.getbbox(text, stroke_width=stroke_w)
        pad = 6
        w, h = bbox[2] - bbox[0] + 2 * pad, bbox[3] - bbox[1] + 2 * pad
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(*fill, alpha),
                                   stroke_width=stroke_w, stroke_fill=(*stroke, alpha))
        if scale != 1.0:
            layer = layer.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
        if angle:
            layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
        img.paste(layer, (int(center[0] - layer.width / 2), int(center[1] - layer.height / 2)), layer)

    def _bubble(self, img, draw, anchor, text):
        s = self.s
        tw = draw.textlength(text, font=self.f_bubble)
        x, y = anchor
        x = min(max(x, tw / 2 + 24 * s), self.W - tw / 2 - 24 * s)
        y = max(y, 52 * s)
        bx0, by0 = x - tw / 2 - 10 * s, y - 40 * s
        draw.rounded_rectangle((bx0, by0, bx0 + tw + 20 * s, by0 + 26 * s), radius=10 * s, fill=(255, 250, 238, 250),
                               outline=(*INK, 255), width=max(1, round(2 * s)))
        draw.polygon([(x - 6 * s, by0 + 25 * s), (x + 2 * s, y - 4 * s), (x + 8 * s, by0 + 25 * s)], fill=(255, 250, 238, 250))
        draw.line((x - 6 * s, by0 + 26 * s, x + 2 * s, y - 4 * s, x + 8 * s, by0 + 26 * s), fill=(*INK, 255), width=max(1, round(2 * s)))
        draw.text((bx0 + 10 * s, by0 + 13 * s), text, font=self.f_bubble, fill=INK, anchor="lm")

    def _sfx(self, img, draw, cam, t, w, muzzle):
        s = self.s
        # +N pop-ups
        for i, h in enumerate(self.holes):
            age = w - h.hit_w
            if age < 0:
                break
            if age > 0.7 or i not in self.popups:
                continue
            if self.bt0 is not None and self.bt0 <= t < self.bt1 and h.kind != "bullet":
                continue
            x, y, z = self._screen(cam, (h.x, -0.2, h.z + 0.3))
            if z <= ge.NEAR:
                continue
            font = self.f_pop[min(4, h.level + (1 if h.kind != "gatling" else 0))]
            if h.kind == "bullet":
                font = self.f_sfx_big
            alpha = int(255 * (1 - seg(age, 0.45, 0.7)))
            self._text(img, f"+{h.day.count}", font, (x, y - 30 * s * ease_out(age / 0.7)), GOLD, alpha=alpha,
                       scale=1 + 0.4 * math.exp(-12 * age))
        for i, ts in enumerate(self.REV_SHOTS[: sum(1 for h in self.holes if h.kind == "revolver")]):
            if 0 <= t - ts < 0.35 and muzzle is not None:
                mx, my, _ = self._screen(cam, muzzle)
                self._text(img, "BANG!", self.f_sfx, (mx + 30 * s, my - 34 * s), (255, 236, 120), angle=8 - 6 * i,
                           scale=1 + 0.5 * math.exp(-14 * (t - ts)))
        if self.LOOK0 + 0.15 <= t < self.DROP0 + 0.25:
            hx, hy, _ = self._screen(cam, self.cowboy_pos + [0, 0, 2.15])
            self._bubble(img, draw, (hx, hy), self.look_line)
        if self.LAND <= t < self.LAND + 0.55:
            gx, gy, _ = self._screen(cam, self.gun_pos + [0, 0, 0.8])
            self._text(img, "THUD!", self.f_sfx_big, (gx - 20 * s, gy - 50 * s), (255, 214, 90), angle=-6,
                       scale=1 + 0.6 * math.exp(-12 * (t - self.LAND)))
        firing = self.GAT0 <= t < self.gat_end and not (self.bt0 is not None and self.bt0 <= t < self.bt1 + 0.1)
        if firing:
            gx, gy, _ = self._screen(cam, self.gun_pos + [0, 0, 1.2])
            jitter = 3 * s * math.sin(t * 71)
            self._text(img, "RATATATATAT", self.f_sfx, (gx - 80 * s + jitter, gy - 70 * s - jitter), (255, 236, 120),
                       angle=6 + 3 * math.sin(t * 40))
        if self.bt1 is not None and 0 <= t - self.bt1 < 0.9:
            self._text(img, "YEEHAW!", self.f_sfx_big, (self.W / 2, self.H * 0.3), (255, 214, 64), angle=-5,
                       scale=1 + 0.8 * math.exp(-10 * (t - self.bt1)), stroke_w=4)
        if self.streak_hole is not None:
            age = w - self.streak_hole.hit_w
            if 0 <= age < 1.0:
                self._text(img, f"x{self.stats.longest_streak} DAY STREAK!", self.f_banner, (self.W / 2, self.H * 0.74),
                           (255, 160, 60), angle=-3, scale=1 + 0.6 * math.exp(-12 * age),
                           alpha=int(255 * (1 - seg(age, 0.75, 1.0))))
        if self.gat_end + 0.2 <= t < self.CARD_IN0:
            hx, hy, _ = self._screen(cam, self.cowboy_pos + [0, 0, 2.15])
            if t > self.reveal1 - 0.2:
                self._bubble(img, draw, (hx, hy), self.end_line)
        if self.reveal1 - 0.3 <= t < self.CARD_IN0 + 0.2:
            a = smooth(seg(t, self.reveal1 - 0.3, self.reveal1 + 0.1))
            self._text(img, f"{self.stats.total:,} COMMITS", self.f_big, (self.W / 2, self.H * 0.13), GOLD,
                       stroke_w=4, alpha=int(255 * a), scale=0.9 + 0.1 * a)

    def _hud(self, draw, t):
        s = self.s
        if t < self.CARD_OUT0 or t >= self.reveal1 - 0.3:
            return
        if self.bt0 is not None and self.bt0 - 0.05 <= t < self.bt1 + 0.6:
            return
        idx = int(np.searchsorted(self.hit_times, t, side="right"))
        count = int(self.counts[idx - 1]) if idx else 0
        x, y = 16 * s, 12 * s
        draw.text((x + 2, y), "COMMITS", font=self.f_label, fill=(*CREAM, 235), stroke_width=2, stroke_fill=(*INK, 200))
        draw.text((x, y + 12 * s), f"{count:,}", font=self.f_counter, fill=GOLD, stroke_width=3, stroke_fill=INK)
        if idx:
            last = self.holes[idx - 1].day.date
            draw.text((x + 2, y + 54 * s), f"{last:%b %d, %Y}".upper(), font=self.f_small, fill=(*CREAM, 230),
                      stroke_width=2, stroke_fill=(*INK, 200))
        # ammo, top right
        rx = self.W - 16 * s
        draw.text((rx, y), "AMMO", font=self.f_label, fill=(*CREAM, 235), anchor="ra", stroke_width=2, stroke_fill=(*INK, 200))
        if t < self.DROP0:
            fired = sum(1 for ts in self.REV_SHOTS if ts <= t)
            for k in range(6):
                bx = rx - (k + 1) * 11 * s
                col = (60, 40, 32, 200) if k < fired else (*BRASS, 255)
                draw.rounded_rectangle((bx, y + 16 * s, bx + 7 * s, y + 34 * s), radius=3 * s, fill=col, outline=(*INK, 255))
        else:
            draw.text((rx, y + 14 * s), "UNLIMITED", font=self.f_banner, fill=GOLD, anchor="ra", stroke_width=3, stroke_fill=INK)

    def _letterbox(self, draw, t):
        if self.bt0 is None:
            return
        a = smooth(seg(t, self.bt0 - 0.05, self.bt0 + 0.25)) * (1 - smooth(seg(t, self.bt1 + 0.25, self.bt1 + 0.6)))
        if a <= 0:
            return
        s = self.s
        bar = 44 * s * a
        draw.rectangle((0, 0, self.W, bar), fill=(12, 8, 10))
        draw.rectangle((0, self.H - bar, self.W, self.H), fill=(12, 8, 10))
        if a > 0.6:
            b = self.stats.busiest
            draw.text((self.W / 2, self.H - bar / 2), f"BIGGEST DAY  ·  {b.date:%b %d}  ·  {b.count} COMMITS".upper(),
                      font=self.f_banner, fill=GOLD, anchor="mm")
            draw.text((self.W / 2, bar / 2), "B U L L E T   T I M E", font=self.f_small, fill=(*CREAM, 200), anchor="mm")

    # ── the WANTED poster ───────────────────────────────────────────────────
    def _build_card(self):
        W, H, s = self.W, self.H, self.W / 800
        rng = random.Random(5)
        card = Image.new("RGB", (W, H), (70, 42, 32))
        d = ImageDraw.Draw(card, "RGBA")
        for i in range(9):  # plank wall behind the poster
            y0 = i * H / 8.5
            d.rectangle((0, y0 + 2, W, y0 + H / 8.5 - 2), fill=PLANKS[i % len(PLANKS)])
            for _ in range(30):
                gx, gy = rng.uniform(0, W), rng.uniform(y0 + 4, y0 + H / 8.5 - 4)
                d.line((gx, gy, gx + rng.uniform(20, 90) * s, gy), fill=(90, 54, 44, 120), width=1)
        # torn paper
        px0, py0, px1, py1 = 34 * s, 14 * s, W - 34 * s, H - 14 * s
        edge = []
        for k in range(40):
            edge.append((px0 + (px1 - px0) * k / 40, py0 + rng.uniform(-2, 3) * s))
        for k in range(20):
            edge.append((px1 + rng.uniform(-3, 2) * s, py0 + (py1 - py0) * k / 20))
        for k in range(40):
            edge.append((px1 - (px1 - px0) * k / 40, py1 + rng.uniform(-3, 2) * s))
        for k in range(20):
            edge.append((px0 + rng.uniform(-2, 3) * s, py1 - (py1 - py0) * k / 20))
        d.polygon([(x + 4 * s, y + 5 * s) for x, y in edge], fill=(30, 16, 14, 120))
        d.polygon(edge, fill=PAPER)
        for _ in range(9):  # stains
            sx, sy, r = rng.uniform(px0, px1), rng.uniform(py0, py1), rng.uniform(20, 70) * s
            d.ellipse((sx - r, sy - r * 0.7, sx + r, sy + r * 0.7), fill=(196, 160, 110, 40))
        for cx, cy in ((px0 + 12 * s, py0 + 12 * s), (px1 - 12 * s, py0 + 12 * s), (px0 + 12 * s, py1 - 12 * s), (px1 - 12 * s, py1 - 12 * s)):
            d.ellipse((cx - 4 * s, cy - 4 * s, cx + 4 * s, cy + 4 * s), fill=(70, 60, 64))
            d.ellipse((cx - 2 * s, cy - 2.5 * s, cx, cy - 0.5 * s), fill=(160, 150, 150))

        st, cal = self.stats, self.cal
        cx = W / 2
        f_wanted = ge.find_font(RYE, round(64 * s))
        f_name = ge.find_font(RYE, round(30 * s))
        f_line = ge.find_font(ARVO, round(14 * s))
        f_lab = ge.find_font(ARVO, round(10 * s))
        f_val = ge.find_font(RYE, round(19 * s))
        f_reward = ge.find_font(RYE, round(26 * s))
        d.text((cx, 66 * s), "WANTED", font=f_wanted, fill=INK, anchor="mm")
        d.text((cx, 106 * s), "DEAD  OR  ALIVE", font=f_line, fill=INK, anchor="mm")
        for side in (-1, 1):
            d.line((cx + side * 90 * s, 106 * s, cx + side * 250 * s, 106 * s), fill=INK, width=max(1, round(2 * s)))

        # the contribution graph, shot full of holes
        pitch = 8.6 * s
        gw = cal.cols * pitch
        gx0, gy0 = cx - gw / 2, 120 * s
        mx = st.max_count
        for day in cal.days:
            x = gx0 + (day.col + 0.5) * pitch
            y = gy0 + (day.row + 0.5) * pitch
            lvl = ge.level_of(day.count, mx)
            if lvl == 0:
                d.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(*INK, 90))
            else:
                r = (1.4 + 0.75 * lvl) * s
                d.ellipse((x - r * 1.35, y - r * 1.35, x + r * 1.35, y + r * 1.35), fill=(120, 70, 40, 150))
                d.ellipse((x - r, y - r, x + r, y + r), fill=(26, 14, 12))
        if st.busiest is not None:
            b = st.busiest
            x, y = gx0 + (b.col + 0.5) * pitch, gy0 + (b.row + 0.5) * pitch
            d.ellipse((x - 9 * s, y - 9 * s, x + 9 * s, y + 9 * s), outline=(196, 40, 40), width=max(1, round(2 * s)))

        d.text((cx, 208 * s), f"@{cal.login.upper()}", font=f_name, fill=INK, anchor="mm")
        d.text((cx, 236 * s), f"FOR {st.total:,} COMMITS IN ONE YEAR", font=f_line, fill=INK, anchor="mm")
        best = f"{st.busiest.date:%b %d} · {st.busiest.count}".upper() if st.busiest else "NONE"
        cols = [("BEST DAY", best), ("LONGEST STREAK", f"{st.longest_streak} DAYS"), ("DAYS OFF", f"{st.days_off}")]
        for i, (lab, val) in enumerate(cols):
            x = cx + (i - 1) * 200 * s
            d.text((x, 262 * s), lab, font=f_lab, fill=(*INK, 200), anchor="mm")
            d.text((x, 283 * s), val, font=f_val, fill=INK, anchor="mm")
        reward = f"REWARD  ${st.total:,}"
        rw = d.textlength(reward, font=f_reward)
        d.rectangle((cx - rw / 2 - 14 * s, 304 * s, cx + rw / 2 + 14 * s, 342 * s), outline=INK, width=max(1, round(2 * s)))
        d.text((cx, 324 * s), reward, font=f_reward, fill=(150, 30, 26), anchor="mm")
        crime = self.rng.choice(CRIMES).format(off=st.days_off)
        d.text((cx, 362 * s), f"ALSO WANTED FOR {crime}".upper(), font=f_lab, fill=(*INK, 220), anchor="mm")
        self.card = card

    def _card(self, img: Image.Image, t: float):
        H = self.H
        if t < self.CARD_OUT0 or t >= self.CARD_IN1 + 0.3:
            offset = 0.0
        elif t < self.CARD_OUT1:
            offset = -H * 1.1 * ease_in(seg(t, self.CARD_OUT0, self.CARD_OUT1))
        elif t < self.CARD_IN0:
            return
        elif t < self.CARD_IN1:
            offset = -H * 1.1 * (1 - ease_in(seg(t, self.CARD_IN0, self.CARD_IN1)))
        else:  # slammed: a little bounce
            k = t - self.CARD_IN1
            offset = -10 * self.s * abs(math.sin(k * 20)) * math.exp(-14 * k)
        img.paste(self.card, (0, int(offset)))
        if self.CARD_IN1 <= t < self.CARD_IN1 + 0.4:
            d = ImageDraw.Draw(img, "RGBA")
            k = (t - self.CARD_IN1) / 0.4
            for i in range(14):
                x = (i + 0.5) * self.W / 14
                r = (10 + 30 * k) * self.s
                d.ellipse((x - r, H - r * 0.6, x + r, H + r * 0.6), fill=(230, 200, 160, int(160 * (1 - k))))


if __name__ == "__main__":
    ge.main(Story, "Render your GitHub contributions as a western shootout GIF.", "dist/high-noon.gif")
