"""
glrender: a compact deferred OpenGL renderer for the profile GIFs.

It runs headless through EGL, on a GPU or on Mesa's llvmpipe (CPU only), so it works on
GitHub's runners as well as on a laptop. Each frame:

  1. sun shadow map (orthographic; alpha-tested, so light passes through holes)
  2. G-buffer: albedo + material, normals, depth
  3. ambient occlusion (SSAO), blurred
  4. deferred lighting: the sun with contact-hardening soft shadows, image-based ambient
     light from an HDRI (spherical harmonics), aerial perspective, the HDRI as the sky
  5. volumetric sunlight, ray-marched through the shadow map (god rays)
  6. soft particles and additive effects
  7. bloom, ACES filmic tonemapping, grading, vignette

Geometry comes in as gifengine polygons: (points, normal(s), sRGB color, level, flags).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

import gifengine as ge

# materials (the vertex attribute `mat`)
M_DIFFUSE, M_EMISSIVE, M_WALL, M_SAND, M_METAL, M_WOOD, M_FOLIAGE = 0, 1, 2, 3, 4, 5, 6
STRIDE = 12  # floats per vertex: pos 3, normal 3, color 3, uv 2, mat 1
EMISSIVE_GAIN = 6.0


def srgb_to_linear(c) -> np.ndarray:
    return (np.asarray(c, np.float32) / 255.0) ** 2.2


def material_of(flags: int) -> int:
    if flags & ge.EMISSIVE:
        return M_EMISSIVE
    for bit, mat in ((ge.WALL, M_WALL), (ge.SAND, M_SAND), (ge.METAL, M_METAL), (ge.WOOD, M_WOOD), (ge.FOLIAGE, M_FOLIAGE)):
        if flags & bit:
            return mat
    return M_DIFFUSE


_fans: dict[int, np.ndarray] = {}


def polys_to_vertices(polys) -> np.ndarray:
    """Triangulate convex polygons (fans) into the interleaved vertex layout."""
    chunks = []
    for poly in polys:
        pts, n, col, _lvl, fl = poly[:5]
        pts = np.asarray(pts, np.float32)
        k = len(pts)
        if k < 3:
            continue
        fan = _fans.get(k)
        if fan is None:
            fan = _fans[k] = np.array([[0, i, i + 1] for i in range(1, k - 1)], np.int32).ravel()
        v = np.zeros((k, STRIDE), np.float32)
        v[:, 0:3] = pts
        v[:, 3:6] = n
        mat = material_of(fl)
        c = srgb_to_linear(col)
        v[:, 6:9] = c * EMISSIVE_GAIN if mat == M_EMISSIVE else c
        if len(poly) > 5 and poly[5] is not None:
            v[:, 9:11] = poly[5]
        v[:, 11] = mat
        chunks.append(v[fan])
    return np.concatenate(chunks) if chunks else np.zeros((0, STRIDE), np.float32)


def flatten(parts) -> list:
    """gifengine parts [(anchor, [poly, ...]), ...] -> [poly, ...]"""
    return [p for _, polys in parts for p in polys]


# ════════════════════════════════════════════════════════════════════════════
# The sky: an HDRI prepared by tools/prepare_sky.py
# ════════════════════════════════════════════════════════════════════════════

SH_C = (0.282095, 0.488603, 1.092548, 0.315392, 0.546274)


def sh9(dirs: np.ndarray, radiance: np.ndarray, weights: np.ndarray) -> np.ndarray:
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    basis = np.stack([
        np.full_like(x, SH_C[0]), SH_C[1] * y, SH_C[1] * z, SH_C[1] * x,
        SH_C[2] * x * y, SH_C[2] * y * z, SH_C[3] * (3 * z * z - 1), SH_C[2] * x * z, SH_C[4] * (x * x - y * y),
    ], 1)
    return (basis[:, :, None] * (radiance * weights[:, None])[:, None, :]).sum(0)  # (9, 3)


@dataclass
class Sky:
    band: np.ndarray        # (h, w, 3) linear radiance of the visible band
    small: np.ndarray       # (64, 128, 3) full sphere, for lighting
    meta: dict
    sun_az: float           # where the sun is placed in the world (radians, 0 = +y, positive towards -x)

    @classmethod
    def load(cls, folder: Path, sun_az_deg: float) -> "Sky":
        meta = json.loads((folder / "sky.json").read_text())
        enc = np.asarray(Image.open(folder / "sky.jpg").convert("RGB"), np.float32) / 255.0
        e = np.clip(enc, 0, 0.995) ** 2.2
        band = e / (1 - e)
        small = np.load(folder / "sky-small.npy", allow_pickle=False).astype(np.float32)
        return cls(band, small, meta, math.radians(sun_az_deg))

    @property
    def u0(self) -> float:
        """Texture u for a world azimuth of 0."""
        return self.meta["sun_u"] - self.sun_az / (2 * math.pi)

    @property
    def to_sun(self) -> np.ndarray:
        el = math.radians(self.meta["sun_el"])
        return np.array([-math.sin(self.sun_az) * math.cos(el), math.cos(self.sun_az) * math.cos(el), math.sin(el)])

    @property
    def sun_irradiance(self) -> np.ndarray:
        return np.asarray(self.meta["sun_irradiance"], np.float32)

    def sh(self, ground_albedo=None) -> np.ndarray:
        h, w, _ = self.small.shape
        el = math.pi / 2 - (np.arange(h) + 0.5) / h * math.pi
        u = (np.arange(w) + 0.5) / w
        az = (u - self.u0) * 2 * math.pi
        EL, AZ = np.meshgrid(el, az, indexing="ij")
        dirs = np.stack([-np.sin(AZ) * np.cos(EL), np.cos(AZ) * np.cos(EL), np.sin(EL)], -1).reshape(-1, 3)
        dw = ((2 * math.pi / w) * (math.pi / h) * np.cos(EL)).reshape(-1)
        rad = self.small.reshape(-1, 3).copy()
        if ground_albedo is not None:  # our own sand under the horizon, lit by the sun and the sky
            below = dirs[:, 2] < 0
            up = sh9(dirs[~below], rad[~below], dw[~below])
            e_up = np.pi * SH_C[0] * up[0] * 2  # rough irradiance of the upper hemisphere
            e_sun = self.sun_irradiance * max(0.0, self.to_sun[2])
            rad[below] = np.asarray(ground_albedo, np.float32) / np.pi * (e_up * 0.5 + e_sun * 0.4)
        return sh9(dirs, rad, dw)


# ════════════════════════════════════════════════════════════════════════════
# Shaders
# ════════════════════════════════════════════════════════════════════════════

COMMON = """
#version 330
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) { float a = 0.5, s = 0.0; for (int i = 0; i < 4; i++) { s += a * noise(p); p = p * 2.03 + 17.0; a *= 0.5; } return s; }
"""

FULLSCREEN_VS = """
#version 330
in vec2 in_pos;
out vec2 vUV;
void main() { vUV = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

MESH_VS = """
#version 330
uniform mat4 uVP;
in vec3 in_pos; in vec3 in_nrm; in vec3 in_col; in vec2 in_uv; in float in_mat;
out vec3 vPos; out vec3 vNrm; out vec3 vCol; out vec2 vUV; flat out int vMat;
void main() {
    vPos = in_pos; vNrm = in_nrm; vCol = in_col; vUV = in_uv; vMat = int(in_mat + 0.5);
    gl_Position = uVP * vec4(in_pos, 1.0);
}
"""

SHADOW_FS = """
#version 330
uniform sampler2D uWall;
in vec3 vPos; in vec3 vNrm; in vec3 vCol; in vec2 vUV; flat in int vMat;
void main() { if (vMat == 2 && texture(uWall, vUV).a < 0.5) discard; }
"""

GBUF_FS = COMMON + """
uniform sampler2D uWall;
in vec3 vPos; in vec3 vNrm; in vec3 vCol; in vec2 vUV; flat in int vMat;
layout(location = 0) out vec4 oAlb;
layout(location = 1) out vec4 oNrm;
void main() {
    vec3 alb = vCol;
    vec3 n = normalize(vNrm);
    if (vMat == 2) {
        vec4 t = texture(uWall, vUV);
        if (t.a < 0.5) discard;
        alb = pow(t.rgb, vec3(2.2));
    } else if (vMat == 3) {  // sand: tone variation and wind ripples
        vec2 p = vPos.xy;
        alb *= 0.84 + 0.3 * (fbm(p * 0.3) * 0.6 + fbm(p * 2.5) * 0.4);
        float ph = dot(p, vec2(0.7, 3.1)) + fbm(p * 0.1) * 10.0;
        float amp = 0.12 * smoothstep(0.25, 0.65, fbm(p * 0.07 + 5.0));
        float fw = length(fwidth(p * 3.1));
        amp *= 1.0 - smoothstep(0.6, 2.0, fw);  // fade out before the ripples alias
        n = normalize(vec3(-vec2(0.7, 3.1) * cos(ph) * amp, 1.0));
    } else if (vMat == 5) {  // weathered wood
        alb *= 0.82 + 0.36 * noise(vec2(vPos.x * 0.7 + vPos.y * 0.7, vPos.z * 9.0));
    } else if (vMat == 6) {  // cactus: a little variation
        alb *= 0.85 + 0.3 * noise(vPos.xy * 3.0 + vPos.z * 4.0);
    }
    oAlb = vec4(alb, float(vMat));
    oNrm = vec4(n, 1.0);
}
"""

SSAO_FS = """
#version 330
uniform sampler2D uDepth;
uniform sampler2D uNrm;
uniform mat4 uProj; uniform mat4 uInvProj; uniform mat4 uView;
uniform vec3 uKernel[16];
uniform float uRadius;
in vec2 vUV;
out float oAO;
vec3 viewPos(vec2 uv) {
    vec4 p = uInvProj * vec4(uv * 2.0 - 1.0, texture(uDepth, uv).r * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}
float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
void main() {
    float d = texture(uDepth, vUV).r;
    if (d >= 1.0) { oAO = 1.0; return; }
    vec3 P = viewPos(vUV);
    vec3 N = normalize(mat3(uView) * texture(uNrm, vUV).xyz);
    float a = 6.2831853 * ign(gl_FragCoord.xy);
    vec3 r = vec3(cos(a), sin(a), 0.0);
    vec3 T = normalize(r - N * dot(r, N));
    mat3 TBN = mat3(T, cross(N, T), N);
    float radius = uRadius * clamp(-P.z / 12.0, 0.6, 3.0);
    float occ = 0.0;
    for (int i = 0; i < 16; i++) {
        vec3 s = P + TBN * uKernel[i] * radius;
        vec4 o = uProj * vec4(s, 1.0);
        vec2 suv = o.xy / o.w * 0.5 + 0.5;
        float sz = viewPos(suv).z;
        float range = smoothstep(0.0, 1.0, radius / max(abs(P.z - sz), 1e-4));
        occ += (sz >= s.z + 0.03 * radius ? 1.0 : 0.0) * range;
    }
    oAO = 1.0 - occ / 16.0;
}
"""

BLUR_AO_FS = """
#version 330
uniform sampler2D uAO;
uniform sampler2D uDepth;
uniform vec2 uTexel;
in vec2 vUV;
out float oAO;
void main() {
    float d0 = texture(uDepth, vUV).r;
    float sum = 0.0, wsum = 0.0;
    for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++) {
        vec2 uv = vUV + vec2(x, y) * uTexel;
        float w = 1.0 / (1.0 + 4000.0 * abs(texture(uDepth, uv).r - d0));
        sum += texture(uAO, uv).r * w; wsum += w;
    }
    oAO = sum / wsum;
}
"""

SKY_GLSL = """
uniform sampler2D uSky;
uniform float uSkyU0, uElTop, uElBottom;
uniform vec3 uToSun;
uniform vec3 uSunColor;     // sun irradiance
uniform vec3 uSkyTint;
uniform vec3 uSkyView;
uniform float uGlow;
vec2 skyUV(vec3 d) {
    float el = asin(clamp(d.z, -1.0, 1.0));
    float az = atan(-d.x, d.y);
    return vec2(fract(az / 6.2831853 + uSkyU0), (radians(uElTop) - el) / radians(uElTop - uElBottom));
}
vec3 skyRadiance(vec3 d, float lod) { return textureLod(uSky, skyUV(d), lod).rgb * uSkyTint; }
vec3 sunGlow(vec3 d) {
    float c = dot(d, uToSun);
    float ang = acos(clamp(c, -1.0, 1.0));
    vec3 col = uSunColor * (0.35 * exp(-ang / 0.03) + 0.06 * exp(-ang / 0.12));
    if (ang < 0.0105) col += uSunColor * 24.0;  // the disc itself
    return col;
}
"""

LIGHT_FS = COMMON + SKY_GLSL + """
uniform sampler2D uAlb;
uniform sampler2D uNrm;
uniform sampler2D uDepth;
uniform sampler2D uAO;
uniform sampler2DShadow uShadow;
uniform sampler2D uShadowRaw;
uniform mat4 uInvVP;
uniform vec3 uEye;
uniform mat4 uLightVP;
uniform vec2 uShadowTexel;
uniform float uShadowWorldTexel;
uniform float uLightRange;
uniform float uPenumbra;       // penumbra width per unit of distance to the occluder
uniform vec3 uSH[9];
uniform float uFogStart, uFogDensity, uFogMax;
uniform float uAmbientGain;
in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(location = 1) out float oDist;

const vec2 DISK[16] = vec2[](
    vec2(-0.94201624, -0.39906216), vec2(0.94558609, -0.76890725), vec2(-0.09418410, -0.92938870), vec2(0.34495938, 0.29387760),
    vec2(-0.91588581, 0.45771432), vec2(-0.81544232, -0.87912464), vec2(-0.38277543, 0.27676845), vec2(0.97484398, 0.75648379),
    vec2(0.44323325, -0.97511554), vec2(0.53742981, -0.47373420), vec2(-0.26496911, -0.41893023), vec2(0.79197514, 0.19090188),
    vec2(-0.24188840, 0.99706507), vec2(-0.81409955, 0.91437590), vec2(0.19984126, 0.78641367), vec2(0.14383161, -0.14100790));

vec3 shIrradiance(vec3 n) {
    const float c1 = 0.429043, c2 = 0.511664, c3 = 0.743125, c4 = 0.886227, c5 = 0.247708;
    return c1 * uSH[8] * (n.x * n.x - n.y * n.y) + c3 * uSH[6] * n.z * n.z + c4 * uSH[0] - c5 * uSH[6]
         + 2.0 * c1 * (uSH[4] * n.x * n.y + uSH[7] * n.x * n.z + uSH[5] * n.y * n.z)
         + 2.0 * c2 * (uSH[3] * n.x + uSH[1] * n.y + uSH[2] * n.z);
}

float sunShadow(vec3 P, vec3 N) {
    vec3 p = P + N * 0.03 + uToSun * 0.02;
    vec4 lp = uLightVP * vec4(p, 1.0);
    vec3 c = lp.xyz / lp.w * 0.5 + 0.5;
    if (c.x < 0.0 || c.y < 0.0 || c.x > 1.0 || c.y > 1.0 || c.z > 1.0) return 1.0;
    float a = 6.2831853 * ign(gl_FragCoord.xy);
    mat2 R = mat2(cos(a), sin(a), -sin(a), cos(a));
    // blocker search: how far away is whatever is in the way?
    float sum = 0.0, cnt = 0.0;
    for (int i = 0; i < 12; i++) {
        float d = texture(uShadowRaw, c.xy + R * DISK[i] * 20.0 * uShadowTexel).r;
        if (d < c.z - 0.0004) { sum += d; cnt += 1.0; }
    }
    if (cnt == 0.0) return 1.0;
    float dist = (c.z - sum / cnt) * uLightRange;
    float pen = clamp(dist * uPenumbra / uShadowWorldTexel, 0.75, 22.0);
    float lit = 0.0;
    for (int i = 0; i < 16; i++) lit += texture(uShadow, vec3(c.xy + R * DISK[i] * pen * uShadowTexel, c.z - 0.0003));
    return lit / 16.0;
}

void main() {
    float d = texture(uDepth, vUV).r;
    vec4 wp = uInvVP * vec4(vUV * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
    vec3 P = wp.xyz / wp.w;
    vec3 V = normalize(P - uEye);
    if (d >= 1.0) {
        oColor = vec4(skyRadiance(V, 0.0) * uSkyView + sunGlow(V) * uGlow, 1.0);
        oDist = 1e5;
        return;
    }
    vec4 ga = texture(uAlb, vUV);
    int mat = int(ga.a + 0.5);
    vec3 alb = ga.rgb;
    vec3 col;
    if (mat == 1) {
        col = alb;
    } else {
        vec3 N = normalize(texture(uNrm, vUV).xyz);
        float ao = texture(uAO, vUV).r;
        float ndl = dot(N, uToSun);
        float wrap = (mat == 6) ? 0.25 : 0.0;
        float diff = max((ndl + wrap) / (1.0 + wrap), 0.0);
        float sh = sunShadow(P, N);  // outside any branch: texture lookups need uniform control flow
        vec3 amb = shIrradiance(N) * uAmbientGain * ao;
        col = alb / 3.14159 * (uSunColor * diff * sh + amb);
        if (mat == 4) {  // metal: sun glint and a sky reflection
            vec3 H = normalize(uToSun - V);
            float spec = pow(max(dot(N, H), 0.0), 80.0) * 12.0;
            vec3 R = reflect(V, N);
            col = alb * 0.15 * amb + alb * (uSunColor * spec * sh * max(ndl, 0.0) + skyRadiance(R, 4.0) * 0.6 * ao);
        }
        // sunlit silhouette edges glow a little when we look towards the sun (cinematic, not physical)
        if (mat != 3 && mat != 2) {
            float rim = pow(1.0 - max(dot(N, -V), 0.0), 4.0) * pow(max(dot(V, uToSun), 0.0), 4.0);
            col += alb / 3.14159 * uSunColor * rim * sh * 0.5;
        }
    }
    float dist = length(P - uEye);
    float fog = uFogMax * (1.0 - exp(-max(dist - uFogStart, 0.0) * uFogDensity));
    vec3 fogCol = skyRadiance(normalize(vec3(V.xy, max(V.z, 0.015))), 5.0) * uSkyView + sunGlow(V) * uGlow * 0.08;
    oColor = vec4(mix(col, fogCol, fog), 1.0);
    oDist = dist;
}
"""

VOLUME_FS = COMMON + """
uniform sampler2D uDepth;
uniform sampler2DShadow uShadow;
uniform mat4 uInvVP;
uniform mat4 uLightVP;
uniform vec3 uEye;
uniform vec3 uToSun;
uniform vec3 uSunColor;
uniform vec3 uBoxMin, uBoxMax;
uniform float uDensity, uG, uHeight;
uniform vec4 uOccluder;   // x0, x1, z1 of the wall at y = 0: dust only hangs in its shadow
uniform float uOccluderOn;
in vec2 vUV;
out vec4 oScatter;
void main() {
    float d = texture(uDepth, vUV).r;
    vec4 wp = uInvVP * vec4(vUV * 2.0 - 1.0, min(d, 0.9999) * 2.0 - 1.0, 1.0);
    vec3 P = wp.xyz / wp.w;
    vec3 rd = normalize(P - uEye);
    float tEnd = d >= 1.0 ? 1e4 : length(P - uEye);
    vec3 inv = 1.0 / (rd + vec3(1e-6));
    vec3 t0 = (uBoxMin - uEye) * inv, t1 = (uBoxMax - uEye) * inv;
    vec3 tn = min(t0, t1), tf = max(t0, t1);
    float ta = max(max(tn.x, tn.y), max(tn.z, 0.0));
    float tb = min(min(tf.x, tf.y), min(tf.z, tEnd));
    if (tb <= ta) { oScatter = vec4(0.0); return; }
    const int N = 56;
    float dt = (tb - ta) / float(N);
    float j = ign(gl_FragCoord.xy);
    float acc = 0.0;
    for (int i = 0; i < N; i++) {
        vec3 p = uEye + rd * (ta + (float(i) + j) * dt);
        vec4 lp = uLightVP * vec4(p, 1.0);
        vec3 c = lp.xyz / lp.w * 0.5 + 0.5;
        float vis = texture(uShadow, vec3(c.xy, c.z - 0.0008));
        vec3 e = min(p - uBoxMin, uBoxMax - p);
        float fade = smoothstep(0.0, 4.0, min(e.x, e.y)) * smoothstep(0.0, 2.0, e.z + 2.0);
        if (uOccluderOn > 0.5) {  // where does this point's sun ray cross the wall plane?
            vec3 q = p + uToSun * (-p.y / uToSun.y);
            fade *= step(p.y, 0.0) * smoothstep(uOccluder.x - 0.5, uOccluder.x + 1.5, q.x)
                  * (1.0 - smoothstep(uOccluder.y - 1.5, uOccluder.y + 0.5, q.x))
                  * (1.0 - smoothstep(uOccluder.z - 0.6, uOccluder.z + 0.4, q.z));
        }
        acc += vis * exp(-max(p.z, 0.0) / uHeight) * fade;
    }
    acc *= dt * uDensity;
    float cosT = dot(rd, uToSun);
    float g = uG;
    float hg = (1.0 - g * g) / (12.566 * pow(1.0 + g * g - 2.0 * g * cosT, 1.5));
    oScatter = vec4(uSunColor * acc * (hg + 0.05), 1.0);
}
"""

BLUR_FS = """
#version 330
uniform sampler2D uSrc;
uniform vec2 uDir;
in vec2 vUV;
out vec4 oColor;
void main() {
    const float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec4 s = texture(uSrc, vUV) * w[0];
    for (int i = 1; i < 5; i++) {
        s += texture(uSrc, vUV + uDir * float(i)) * w[i];
        s += texture(uSrc, vUV - uDir * float(i)) * w[i];
    }
    oColor = s;
}
"""

PARTICLE_VS = """
#version 330
uniform mat4 uVP;
in vec2 in_corner;
in vec3 i_c; in vec3 i_u; in vec3 i_v; in vec4 i_col; in vec3 i_par;
out vec2 vQ; out vec4 vCol; out vec3 vWorld; flat out vec3 vPar; flat out vec3 vCenter;
void main() {
    vec3 p = i_c + i_u * in_corner.x + i_v * in_corner.y;
    vQ = in_corner; vCol = i_col; vPar = i_par; vWorld = p; vCenter = i_c;
    gl_Position = uVP * vec4(p, 1.0);
}
"""

PARTICLE_FS = """
#version 330
uniform sampler2D uDist;
uniform sampler2DShadow uShadow;
uniform mat4 uLightVP;
uniform vec2 uScreen;
uniform vec3 uEye;
uniform vec3 uSunColor;
uniform vec3 uAmbient;
in vec2 vQ; in vec4 vCol; in vec3 vWorld; flat in vec3 vPar; flat in vec3 vCenter;
out vec4 oColor;
void main() {
    float r = length(vQ);
    int shape = int(vPar.x + 0.5);
    float a;
    if (shape == 0) a = exp(-r * r * 3.5) * (1.0 - smoothstep(0.85, 1.0, r));                  // soft puff
    else if (shape == 1) a = exp(-pow((r - 0.78) / 0.1, 2.0));                                  // shock ring
    else if (shape == 2) a = exp(-r * r * 9.0) + 0.6 * exp(-abs(vQ.y) * 14.0 - vQ.x * vQ.x * 2.5)
                             + 0.6 * exp(-abs(vQ.x) * 14.0 - vQ.y * vQ.y * 2.5);                  // flash
    else if (shape == 3) a = exp(-vQ.y * vQ.y * 7.0) * (1.0 - smoothstep(0.55, 1.0, abs(vQ.x))); // streak
    else a = 1.0 - smoothstep(0.8, 1.0, r);                                                     // disc
    float scene = texture(uDist, gl_FragCoord.xy / uScreen).r;
    a *= clamp((scene - distance(vWorld, uEye)) / 0.25, 0.0, 1.0);
    vec3 col = vCol.rgb;
    if (vPar.y > 0.5) {  // lit: dust and smoke
        vec4 lp = uLightVP * vec4(vCenter, 1.0);
        vec3 c = lp.xyz / lp.w * 0.5 + 0.5;
        float vis = texture(uShadow, vec3(c.xy, c.z - 0.002));
        col = vCol.rgb / 3.14159 * (uAmbient + uSunColor * vis * 0.6);
    }
    float alpha = clamp(a * vCol.a, 0.0, 1.0);
    oColor = vec4(col * alpha, vPar.z > 0.5 ? 0.0 : alpha);
}
"""

DOWN_FS = """
#version 330
uniform sampler2D uSrc;
uniform sampler2D uAdd;
uniform vec2 uTexel;
uniform float uThreshold;
uniform int uFirst;
in vec2 vUV;
out vec4 oColor;
void main() {
    vec2 t = uTexel;
    vec3 c = texture(uSrc, vUV).rgb * 0.5
           + (texture(uSrc, vUV + vec2(-t.x, -t.y)).rgb + texture(uSrc, vUV + vec2(t.x, -t.y)).rgb
           + texture(uSrc, vUV + vec2(-t.x, t.y)).rgb + texture(uSrc, vUV + vec2(t.x, t.y)).rgb) * 0.125;
    if (uFirst == 1) {
        c += texture(uAdd, vUV).rgb;
        float l = max(max(c.r, c.g), c.b);
        c *= max(l - uThreshold, 0.0) / max(l, 1e-4);
        c = min(c, vec3(400.0));
    }
    oColor = vec4(c, 1.0);
}
"""

UP_FS = """
#version 330
uniform sampler2D uSrc;
uniform vec2 uTexel;
in vec2 vUV;
out vec4 oColor;
void main() {
    vec2 t = uTexel;
    vec3 c = texture(uSrc, vUV).rgb * 4.0
           + (texture(uSrc, vUV + vec2(t.x, 0)).rgb + texture(uSrc, vUV - vec2(t.x, 0)).rgb
           + texture(uSrc, vUV + vec2(0, t.y)).rgb + texture(uSrc, vUV - vec2(0, t.y)).rgb) * 2.0
           + texture(uSrc, vUV + t).rgb + texture(uSrc, vUV - t).rgb
           + texture(uSrc, vUV + vec2(t.x, -t.y)).rgb + texture(uSrc, vUV + vec2(-t.x, t.y)).rgb;
    oColor = vec4(c / 16.0, 1.0);
}
"""

COMPOSITE_FS = """
#version 330
uniform sampler2D uHDR;
uniform sampler2D uScatter;
uniform sampler2D uBloom;
uniform float uExposure, uBloomStrength, uSaturation, uContrast, uVignette;
uniform vec3 uLift, uGain;
in vec2 vUV;
out vec4 oColor;
vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
void main() {
    vec3 c = texture(uHDR, vUV).rgb + texture(uScatter, vUV).rgb;
    c += texture(uBloom, vUV).rgb * uBloomStrength;
    c *= uExposure;
    c = aces(c);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3(l), c, uSaturation), 0.0);
    c = pow(c, vec3(1.0 / 2.2));
    c = clamp((c - 0.5) * uContrast + 0.5, 0.0, 1.0);
    c = c * uGain + uLift * (1.0 - c);
    vec2 q = vUV - 0.5;
    c *= 1.0 - uVignette * dot(q, q) * 2.2;
    oColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""


# ════════════════════════════════════════════════════════════════════════════
# Renderer
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class Grade:
    exposure: float = 1.0
    sky_view: tuple = (1.0, 1.0, 1.0)  # gain of the visible sky only, not of the light it gives
    glow: float = 1.0           # sun disc and halo
    sun: float = 1.0            # key light gain (artistic: golden hour wants more contrast than physics)
    bloom: float = 0.06
    bloom_threshold: float = 1.2
    saturation: float = 1.1
    contrast: float = 1.05
    vignette: float = 0.35
    lift: tuple = (0.0, 0.0, 0.0)
    gain: tuple = (1.0, 1.0, 1.0)
    sky_tint: tuple = (1.0, 1.0, 1.0)
    ambient: float = 1.0
    fog_start: float = 40.0
    fog_density: float = 0.004
    fog_max: float = 0.85
    haze_density: float = 0.05
    haze_g: float = 0.72
    haze_height: float = 4.0
    penumbra: float = 0.02


@dataclass
class Particle:
    """A camera-facing (or oriented) quad: center, half-axes u/v, linear color, alpha,
    shape (0 puff, 1 ring, 2 flash, 3 streak, 4 disc), lit by the sun, additive."""
    center: np.ndarray
    u: np.ndarray
    v: np.ndarray
    color: tuple
    alpha: float = 1.0
    shape: int = 0
    lit: bool = False
    additive: bool = False


def create_context() -> moderngl.Context:
    errors = []
    versioned = {"backend": "egl", "libgl": "libGL.so.1", "libegl": "libEGL.so.1"}  # without -dev packages
    for kwargs in (versioned, {"backend": "egl"}, {}):
        try:
            return moderngl.create_context(standalone=True, require=330, **kwargs)
        except Exception as err:  # noqa: BLE001 - try the next backend
            errors.append(f"{kwargs or 'default'}: {err}")
    raise RuntimeError("no OpenGL 3.3 context (on Linux: apt install libgl1 libegl1 libgl1-mesa-dri)\n  " + "\n  ".join(errors))


def look_at(eye, f, r, u) -> np.ndarray:
    V = np.eye(4)
    V[0, :3], V[1, :3], V[2, :3] = r, u, -f
    V[:3, 3] = -V[:3, :3] @ eye
    return V


def perspective(fovy: float, aspect: float, near: float, far: float) -> np.ndarray:
    t = 1 / math.tan(fovy / 2)
    P = np.zeros((4, 4))
    P[0, 0], P[1, 1] = t / aspect, t
    P[2, 2], P[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    P[3, 2] = -1
    return P


def ortho(l, r, b, t, n, f) -> np.ndarray:
    O = np.eye(4)
    O[0, 0], O[1, 1], O[2, 2] = 2 / (r - l), 2 / (t - b), -2 / (f - n)
    O[:3, 3] = -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)
    return O


def mat_bytes(M) -> bytes:
    return np.asarray(M, np.float32).T.tobytes()


class Renderer:
    NEAR, FAR = 0.3, 4000.0

    def __init__(self, width: int, height: int, sky: Sky, shadow_box, volume_box, grade: Grade | None = None,
                 ground_albedo=(0.45, 0.32, 0.22), occluder=None):
        self.W, self.H = width, height
        self.sky, self.grade = sky, grade or Grade()
        self.ctx = ctx = create_context()
        self.volume_box = np.asarray(volume_box, np.float32)
        self.occluder = occluder  # (x0, x1, z1): a wall in the y = 0 plane whose shadow holds the dust
        self.to_sun = sky.to_sun.astype(np.float32)
        self.sun = sky.sun_irradiance * self.grade.sun
        self.sh = (sky.sh(ground_albedo) * np.asarray(self.grade.sky_tint, np.float32)).astype(np.float32)

        prog = ctx.program
        self.p_shadow = prog(vertex_shader=MESH_VS, fragment_shader=SHADOW_FS)
        self.p_gbuf = prog(vertex_shader=MESH_VS, fragment_shader=GBUF_FS)
        self.p_ssao = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=SSAO_FS)
        self.p_aoblur = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=BLUR_AO_FS)
        self.p_light = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=LIGHT_FS)
        self.p_volume = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=VOLUME_FS)
        self.p_blur = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=BLUR_FS)
        self.p_particle = prog(vertex_shader=PARTICLE_VS, fragment_shader=PARTICLE_FS)
        self.p_down = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=DOWN_FS)
        self.p_up = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=UP_FS)
        self.p_comp = prog(vertex_shader=FULLSCREEN_VS, fragment_shader=COMPOSITE_FS)

        quad = ctx.buffer(np.array([-1, -1, 3, -1, -1, 3], np.float32).tobytes())
        self.fs = {p: ctx.vertex_array(p, [(quad, "2f", "in_pos")])
                   for p in (self.p_ssao, self.p_aoblur, self.p_light, self.p_volume, self.p_blur, self.p_down, self.p_up, self.p_comp)}

        # sky texture with mipmaps (blurred lookups give the fog its color)
        band = np.ascontiguousarray(sky.band.astype(np.float16))
        self.t_sky = ctx.texture((band.shape[1], band.shape[0]), 3, band.tobytes(), dtype="f2")
        self.t_sky.repeat_x, self.t_sky.repeat_y = True, False
        self.t_sky.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.t_sky.build_mipmaps()

        # shadow map fitted to the region of interest
        self._fit_shadow(np.asarray(shadow_box, np.float64))
        self.t_shadow = ctx.depth_texture(self.shadow_size)
        self.t_shadow.compare_func = ""
        self.t_shadow.repeat_x = self.t_shadow.repeat_y = False
        self.fb_shadow = ctx.framebuffer(depth_attachment=self.t_shadow)
        self.s_shadow = ctx.sampler(texture=self.t_shadow, compare_func="<=", repeat_x=False, repeat_y=False,
                                    filter=(moderngl.LINEAR, moderngl.LINEAR))

        W, H = width, height
        self.t_alb = ctx.texture((W, H), 4, dtype="f2")
        self.t_nrm = ctx.texture((W, H), 4, dtype="f2")
        self.t_depth = ctx.depth_texture((W, H))
        self.t_depth.compare_func = ""
        for t in (self.t_alb, self.t_nrm, self.t_depth):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
            t.repeat_x = t.repeat_y = False
        self.fb_gbuf = ctx.framebuffer([self.t_alb, self.t_nrm], self.t_depth)
        self.t_ao = ctx.texture((W, H), 1, dtype="f2")
        self.t_ao2 = ctx.texture((W, H), 1, dtype="f2")
        self.fb_ao, self.fb_ao2 = ctx.framebuffer([self.t_ao]), ctx.framebuffer([self.t_ao2])
        self.t_hdr = ctx.texture((W, H), 4, dtype="f2")
        self.t_dist = ctx.texture((W, H), 1, dtype="f4")
        self.t_dist.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.fb_light = ctx.framebuffer([self.t_hdr, self.t_dist])  # no depth: the pass samples it
        self.fb_hdr = ctx.framebuffer([self.t_hdr], self.t_depth)
        hw, hh = W // 2, H // 2
        self.t_vol = [ctx.texture((hw, hh), 4, dtype="f2") for _ in range(2)]
        for t in self.t_vol:
            t.repeat_x = t.repeat_y = False
        self.fb_vol = [ctx.framebuffer([t]) for t in self.t_vol]
        self.bloom = []
        bw, bh = W, H
        for _ in range(6):
            bw, bh = max(1, bw // 2), max(1, bh // 2)
            t = ctx.texture((bw, bh), 4, dtype="f2")
            t.repeat_x = t.repeat_y = False
            self.bloom.append((t, ctx.framebuffer([t])))
        self.t_out = ctx.texture((W, H), 3)
        self.fb_out = ctx.framebuffer([self.t_out])

        rng = np.random.default_rng(3)
        kernel = []
        for i in range(16):
            v = rng.normal(size=3)
            v[2] = abs(v[2]) + 0.1
            v = v / np.linalg.norm(v) * rng.uniform(0.2, 1.0) * (0.3 + 0.7 * ((i + 1) / 16) ** 2)
            kernel.append(v)
        self.kernel = np.array(kernel, np.float32)

        self.t_wall = ctx.texture((4, 4), 4, b"\xff" * 64)
        self.static_vbo = None
        self.static_vaos = None
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], np.float32)
        self.corner_vbo = ctx.buffer(corners.tobytes())

    # ── setup ────────────────────────────────────────────────────────────────
    def _fit_shadow(self, box):
        lo, hi = box
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        d = -self.to_sun.astype(np.float64)
        r = ge.unit(np.cross(d, (0, 0, 1)))
        u = np.cross(r, d)
        center = corners.mean(0)
        eye = center - d * 200
        V = look_at(eye, d, r, u)
        pc = (V @ np.c_[corners, np.ones(8)].T).T[:, :3]
        (x0, y0, z0), (x1, y1, z1) = pc.min(0), pc.max(0)
        n, f = -z1 - 5, -z0 + 5
        self.light_vp = ortho(x0, x1, y0, y1, n, f) @ V
        self.light_range = f - n
        ext_x, ext_y = x1 - x0, y1 - y0
        big = 4096
        sw = big if ext_x >= ext_y else max(256, int(big * ext_x / ext_y))
        sh = big if ext_y > ext_x else max(256, int(big * ext_y / ext_x))
        self.shadow_size = (sw, sh)
        self.shadow_world_texel = max(ext_x / sw, ext_y / sh)

    def set_static(self, polys):
        data = polys_to_vertices(polys)
        self.static_vbo = self.ctx.buffer(data.tobytes())
        self.static_vaos = self._vaos(self.static_vbo)

    def _vaos(self, vbo):
        fmt = (vbo, "3f 3f 3f 2f 1f", "in_pos", "in_nrm", "in_col", "in_uv", "in_mat")
        return (self.ctx.vertex_array(self.p_shadow, [fmt], skip_errors=True),
                self.ctx.vertex_array(self.p_gbuf, [fmt], skip_errors=True))

    def set_wall(self, img: Image.Image, uv_aspect=None):
        img = img.convert("RGBA")
        if self.t_wall.size != img.size:
            self.t_wall.release()
            self.t_wall = self.ctx.texture(img.size, 4)
            self.t_wall.repeat_x = self.t_wall.repeat_y = False
            self.t_wall.anisotropy = 8.0
            self.t_wall.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.t_wall.write(img.tobytes())
        self.t_wall.build_mipmaps()

    # ── per frame ────────────────────────────────────────────────────────────
    @staticmethod
    def _set(prog, **values):
        for k, v in values.items():
            if k not in prog:
                continue
            if isinstance(v, (bytes, bytearray)):
                prog[k].write(v)
            else:
                prog[k].value = v

    def render(self, cam: ge.Camera, polys, particles: list[Particle]) -> Image.Image:
        ctx, g = self.ctx, self.grade
        W, H = self.W, self.H
        V = look_at(cam.eye, cam.f, cam.r, cam.u)
        fovy = 2 * math.atan((cam.h / 2) / cam.focal)
        P = perspective(fovy, W / H, self.NEAR, self.FAR)
        VP = P @ V
        inv_vp = np.linalg.inv(VP)
        sun = tuple(float(c) for c in self.sun)
        to_sun = tuple(float(c) for c in self.to_sun)
        eye = tuple(float(c) for c in cam.eye)

        dyn = polys_to_vertices(polys)
        dyn_vbo = ctx.buffer(dyn.tobytes()) if len(dyn) else None
        dyn_vaos = self._vaos(dyn_vbo) if dyn_vbo else None
        self.t_wall.use(0)

        # 1. shadow map
        self.fb_shadow.use()
        self.fb_shadow.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE)
        ctx.polygon_offset = (1.5, 3.0)
        self._set(self.p_shadow, uVP=mat_bytes(self.light_vp), uWall=0)
        for vaos in (self.static_vaos, dyn_vaos):
            if vaos:
                vaos[0].render(moderngl.TRIANGLES)
        ctx.polygon_offset = (0.0, 0.0)

        # 2. G-buffer
        self.fb_gbuf.use()
        self.fb_gbuf.clear(0, 0, 0, 0, depth=1.0)
        self._set(self.p_gbuf, uVP=mat_bytes(VP), uWall=0)
        for vaos in (self.static_vaos, dyn_vaos):
            if vaos:
                vaos[1].render(moderngl.TRIANGLES)
        ctx.disable(moderngl.DEPTH_TEST)

        # 3. SSAO
        self.t_depth.use(1)
        self.t_nrm.use(2)
        self.fb_ao.use()
        self._set(self.p_ssao, uDepth=1, uNrm=2, uProj=mat_bytes(P), uInvProj=mat_bytes(np.linalg.inv(P)),
                  uView=mat_bytes(V), uKernel=self.kernel.tobytes(), uRadius=0.45)
        self.fs[self.p_ssao].render(moderngl.TRIANGLES)
        self.t_ao.use(3)
        self.fb_ao2.use()
        self._set(self.p_aoblur, uAO=3, uDepth=1, uTexel=(1 / W, 1 / H))
        self.fs[self.p_aoblur].render(moderngl.TRIANGLES)

        # 4. lighting
        self.t_alb.use(0)
        self.t_ao2.use(3)
        self.s_shadow.use(4)
        self.t_shadow.use(5)
        self.t_sky.use(6)
        sky_uniforms = dict(uSky=6, uSkyU0=float(self.sky.u0), uElTop=float(self.sky.meta["el_top"]),
                            uElBottom=float(self.sky.meta["el_bottom"]), uToSun=to_sun, uSunColor=sun,
                            uSkyTint=tuple(g.sky_tint), uSkyView=tuple(g.sky_view), uGlow=g.glow)
        self.fb_light.use()
        self._set(self.p_light, uAlb=0, uDepth=1, uNrm=2, uAO=3, uShadow=4, uShadowRaw=5, **sky_uniforms,
                  uInvVP=mat_bytes(inv_vp), uEye=eye, uLightVP=mat_bytes(self.light_vp),
                  uShadowTexel=(1 / self.shadow_size[0], 1 / self.shadow_size[1]),
                  uShadowWorldTexel=float(self.shadow_world_texel), uLightRange=float(self.light_range),
                  uPenumbra=g.penumbra, uSH=self.sh.tobytes(), uFogStart=g.fog_start, uFogDensity=g.fog_density,
                  uFogMax=g.fog_max, uAmbientGain=g.ambient)
        self.fs[self.p_light].render(moderngl.TRIANGLES)
        self.s_shadow.clear(4)

        # 5. volumetric sunlight at half resolution, then blurred
        hw, hh = W // 2, H // 2
        self.s_shadow.use(4)
        self.fb_vol[0].use()
        self._set(self.p_volume, uDepth=1, uShadow=4, uInvVP=mat_bytes(inv_vp), uLightVP=mat_bytes(self.light_vp),
                  uEye=eye, uToSun=to_sun, uSunColor=sun, uBoxMin=tuple(map(float, self.volume_box[0])),
                  uBoxMax=tuple(map(float, self.volume_box[1])), uDensity=g.haze_density, uG=g.haze_g,
                  uHeight=g.haze_height, uOccluderOn=float(self.occluder is not None),
                  uOccluder=(*map(float, self.occluder or (0, 0, 0)), 0.0))
        self.fs[self.p_volume].render(moderngl.TRIANGLES)
        for src, dst, direction in ((0, 1, (1.5 / hw, 0)), (1, 0, (0, 1.5 / hh))):
            self.t_vol[src].use(7)
            self.fb_vol[dst].use()
            self._set(self.p_blur, uSrc=7, uDir=direction)
            self.fs[self.p_blur].render(moderngl.TRIANGLES)

        # 6. particles over the lit scene (depth-tested, premultiplied alpha / additive)
        if particles:
            pv = particles_to_instances(particles, cam.eye)
            ibuf = ctx.buffer(pv.tobytes())
            vao = ctx.vertex_array(self.p_particle, [(self.corner_vbo, "2f", "in_corner"),
                                                     (ibuf, "3f 3f 3f 4f 3f/i", "i_c", "i_u", "i_v", "i_col", "i_par")],
                                   skip_errors=True)
            self.fb_hdr.use()
            ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
            ctx.depth_mask = False
            ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
            self.t_dist.use(8)
            amb = self.sh[0] * SH_C[0] * math.pi * 2
            self._set(self.p_particle, uVP=mat_bytes(VP), uDist=8, uShadow=4, uLightVP=mat_bytes(self.light_vp),
                      uScreen=(float(W), float(H)), uEye=eye, uSunColor=sun, uAmbient=tuple(float(c) for c in amb))
            vao.render(moderngl.TRIANGLES, instances=len(particles))
            ctx.depth_mask = True
            ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
            vao.release()
            ibuf.release()
        self.s_shadow.clear(4)

        # 7. bloom: threshold + downsample chain, then upsample and accumulate
        src, first = self.t_hdr, 1
        for t, fb in self.bloom:
            src.use(9)
            self.t_vol[0].use(10)
            fb.use()
            self._set(self.p_down, uSrc=9, uAdd=10, uTexel=(1 / src.size[0], 1 / src.size[1]),
                      uThreshold=g.bloom_threshold, uFirst=first)
            self.fs[self.p_down].render(moderngl.TRIANGLES)
            src, first = t, 0
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        for (t_small, _), (_, fb_big) in zip(self.bloom[::-1], self.bloom[-2::-1]):
            t_small.use(9)
            fb_big.use()
            self._set(self.p_up, uSrc=9, uTexel=(1 / t_small.size[0], 1 / t_small.size[1]))
            self.fs[self.p_up].render(moderngl.TRIANGLES)
        ctx.disable(moderngl.BLEND)

        # 8. composite + tonemap
        self.t_hdr.use(0)
        self.t_vol[0].use(1)
        self.bloom[0][0].use(2)
        self.fb_out.use()
        self._set(self.p_comp, uHDR=0, uScatter=1, uBloom=2, uExposure=g.exposure, uBloomStrength=g.bloom,
                  uSaturation=g.saturation, uContrast=g.contrast, uVignette=g.vignette, uLift=tuple(g.lift),
                  uGain=tuple(g.gain))
        self.fs[self.p_comp].render(moderngl.TRIANGLES)
        data = self.fb_out.read(components=3, alignment=1)
        if dyn_vbo:
            for v in dyn_vaos:
                v.release()
            dyn_vbo.release()
        img = np.frombuffer(data, np.uint8).reshape(H, W, 3)[::-1]
        return Image.fromarray(np.ascontiguousarray(img))


def particles_to_instances(particles: list[Particle], eye) -> np.ndarray:
    # back to front, so alpha blending composes correctly
    eye = np.asarray(eye, float)
    order = sorted(range(len(particles)), key=lambda i: -float(np.linalg.norm(np.asarray(particles[i].center) - eye)))
    out = np.zeros((len(particles), 16), np.float32)
    for row, i in enumerate(order):
        p = particles[i]
        out[row, 0:3] = p.center
        out[row, 3:6] = p.u
        out[row, 6:9] = p.v
        out[row, 9:12] = p.color
        out[row, 12] = p.alpha
        out[row, 13:16] = (p.shape, float(p.lit), float(p.additive))
    return out


def billboard_axes(cam: ge.Camera, radius: float, spin: float = 0.0, stretch: float = 1.0):
    c, s = math.cos(spin), math.sin(spin)
    u = (c * cam.r + s * cam.u) * radius * stretch
    v = (-s * cam.r + c * cam.u) * radius
    return u, v
