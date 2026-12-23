#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pillow>=10.1", "opencv-python-headless>=4.8"]
# ///
"""
One-off: turn a Poly Haven HDRI into the compact sky assets the renderer loads.

    uv run tools/prepare_sky.py goegap_road

Writes assets/sky.jpg (the visible band of the panorama, HDR squeezed into 8 bits),
assets/sky-small.npy (a tiny full-sphere copy for image-based lighting) and
assets/sky.json (the sun, which is cut out of both and becomes the shadow-casting
light, plus the numbers needed to decode the JPEG). Poly Haven assets are CC0.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

EL_TOP, EL_BOTTOM = 75.0, -12.0   # the part of the sky the cameras can see
WIDTH = 4096


def area_weights(h: int, w: int) -> np.ndarray:
    theta = (np.arange(h) + 0.5) / h * math.pi
    return ((2 * math.pi / w) * (math.pi / h) * np.sin(theta))[:, None]


def main():
    asset = sys.argv[1] if len(sys.argv) > 1 else "goegap_road"
    out = Path(__file__).resolve().parent.parent / "assets"
    out.mkdir(exist_ok=True)
    cache = Path("/tmp") / f"{asset}_4k.hdr"
    if not cache.exists():
        req = urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers={"User-Agent": "sky-prep/1.0"})
        url = json.load(urllib.request.urlopen(req))["hdri"]["4k"]["hdr"]["url"]
        req = urllib.request.Request(url, headers={"User-Agent": "sky-prep/1.0"})
        cache.write_bytes(urllib.request.urlopen(req).read())
    hdr = cv2.imread(str(cache), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
    h, w, _ = hdr.shape
    lum = hdr @ np.array([0.2126, 0.7152, 0.0722], np.float32)

    # The sun: everything far brighter than the sky around it.
    blurred = cv2.GaussianBlur(lum, (0, 0), 3)
    sy, sx = np.unravel_index(np.argmax(blurred), blurred.shape)
    sun_u, sun_el = (sx + 0.5) / w, 90 - (sy + 0.5) / h * 180
    yy, xx = np.mgrid[0:h, 0:w]
    near_sun = (np.abs(yy - sy) < h * 0.04) & (np.minimum(np.abs(xx - sx), w - np.abs(xx - sx)) < w * 0.04)
    ring = near_sun & (np.abs(yy - sy) > h * 0.025)
    sky_level = float(np.median(lum[ring]))
    mask = near_sun & (lum > sky_level * 4)
    dw = area_weights(h, w)
    sun_irr = (hdr * mask[..., None] * dw[..., None]).sum((0, 1))
    sun_radius = math.sqrt(float((mask * dw).sum()) / math.pi)
    clamp = np.minimum(1.0, sky_level * 4 / np.maximum(lum, 1e-6))
    sky = hdr * np.where(mask, clamp, 1.0)[..., None]

    # Scale so that the sky away from the sun sits around 1.0.
    upper = sky[: h // 2]
    scale = 1.0 / float(np.median(upper @ np.array([0.2126, 0.7152, 0.0722], np.float32)))
    sky *= scale

    # The visible band, HDR squeezed into 8 bits: e = (x / (1 + x)) ** (1 / 2.2).
    r0 = int((90 - EL_TOP) / 180 * h)
    r1 = int((90 - EL_BOTTOM) / 180 * h)
    band = cv2.resize(sky[r0:r1], (WIDTH, round((r1 - r0) * WIDTH / w)), interpolation=cv2.INTER_AREA)
    enc = (band / (1 + band)) ** (1 / 2.2)
    Image.fromarray((np.clip(enc, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out / "sky.jpg", quality=93, subsampling=0)

    small = cv2.resize(sky, (128, 64), interpolation=cv2.INTER_AREA).astype(np.float16)
    np.save(out / "sky-small.npy", small)

    meta = {
        "source": f"Poly Haven, '{asset}' (CC0): https://polyhaven.com/a/{asset}",
        "encoding": "jpg: e = (x / (1 + x)) ** (1 / 2.2); rows span el_top..el_bottom, columns 0..360 deg",
        "el_top": EL_TOP, "el_bottom": EL_BOTTOM,
        "sun_u": round(float(sun_u), 5), "sun_el": round(float(sun_el), 3),
        "sun_irradiance": [round(float(c * scale), 4) for c in sun_irr],
        "sun_radius_deg": round(math.degrees(sun_radius), 3),
    }
    (out / "sky.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(f"sky.jpg {(out / 'sky.jpg').stat().st_size / 1e6:.2f} MB, sky level {sky_level:.1f}, scale {scale:.4f}")


if __name__ == "__main__":
    main()
