"""
Portrait retouch v4 - brighter skin, highlights protected (no blown shirt).
"""
import numpy as np
from PIL import Image, ImageFilter
import sys

WD = r"C:\Users\Zxcvb\OneDrive\Документы\deepseek-harness\default-workspace\photo-edit"
SRC = WD + r"\portrait-original.jpg"

import retouch3 as R


def tone_safe(a, gamma=0.78, shoulder=1.05, contrast=0.18, protect=0.82):
    """Brighten mostly through gamma (never clips), then a highlight-protected S-curve."""
    x = np.clip(a, 0, 1) ** gamma
    x = 1 - (1 - x) ** shoulder
    s = R.smoothstep(x)
    w = 1 - R.smoothstep((x - protect) / (1 - protect))     # 1 in mids/shadow, 0 at white
    x = x + (s - x) * contrast * w
    return np.clip(x, 0, 1)


def retouch(im, eyes=(), smooth=0.42, even=0.30, under=0.10, lift=0.11,
            gamma=0.78, shoulder=1.05, contrast=0.18, protect=0.82,
            sat=1.08, warmth=0.008, sharp=0.35):
    a = R.white_balance(R.to_arr(im))
    m = R.skin_mask(a)
    a = R.skin_smooth(a, m, strength=smooth)
    a = R.chroma_even(a, m, amount=0.55, radius=5)
    a = R.even_skin(a, m, amount=even, radius=16)
    a = R.under_eye_lift(a, m, amount=under)
    a = R.skin_tone(a, m)
    a = R.eye_enhance(a, eyes, amount=0.35)
    a = tone_safe(a, gamma, shoulder, contrast, protect)
    a = R.colour(a, sat, warmth)
    a = R.sharpen(a, sharp, 1.0)
    return R.to_img(a)


if __name__ == "__main__":
    src = Image.open(SRC).convert("RGB")
    a0 = R.to_arr(src)
    m0 = R.skin_mask(a0) > 0.5
    y0 = R.luma(a0)
    print("orig skin mean %.4f  shirt hl clip %.2f%%" % (
        y0[m0].mean(), 100 * (y0[(y0 > 0.85) & ~m0 & (np.indices(y0.shape)[0] > 480)] >= 0.999).mean()))

    variants = {
        "a": dict(gamma=0.78, shoulder=1.05, contrast=0.18),
        "b": dict(gamma=0.74, shoulder=1.06, contrast=0.20),
        "c": dict(gamma=0.82, shoulder=1.04, contrast=0.16),
    }
    for name, kw in variants.items():
        out = retouch(src, eyes=R.EYES, **kw)
        p = WD + r"\v4-%s.jpg" % name
        out.save(p, quality=96, subsampling=0)
        b = R.to_arr(out)
        y = R.luma(b)
        shirt = (y > 0.85) & ~m0 & (np.indices(y.shape)[0] > 480)
        sk = (y[m0] >= 0.999).mean() * 100
        print("  v4-%s skin mean %.4f  skin clip %.2f%%  shirt clip %.2f%%" % (
            name, y[m0].mean(), sk, 100 * (y[shirt] >= 0.999).mean()))
