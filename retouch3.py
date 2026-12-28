"""
Portrait retouch v3 - final candidate.
Brighter, even, fresh skin; keeps real texture and facial structure.
"""
import numpy as np
from PIL import Image, ImageFilter

WD = r"C:\Users\Zxcvb\OneDrive\Документы\deepseek-harness\default-workspace\photo-edit"
SRC = WD + r"\portrait-original.jpg"


def to_arr(im):
    return np.asarray(im).astype(np.float32) / 255.0


def to_img(a):
    return Image.fromarray(np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8))


def gblur(a, r):
    return to_arr(to_img(a).filter(ImageFilter.GaussianBlur(r)))


def blur_mask(m, r):
    im = Image.fromarray(np.clip(m * 255.0, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r))).astype(np.float32) / 255.0


def morph(m, size, op):
    im = Image.fromarray(np.clip(m * 255.0, 0, 255).astype(np.uint8))
    f = ImageFilter.MaxFilter(size) if op == "max" else ImageFilter.MinFilter(size)
    return np.asarray(im.filter(f)).astype(np.float32) / 255.0


def luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def white_balance(a, strength=0.6):
    h, w, _ = a.shape
    m = np.zeros((h, w), bool)
    ry, rx = int(h * 0.06), int(w * 0.06)
    m[:ry, :] = True; m[-ry:, :] = True; m[:, :rx] = True; m[:, -rx:] = True
    mn, mx = a.min(axis=2), a.max(axis=2)
    sel = a[m & (mn > 0.72) & ((mx - mn) < 0.10)]
    if len(sel) < 100:
        return a
    means = sel.mean(axis=0)
    gains = np.clip(1.0 + (means.mean() / np.maximum(means, 1e-6) - 1.0) * strength, 0.92, 1.10)
    return np.clip(a * gains[None, None, :], 0, 1)


def skin_mask(a):
    r, g, b = a[..., 0] * 255, a[..., 1] * 255, a[..., 2] * 255
    y = luma(a)
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    m = ((cb >= 76) & (cb <= 132) & (cr >= 130) & (cr <= 182) & (y > 0.18)).astype(np.float32)
    m = morph(m, 7, "max"); m = morph(m, 7, "min")
    m = morph(m, 5, "min"); m = morph(m, 5, "max")
    m = (blur_mask(m, 5) > 0.45).astype(np.float32)
    return blur_mask(m, 3)


def skin_smooth(a, m, strength, radius=3.6, spike_t=0.022):
    y = luma(a)
    keep = smoothstep((y - 0.30) / 0.28)
    w = np.clip(m * (0.35 + 0.65 * keep), 0, 1) * strength
    big = gblur(a, radius)
    d = a - big
    ad = np.abs(d)
    d2 = np.sign(d) * np.where(ad < spike_t, ad, spike_t + (ad - spike_t) * 0.45)
    sm = big + d2
    return np.clip(a * (1 - w[..., None]) + sm * w[..., None], 0, 1)


def chroma_even(a, m, amount=0.55, radius=5):
    y = luma(a)[..., None]
    cb = gblur(a - y, radius)
    w = np.clip(m * amount, 0, 1)[..., None]
    return np.clip(a * (1 - w) + (y + cb) * w, 0, 1)


def even_skin(a, m, amount=0.30, radius=16):
    """Lift areas that are darker than the local skin average (blotches, shadows)."""
    y = luma(a)
    num = gblur(y * m, radius)
    den = np.maximum(gblur(m, radius), 1e-4)
    local = num / den
    deficit = np.clip(local - y, 0, 1)
    lift = (m * amount * deficit)[..., None]
    return np.clip(a + lift * (1 - a), 0, 1)


def under_eye_lift(a, m, amount=0.10):
    """Extra, gentle lightening of the eye-socket band."""
    h, w, _ = a.shape
    band = np.zeros((h, w), np.float32)
    y0, y1 = int(h * 0.39), int(h * 0.50)
    band[y0:y1, int(w * 0.30):int(w * 0.70)] = 1.0
    band = blur_mask(band, 18)
    y = luma(a)
    k = np.clip((0.55 - y) / 0.55, 0, 1) ** 1.2
    lift = (m * band * k * amount)[..., None]
    return np.clip(a + lift * (1 - a), 0, 1)


def eye_enhance(a, eyes, amount=0.35):
    """Slight sclera lift + local contrast on eyes/brows."""
    h, w, _ = a.shape
    box = np.zeros((h, w), np.float32)
    for (x0, y0, x1, y1) in eyes:
        box[y0:y1, x0:x1] = 1.0
    box = blur_mask(box, 8)
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = mx - mn
    y = luma(a)
    sclera = (sat < 0.10) & (y > 0.45) & (y < 0.92)
    sclera = sclera.astype(np.float32) * box
    lift = (sclera * amount * 0.35)[..., None]
    a = np.clip(a + lift * (1 - a), 0, 1)
    # local contrast (clarity) inside the eye band -> crisper iris/brows
    b = gblur(a, 6)
    a = np.clip(a + (a - b) * (0.25 * box)[..., None], 0, 1)
    return a


def skin_tone(a, m, warm=(0.016, 0.006, -0.014), sat=1.06):
    y = luma(a)[..., None]
    a = np.clip(y + (a - y) * (1 + (sat - 1) * m[..., None]), 0, 1)
    w = (m * smoothstep((0.98 - y[..., 0]) / 0.45))[..., None]
    a = a + w * np.array(warm, np.float32)
    return np.clip(a, 0, 1)


def tone(a, exposure=1.045, gamma=0.935, shoulder=1.07, contrast=0.12):
    x = np.clip(a * exposure, 0, 1) ** gamma
    x = 1 - (1 - x) ** shoulder
    s = smoothstep(x)
    return np.clip(x * (1 - contrast) + s * contrast, 0, 1)


def colour(a, sat=1.08, warmth=0.008):
    y = luma(a)[..., None]
    a = np.clip(y + (a - y) * sat, 0, 1)
    w = smoothstep(1 - np.abs(y - 0.58) / 0.42)
    a = a + warmth * w * np.array([1.0, 0.4, -0.85], np.float32)
    return np.clip(a, 0, 1)


def sharpen(a, amount=0.35, radius=1.0):
    return np.clip(a + (a - gblur(a, radius)) * amount, 0, 1)


def retouch(im, eyes=(), smooth=0.42, even=0.30, under=0.10, lift=0.11,
            exposure=1.045, gamma=0.935, shoulder=1.07, contrast=0.12,
            sat=1.08, warmth=0.008, sharp=0.35):
    a = white_balance(to_arr(im))
    m = skin_mask(a)
    a = skin_smooth(a, m, strength=smooth)
    a = chroma_even(a, m, amount=0.55, radius=5)
    a = even_skin(a, m, amount=even, radius=16)
    a = under_eye_lift(a, m, amount=under)
    a = skin_tone(a, m)
    a = eye_enhance(a, eyes, amount=0.35) if eyes else a
    a = tone(a, exposure, gamma, shoulder, contrast)
    a = colour(a, sat, warmth)
    a = sharpen(a, sharp, 1.0)
    return to_img(a)


EYES = [(228, 248, 310, 305), (340, 244, 424, 302)]

if __name__ == "__main__":
    src = Image.open(SRC).convert("RGB")
    variants = {
        "final": dict(smooth=0.42, even=0.30, under=0.10, lift=0.11,
                      exposure=1.045, gamma=0.935, shoulder=1.07, contrast=0.12,
                      sat=1.08, warmth=0.008, sharp=0.35),
        "bright": dict(smooth=0.40, even=0.34, under=0.13, lift=0.13,
                       exposure=1.07, gamma=0.915, shoulder=1.09, contrast=0.12,
                       sat=1.08, warmth=0.009, sharp=0.35),
    }
    for name, kw in variants.items():
        out = retouch(src, eyes=EYES, **kw)
        p = WD + r"\v3-%s.jpg" % name
        out.save(p, quality=96, subsampling=0)
        print("saved", p)
