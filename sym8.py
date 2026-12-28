"""
Symmetric face v8 - adaptive mirror axis.
Constant axis over the face (keeps the eyes/nose/mouth spacing), gradually bending
towards the neck's own centre lower down, so the jaw/neck contour stays natural.
The shirt/collar/lapels/tie are untouched.
"""
import numpy as np
from PIL import Image, ImageFilter


WD = r"C:\Users\Zxcvb\OneDrive\Документы\deepseek-harness\default-workspace\photo-edit"
SRC = WD + r"\portrait-final.jpg"

FACE_AX = 322.0
NECK_AX = 333.0
BEND = (350.0, 450.0)      # axis ramps from FACE_AX to NECK_AX between these y
BAND, RAMP = 16, 10


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def axis_profile(h):
    y = np.arange(h, dtype=np.float32)
    f = smoothstep((y - BEND[0]) / (BEND[1] - BEND[0]))
    return (FACE_AX + (NECK_AX - FACE_AX) * f).round().astype(np.int32)


def sym_blend(im):
    a = np.asarray(im).astype(np.float32)
    h, w, _ = a.shape
    axes = axis_profile(h)
    xs = np.arange(w)
    idx = np.clip(2 * axes[:, None] - xs[None, :], 0, w - 1)      # (h, w)
    mir = np.take_along_axis(a, idx[..., None].repeat(3, axis=2), axis=1)

    d = xs[None, :] - axes[:, None]
    t = np.zeros((h, w), np.float32)
    t = np.where((d > -BAND - RAMP) & (d < -BAND), 0.5 * smoothstep((d + BAND + RAMP) / RAMP), t)
    t = np.where(np.abs(d) <= BAND, 0.5, t)
    t = np.where((d > BAND) & (d < BAND + RAMP), 0.5 + 0.5 * smoothstep((d - BAND) / RAMP), t)
    t = np.where(d >= BAND + RAMP, 1.0, t)
    out = a * (1 - t[..., None]) + mir * t[..., None]
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def shirt_line(im, white_luma=0.80, white_sat=0.11, clamp=555):
    """Top edge of the shirt, per column; columns without shirt are interpolated."""
    a = np.asarray(im).astype(np.float32) / 255.0
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    sat = a.max(2) - a.min(2)
    white = (y > white_luma) & (sat < white_sat)
    h, w = white.shape
    line = np.full(w, np.nan, np.float32)
    for x in range(w):
        yy = h - 1
        if not white[yy, x]:
            continue
        while yy > 0 and white[yy - 1, x]:
            yy -= 1
        line[x] = min(yy, clamp)
    good = ~np.isnan(line) & (line < 515)      # only real collar columns
    xs = np.arange(w)
    line = np.interp(xs, xs[good], line[good]).astype(np.float32)
    return np.minimum(np.convolve(line, np.ones(7) / 7, mode="same"), clamp)


def build(im, feather=5):
    h, w = im.size[1], im.size[0]
    s = sym_blend(im)
    a = np.asarray(im).astype(np.float32) / 255.0
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    sat = a.max(2) - a.min(2)

    line = shirt_line(im)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    m = 1 - smoothstep((yy - (line - feather)) / (2 * feather))

    # never paint over the white shirt / collar (only in the lower part of the frame)
    white = ((y > 0.78) & (sat < 0.12)).astype(np.float32)
    wm = Image.fromarray((white * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))
    wm = np.asarray(wm).astype(np.float32) / 255.0
    fade = smoothstep((yy - 415) / 45)
    m = m * (1 - wm * fade)

    # never paint over the dark suit / tie (lower part of the frame)
    dark = ((y < 0.42) & (yy > 468)).astype(np.float32)
    dm = Image.fromarray((dark * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))
    m = m * (1 - np.asarray(dm).astype(np.float32) / 255.0)

    src = np.asarray(im).astype(np.float32) / 255.0
    b = np.asarray(s).astype(np.float32) / 255.0
    out = src * (1 - m[..., None]) + b * m[..., None]
    return Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)), m


if __name__ == "__main__":
    im = Image.open(SRC).convert("RGB")
    out, m = build(im)
    out.save(WD + r"\portrait-symmetric.jpg", quality=96, subsampling=0)
    Image.fromarray((np.repeat(m[..., None], 3, 2) * 255).astype(np.uint8)).save(
        WD + r"\mask-preview.png")
    print("saved, axes 355:%.0f 445:%.0f" % (axis_profile(640)[356], axis_profile(640)[446]))
