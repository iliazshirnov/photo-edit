"""Final render: side-by-side + main deliverable."""
import numpy as np
from PIL import Image
import retouch3 as R
import retouch4 as V

WD = r"C:\Users\Zxcvb\OneDrive\Документы\deepseek-harness\default-workspace\photo-edit"
SRC = WD + r"\portrait-original.jpg"

src = Image.open(SRC).convert("RGB")


def final(im, skin_sat=1.09, **kw):
    a = R.white_balance(R.to_arr(im))
    m = R.skin_mask(a)
    a = R.skin_smooth(a, m, strength=kw.get("smooth", 0.42))
    a = R.chroma_even(a, m, amount=0.55, radius=5)
    a = R.even_skin(a, m, amount=kw.get("even", 0.30), radius=16)
    a = R.under_eye_lift(a, m, amount=kw.get("under", 0.11))
    a = R.skin_tone(a, m, warm=(0.020, 0.008, -0.016), sat=skin_sat)
    a = R.eye_enhance(a, R.EYES, amount=0.40)
    a = V.tone_safe(a, gamma=kw.get("gamma", 0.76), shoulder=1.05,
                    contrast=kw.get("contrast", 0.19), protect=0.82)
    a = R.colour(a, sat=1.09, warmth=0.009)
    a = R.sharpen(a, 0.36, 1.0)
    return R.to_img(a)


out = final(src)
p = WD + r"\portrait-final.jpg"
out.save(p, quality=96, subsampling=0)

# metrics
a0 = R.to_arr(src); m0 = R.skin_mask(a0) > 0.5
b = R.to_arr(out); y = R.luma(b); y0 = R.luma(a0)
shirt = (y0 > 0.85) & ~m0 & (np.indices(y.shape)[0] > 480)
print("skin mean %.4f -> %.4f (+%.0f%%)" % (y0[m0].mean(), y[m0].mean(),
      100 * (y[m0].mean() / y0[m0].mean() - 1)))
print("skin clip %.2f%%  shirt clip %.2f%%  face sat %.3f -> %.3f" % (
    100 * (y[m0] >= 0.999).mean(), 100 * (y[shirt] >= 0.999).mean(),
    (a0.max(2) - a0.min(2))[m0].mean(), (b.max(2) - b.min(2))[m0].mean()))

# side by side
pad = 10
side = Image.new("RGB", (640 * 2 + pad, 640), (255, 255, 255))
side.paste(src, (0, 0))
side.paste(out, (640 + pad, 0))
side.save(WD + r"\portrait-before-after.jpg", quality=95, subsampling=0)
print("saved", p)
