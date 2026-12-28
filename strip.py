from PIL import Image
import sys

WD = r"C:\Users\Zxcvb\OneDrive\Документы\deepseek-harness\default-workspace\photo-edit"
files = sys.argv[1:]
ims = [Image.open(f).convert("RGB") for f in files]
box = (190, 200, 450, 420)
crops = []
for im in ims:
    c = im.crop(box)
    crops.append(c.resize((c.width * 2, c.height * 2), Image.LANCZOS))
pad = 8
w = sum(c.width for c in crops) + pad * (len(crops) - 1)
h = max(c.height for c in crops)
out = Image.new("RGB", (w, h), (255, 255, 255))
x = 0
for c in crops:
    out.paste(c, (x, 0))
    x += c.width + pad
out.save(WD + r"\cmp-strip.png")
print("ok", out.size)
