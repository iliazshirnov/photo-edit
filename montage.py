from PIL import Image
import sys

WD = r"C:\Users\Zxcvb\OneDrive\Документы\deepseek-harness\default-workspace\photo-edit"
out_name, scale, box, *files = sys.argv[1:]
box = tuple(int(v) for v in box.split(","))
scale = float(scale)
ims = [Image.open(f).convert("RGB").crop(box) for f in files]
cs = [im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS) for im in ims]
pad = 8
w = sum(c.width for c in cs) + pad * (len(cs) - 1)
h = max(c.height for c in cs)
out = Image.new("RGB", (w, h), (255, 255, 255))
x = 0
for c in cs:
    out.paste(c, (x, 0))
    x += c.width + pad
out.save(WD + "\\" + out_name)
print("ok", out.size)
