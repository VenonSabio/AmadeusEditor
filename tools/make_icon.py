"""Amadeus Editor icon (original design): a glowing red "A" whose crossbar is
an audio waveform, over a dark rounded tile with a faint circuit grid.
Writes assets/icon_1024.png, assets/icon_256.png and assets/amadeus.ico."""
import math, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageChops

S = 1024
SS = 2  # supersampling
W = S * SS
out = Path(sys.argv[1] if len(sys.argv) > 1 else "assets")
out.mkdir(parents=True, exist_ok=True)

def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))

# --- tile background: vertical gradient, rounded
bg = Image.new("RGBA", (W, W), (0, 0, 0, 0))
grad = Image.new("RGBA", (W, W))
top, bot = (30, 20, 34, 255), (10, 10, 14, 255)
gd = ImageDraw.Draw(grad)
for y in range(W):
    gd.line([(0, y), (W, y)], fill=lerp(top, bot, y / W))
mask = Image.new("L", (W, W), 0)
pad = int(W * 0.04)
ImageDraw.Draw(mask).rounded_rectangle([pad, pad, W - pad, W - pad], radius=int(W * 0.22), fill=255)
bg.paste(grad, (0, 0), mask)

# faint circuit grid + nodes
grid = Image.new("RGBA", (W, W), (0, 0, 0, 0))
g = ImageDraw.Draw(grid)
step = W // 16
for i in range(1, 16):
    a = 22 if i % 4 else 40
    g.line([(i * step, 0), (i * step, W)], fill=(255, 60, 90, a), width=SS * 2)
    g.line([(0, i * step), (W, i * step)], fill=(255, 60, 90, a), width=SS * 2)
for (cx, cy) in [(3, 4), (12, 3), (13, 11), (2, 12), (9, 14), (6, 2)]:
    r = SS * 7
    g.ellipse([cx * step - r, cy * step - r, cx * step + r, cy * step + r], fill=(255, 90, 120, 110))
grid = Image.composite(grid, Image.new("RGBA", (W, W), (0, 0, 0, 0)), mask)
bg = Image.alpha_composite(bg, grid)

# --- the "A": two thick strokes meeting at the apex + waveform crossbar
def a_layer(width_scale=1.0):
    lay = Image.new("L", (W, W), 0)
    d = ImageDraw.Draw(lay)
    apex = (W * 0.5, W * 0.17)
    left = (W * 0.2, W * 0.83)
    right = (W * 0.8, W * 0.83)
    th = int(W * 0.105 * width_scale)
    d.line([left, apex], fill=255, width=th)
    d.line([apex, right], fill=255, width=th)
    # rounded joints/ends
    for p in (apex, left, right):
        d.ellipse([p[0] - th / 2, p[1] - th / 2, p[0] + th / 2, p[1] + th / 2], fill=255)
    return lay

def wave_layer(width_scale=1.0):
    lay = Image.new("L", (W, W), 0)
    d = ImageDraw.Draw(lay)
    y0 = W * 0.6
    x0, x1 = W * 0.17, W * 0.83
    n = 900
    pts = []
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        u = (x - W / 2) / (W * 0.33)
        env = max(0.0, 1 - u * u) ** 1.5
        y = y0 - math.sin(i / n * math.pi * 9) * W * 0.085 * env * (0.6 + 0.4 * math.cos(i / n * math.pi * 3.1))
        pts.append((x, y))
    d.line(pts, fill=255, width=int(W * 0.03 * width_scale), joint="curve")
    return lay

shape = ImageChops.lighter(a_layer(), wave_layer())
# fill: red → magenta gradient
fill = Image.new("RGBA", (W, W))
fd = ImageDraw.Draw(fill)
for y in range(W):
    fd.line([(0, y), (W, y)], fill=lerp((255, 70, 95, 255), (200, 30, 140, 255), y / W))
# glow
glow_mask = ImageChops.lighter(a_layer(1.6), wave_layer(2.2)).filter(ImageFilter.GaussianBlur(W * 0.035))
glow = Image.new("RGBA", (W, W), (255, 40, 80, 0))
glow.putalpha(glow_mask.point(lambda v: int(v * 0.85)))
img = Image.alpha_composite(bg, glow)
fg = Image.new("RGBA", (W, W), (0, 0, 0, 0))
fg.paste(fill, (0, 0), shape)
img = Image.alpha_composite(img, fg)
# thin white core on the waveform for a "live signal" look
core = Image.new("RGBA", (W, W), (255, 235, 240, 0))
core.putalpha(wave_layer(0.3))
img = Image.alpha_composite(img, core)
# keep everything inside the tile
img.putalpha(ImageChops.multiply(img.getchannel("A"), mask))

big = img.resize((S, S), Image.LANCZOS)
big.save(out / "icon_1024.png")
big.resize((256, 256), Image.LANCZOS).save(out / "icon_256.png")
big.save(out / "amadeus.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
big.resize((64, 64), Image.LANCZOS).save(out / "icon_64.png")
print("ok")
