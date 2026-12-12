"""Draw perception results on a frame so you can look at them (Read the PNG).

from overlay import draw
img = draw(rgb, masks=[m1, m2], boxes=[[x0, y0, x1, y1]], points=[(y, x)], labels=["red cube", "target", "p"], scale=2)
draw(..., path="notes/perc_r03_t120.png")   # also saves a PNG
python tools/overlay.py rollouts/r03 120 "red cube" [--box]   # segment (or detect with --box) on frame t=120, save PNG
Masks are filled translucent with an outline; colours cycle per item; labels are printed next to each item.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COL = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 128, 0), (0, 255, 0), (255, 0, 0), (0, 128, 255)]


def draw(rgb, masks=(), boxes=(), points=(), labels=(), scale=2, path=None):
    im = np.asarray(rgb, np.uint8)[..., :3].copy().astype(np.float32)
    labels = list(labels); i = 0
    outl = []
    for m in masks:
        m = np.asarray(m, bool); c = np.array(COL[i % len(COL)], np.float32)
        im[m] = 0.55 * im[m] + 0.45 * c
        e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        im[e] = c; outl.append((i, m)); i += 1
    out = Image.fromarray(im.clip(0, 255).astype(np.uint8)).resize((im.shape[1] * scale, im.shape[0] * scale), Image.NEAREST)
    d = ImageDraw.Draw(out)
    for j, m in outl:
        if m.any() and j < len(labels):
            r, c = np.nonzero(m); d.text((c.min() * scale, max(r.min() * scale - 10, 0)), str(labels[j]), fill=COL[j % len(COL)])
    for b in boxes:
        c = COL[i % len(COL)]; x0, y0, x1, y1 = [v * scale for v in b]
        d.rectangle([x0, y0, x1, y1], outline=c, width=2)
        if i < len(labels):
            d.text((x0, max(y0 - 10, 0)), str(labels[i]), fill=c)
        i += 1
    for p in points:
        c = COL[i % len(COL)]; y, x = p[0] * scale, p[1] * scale
        d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=c, width=2)
        if i < len(labels):
            d.text((x + 6, y - 6), str(labels[i]), fill=c)
        i += 1
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True); out.save(path)
    return np.asarray(out)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import vision
    rd, t, text = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    F = np.load(rd / "frames.npz"); i = int(np.argmin(np.abs(F["t"] - t))); rgb = F["front_rgb"][i]
    if "--box" in sys.argv:
        dets = vision.detect(rgb, text)
        img = draw(rgb, boxes=[d["box_xyxy"] for d in dets], labels=[f'{d["label"]} {d["score"]:.2f}' for d in dets])
    else:
        segs = vision.segment(rgb, text=text)
        img = draw(rgb, masks=[s["mask"] for s in segs], labels=[f"{text} {s['score']:.2f}" for s in segs])
    out = Path("notes") / f"overlay_{rd.name}_t{int(F['t'][i])}_{text.replace(' ', '_')}.png"
    out.parent.mkdir(exist_ok=True); Image.fromarray(img).save(out); print(out)
