import math
import random
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, ImageDraw

# ======= налаштування =======
OUT_DIR = Path("in")
W, H = 160, 120  # як у твоєму MCU

# Прямі CDN-лінки на оригінали (без Special:FilePath -> без 403)
REMOTE_IMAGES = [
    ("boat_vintage", "https://upload.wikimedia.org/wikipedia/commons/d/df/Research_vessel_boat_vintage_photography.jpg"),
    ("mandril",      "https://upload.wikimedia.org/wikipedia/commons/9/93/Mandril.jpg"),
    ("peppers",      "https://upload.wikimedia.org/wikipedia/commons/6/62/Peppers.jpg"),
    ("red_pepper",   "https://upload.wikimedia.org/wikipedia/commons/8/87/Red-Pepper.jpg"),
]

HEADERS = {
    "User-Agent": "psoc-edge-img-test/1.0 (python requests; contact: none)"
}

# ======= утиліти =======
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def center_crop_resize_gray(img: Image.Image, w=W, h=H) -> Image.Image:
    """Resize with center-crop; output GRAY8."""
    img = img.convert("L")
    iw, ih = img.size
    target_ratio = w / h
    src_ratio = iw / ih

    if src_ratio > target_ratio:
        new_w = int(ih * target_ratio)
        x0 = (iw - new_w) // 2
        img = img.crop((x0, 0, x0 + new_w, ih))
    else:
        new_h = int(iw / target_ratio)
        y0 = (ih - new_h) // 2
        img = img.crop((0, y0, iw, y0 + new_h))

    return img.resize((w, h), Image.BILINEAR)

def save_gray(img: Image.Image, name: str):
    out = OUT_DIR / f"{name}.png"
    img.save(out)
    print("saved", out)

def download_image(url: str, timeout=25) -> Image.Image:
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return Image.open(BytesIO(r.content))

# ======= синтетичні генератори =======
def gen_gradient_with_step():
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    for x in range(W):
        v = int(255 * x / (W - 1))
        d.line([(x, 0), (x, H - 1)], fill=v)
    d.rectangle([W//3, H//4, W//3 + 40, H//4 + 30], fill=0)
    d.rectangle([10, 10, 35, 35], fill=255)
    return img

def gen_checker_lines():
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    cell = 8
    for y in range(0, H, cell):
        for x in range(0, W, cell):
            if ((x//cell) + (y//cell)) % 2 == 0:
                d.rectangle([x, y, x+cell-1, y+cell-1], fill=220)

    for x in range(5, W, 12):
        d.line([(x, 0), (x, H-1)], fill=255, width=1)
    for y in range(7, H, 20):
        d.line([(0, y), (W-1, y)], fill=0, width=2)
    d.line([(0, H//2), (W-1, H//2)], fill=255, width=3)
    return img

def gen_circles_rings():
    img = Image.new("L", (W, H), 30)
    d = ImageDraw.Draw(img)
    cx, cy = W//2, H//2
    for r in range(10, min(W, H)//2, 10):
        d.ellipse([cx-r, cy-r, cx+r, cy+r], outline=200, width=2)
    d.line([(0, 0), (W-1, H-1)], fill=255, width=2)
    d.line([(0, H-1), (W-1, 0)], fill=80, width=1)
    return img

def gen_text_edges():
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    d.rectangle([5, 5, W-6, H-6], outline=180, width=1)
    d.text((10, 18), "EDGE TEST", fill=255)
    d.text((10, 40), "1234567890", fill=200)
    d.text((10, 62), "blur/sharp", fill=220)
    return img

def gen_noise_plus_shapes(seed=7):
    random.seed(seed)
    img = Image.new("L", (W, H), 0)
    px = img.load()
    for y in range(H):
        for x in range(W):
            px[x, y] = random.randint(0, 80)

    d = ImageDraw.Draw(img)
    d.rectangle([25, 25, 120, 85], fill=180)
    d.ellipse([60, 35, 100, 75], fill=40)
    return img

def gen_moire_sine():
    img = Image.new("L", (W, H), 0)
    px = img.load()
    for y in range(H):
        for x in range(W):
            v = 128 + 60*math.sin(2*math.pi*x/9.0) + 40*math.sin(2*math.pi*y/13.0)
            px[x, y] = max(0, min(255, int(v)))
    return img

def main():
    ensure_dir(OUT_DIR)

    # 1) синтетика (супер показова для фільтрів)
    synthetic = {
        "syn_gradient_step": gen_gradient_with_step(),
        "syn_checker_lines": gen_checker_lines(),
        "syn_circles_rings": gen_circles_rings(),
        "syn_text_edges": gen_text_edges(),
        "syn_noise_shapes": gen_noise_plus_shapes(seed=7),
        "syn_moire_sine": gen_moire_sine(),
    }
    for name, img in synthetic.items():
        save_gray(img, name)

    # 2) реальні фото (texture/edges/contrast)
    for name, url in REMOTE_IMAGES:
        try:
            print("downloading", name, url)
            img = download_image(url)
            img = center_crop_resize_gray(img, W, H)
            save_gray(img, f"real_{name}")
        except Exception as e:
            print("FAILED", name, e)

    print("\nDone. Now run your UART pipeline on ./in/*.png")

if __name__ == "__main__":
    main()
