import time
import csv
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import serial

# Pretty UI
try:
    from rich.table import Table
    from rich.live import Live
    from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
    HAVE_RICH = True
except Exception:
    HAVE_RICH = False

# ----------------- User settings -----------------
PORT = "COM3"
BAUD = 921600

IN_DIR = Path("in")
OUT_DIR = Path("results_overlap")
LOG_DIR = Path("logs_overlap")

FULL_W = 800
FULL_H = 600

CORE_W = 160
CORE_H = 120

HALO = 3  # for filters (needs >= radius of kernel)
# "BORDER_GUARD" is the unsafe band near tile core edges where keypoints / DoG / FAST love to explode.
BORDER_GUARD = 16  # 8..24 typical

# Overlap step: smaller step -> more overlap -> fewer seams, but more tiles
STEP_X = CORE_W - 2 * BORDER_GUARD
STEP_Y = CORE_H - 2 * BORDER_GUARD
assert STEP_X > 0 and STEP_Y > 0

TILE_W = CORE_W + 2 * HALO
TILE_H = CORE_H + 2 * HALO

# MCU limits (must match your C MAX_TILE_W/H)
assert TILE_W <= 168 and TILE_H <= 128

# Input / output formats (must match MCU)
IN_FMT_GRAY10_U16 = 10
OUT_FMT_RGB565 = 2

ALGOS = {
    "invert": 1,
    "roberts": 2,
    "sobel": 3,
    "laplacian": 4,
    "contrast_stretch": 10,
    "hist_equalize": 11,
    "gauss_blur": 12,
    "unsharp": 13,
    "canny_lite": 20,
    "otsu_binary": 21,
    "erode": 22,
    "dilate": 23,
    "silhouette_outline": 24,
    "dog_blobs": 30,
    "hog_vis": 40,
    "orb_fast_kp": 41,
    "brisk_fast_kp": 42,
    "sift_dog_kp": 43,
    "surf_hessian_kp": 44,
}

# Default algo parameters p0..p3 (tune per your MCU implementation)
ALGO_PARAMS = {
    "roberts": (80, 0, 0, 0),
    "sobel": (70, 0, 0, 0),
    "laplacian": (80, 0, 0, 0),
    "canny_lite": (25, 70, 0, 0),   # low/high
    "dog_blobs": (90, 0, 0, 0),
    "sift_dog_kp": (60, 0, 0, 0),
    "orb_fast_kp": (25, 250, 0, 0),
    "brisk_fast_kp": (15, 400, 0, 0),
    "surf_hessian_kp": (900, 0, 0, 0),
}

MAGIC_IN = b"IMG2"
MAGIC_OUT = b"IM2O"

# Request:
# 4s magic
# B algo, B in_fmt, B r0
# 11*H (full_w full_h x y tile_w tile_h halo p0 p1 p2 p3)
# I payload_len
REQ_PACK = "<4sBBB" + "H"*11 + "I"
REQ_SIZE = struct.calcsize(REQ_PACK)

# Response (your MCU currently sends 43 bytes header):
# 4s magic
# B algo, B out_fmt, B r0
# 6*H (full_w full_h x y tile_w tile_h)
# 6*I (out_len proc_us ram_used m0 m1 m2)
RESP_PACK = "<4sBBB" + "H"*6 + "I"*6
RESP_SIZE = struct.calcsize(RESP_PACK)

@dataclass
class Totals:
    proc_us: int = 0
    m0: int = 0
    m1: int = 0
    m2: int = 0
    tiles: int = 0

def ensure_dirs():
    IN_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    for a in ALGOS:
        (OUT_DIR / a).mkdir(parents=True, exist_ok=True)

def list_images():
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return [p for p in IN_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts]

def load_as_gray10(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    img.thumbnail((FULL_W, FULL_H), Image.BICUBIC)
    canvas = Image.new("L", (FULL_W, FULL_H), 0)
    ox = (FULL_W - img.size[0]) // 2
    oy = (FULL_H - img.size[1]) // 2
    canvas.paste(img, (ox, oy))
    arr8 = np.asarray(canvas, dtype=np.uint16)
    arr10 = (arr8 * 1023 + 127) // 255
    return arr10.astype(np.uint16)

def pad_with_edge(a: np.ndarray, pad: int) -> np.ndarray:
    return np.pad(a, ((pad, pad), (pad, pad)), mode="edge")

def rgb565_to_rgb888(buf565: bytes, w: int, h: int) -> np.ndarray:
    d = np.frombuffer(buf565, dtype=np.uint16).reshape(h, w)
    r = ((d >> 11) & 0x1F).astype(np.uint8)
    g = ((d >> 5) & 0x3F).astype(np.uint8)
    b = (d & 0x1F).astype(np.uint8)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return np.dstack([r, g, b])

def feather_weights(h: int, w: int, ramp: int) -> np.ndarray:
    """
    weight mask 0..1, lower near borders, high in center
    ramp controls how many pixels the fade takes.
    """
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ramp = max(0, min(ramp, min(h//2, w//2)))
    if ramp > 0:
        r = np.linspace(0.0, 1.0, ramp+1, dtype=np.float32)[1:]
        wy[:ramp] = r
        wy[-ramp:] = r[::-1]
        wx[:ramp] = r
        wx[-ramp:] = r[::-1]
    return wy[:, None] * wx[None, :]

def tile_positions(full_w: int, full_h: int):
    # ensure last tile reaches the end
    xs = list(range(0, max(1, full_w - CORE_W + 1), STEP_X))
    ys = list(range(0, max(1, full_h - CORE_H + 1), STEP_Y))
    if xs[-1] != full_w - CORE_W:
        xs.append(full_w - CORE_W)
    if ys[-1] != full_h - CORE_H:
        ys.append(full_h - CORE_H)
    for y in ys:
        for x in xs:
            yield x, y

def run_tile(ser: serial.Serial, algo_id: int,
             full_w: int, full_h: int, x: int, y: int,
             tile10: np.ndarray, halo: int,
             p0: int, p1: int, p2: int, p3: int):

    th, tw = tile10.shape
    payload = tile10.astype(np.uint16).tobytes()

    hdr = struct.pack(
        REQ_PACK,
        MAGIC_IN, algo_id, IN_FMT_GRAY10_U16, 0,
        full_w, full_h,
        x, y,
        tw, th,
        halo,
        p0, p1, p2, p3,
        len(payload)
    )

    ser.write(hdr)
    ser.write(payload)
    ser.flush()

    resp = ser.read(RESP_SIZE)
    if len(resp) != RESP_SIZE:
        raise RuntimeError(f"Short response header: got {len(resp)} expected {RESP_SIZE}")

    (magic, _ra, out_fmt, _r0,
     _fw, _fh, rx, ry, out_tw, out_th,
     out_len, proc_us, ram_used, m0, m1, m2) = struct.unpack(RESP_PACK, resp)

    if magic != MAGIC_OUT:
        raise RuntimeError(f"Bad magic: {magic}")
    if out_fmt != OUT_FMT_RGB565:
        raise RuntimeError(f"Bad out_fmt: {out_fmt}")

    data = ser.read(out_len)
    if len(data) != out_len:
        raise RuntimeError(f"Short payload: got {len(data)} expected {out_len}")

    return rx, ry, out_tw, out_th, data, proc_us, ram_used, m0, m1, m2

def make_table(last_img, totals_by_algo):
    if not HAVE_RICH:
        return None
    t = Table(title="Overlap streaming (seam-free)")
    t.add_column("Algo")
    t.add_column("tiles", justify="right")
    t.add_column("proc_us", justify="right")
    t.add_column("m0", justify="right")
    t.add_column("m1", justify="right")
    t.add_column("m2", justify="right")
    t.add_column("last image")
    for a, tot in totals_by_algo.items():
        t.add_row(a, str(tot.tiles), str(tot.proc_us), str(tot.m0), str(tot.m1), str(tot.m2), last_img.get(a, ""))
    return t

def stitch_full_image(ser: serial.Serial, algo_name: str, full10: np.ndarray):
    full_h, full_w = full10.shape
    padded = pad_with_edge(full10, HALO)

    out_acc = np.zeros((full_h, full_w, 3), dtype=np.float32)
    w_acc = np.zeros((full_h, full_w, 1), dtype=np.float32)

    # Make weights that strongly downweight BORDER_GUARD area to kill seams.
    W = feather_weights(CORE_H, CORE_W, ramp=BORDER_GUARD)[:, :, None]

    algo_id = ALGOS[algo_name]
    p0, p1, p2, p3 = ALGO_PARAMS.get(algo_name, (0, 0, 0, 0))

    totals = Totals()

    for x, y in tile_positions(full_w, full_h):
        # extract (CORE + HALO) from padded
        px = x + HALO
        py = y + HALO
        tile = padded[py - HALO: py + CORE_H + HALO,
                      px - HALO: px + CORE_W + HALO]

        if tile.shape != (TILE_H, TILE_W):
            raise RuntimeError(f"Bad tile shape {tile.shape}, expected {(TILE_H, TILE_W)}")

        rx, ry, tw, th, out565, proc_us, ram_used, m0, m1, m2 = run_tile(
            ser, algo_id, full_w, full_h, x, y, tile, HALO, p0, p1, p2, p3
        )

        rgb = rgb565_to_rgb888(out565, tw, th)
        # crop HALO => CORE region
        core_rgb = rgb[HALO:HALO+CORE_H, HALO:HALO+CORE_W].astype(np.float32)

        # Blend into full frame with weights
        out_acc[y:y+CORE_H, x:x+CORE_W, :] += core_rgb * W
        w_acc[y:y+CORE_H, x:x+CORE_W, :] += W

        totals.proc_us += int(proc_us)
        totals.m0 += int(m0)
        totals.m1 += int(m1)
        totals.m2 += int(m2)
        totals.tiles += 1

    out = out_acc / np.maximum(w_acc, 1e-6)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out, totals

def main():
    ensure_dirs()
    imgs = list_images()
    if not imgs:
        raise SystemExit("Put images into ./in")

    log_path = LOG_DIR / f"run_{int(time.time())}.csv"
    totals_by_algo = {a: Totals() for a in ALGOS}
    last_img_by_algo = {}

    total_jobs = len(imgs) * len(ALGOS)

    with serial.Serial(PORT, BAUD, timeout=10) as ser, open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "algo", "proc_us_total", "tiles", "m0", "m1", "m2", "saved_to"])

        if HAVE_RICH:
            progress = Progress(
                TextColumn("[bold]Progress[/bold]"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
            )
            task = progress.add_task("run", total=total_jobs)
            live = Live(refresh_per_second=8)
            live.start()
            progress.start()
        else:
            progress = None
            live = None
            task = None

        try:
            for img_path in imgs:
                full10 = load_as_gray10(img_path)  # (600,800)

                for algo in ALGOS:
                    out_rgb, tot = stitch_full_image(ser, algo, full10)
                    out_file = OUT_DIR / algo / f"{img_path.stem}_{algo}.png"
                    Image.fromarray(out_rgb, mode="RGB").save(out_file)

                    totals_by_algo[algo].proc_us += tot.proc_us
                    totals_by_algo[algo].m0 += tot.m0
                    totals_by_algo[algo].m1 += tot.m1
                    totals_by_algo[algo].m2 += tot.m2
                    totals_by_algo[algo].tiles += tot.tiles
                    last_img_by_algo[algo] = img_path.name

                    writer.writerow([img_path.name, algo, tot.proc_us, tot.tiles, tot.m0, tot.m1, tot.m2, str(out_file)])

                    if HAVE_RICH:
                        progress.update(task, advance=1)
                        live.update(make_table(last_img_by_algo, totals_by_algo))
                    else:
                        print(f"{img_path.name} {algo} us={tot.proc_us} tiles={tot.tiles} m0={tot.m0} m1={tot.m1} m2={tot.m2}")

        finally:
            if HAVE_RICH:
                progress.stop()
                live.stop()

    print("Log saved:", log_path)
    print("Results:", OUT_DIR)
    print(f"Overlap config: STEP_X={STEP_X} STEP_Y={STEP_Y} BORDER_GUARD={BORDER_GUARD} HALO={HALO}")

if __name__ == "__main__":
    main()