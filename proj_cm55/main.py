import time
import csv
import struct
from pathlib import Path

import serial
from PIL import Image

PORT = "COM3"
BAUD = 921600  # faster

W, H = 160, 120
IN_FMT_GRAY8 = 1
OUT_FMT_RGB565 = 2

ALGOS = {
    "invert": 1,
    "roberts": 2,
    "sobel": 3,
    "contrast_stretch": 10,
    "hist_equalize": 11,
    "gauss_blur": 12,
    "unsharp": 13,
    "laplacian": 14,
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

MAGIC_IN = b"IMG1"
MAGIC_OUT = b"IMGO"

IN_DIR = Path("in")
RESULTS_DIR = Path("results")
LOGS_DIR = Path("logs")

REQ_PACK = "<4sBHHBI"        # 14 bytes
RESP_PACK = "<4sBHHBIII"     # 22 bytes
REQ_SIZE = struct.calcsize(REQ_PACK)
RESP_SIZE = struct.calcsize(RESP_PACK)

# Pretty CLI (optional)
try:
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live
    console = Console()
    HAVE_RICH = True
except Exception:
    HAVE_RICH = False


def ensure_dirs():
    RESULTS_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    for name in ALGOS.keys():
        (RESULTS_DIR / name).mkdir(parents=True, exist_ok=True)


def list_images():
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return [p for p in IN_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts]


def prep_gray_payload(path: Path) -> bytes:
    img = Image.open(path).convert("L").resize((W, H), Image.BILINEAR)
    return img.tobytes()


def rgb565_to_rgb888(payload565: bytes, w: int, h: int) -> Image.Image:
    rgb = bytearray(w * h * 3)
    j = 0
    for i in range(0, len(payload565), 2):
        px = payload565[i] | (payload565[i + 1] << 8)
        r = (px >> 11) & 0x1F
        g = (px >> 5) & 0x3F
        b = (px >> 0) & 0x1F
        rgb[j] = (r << 3) | (r >> 2)
        rgb[j + 1] = (g << 2) | (g >> 4)
        rgb[j + 2] = (b << 3) | (b >> 2)
        j += 3
    return Image.frombytes("RGB", (w, h), bytes(rgb))


def run_one(ser: serial.Serial, algo_id: int, gray_payload: bytes):
    length = len(gray_payload)
    hdr = struct.pack(REQ_PACK, MAGIC_IN, algo_id, W, H, IN_FMT_GRAY8, length)

    ser.write(hdr)
    ser.write(gray_payload)
    ser.flush()

    resp_hdr = ser.read(RESP_SIZE)
    if len(resp_hdr) != RESP_SIZE:
        raise RuntimeError("No/short response header")

    magic, r_algo, rw, rh, out_fmt, out_len, proc_us, ram_used = struct.unpack(RESP_PACK, resp_hdr)
    if magic != MAGIC_OUT:
        raise RuntimeError(f"Bad magic: {magic}")
    if out_fmt != OUT_FMT_RGB565:
        raise RuntimeError(f"Unexpected out_fmt: {out_fmt}")

    payload = ser.read(out_len)
    if len(payload) != out_len:
        raise RuntimeError("Short payload")

    return rw, rh, payload, proc_us, ram_used


def make_table(rows, title="MCU image pipeline"):
    if not HAVE_RICH:
        return None
    t = Table(title=title)
    t.add_column("Image", overflow="fold")
    t.add_column("Algo")
    t.add_column("proc_us", justify="right")
    t.add_column("ram", justify="right")
    t.add_column("saved_to", overflow="fold")
    for r in rows[-20:]:
        t.add_row(r["file"], r["algo"], str(r["proc_us"]), str(r["ram"]), r["out"])
    return t


def main():
    if not IN_DIR.exists():
        raise SystemExit("Create './in' and put images there.")
    ensure_dirs()

    imgs = list_images()
    if not imgs:
        raise SystemExit("No images found in ./in")

    log_path = LOGS_DIR / f"run_{int(time.time())}.csv"

    rows = []
    total = len(imgs) * len(ALGOS)

    with serial.Serial(PORT, baudrate=BAUD, timeout=10) as ser, open(log_path, "w", newline="", encoding="utf-8") as f:
        # optional hello
        try:
            line = ser.readline().decode(errors="ignore").strip()
            if line:
                print("Board:", line)
        except Exception:
            pass

        writer = csv.writer(f)
        writer.writerow(["file", "algo", "w", "h", "bytes_in", "bytes_out", "proc_us_mcu", "ram_used_bytes", "saved_to"])

        idx = 0

        if HAVE_RICH:
            live = Live(make_table(rows), refresh_per_second=8)
            live.start()
        else:
            live = None

        try:
            for img_path in imgs:
                gray = prep_gray_payload(img_path)

                for algo_name, algo_id in ALGOS.items():
                    rw, rh, out565, proc_us, ram_used = run_one(ser, algo_id, gray)
                    out_img = rgb565_to_rgb888(out565, rw, rh)

                    out_file = RESULTS_DIR / algo_name / f"{img_path.stem}_{algo_name}.png"
                    out_img.save(out_file)

                    writer.writerow([img_path.name, algo_name, rw, rh, len(gray), len(out565), proc_us, ram_used, str(out_file)])

                    rows.append({
                        "file": img_path.name,
                        "algo": algo_name,
                        "proc_us": proc_us,
                        "ram": ram_used,
                        "out": str(out_file),
                    })

                    idx += 1
                    if HAVE_RICH:
                        live.update(make_table(rows, title=f"Progress {idx}/{total}"))
                    else:
                        print(f"{idx:4}/{total}  {img_path.name:25}  {algo_name:18}  {proc_us:8} us  ram={ram_used}")

        finally:
            if HAVE_RICH:
                live.stop()

    if HAVE_RICH:
        console.print(make_table(rows, title="Done (last 20 rows shown)"))
        console.print(f"[bold]Log saved:[/bold] {log_path}")
    else:
        print("Log saved:", log_path)


if __name__ == "__main__":
    main()
