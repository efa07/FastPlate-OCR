import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

from PIL import Image, ImageOps, ImageStat

try:
    from plate_layout import detect_layout
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2", "numpy"):
        raise
    detect_layout = None

STATIC = Path(__file__).parent / "static"
MODEL = "cct-s-v2-global-model"
LIMIT = 10 * 1024 * 1024


def load_model():
    from fast_plate_ocr import LicensePlateRecognizer
    return LicensePlateRecognizer(MODEL, device="cpu")


def hide_symbols(image, masks):
    """Mask before cropping. Coordinates are thousandths of the original image."""
    w, h = image.size
    for mask in masks:
        x1, y1, x2, y2 = map(int, mask.split(","))
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            raise ValueError
        l, t, r, b = (round(x1*w/1000), round(y1*h/1000),
                      round(x2*w/1000), round(y2*h/1000))
        if l >= r or t >= b:
            raise ValueError
        fill_box(image, (l, t, r, b))


def fill_box(image, box):
    w, h = image.size
    l, t, r, b = box
    # Estimate the background using only pixels bordering the symbol.
    pad = max(2, min(w, h) // 40)
    x, y = max(0, l-pad), max(0, t-pad)
    patch = image.crop((x, y, min(w, r+pad), min(h, b+pad)))
    ring = Image.new("L", patch.size, 255)
    ring.paste(0, (l-x, t-y, r-x, b-y))
    if not ring.getbbox():
        raise ValueError
    fill = tuple(ImageStat.Stat(patch, ring).median)
    image.paste(fill, (l, t, r, b))


def auto_prepare(image):
    if detect_layout is None:
        return image, {}
    layout = detect_layout(image)
    if not layout:
        return image, {}
    flag, row = layout
    w, h = image.size

    def percentages(box):
        return [round(100*v/size, 2) for v, size in zip(box, (w, h, w, h))]

    if row:
        return image.crop(row), {"serial": percentages(row)}
    # Keep the full registration if no distinct row can be located.
    l, t, r, b = flag
    pad = max(1, h//60)
    box = max(0, l-pad), max(0, t-pad), min(w, r+pad), min(h, b+pad)
    fill_box(image, box)
    return image, {"flag": percentages(box)}


def recognize(image):
    if model is not None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plate.png"
            image.save(path)
            return model.run(str(path))[0].plate

    data = io.BytesIO()
    image = ImageOps.autocontrast(image.convert("L"))
    image.thumbnail((1600, 600))
    image.save(data, "PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "7", "-c",
         "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
        input=data.getvalue(), capture_output=True, check=True, timeout=10,
    )
    return re.sub("[^A-Z0-9]", "", result.stdout.decode())


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send(self, data, mime="application/json", status=200):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/status":
            return self.send({"engine": MODEL if model else "Tesseract fallback"})
        if self.path == "/":
            return self.send((STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path in ("/1.png", "/2.png", "/3.png"):
            return self.send((STATIC / self.path[1:]).read_bytes(), "image/png")
        self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/read":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= LIMIT:
            return self.send({"error": "Choose a file up to 10 MB."}, status=413)
        try:
            with Image.open(io.BytesIO(self.rfile.read(size)), formats=["PNG", "JPEG", "WEBP"]) as im:
                if im.width * im.height > 20_000_000:
                    raise ValueError()
                image = ImageOps.exif_transpose(im).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            return self.send({"error": "Use a valid JPG, PNG or WebP under 20 megapixels."}, status=400)
        try:
            params = parse_qs(url.query, keep_blank_values=True, max_num_fields=10)
            automatic = params.get("auto", ["1"]) == ["1"] and "mask" not in params
            hide_symbols(image, params.get("mask", []))
            crop = params.get("crop")
            if crop is not None:
                left, top, right, bottom = map(int, crop[0].split(","))
                if min(left, top, right, bottom) < 0 or left + right >= 100 or top + bottom >= 100:
                    raise ValueError
                automatic = automatic and not any((left, top, right, bottom))
                w, h = image.size
                box = (round(w * left / 100), round(h * top / 100),
                       round(w * (100 - right) / 100), round(h * (100 - bottom) / 100))
                if box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError
                image = image.crop(box)
        except ValueError:
            return self.send({"error": "Check the crop and symbol boxes. Leave the plate text visible."}, status=400)
        start = time.perf_counter()
        try:
            image, area = auto_prepare(image) if automatic else (image, {})
            plate = recognize(image)
        except Exception as exc:
            print(exc, flush=True)
            return self.send({"error": "OCR failed. Try another image."}, status=500)
        if not plate:
            return self.send({"error": "No text found. Try a closer crop of the plate."}, status=422)
        self.send({**area, "plate": plate, "ms": round((time.perf_counter() - start) * 1000)})


if __name__ == "__main__":
    try:
        model = load_model()
    except ModuleNotFoundError as exc:
        if exc.name != "fast_plate_ocr" or not shutil.which("tesseract"):
            raise
        print("FastPlateOCR unavailable. Using Tesseract.", flush=True)
        model = None
    port = int(os.getenv("PORT", "8000"))
    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
