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

from PIL import Image, ImageFilter, ImageOps, ImageStat

try:
    from plate_layout import detect_layout, find_plate
except ModuleNotFoundError as exc:
    if exc.name not in ("cv2", "numpy"):
        raise
    detect_layout = find_plate = None

STATIC = Path(__file__).parent / "static"
MODEL = "cct-s-v2-global-model"
LIMIT = 10 * 1024 * 1024
HEIGHT = 250
# (side margin as a share of width, blur at HEIGHT pixels). The margin keeps tight
# crops from filling the frame; the blur smooths security print inside characters.
READS = ((0.25, 3), (0.4, 2), (0.6, 3))
MIN_CONFIDENCE = 0.8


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
    if not layout or not layout[1]:
        # Loose or tilted photo: isolate the plate, then look for the row again.
        plate = find_plate(image)
        found = plate and detect_layout(plate)
        if found and found[1]:
            # Coordinates would refer to the levelled plate, so none are returned.
            return plate.crop(found[1]), {"trimmed": True}
    if not layout:
        return image, {}
    flag, row = layout
    w, h = image.size

    def percentages(box):
        return [round(100*v/size, 2) for v, size in zip(box, (w, h, w, h))]

    if row:
        return image.crop(row), {"serial": percentages(row), "trimmed": True}
    # Keep the full registration if no distinct row can be located.
    l, t, r, b = flag
    pad = max(1, h//60)
    box = max(0, l-pad), max(0, t-pad), min(w, r+pad), min(h, b+pad)
    fill_box(image, box)
    return image, {"flag": percentages(box)}


def variants(image):
    """Same plate at one height, with different side margins and smoothing."""
    width = max(1, round(image.width * HEIGHT / image.height))
    base = image.resize((width, HEIGHT), Image.Resampling.LANCZOS)
    result = []
    for margin, radius in READS:
        side = round(width * margin)
        # Stretch the edge pixels outward so the margin matches the plate.
        padded = Image.new("RGB", (width + 2 * side, HEIGHT + 20))
        padded.paste(base.crop((0, 0, 1, HEIGHT)).resize((side, HEIGHT)), (0, 10))
        padded.paste(base.crop((width - 1, 0, width, HEIGHT)).resize((side, HEIGHT)), (width + side, 10))
        padded.paste(base, (side, 10))
        padded.paste(padded.crop((0, 10, padded.width, 11)).resize((padded.width, 10)), (0, 0))
        bottom = padded.crop((0, HEIGHT + 9, padded.width, HEIGHT + 10))
        padded.paste(bottom.resize((padded.width, 10)), (0, HEIGHT + 10))
        result.append(padded.filter(ImageFilter.GaussianBlur(radius)))
    return result


def vote(reads):
    """Pick each character by summed confidence among reads of the likeliest length."""
    lengths = {}
    for text, probs in reads:
        lengths[len(text)] = lengths.get(len(text), 0) + sum(probs) / max(1, len(probs))
    length = max(lengths, key=lengths.get)
    plate, confidence = "", []
    for i in range(length):
        scores = {}
        for text, probs in reads:
            if len(text) == length:
                scores[text[i]] = scores.get(text[i], 0) + probs[i]
        char = max(scores, key=scores.get)
        plate += char
        # Disagreement between reads lowers the score.
        confidence.append(scores[char] / len(reads))
    return plate, round(float(min(confidence, default=0)), 3)


def recognize(image):
    """Return (plate, confidence). Confidence is that of the weakest character."""
    if model is not None:
        reads = []
        with tempfile.TemporaryDirectory() as folder:
            for i, variant in enumerate(variants(image)):
                path = Path(folder) / f"{i}.png"
                variant.save(path)
                result = model.run(str(path), return_confidence=True)[0]
                probs = result.char_probs[:len(result.plate)]
                reads.append((result.plate, [float(p) for p in probs]))
        return vote(reads)

    data = io.BytesIO()
    image = ImageOps.autocontrast(image.convert("L"))
    image.thumbnail((1600, 600))
    image.save(data, "PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "7", "-c",
         "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
        input=data.getvalue(), capture_output=True, check=True, timeout=10,
    )
    return re.sub("[^A-Z0-9]", "", result.stdout.decode()), None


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
            plate, confidence = recognize(image)
        except Exception as exc:
            print(exc, flush=True)
            return self.send({"error": "OCR failed. Try another image."}, status=500)
        if not plate:
            return self.send({"error": "No text found. Try a closer crop of the plate."}, status=422)
        if confidence is not None:
            area = {**area, "confidence": confidence, "review": confidence < MIN_CONFIDENCE
                    or (automatic and not area.get("trimmed"))}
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
