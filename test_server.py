import io
import json
import shutil
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import server


class Request:
    def __init__(self, data):
        self.input = io.BytesIO(data)
        self.output = io.BytesIO()

    def settimeout(self, timeout):
        pass

    def makefile(self, *args):
        return self.input

    def sendall(self, data):
        self.output.write(data)


def request(path, body=None):
    method = "GET" if body is None else "POST"
    body = body or b""
    data = f"{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\n\r\n"
    client = Request(data.encode() + body)
    server.Handler(client, ("127.0.0.1", 0), None)
    headers, result = client.output.getvalue().split(b"\r\n\r\n", 1)
    return int(headers.split()[1]), result


class Tests(unittest.TestCase):
    @patch.object(server, "model", None, create=True)
    @unittest.skipUnless(shutil.which("tesseract"), "Requires Tesseract")
    def test_samples(self):
        for i, expected in enumerate(["AB12CDE", "M4821K", "TX7294"], 1):
            status, image = request(f"/{i}.png")
            self.assertEqual(status, 200)
            status, data = request("/api/read", image)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(data)["plate"], expected)

    def test_routes(self):
        self.assertIn(b"License plate reader", request("/")[1])
        self.assertEqual(request("/server.py")[0], 404)
        self.assertEqual(request("/api/read", b"invalid")[0], 400)
        self.assertEqual(request("/api/read", b"x" * (server.LIMIT + 1))[0], 413)

    @patch.object(server, "model", create=True)
    def test_adapter(self, model):
        model.run.return_value = [SimpleNamespace(plate="AB12CDE", char_probs=[.9]*7)]
        status, data = request("/api/read", request("/1.png")[1])
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["plate"], "AB12CDE")

    def test_vote(self):
        reads = [("A60", [.9, .6, .9]), ("A00", [.9, .9, .9]), ("A00", [.9, .9, .9])]
        self.assertEqual(server.vote(reads), ("A00", .6))

    @patch.object(server, "recognize", return_value=("ABC", .9))
    def test_crop_before_ocr(self, recognize):
        image = request("/1.png")[1]
        self.assertEqual(request("/api/read?crop=25,10,25,15", image)[0], 200)
        self.assertEqual(recognize.call_args.args[0].size, (306, 120))
        for invalid in ("50,0,50,0", "-1,0,0,0", "bad"):
            self.assertEqual(request("/api/read?crop=" + invalid, image)[0], 400)
        recognize.assert_called_once()

    @patch.object(server, "recognize", return_value=("ABC", .9))
    def test_symbols_before_crop(self, recognize):
        image = server.Image.new("RGB", (200, 100), "gold")
        image.paste("navy", (40, 20, 60, 80))
        image.paste("red", (140, 20, 160, 80))
        buf = io.BytesIO()
        image.save(buf, "PNG")
        path = "/api/read?crop=10,0,10,0&mask=200,200,300,800&mask=700,200,800,800"
        self.assertEqual(request(path, buf.getvalue())[0], 200)
        cleaned = recognize.call_args.args[0]
        self.assertEqual(cleaned.size, (160, 100))
        self.assertEqual(cleaned.getcolors(), [(16000, (255, 215, 0))])
        for invalid in ("0,0,1000,1000", "0,50,90,10", "0,0,1001,90", "abc"):
            self.assertEqual(request("/api/read?mask=" + invalid, buf.getvalue())[0], 400)
        recognize.assert_called_once()

    @patch.object(server, "recognize", return_value=("03602", .9))
    def test_auto_selection_and_manual_override(self, recognize):
        image = server.Image.new("RGB", (300, 100), "white")
        for i, color in enumerate(["green", "yellow", "red"]):
            image.paste(color, (40, 10+10*i, 80, 20+10*i))

        def read(query=""):
            buf = io.BytesIO()
            image.save(buf, "PNG")
            status, body = request("/api/read" + query, buf.getvalue())
            self.assertEqual(status, 200)
            return json.loads(body)

        self.assertIn("flag", read())
        self.assertEqual(recognize.call_args.args[0].getpixel((55, 22)), (255, 255, 255))
        for x in range(95, 220, 25):
            image.paste("black", (x, 30, x+16, 85))
        result = read("?auto=1&crop=0,0,0,0")
        self.assertIn("serial", result)
        self.assertEqual(result["plate"], "03602")
        for query in ("?auto=0", "?crop=1,0,0,0", "?mask=10,20,40,50"):
            self.assertNotIn("serial", read(query))
        image.paste("blue", (40, 20, 80, 30))
        # Without a valid tricolor, the main row is still readable.
        self.assertIsNone(server.detect_layout(image)[0])
        self.assertIn("serial", read())

    def test_auto_trim_smaller_edge_labels(self):
        for bg, fg in [("white", "black"), ("black", "white")]:
            image = server.Image.new("RGB", (400, 160), bg)
            for x in range(85, 325, 40):
                image.paste(fg, (x, 45, x+25, 118))
            for box in [(20, 35, 50, 82), (20, 90, 50, 137),
                        (350, 56, 370, 100), (175, 5, 200, 28),
                        (150, 135, 170, 155)]:
                image.paste(fg, box)
            cropped, area = server.auto_prepare(image)
            self.assertIn("serial", area)
            self.assertEqual(cropped.convert("L").histogram()[0 if fg == "black" else 255],
                             6 * 25 * 73)

    def test_ambiguous_rows_keep_full_image(self):
        image = server.Image.new("RGB", (400, 160), "white")
        for y in (10, 90):
            for x in range(70, 310, 40):
                image.paste("black", (x, y, x+25, y+60))
        self.assertIsNone(server.detect_layout(image))
