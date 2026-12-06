"""Serve the verified detector as a local image-upload demonstration."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageOps, JpegImagePlugin, PngImagePlugin, WebPImagePlugin


ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_suffix(".html")
CHECKPOINT = ROOT / "results/scale_aware_training/pilot_v1/train320/train/weights/epoch11.pt"
EXPECTED_SHA = "5663d34d273315cb34108a477e284eaa4b5c77f4fca8f4fc7e2e6c9988aef548"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def decode_upload(payload):
    if not 0 < len(payload) <= MAX_BYTES:
        raise ValueError("Choose a JPEG, PNG, or WebP image up to 10 MiB.")
    if payload.startswith(b"\xff\xd8\xff"):
        decoder = JpegImagePlugin.JpegImageFile
    elif payload.startswith(b"\x89PNG\r\n\x1a\n"):
        decoder = PngImagePlugin.PngImageFile
    elif payload.startswith(b"RIFF") and payload[8:12] == b"WEBP":
        decoder = WebPImagePlugin.WebPImageFile
    else:
        raise ValueError("The uploaded image could not be decoded.")
    try:
        with decoder(BytesIO(payload)) as image:
            if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Use a still image of at most 20 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (SyntaxError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The uploaded image could not be decoded.") from error


def handler_for(detector, title, sample=None):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, content_type, content):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def reply_json(self, status, data):
            self.reply(status, "application/json", json.dumps(data).encode())

        def do_GET(self):
            if self.path == "/":
                self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif self.path == "/model":
                self.reply_json(200, {"name": title, "sample_available": sample is not None})
            elif self.path == "/sample" and sample is not None:
                self.reply(200, "application/octet-stream", sample)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{self.server.server_port}"):
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("Choose an image up to 10 MiB.")
                self.connection.settimeout(15)
                image = decode_upload(self.rfile.read(size))
            except (ValueError, TimeoutError) as error:
                self.reply_json(400, {"error": str(error)})
                return

            try:
                from src.detection.ultralytics_detector import detections_to_dicts

                detections, result, seconds = detector.predict(image, image_size=320)
                rendered = Image.fromarray(result.plot()[:, :, ::-1])
                rendered.thumbnail((1600, 1600))
                buffer = BytesIO()
                rendered.save(buffer, format="JPEG", quality=88)
                self.reply_json(200, {"detections": detections_to_dicts(detections),
                                      "duration_ms": seconds * 1000,
                                      "image": base64.b64encode(buffer.getvalue()).decode()})
            except (RuntimeError, ValueError, OSError) as error:
                self.log_error("Inference failed: %s", error)
                self.reply_json(500, {"error": "Inference failed. Check the local server log."})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=CHECKPOINT)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--sample", type=Path, help="Optional local image to offer in the demo")
    args = parser.parse_args()
    sample = None
    if args.sample is not None:
        try:
            with args.sample.open("rb") as stream:
                sample = stream.read(MAX_BYTES + 1)
            decode_upload(sample)
        except (OSError, ValueError) as error:
            parser.error(f"Cannot load sample: {error}")
    if not args.model.is_file():
        parser.error("Local detector checkpoint is missing. Use --model with an existing detection .pt file.")
    if args.model.resolve() == CHECKPOINT.resolve():
        with args.model.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != EXPECTED_SHA:
                parser.error("The archived ARMBench detector failed its checksum check.")
    from src.detection.ultralytics_detector import UltralyticsDetector

    detector = UltralyticsDetector(str(args.model))
    if detector.model.task != "detect":
        parser.error("The demo requires a detection checkpoint. Mask evaluation is documented separately.")
    title = "YOLO26n · ARMBench Object · seed 0" if args.model.resolve() == CHECKPOINT.resolve() else args.model.name
    with HTTPServer(("127.0.0.1", args.port), handler_for(detector, title, sample)) as server:
        print(f"Open http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
