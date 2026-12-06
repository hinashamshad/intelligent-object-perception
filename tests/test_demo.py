from io import BytesIO
from http.client import HTTPConnection
from http.server import HTTPServer
import json
from threading import Thread

from PIL import Image
import pytest

from scripts.demo import decode_upload, handler_for


@pytest.mark.parametrize("format_name, mode", [("PNG", "RGBA"), ("JPEG", "RGB"), ("WEBP", "RGB")])
def test_demo_accepts_a_still_image_and_normalizes_rgb(format_name, mode):
    buffer = BytesIO()
    Image.new(mode, (12, 8)).save(buffer, format=format_name)
    image = decode_upload(buffer.getvalue())
    assert (image.size, image.mode) == ((12, 8), "RGB")


@pytest.mark.parametrize("payload", [b"", b"<html>not an image</html>", b"x" * (10 * 1024**2 + 1)])
def test_demo_rejects_invalid_uploads(payload):
    with pytest.raises(ValueError):
        decode_upload(payload)


def test_local_demo_reports_configuration_and_rejects_invalid_posts():
    with HTTPServer(("127.0.0.1", 0), handler_for(None, "Local detector", b"sample")) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            connection.request("GET", "/model")
            response = connection.getresponse()
            assert response.status == 200
            assert json.loads(response.read()) == {"name": "Local detector", "sample_available": True}
            connection.request("GET", "/sample")
            response = connection.getresponse()
            assert response.read() == b"sample"
            connection.request("POST", "/predict", b"invalid")
            response = connection.getresponse()
            assert response.status == 400
            assert "could not be decoded" in json.loads(response.read())["error"]
            connection.request("POST", "/predict", b"invalid", {"Origin": "https://example.com"})
            response = connection.getresponse()
            assert response.status == 403
            response.read()
        finally:
            connection.close()
            server.shutdown()
            thread.join()
