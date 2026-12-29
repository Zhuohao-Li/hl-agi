"""Serve the pronunciation dictionary and its API on this computer only."""

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np

from .acoustic import RATE
from .book import DEFAULT, Book, encode

HOST = "127.0.0.1"
PAGE = Path(__file__).with_name("voice.html")
MAX_BODY = 132_000  # 128,000 bytes of base64 for 6 s plus JSON and escaped Unicode


def parse_clip(raw: bytes):
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("pcm"), str):
        raise TypeError("Expected a base64 PCM16LE clip")
    label, tag = data.get("label", ""), data.get("tag", "")
    if not isinstance(label, str) or not isinstance(tag, str) or len(tag) > 24:
        raise ValueError("Expected text and an optional dialect of up to 24 characters")
    try:
        pcm = base64.b64decode(data["pcm"], validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64") from exc
    if len(pcm) % 2 or not 0 < len(pcm) <= 2 * RATE * 6:
        raise ValueError("Expected mono 8 kHz PCM16LE up to six seconds")
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    return encode(samples), label.strip(), tag.strip()


class VoiceServer(ThreadingHTTPServer):
    def __init__(self, book: Path = DEFAULT, port: int = 8765):
        self.path = book
        self.lock = Lock()
        super().__init__((HOST, port), Handler)

    def api(self, path: str, body: bytes = b""):
        if path != "/status":
            code, label, tag = parse_clip(body)
        # Reload inside the lock so concurrent teaching doesn't lose examples.
        with self.lock:
            book = Book.load(self.path)
            if path == "/teach":
                book.teach(label, code, tag)
                book.save(self.path)
        matches = book.rank(code, tag)[:3] if path == "/recognize" else []
        labels = sorted({item.text for item in book.items})
        return {
            "words": len(labels),
            "templates": len(book.items),
            "bytes": len(book.dump()),
            "labels": labels,
            "results": [{"text": word, "distance": cost} for word, cost in matches],
        }


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def local(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        allowed = {f"{HOST}:{port}", f"localhost:{port}"}
        if port == 80:
            allowed.update((HOST, "localhost"))
        if host not in allowed or len(self.headers.get_all("Host", [])) != 1:
            return False
        origins = self.headers.get_all("Origin", [])
        # Navigation and same-origin GET requests typically omit Origin.
        return origins == [f"http://{host}"] or (self.command == "GET" and not origins)

    def reply(self, code, content):
        html = isinstance(content, bytes)
        data = content if html else json.dumps(content).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(data)

    def respond(self, body=b""):
        try:
            data = self.server.api(self.path, body)
        except (TypeError, ValueError) as exc:
            return self.reply(400, {"error": str(exc)})
        except OSError:
            return self.reply(500, {"error": "Cannot read or save local dictionary"})
        self.reply(200, data)

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "Use the local server address"})
        if self.path == "/":
            return self.reply(200, PAGE.read_bytes())
        if self.path == "/status":
            return self.respond()
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.local():
            return self.reply(403, {"error": "Expected a same-origin request"})
        if self.path not in ("/recognize", "/teach"):
            return self.reply(404, {"error": "Not found"})
        if (
            len(self.headers.get_all("Content-Type", [])) != 1
            or self.headers.get_content_type() != "application/json"
        ):
            return self.reply(415, {"error": "Expected application/json"})
        sizes = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(sizes) != 1 or not sizes[0].isdecimal():
            return self.reply(400, {"error": "Expected one Content-Length"})
        if len(sizes[0]) > 6 or int(sizes[0]) > MAX_BODY:
            return self.reply(413, {"error": "Use a clip of at most six seconds"})
        size = int(sizes[0])
        body = self.rfile.read(size)
        if len(body) != size:
            return self.reply(400, {"error": "Incomplete request"})
        self.respond(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", type=Path, default=DEFAULT)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with VoiceServer(args.book, args.port) as server:
        print(f"http://{HOST}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
