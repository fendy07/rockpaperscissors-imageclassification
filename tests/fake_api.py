"""
API tiruan untuk menguji UI tanpa TensorFlow. Hasilnya tetap, bukan prediksi model.
    python tests/fake_api.py            # http://localhost:8000
"""

import json
from email import message_from_bytes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PREDICTION = {
    "label": "scissors",
    "confidence": 0.962,
    "probabilities": {"paper": 0.031, "rock": 0.007, "scissors": 0.962},
}
IMAGE_SIGNATURES = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.reply(*self.server.health)
        else:
            self.reply(404, {"detail": "Not Found"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.path != "/predict":
            return self.reply(404, {"detail": "Not Found"})
        message = message_from_bytes(
            b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body
        )
        parts = {
            part.get_param("name", header="content-disposition"): part
            for part in message.get_payload()
        }
        if "file" not in parts:
            return self.reply(422, {"detail": [{"msg": "Field required"}]})
        self.server.uploads.append(parts["file"].get_filename())
        if self.server.predict is not None:
            return self.reply(*self.server.predict)
        if not parts["file"].get_payload(decode=True).startswith(IMAGE_SIGNATURES):
            return self.reply(415, {"detail": "Unsupported image type"})
        self.reply(200, PREDICTION)

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def make_server(port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.health = (200, {"status": "ok"})
    server.predict = None   # isi (status, body) untuk memaksa jawaban tertentu
    server.uploads = []
    return server


if __name__ == "__main__":
    print("API tiruan di http://localhost:8000")
    make_server(8000).serve_forever()
