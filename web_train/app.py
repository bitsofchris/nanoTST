from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import urlparse

if __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from web_train.trainer import TrainerManager, TrainingConfig, describe_network, list_runs, preview_data


HOST = "127.0.0.1"
PORT = 8000
STATIC_DIR = Path(__file__).resolve().parent / "static"
MANAGER = TrainerManager()


class AppHandler(BaseHTTPRequestHandler):
    server_version = "NanoTSTWeb/0.1"

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._send_json(MANAGER.state())
            return
        if parsed.path == "/api/runs":
            self._send_json(list_runs())
            return
        if parsed.path in {"/", "/index.html"}:
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return
        if parsed.path.startswith("/static/"):
            target = STATIC_DIR / parsed.path.removeprefix("/static/")
            content_type = {
                ".css": "text/css; charset=utf-8",
                ".js": "application/javascript; charset=utf-8",
                ".html": "text/html; charset=utf-8",
            }.get(target.suffix, "application/octet-stream")
            self._send_file(target, content_type)
            return
        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/start":
                payload = self._read_json()
                config = TrainingConfig.from_payload(payload)
                self._send_json(MANAGER.start(config))
                return
            if parsed.path == "/api/pause":
                self._send_json(MANAGER.pause())
                return
            if parsed.path == "/api/resume":
                self._send_json(MANAGER.resume())
                return
            if parsed.path == "/api/stop":
                self._send_json(MANAGER.stop())
                return
            if parsed.path == "/api/save":
                self._send_json(MANAGER.save())
                return
            if parsed.path == "/api/network":
                payload = self._read_json()
                config = TrainingConfig.from_payload(payload)
                self._send_json(describe_network(config))
                return
            if parsed.path == "/api/data-preview":
                payload = self._read_json()
                config = TrainingConfig.from_payload(payload)
                self._send_json(preview_data(config))
                return
            if parsed.path == "/api/attention":
                payload = self._read_json()
                self._send_json(
                    MANAGER.attention(
                        case_name=str(payload.get("case", "sine")),
                        layer=int(payload.get("layer", 0)),
                        head=int(payload.get("head", 0)),
                    )
                )
                return
            if parsed.path == "/api/probes":
                payload = self._read_json()
                self._send_json(
                    MANAGER.probes(
                        factor=str(payload.get("factor", "family_id")),
                        summary=str(payload.get("summary", "last")),
                    )
                )
                return
            if parsed.path == "/api/features":
                payload = self._read_json()
                feature_value = payload.get("feature")
                feature = None if feature_value in {None, ""} else int(feature_value)
                self._send_json(
                    MANAGER.features(
                        layer=str(payload.get("layer", "final_norm")),
                        factor=str(payload.get("factor", "freq")),
                        feature=feature,
                        summary=str(payload.get("summary", "last")),
                    )
                )
                return
            if parsed.path == "/api/intervention":
                payload = self._read_json()
                self._send_json(
                    MANAGER.intervention(
                        case_name=str(payload.get("case", "sine")),
                        target=str(payload.get("target", "blocks.0.attn")),
                        scale=float(payload.get("scale", 0.0)),
                    )
                )
                return
            self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), AppHandler)
    print(f"NanoTST web training cockpit: http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
