#!/usr/bin/env python3
"""Edge-AI NPU Phase 2A Interactive Vision Demo Web Server (zero external web dependencies).

Usage:
    .venv/bin/python apps/vision_demo/server.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import pathlib
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.vision_demo.engine import VisionDemoEngine
from apps.vision_demo.fetch_models import MODELS_DIR, ensure_assets

INDEX_HTML = pathlib.Path(__file__).resolve().parent / "index.html"
ENGINE: VisionDemoEngine | None = None


class VisionDemoHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: ANN002
        sys.stderr.write(f"[vision_demo] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: pathlib.Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        assert ENGINE is not None
        parsed = urlparse(self.path)
        p = parsed.path
        if p in ("/", "/index.html"):
            self._send_file(INDEX_HTML, "text/html; charset=utf-8")
            return
        if p == "/api/status":
            self._send_json(ENGINE.status_payload())
            return
        if p.startswith("/api/sample/"):
            fname = pathlib.Path(unquote(p[len("/api/sample/") :])).name
            self._send_file(MODELS_DIR / fname)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        assert ENGINE is not None
        parsed = urlparse(self.path)
        p = parsed.path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 64 * 1024 * 1024:
                self._send_json({"error": f"Invalid Content-Length: {length}"}, HTTPStatus.BAD_REQUEST)
                return
            body = self.rfile.read(length)
            req = json.loads(body.decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Bad JSON request: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            if p == "/api/infer":
                out = ENGINE.infer(
                    model_id=str(req.get("model_id", "yolov8n_320")),
                    rgb_b64=str(req["rgb_b64"]),
                    img_size=int(req.get("img_size", 320)),
                    conf_thresh=float(req.get("conf_thresh", 0.25)),
                    iou_thresh=float(req.get("iou_thresh", 0.45)),
                    run_fp32_ref=bool(req.get("run_fp32_ref", True)),
                )
                self._send_json(out)
                return
            if p == "/api/rtl_verify":
                out = ENGINE.verify_real_rtl(model_id=str(req.get("model_id", "yolov8n_320")))
                self._send_json(out)
                return
            self._send_json({"error": f"Unknown endpoint {p}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main() -> None:
    global ENGINE
    ap = argparse.ArgumentParser(description="Edge-AI NPU Phase 2A Interactive Vision Demo Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--skip-fetch", action="store_true", help="Skip downloading missing assets")
    ap.add_argument("--precompile", default="", help="Optional comma-separated model IDs to precompile at startup")
    args = ap.parse_args()

    if not args.skip_fetch:
        ensure_assets()

    ENGINE = VisionDemoEngine()
    if args.precompile:
        for mid in [x.strip() for x in args.precompile.split(",") if x.strip()]:
            print(f"[vision_demo] Precompiling {mid}...")
            ENGINE.ensure_compiled(mid)

    srv = ThreadingHTTPServer((args.host, args.port), VisionDemoHandler)
    print(f"================================================================")
    print(f" Edge-AI NPU Phase 2A Vision Demo App Ready!")
    print(f" Open in browser: http://{args.host}:{args.port}")
    print(f"================================================================", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[vision_demo] Shutting down.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
