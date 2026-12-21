"""Loopback review server with bounded uploads and same-origin edits."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import sqlite3
from threading import BoundedSemaphore
from urllib.parse import parse_qs, unquote, urlsplit

from .dataset import DOMAINS
from .io import CensusError, MAX_BYTES, canonical
from .metrics import report
from .review import ReviewStore
from .taxonomy import vocabulary

STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


class Station(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 8

    def __init__(self, port, database, predictor):
        self.store = ReviewStore(database, predictor)
        self.slots = BoundedSemaphore(4)
        self.inference = BoundedSemaphore(1)
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
            self.shutdown_request(request)
            return
        super().process_request(request, address)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(40)
        super().setup()

    def emit(self, code, payload, media="application/json"):
        if isinstance(payload, dict) or isinstance(payload, list):
            payload = canonical(payload)
        self.send_response(code)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; img-src 'self' blob:; script-src 'self'; style-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(payload)

    def dispatch(self, method):
        port = self.server.server_port
        if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            raise CensusError("host", "Review is only available through loopback")
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
            raise CensusError("origin", "Cross-origin requests are disabled")
        parsed = urlsplit(self.path)
        path = parsed.path
        store = self.server.store
        if method == "GET" and path in STATIC:
            name, media = STATIC[path]
            return self.emit(200, files("scene_census").joinpath("static", name).read_bytes(), media + "; charset=utf-8")
        if method == "GET" and path == "/api/taxonomy":
            return self.emit(200, {**vocabulary(), "domains": DOMAINS,
                                   "model_sha256": store.predictor.model_sha,
                                   "source": store.predictor.meta["source"]})
        if path == "/api/reviews":
            if method == "GET":
                offset = int(parse_qs(parsed.query).get("offset", ["0"])[0])
                if not 0 <= offset <= 2000:
                    raise CensusError("offset", "Invalid explorer page")
                return self.emit(200, store.list(offset))
            self.check_write()
            domain = self.headers.get("X-Scene-Domain", "standard")
            if domain not in DOMAINS:
                raise CensusError("domain", "Unknown benchmark-style domain")
            payload = self.body(MAX_BYTES)
            if not self.server.inference.acquire(timeout=15):
                raise CensusError("busy", "Inference is busy. Retry this image")
            try:
                record = store.add(payload, unquote(self.headers.get("X-Scene-Name", "Image")),
                                   self.headers.get("X-Scene-Tile") == "1", domain)
            finally:
                self.server.inference.release()
            return self.emit(201, record)
        parts = path.strip("/").split("/")
        if len(parts) not in (3, 4) or parts[:2] != ["api", "reviews"]:
            raise CensusError("not_found", "Route does not exist")
        ident, operation = parts[2], parts[3] if len(parts) == 4 else ""
        if method == "GET":
            row = store.one(ident)
            if operation == "image":
                return self.emit(200, row["pixels"], "image/png")
            if operation == "metrics":
                if row["truth"] is None:
                    raise CensusError("not_found", "Attach a reference annotation to compute metrics")
                truth = json.loads(row["truth"])
                data = {"id": ident, "site": ident, "truth": truth}
                return self.emit(200, {key: report([{**data, "prediction": json.loads(row[column])}], bootstrap=0)
                                       for key, column in (("prediction", "prediction"), ("edited", "edited"))})
            if not operation:
                return self.emit(200, store.record(row))
        if method == "POST":
            self.check_write()
            request = json.loads(self.body(12_000_000 if operation == "truth" else 150_000))
            if operation == "edit":
                return self.emit(200, store.edit(ident, request))
            if operation == "truth":
                store.set_truth(ident, request)
                return self.emit(200, {"saved": True})
        raise CensusError("not_found", "Route does not exist")

    def check_write(self):
        if self.headers.get("X-Scene-Request") != "review-v1":
            raise CensusError("origin", "Missing same-origin review request header")

    def body(self, limit):
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= limit:
            raise CensusError("byte_limit", f"Request must contain 1 to {limit} bytes")
        payload = self.rfile.read(size)
        if len(payload) != size:
            raise CensusError("body", "Incomplete request")
        return payload

    def handle_method(self, method):
        try:
            return self.dispatch(method)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except CensusError as error:
            status = {"not_found": 404, "host": 403, "origin": 403, "conflict": 409,
                      "byte_limit": 413, "busy": 503, "workspace_limit": 507}.get(error.code, 422)
            self.emit(status, {"error": error.code, "message": str(error)})
        except (ValueError, TypeError, AttributeError) as error:
            self.emit(422, {"error": "request", "message": str(error)})
        except sqlite3.Error:
            self.emit(HTTPStatus.INSUFFICIENT_STORAGE,
                      {"error": "workspace_write", "message": "Review storage refused the operation"})

    def do_GET(self):
        self.handle_method("GET")

    def do_POST(self):
        self.handle_method("POST")
