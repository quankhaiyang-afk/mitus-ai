"""Máy chủ HTTP nhỏ: POST /read với thân là tệp ảnh -> JSON.  python -m mitus.serve [--port 8765]

    curl --data-binary @anh.png http://127.0.0.1:8765/read
"""
import argparse
import hmac
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

from . import __version__


def flag(v):
    if v not in ("0", "1"):
        raise ValueError(f"cần 0 hoặc 1, đang nhận {v!r}")
    return v == "1"


OPTIONS = {"min_conf": float, "symbols": flag, "rotate": flag, "words": flag, "order": str, "region": lambda v: [int(n) for n in v.split(",")]}


def options(query):
    out = {}
    for k, v in parse_qsl(query, keep_blank_values=True):
        if k not in OPTIONS:
            raise ValueError(f"không có tuỳ chọn {k!r}, chỉ có {', '.join(OPTIONS)}")
        out[k] = OPTIONS[k](v)
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30                                             # khách gửi quá chậm thì ngắt
    unread = 0

    def reply(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if code >= 400:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        if code >= 400:
            self.linger()

    def linger(self):
        """Nhận nốt phần thân chưa đọc rồi mới đóng; đóng ngay thì bên gọi thấy lỗi mạng thay vì mã lỗi."""
        self.close_connection, left = True, min(self.unread, 64 << 20)
        try:
            while left > 0 and (got := len(self.rfile.read1(min(left, 1 << 16)))):
                left -= got
        except OSError:                                      # bên gọi đã đóng trước
            pass

    def body(self, size):
        self.unread = 0
        return self.rfile.read(size)

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {"error": "chỉ có GET /health và POST /read"})
        self.reply(200, {"ok": True, "version": __version__, "device": self.server.ocr.device, "images": self.server.images})

    def do_POST(self):
        n = self.headers.get("Content-Length") or ""
        self.unread = int(n) if n.isdecimal() else 0
        url = urlsplit(self.path)
        if url.path != "/read":
            return self.reply(404, {"error": "chỉ có POST /read"})
        if self.server.token and not hmac.compare_digest((self.headers.get("Authorization") or "").encode(), f"Bearer {self.server.token}".encode()):
            return self.reply(401, {"error": "thiếu hoặc sai mã truy cập"})
        size = self.headers.get("Content-Length") or ""
        if not size.isdecimal():
            return self.reply(411, {"error": "thiếu Content-Length hợp lệ"})
        size = int(size)
        if size > self.server.max_bytes:
            return self.reply(413, {"error": f"tệp quá lớn, tối đa {self.server.max_bytes >> 20} MB"})
        if not self.server.slots.acquire(blocking=False):
            return self.reply(503, {"error": "đang bận, thử lại sau"})
        try:
            opts = options(url.query)
            lines = self.server.ocr.read(self.body(size), **opts)
        except ValueError as e:
            return self.reply(400, {"error": str(e)})
        finally:
            self.server.slots.release()
        with self.server.count:
            self.server.images += 1
        self.reply(200, {"lines": lines, "ms": round(self.server.ocr.timing["total"], 1)})


def make_server(ocr, host="127.0.0.1", port=8765, max_mb=20, token="", busy=16):
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise ValueError(f"Nghe trên {host} là mở cho máy khác: cần đặt biến môi trường MITUS_TOKEN")
    s = ThreadingHTTPServer((host, port), Handler)
    s.daemon_threads = True
    s.ocr, s.max_bytes = ocr, max_mb << 20
    s.token, s.slots = token, threading.BoundedSemaphore(busy)
    s.images, s.count = 0, threading.Lock()
    return s


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="mitus.serve", description="Máy chủ OCR qua HTTP.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", choices=["auto", "cuda", "dml", "cpu"])
    ap.add_argument("--max-mb", type=int, default=20, help="cỡ tệp tối đa")
    ap.add_argument("--threads", type=int, default=0, help="số luồng CPU, 0 là tự chọn")
    ap.add_argument("--device-id", type=int, help="chọn GPU khi máy có nhiều card")
    ap.add_argument("--det-size", type=int, default=960, help="cỡ ô dò")
    ap.add_argument("--weights", help="thư mục trọng số khác")
    a = ap.parse_args(argv)
    from .ocr import MitusOCR
    ocr = MitusOCR(weights=a.weights, device=a.device, det_size=a.det_size, threads=a.threads, device_id=a.device_id).warmup()
    s = make_server(ocr, a.host, a.port, a.max_mb, os.environ.get("MITUS_TOKEN", ""))
    print(f"Mitus đang nghe ở http://{a.host}:{a.port} ({ocr.device})", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        s.server_close()


if __name__ == "__main__":
    main()
