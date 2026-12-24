import http.client
import json
import threading

import pytest
from conftest import SAMPLES

from mitus.serve import make_server

CARD = (SAMPLES / "05_danh_thiep.png").read_bytes()


@pytest.fixture
def start(ocr):
    """start(**kw) mở máy chủ ở cổng trống, trả về hàm gọi call(method, path, body, headers) -> (mã, json)."""
    opened = []

    def go(**kw):
        s = make_server(ocr, port=0, **kw)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        opened.append(s)

        def call(method, path, body=None, headers={}):
            c = http.client.HTTPConnection("127.0.0.1", s.server_address[1], timeout=60)
            c.request(method, path, body, headers)
            r = c.getresponse()
            return r.status, json.loads(r.read())
        call.server = s
        return call
    yield go
    for s in opened:
        s.shutdown(), s.server_close()


def test_read(start):
    call = start()
    code, res = call("POST", "/read", CARD)
    assert code == 200 and len(res["lines"]) == 7 and res["ms"] > 0
    assert call("POST", "/read", b"khong phai anh")[0] == 400
    assert call("POST", "/read", b"")[0] == 400
    for _ in range(5):                                       # trả lỗi khi chưa đọc thân: bên gọi vẫn phải nhận được mã
        assert call("POST", "/khac", CARD * 20)[0] == 404


def test_options(start):
    call = start()
    res = call("POST", "/read?words=1&min_conf=0.5&region=0,0,700,120", CARD)[1]["lines"]
    assert 1 <= len(res) < 7 and res[0]["words"]
    for bad in ("la=1", "words=co", "order=x", "region=1,2", "min_conf=a"):
        assert call("POST", f"/read?{bad}", CARD)[0] == 400, bad


def test_size_limit(start):
    call = start(max_mb=1)
    assert call("POST", "/read", headers={"Content-Length": str(5 << 30)})[0] == 413     # không gửi thân: phải bị chặn ngay
    assert call("POST", "/read", headers={"Content-Length": "-5"})[0] == 411
    assert call("POST", "/read", CARD)[0] == 200


def test_health(start):
    call = start()
    call("POST", "/read", CARD)
    code, h = call("GET", "/health")
    assert code == 200 and h["ok"] and h["images"] == 1 and h["device"] == "CPUExecutionProvider"
    assert call("GET", "/")[0] == 404


def test_token(start, ocr):
    with pytest.raises(ValueError, match="MITUS_TOKEN"):
        make_server(ocr, "0.0.0.0", 0)
    call = start(token="ma-thu")
    assert call("POST", "/read", CARD)[0] == 401
    assert call("POST", "/read", CARD, {"Authorization": "Bearer sai"})[0] == 401
    assert call("POST", "/read", CARD, {"Authorization": "Bearer ma-thu"})[0] == 200


def test_busy(start):
    call = start(busy=1)
    call.server.slots.acquire()
    assert call("POST", "/read", CARD)[0] == 503
    call.server.slots.release()
    assert call("POST", "/read", CARD)[0] == 200
    assert call("POST", "/read", b"x")[0] == 400 and call("POST", "/read", CARD)[0] == 200     # lỗi cũng phải trả chỗ


def test_command_line(ocr, monkeypatch, capsys):
    import mitus.ocr
    from mitus import serve
    made = []
    monkeypatch.setattr(mitus.ocr, "MitusOCR", lambda **kw: made.append(kw) or ocr)
    monkeypatch.setattr(serve.ThreadingHTTPServer, "serve_forever", lambda s: (_ for _ in ()).throw(KeyboardInterrupt))
    serve.main(["--port", "0", "--threads", "4", "--det-size", "640"])
    assert made == [dict(weights=None, device=None, det_size=640, threads=4, device_id=None)] and "đang nghe" in capsys.readouterr().out
