"""Phần chọn thiết bị và quản lý phiên của MitusOCR. GPU được giả lập để chạy được trên mọi máy."""
import onnxruntime as ort
import pytest
from conftest import SAMPLES

import mitus.ocr as mod
from mitus.ocr import MitusOCR

REAL = ort.InferenceSession


def spy(monkeypatch, make=None):
    """Ghi lại mọi phiên được mở: [(tên tệp, SessionOptions, providers)]."""
    log = []

    def session(path, opts, providers, **kw):
        assert kw == {"enable_fallback": 0}
        log.append((str(path), opts, providers))
        return make(path, opts, providers) if make else REAL(path, opts, ["CPUExecutionProvider"])
    monkeypatch.setattr(mod.ort, "InferenceSession", session)
    return log


def test_cpu_does_not_spin(monkeypatch):
    log = spy(monkeypatch)
    MitusOCR(device="cpu")
    assert all(o.get_session_config_entry("session.intra_op.allow_spinning") == "0" for _, o, _ in log)


def test_threads(monkeypatch):
    log = spy(monkeypatch)
    MitusOCR(device="cpu", threads=2)
    assert log[0][1].intra_op_num_threads == 2


def test_unknown_device():
    with pytest.raises(ValueError, match="auto, cuda, dml, cpu"):
        MitusOCR(device="gpu")


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="det.onnx"):
        MitusOCR(weights=tmp_path, device="cpu")


@pytest.mark.parametrize("n", [0, -5, 10, 100000])
def test_det_size(n):
    with pytest.raises(ValueError, match="det_size"):
        MitusOCR(device="cpu", det_size=n)


def fake_gpu(monkeypatch, fail):
    """Máy có DirectML nhưng fail(path) quyết định phiên GPU nào hỏng. Phiên GPU còn lại chạy thật trên CPU."""
    class Session:
        def __init__(self, path, opts, dml):
            if dml and fail(str(path)):
                raise RuntimeError("DML hỏng giả lập")
            self.s, self.dml = REAL(path, opts, ["CPUExecutionProvider"]), dml
            self.run = self.s.run

        def get_providers(self):
            return ["DmlExecutionProvider"] if self.dml else self.s.get_providers()
    monkeypatch.setattr(mod.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    return spy(monkeypatch, lambda p, o, ep: Session(p, o, "Dml" in str(ep)))


def test_auto_falls_back_to_cpu(monkeypatch):
    fake_gpu(monkeypatch, lambda path: True)
    m = MitusOCR()
    assert m.device == "CPUExecutionProvider" and not m.gpu
    assert len(m.read(SAMPLES / "05_danh_thiep.png")) == 7
    assert "giả lập" in m.why["dml"]
    with pytest.raises(RuntimeError, match="dml: RuntimeError: DML hỏng giả lập"):
        MitusOCR(device="dml")


def test_nan_gpu_is_skipped(monkeypatch):
    import numpy as np
    fake_gpu(monkeypatch, lambda path: False)
    make = mod.ort.InferenceSession

    def session(path, opts, ep, **kw):
        s = make(path, opts, ep, **kw)
        if s.dml:
            s.run = lambda *a: [np.zeros((8, 80), np.int32), np.full((8, 80), np.nan, np.float16)]
        return s
    monkeypatch.setattr(mod.ort, "InferenceSession", session)
    m = MitusOCR()
    assert not m.gpu and "NaN" in m.why["dml"]


def test_gpu_without_fp16_uses_fp32(monkeypatch):
    log = fake_gpu(monkeypatch, lambda path: "fp16" in path)
    m = MitusOCR()
    assert m.gpu and not m.half
    assert len(m.read(SAMPLES / "05_danh_thiep.png")) == 7
    assert not any("fp16" in p for p, *_ in log[1:])


def read_parallel(m, img, threads=6, times=3):
    from concurrent.futures import ThreadPoolExecutor
    want = [r["text"] for r in m.read(img)]
    with ThreadPoolExecutor(threads) as ex:
        for got in ex.map(lambda _: [r["text"] for r in m.read(img)], range(threads * times)):
            assert got == want


def test_threads_never_overlap_on_gpu(monkeypatch):
    import threading
    import time
    fake_gpu(monkeypatch, lambda path: "fp16" in path)
    m, busy = MitusOCR(), threading.Lock()
    net = m.net

    def guarded(*a):
        s = net(*a)

        class One:
            def run(self, *b):
                assert busy.acquire(blocking=False), "hai luồng cùng chạy GPU"
                time.sleep(.002)
                try:
                    return s.run(*b)
                finally:
                    busy.release()
        return One()
    m.net = guarded
    read_parallel(m, SAMPLES / "05_danh_thiep.png", 4, 2)


def test_threads_cpu(ocr):
    read_parallel(ocr, SAMPLES / "05_danh_thiep.png", 4, 2)


@pytest.mark.skipif(not __import__("os").environ.get("MITUS_TEST_GPU"), reason="đặt MITUS_TEST_GPU=1 để thử trên GPU thật")
def test_threads_real_gpu():
    read_parallel(MitusOCR(device="dml"), SAMPLES / "01_hoa_don.png", 6, 10)


def test_timing_is_per_thread(ocr):
    import threading
    ocr.read(SAMPLES / "05_danh_thiep.png")
    seen = []
    t = threading.Thread(target=lambda: seen.append(ocr.timing))
    t.start(), t.join()
    assert seen == [{}] and ocr.timing["total"] > 0


def test_session_cache_is_bounded(monkeypatch):
    fake_gpu(monkeypatch, lambda path: "fp16" in path)
    monkeypatch.setattr(mod, "MAX_NETS", 3)
    m = MitusOCR()
    first = m.net("rec", 8, 32, 96)
    for w in (192, 320, 96, 480, 640):
        m.net("rec", 8, 32, w)
    assert [k[3] for k in m.nets] == [96, 480, 640]          # 96 vừa dùng lại nên còn
    assert m.net("rec", 8, 32, 96) is first


def test_recovers_from_lost_gpu(monkeypatch):
    fake_gpu(monkeypatch, lambda path: "fp16" in path)
    m = MitusOCR()
    want = m.read(SAMPLES / "05_danh_thiep.png")

    def dead(*a):
        raise RuntimeError("DXGI_ERROR_DEVICE_REMOVED")
    for s in m.nets.values():
        s.run = dead
    assert m.read(SAMPLES / "05_danh_thiep.png") == want


def test_close():
    with MitusOCR(device="cpu") as m:
        assert len(m.read(SAMPLES / "05_danh_thiep.png")) == 7
    assert not m.nets
    assert len(m.read(SAMPLES / "05_danh_thiep.png")) == 7


def test_device_id(monkeypatch):
    log = fake_gpu(monkeypatch, lambda path: False)
    MitusOCR(device="dml", device_id=1)
    assert log[0][2] == [("DmlExecutionProvider", {"device_id": "1"})]


def test_warmup(monkeypatch):
    log = fake_gpu(monkeypatch, lambda path: "fp16" in path)
    m = MitusOCR().warmup([(400, 700)])
    n = len(log)
    m.read(SAMPLES / "05_danh_thiep.png")                    # 400 x 700
    assert len(log) == n


def test_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MITUS_DEVICE", "cpu")
    assert MitusOCR().device == "CPUExecutionProvider"
    monkeypatch.setenv("MITUS_WEIGHTS", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        MitusOCR()
