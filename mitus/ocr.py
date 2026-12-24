"""Đọc chữ trong ảnh bằng ONNX Runtime (không cần torch)."""
import math
import os
import threading
import time
from collections import OrderedDict
from itertools import groupby

import cv2
import numpy as np
import onnxruntime as ort

from .charset import decode, decode_words
from .image import to_gray
from .layout import group_columns, group_rows

EP = {"cuda": ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
      "dml": ("DmlExecutionProvider", {"performance_preference": "high_performance"}),
      "cpu": ("CPUExecutionProvider", {})}
WIDTHS = (96, 192, 320, 480, 640, 800)  # các bề rộng cố định khi chạy GPU
BATCH = 8
WEIGHTS = [os.path.join(os.path.dirname(os.path.abspath(__file__)), *p) for p in (("..", "weights"), ("weights",))]   # trong repo, hoặc trong gói đã cài
MIN_TEXT = 16  # chiều cao dòng (px ở ảnh dò) mà dưới mức đó thì dò bắt đầu sót
ZOOM_AREA = 1_500_000  # ảnh nhiều điểm ảnh hơn mức này thì không phóng đôi, tránh chạy quá lâu
MAX_NETS = 32  # số phiên GPU giữ lại, mỗi cỡ ảnh một phiên


def find_lines(m, k):
    """Bản đồ dò -> danh sách (tâm, (rộng, cao), góc độ) theo toạ độ ảnh gốc, đã xếp theo thứ tự đọc. k: pixel gốc / pixel map."""
    m = m.astype(np.float32)
    n, lab = cv2.connectedComponents((m > .5).astype(np.uint8), connectivity=8)
    lab3 = cv2.dilate(lab.astype(np.float32), np.ones((3, 1), np.uint8)).astype(np.int32)    # thêm viền trên/dưới, nơi độ phủ < 0.5
    yy, xx = np.nonzero((lab3 > 0) & (m > .05))
    li, wt = lab3[yy, xx], m[yy, xx]
    mass, sx, sy = (np.bincount(li, wt * v, n) for v in (1, xx + .5, yy + .5))
    cs = cv2.findContours((m > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    ang = []
    for c in cs:
        (w, h), a = cv2.minAreaRect(c)[1:]
        if abs(a) > 45:                                      # quy ước góc khác nhau giữa các bản OpenCV
            a, w, h = a - math.copysign(90, a), h, w
        ang.append(a if w > 5 * h and w > 12 else None)      # dòng ngắn thì góc không tin được
    long = [a for a in ang if a is not None]
    page = float(np.median(long)) if long else 0.
    out = []
    for c, a in zip(cs, ang):
        a = page if a is None else a
        t = math.radians(a)
        R = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        p = (c[:, 0] + .5) @ R.T
        lo, hi = p.min(0) - .5, p.max(0) + .5
        w, h = hi - lo
        if w * h < 2:
            continue
        i = lab[c[0, 0, 1], c[0, 0, 0]]                      # tổng độ phủ / bề rộng = chiều cao mịn hơn một ô
        h = mass[i] / w * 2                                  # lõi cao 50%, thụt 0.25h mỗi đầu
        mid = np.array([(lo[0] + hi[0]) / 2, (R @ np.array([sx[i], sy[i]]) / mass[i])[1]])
        out.append((mid @ R * k, ((w + .5 * h + .24 * h) * k, h * 1.2 * k), a))  # thêm lề như line_image
    return [b for r in group_rows(out, page) for b in r]


def crop(g, box):
    """Cắt một dòng từ ảnh gốc, nắn thẳng, đưa về cao 32."""
    (w, h), t = box[1], math.radians(box[2])
    u, v = np.array([math.cos(t), math.sin(t)]) * w / 2, np.array([-math.sin(t), math.cos(t)]) * h / 2
    pts = np.float32([box[0] - u - v, box[0] + u - v, box[0] + u + v, box[0] - u + v])
    W = max(8, round(w * 32 / h))
    w, h = (max(1, round(w)), round(h)) if h > 32 else (W, 32)                               # dòng thấp: phóng thẳng tới cao 32
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) - .5
    x0, y0 = np.clip(np.floor(pts.min(0)).astype(int) - 3, 0, [g.shape[1] - 1, g.shape[0] - 1])   # chỉ lấy vùng quanh dòng
    x1, y1 = np.maximum(np.ceil(pts.max(0)).astype(int) + 3, [x0 + 1, y0 + 1])
    a = cv2.warpPerspective(g[y0:y1, x0:x1], cv2.getPerspectiveTransform(np.float32(pts - .5 - [x0, y0]), dst), (w, h), flags=cv2.INTER_LINEAR if h > 32 else cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE)
    return pts, a if h == 32 else cv2.resize(a, (W, 32), interpolation=cv2.INTER_AREA)


def tile_starts(n, size, overlap=128):
    """Vị trí đầu các ô dài size phủ kín đoạn dài n, là bội của 4 để khớp ô của bản đồ dò."""
    if n <= size:
        return [0]
    k = math.ceil((n - size) / (size - min(overlap, size // 4)))
    return [-(-(n - size) * i // k // 4) * 4 for i in range(k + 1)]


def trust(res):
    """Độ tin trung bình theo số ký tự của một kết quả đọc."""
    n = sum(len(r["text"]) for r in res)
    return sum(r["conf"] * len(r["text"]) for r in res) / n if n else 0.


def with_words(res):
    """Mọi thứ có "box" trong kết quả: từng dòng rồi từng từ của dòng."""
    for r in res:
        yield r
        yield from r.get("words", ())


def unturn(p, k, h, w):
    """Đưa toạ độ trên np.rot90(ảnh, k) về ảnh gốc cao h, rộng w."""
    x, y = p[:, 0], p[:, 1]
    return np.stack([(x, y), (w - y, x), (w - x, h - y), (y, h - x)][k], 1)


class MitusOCR:
    def __init__(self, weights=None, device=None, det_size=960, threads=0, device_id=None, tile=True):
        weights = weights or os.environ.get("MITUS_WEIGHTS") or next(filter(os.path.isdir, WEIGHTS), WEIGHTS[0])
        device = device or os.environ.get("MITUS_DEVICE") or "auto"
        if device != "auto" and device not in EP:
            raise ValueError(f"device phải là auto, {', '.join(EP)}; đang nhận {device!r}")
        if not 64 <= det_size <= 8192:
            raise ValueError(f"det_size phải từ 64 tới 8192, đang nhận {det_size}")
        for f in ("det.onnx", "rec.onnx"):
            if not os.path.isfile(os.path.join(weights, f)):
                raise FileNotFoundError(f"Thiếu trọng số {f} trong {os.path.abspath(weights)}")
        have = ort.get_available_providers()
        if "CUDAExecutionProvider" in have and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        self.weights, self.det_size, self.nets, self._local = weights, det_size, OrderedDict(), threading.local()
        self.lock = threading.RLock()
        self.tile = tile                                     # False: luôn ép cả ảnh vào một ô det_size
        self.threads = threads                               # số luồng CPU, 0: để onnxruntime tự chọn
        why = {}
        for d, half in [(d, h) for d in (EP if device == "auto" else [device]) for h in ((True, False) if d != "cpu" else (False,))]:
            if EP[d][0] not in have:
                why[d] = f"onnxruntime đang cài không có {EP[d][0]}"
                continue
            self.ep, self.gpu, self.half = EP[d], d != "cpu", half
            if self.gpu and device_id is not None:           # performance_preference sẽ át device_id nên bỏ đi
                self.ep = (EP[d][0], {k: v for k, v in EP[d][1].items() if k != "performance_preference"} | {"device_id": str(device_id)})
            self.lut = (np.arange(256) / 255).astype(np.float16 if half else np.float32)
            try:
                self.device = self.net("rec", BATCH, 32, 320).get_providers()[0]
                if self.device != EP[d][0]:                  # thiếu DLL thì onnxruntime lặng lẽ rơi về CPU
                    why[d] = "thiếu thư viện của GPU"
                elif np.isfinite(self.run("rec", np.zeros((BATCH, 1, 32, 320), np.uint8))[1]).all():
                    break
                else:
                    why[d] = "ra số NaN khi chạy thử"
            except Exception as e:                           # onnxruntime không có lớp lỗi chung nào khác
                why[d] = f"{type(e).__name__}: {str(e)[:300]}"
            self.nets.clear()
        else:
            raise RuntimeError(f"Không chạy được trên {device}. " + "; ".join(f"{d}: {w}" for d, w in why.items()))
        self.why = why                                       # vì sao bỏ qua các thiết bị ưu tiên hơn

    def warmup(self, sizes=()):
        """Mở và chạy thử trước các phiên. sizes: các cỡ ảnh (cao, rộng) sẽ gặp; trống thì chỉ chuẩn bị phần đọc dòng."""
        for w in WIDTHS if self.gpu else WIDTHS[:1]:
            self.run("rec", np.zeros((BATCH, 1, 32, w), np.uint8))
        for h, w in sizes:
            self.detect(np.zeros((h, w), np.uint8))
        return self

    def close(self):
        """Bỏ mọi phiên để trả bộ nhớ. Đọc tiếp sau đó vẫn được, phiên sẽ mở lại."""
        with self.lock:
            self.nets.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def timing(self):
        """Thời gian (ms) của lần read() gần nhất trên luồng đang gọi: load, det, crop, rec, total."""
        return getattr(self._local, "timing", {})

    def net(self, kind, n, h, w):
        """GPU: mỗi shape một phiên với shape đóng cứng (DirectML nhanh gấp 2-4 lần shape động). CPU: một phiên động."""
        key = (kind, n, h, w) if self.gpu else kind
        if key not in self.nets:
            o = ort.SessionOptions()
            o.log_severity_level = 3
            if not self.gpu:
                o.add_session_config_entry("session.intra_op.allow_spinning", "0")
                o.intra_op_num_threads = self.threads
            if self.gpu:
                o.enable_mem_pattern = False                 # DirectML bắt buộc
                for k, v in (("n", n), ("h", h), ("w", w)):
                    o.add_free_dimension_override_by_name(k, v)
            path = os.path.join(self.weights, kind + (".fp16.onnx" if self.half else ".onnx"))
            self.nets[key] = ort.InferenceSession(path, o, [self.ep], enable_fallback=0)
            while len(self.nets) > MAX_NETS:
                self.nets.popitem(last=False)
        self.nets.move_to_end(key)
        return self.nets[key]

    def run(self, kind, x):
        """x: uint8 [n, 1, h, w]"""
        shape, x = x.shape, {"x": self.lut[x]}
        with self.lock:
            s = self.net(kind, shape[0], *shape[2:])
            if self.gpu:                                     # DirectML sập cả tiến trình nếu hai luồng cùng chạy
                try:
                    return s.run(None, x)
                except Exception:                            # driver vừa khởi động lại: phiên cũ hỏng hết
                    self.nets.clear()
                    return self.net(kind, shape[0], *shape[2:]).run(None, x)
        return s.run(None, x)

    def heat(self, g, s):
        """Bản đồ dò của cả ảnh ở tỉ lệ s. Ảnh to hơn một ô thì dò từng ô chồng nhau rồi ghép."""
        h, w = (max(1, round(n * s)) for n in g.shape)
        if s != 1:
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        q = 128 if self.gpu else 32                          # GPU: ít cỡ khác nhau hơn
        size, bg = -(-self.det_size // q) * q, np.median(g[::16, ::16])
        out = np.zeros((-(-h // 4), -(-w // 4)), np.float32)
        for y in tile_starts(h, size):
            for x in tile_starts(w, size):
                p = g[y:y + size, x:x + size]
                t = np.full([-(-n // q) * q for n in p.shape], bg, np.uint8)
                t[:p.shape[0], :p.shape[1]] = p
                m = self.run("det", t[None, None])[0][0, 0][:-(-p.shape[0] // 4), :-(-p.shape[1] // 4)]
                a, b = 8 * (y > 0), 8 * (x > 0)              # sát mép ô thì mạng nhìn thiếu ngữ cảnh
                v = out[y // 4 + a:y // 4 + m.shape[0], x // 4 + b:x // 4 + m.shape[1]]
                np.maximum(v, m[a:, b:], out=v)
        return out

    def detect(self, g):
        s = min(1, self.det_size / max(g.shape))
        if self.tile and max(g.shape) > 2.5 * min(g.shape):  # ảnh dài: tính tỉ lệ theo cạnh ngắn
            s = min(1, self.det_size / min(g.shape))
        if self.tile:
            s = max(s, .25)                                  # nhỏ hơn nữa thì bản đồ dò chỉ còn nhiễu
        while True:
            boxes = find_lines(self.heat(g, s), 4 / s)
            clear = boxes and np.median([b[1][1] for b in boxes]) * s >= MIN_TEXT
            if clear or not self.tile or s == 2 or s == 1 and (not boxes or g.size > ZOOM_AREA):
                return boxes
            s = min(1, s * 2) if s < 1 else 2

    def recognize(self, ims, words=False):
        """Danh sách ảnh xám cao 32 -> [(chữ, độ tin)], words=True thì thêm [(từ, độ tin, đầu, cuối)] với đầu, cuối là phần 0..1 của bề rộng."""
        out, order = [None] * len(ims), sorted(range(len(ims)), key=lambda i: ims[i].shape[1])
        for k in range(0, len(ims), BATCH):
            part = order[k:k + BATCH]
            w = ims[part[-1]].shape[1]
            W = next((v for v in WIDTHS if v >= w), -(-w // 320) * 320) if self.gpu else -(-w // 32) * 32
            x = np.zeros((BATCH if self.gpu else len(part), 1, 32, W), np.uint8)
            for r, i in zip(x, part):
                a = ims[i]
                r[0, :, :a.shape[1]], r[0, :, a.shape[1]:] = a, np.median(a[:, -1])   # như synth.pad_width
            ids, probs = self.run("rec", x)
            for i, a, p in zip(part, ids.tolist(), probs.tolist()):
                out[i] = decode(a, p)
                if words:
                    end = ims[i].shape[1] / 4                # mỗi bước của mạng rộng 4 px, phần sau đó là lề đệm
                    out[i] += ([(t, c, min(1., u / end), min(1., v / end)) for t, c, u, v in decode_words(a, p)],)
        return out

    def read(self, img, *, min_conf=0., symbols=False, region=None, order="rows", rotate=False, words=False):
        """Đọc một ảnh -> [{"text", "conf", "row", "box"}] theo thứ tự đọc.

        conf: độ tin 0..1. row: số hàng, các ô cùng hàng trong bảng có cùng số. box: 4 góc, từ trên trái theo chiều kim đồng hồ.

        min_conf: bỏ các dòng có độ tin thấp hơn mức này (0..1).
        symbols: giữ cả dòng không có chữ hay số nào, ví dụ "***" (dễ lẫn nét kẻ).
        region: (x, y, rộng, cao) nếu chỉ cần đọc một vùng; toạ độ trả về vẫn theo cả ảnh.
        order: "rows" đọc theo hàng (hoá đơn, bảng), "columns" đọc hết cột trái rồi sang cột phải (báo, tờ rơi).
        rotate: ảnh đọc ra độ tin thấp thì thử thêm ba hướng xoay 90 độ; box vẫn theo ảnh gốc, bắt đầu từ góc trên trái của chữ.
        words: mỗi dòng có thêm "words": [{"text", "conf", "box"}] cho từng từ.
        """
        group = {"rows": group_rows, "columns": group_columns}.get(order)
        if not group:
            raise ValueError(f"order phải là rows hoặc columns, đang nhận {order!r}")
        t0 = time.perf_counter()
        g = to_gray(img)
        x0, y0, w, h = region or (0, 0, g.shape[1], g.shape[0])
        if min(x0, y0) < 0 or min(w, h) < 1 or x0 >= g.shape[1] or y0 >= g.shape[0]:
            raise ValueError(f"region {tuple(region)} nằm ngoài ảnh rộng {g.shape[1]}, cao {g.shape[0]}")
        g = g[y0:y0 + h, x0:x0 + w]
        opts = group, min_conf, symbols, words
        self._local.timing = {}
        load = time.perf_counter() - t0
        res = self._read(g, *opts)
        if rotate and trust(res) < .9:                       # đúng chiều thì độ tin luôn trên 0,95
            turned = [(res, 0)] + [(self._read(np.rot90(g, k), *opts), k) for k in (2, 1, 3)]
            res, k = max(turned, key=lambda r: trust(r[0]) * sum(len(l["text"]) for l in r[0]) ** .5)   # vài ký tự rác tin cậy cao không được thắng
            for r in with_words(res):
                r["box"] = unturn(r["box"], k, *g.shape)
        for r in with_words(res):
            r["box"] = (r["box"] + np.array([x0, y0])).round(1).tolist()
        self._local.timing |= {"load": load * 1e3, "total": (time.perf_counter() - t0) * 1e3}
        return res

    def read_text(self, img, **kw):
        """Như read() nhưng trả về một chuỗi: mỗi hàng một dòng, các ô cùng hàng cách nhau bằng tab."""
        return "\n".join("\t".join(r["text"] for r in row) for _, row in groupby(self.read(img, **kw), key=lambda r: r["row"]))

    def read_lines(self, imgs):
        """Mỗi ảnh là đúng một dòng chữ, đã cắt sát -> [(chữ, độ tin)]. Bỏ qua bước dò nên nhanh hơn read()."""
        out = []
        for g in map(to_gray, imgs):
            h, w = g.shape
            out.append(cv2.resize(g, (max(8, round(w * 32 / h)), 32), interpolation=cv2.INTER_AREA if h > 32 else cv2.INTER_CUBIC))
        return self.recognize(out)

    def _read(self, g, group, min_conf, symbols, words):
        t1 = time.perf_counter()
        rows = [(i, b) for i, r in enumerate(group(self.detect(g))) for b in r]
        t2 = time.perf_counter()
        cut = [crop(g, b) for _, b in rows]
        t3 = time.perf_counter()
        slab = lambda p, a, b: np.stack([p[0] + (p[1] - p[0]) * a, p[0] + (p[1] - p[0]) * b, p[3] + (p[2] - p[3]) * b, p[3] + (p[2] - p[3]) * a])
        res = [{"text": t, "conf": round(c, 4), "row": i, "box": p.astype(float)}
               | ({"words": [{"text": s, "conf": round(q, 4), "box": slab(p.astype(float), u, v)} for s, q, u, v in more[0]]} if words else {})
               for (i, _), (p, _), (t, c, *more) in zip(rows, cut, self.recognize([a for _, a in cut], words))
               if round(c, 4) >= min_conf and t and (symbols or any(map(str.isalnum, t)))]
        spent = {"det": t2 - t1, "crop": t3 - t2, "rec": time.perf_counter() - t3}
        self._local.timing = {k: self._local.timing.get(k, 0) + v * 1e3 for k, v in spent.items()}
        return res
