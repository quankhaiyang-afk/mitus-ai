"""Đo độ đúng và tốc độ trên samples/. Chạy: python bench.py [--device auto] [--runs 20] [--easyocr]"""
import argparse
import json
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

from mitus.metrics import distance

SAMPLES = Path(__file__).parent / "samples"
WARMUP = 3


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def align(pred, gold):
    """Ghép 1-1 từng dòng, cặp giống nhất trước, không xét thứ tự -> [(nhãn, dự đoán, số ký tự lỗi)].

    Dòng nhãn không được ghép tính thiếu cả dòng, dòng dự đoán không được ghép tính thừa cả dòng (phía kia là "").
    """
    pred, gold = [p for p in map(norm, pred) if p], [g for g in map(norm, gold) if g]
    pairs = []
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            d = distance(g, p)
            pos = abs(i / len(gold) - j / len(pred))  # hai cặp giống ngang nhau: ưu tiên vị trí gần
            pairs.append((d / max(len(g), len(p)), pos, i, j, d))
    out, left_g, left_p = [], set(range(len(gold))), set(range(len(pred)))
    for ratio, _, i, j, d in sorted(pairs):
        if ratio < 1 and i in left_g and j in left_p:
            left_g.remove(i)
            left_p.remove(j)
            out.append((i, (gold[i], pred[j], d)))
    out += [(i, (gold[i], "", len(gold[i]))) for i in left_g] + [(len(gold), ("", pred[j], len(pred[j]))) for j in sorted(left_p)]
    return [r for _, r in sorted(out, key=lambda r: r[0])]


def score(pred, gold):
    """Trả về (số ký tự lỗi, số dòng đúng hoàn toàn)."""
    rows = align(pred, gold)
    return sum(d for *_, d in rows), sum(d == 0 for *_, d in rows)


def load(folder=SAMPLES):
    out = []
    for f in sorted(Path(folder).iterdir()):
        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic"):
            if not f.with_suffix(".txt").exists():
                print(f"Bỏ qua {f.name}: chưa có {f.stem}.txt", file=sys.stderr)
                continue
            out.append((f, [g for g in map(norm, f.with_suffix(".txt").read_text("utf-8").splitlines()) if g]))
    return out


def bench(name, read, data, runs, warmup=WARMUP, errors=False):
    """read(path) -> (danh sách chữ, ms)."""
    print(f"\n== {name} ==\n{'ảnh':<26}{'ký tự':>9}{'dòng đúng':>17}{'ms':>9}")
    E = C = X = N = 0
    all_ms, rows = [], []
    for path, gold in data:
        first = read(path)[1] if warmup else None
        for _ in range(warmup - 1):  # mỗi cỡ ảnh mới đều phải khởi động lại
            read(path)
        res = [read(path) for _ in range(runs)]
        ms = statistics.median(r[1] for r in res)
        err, exact = score(res[-1][0], gold)
        chars = sum(map(len, gold))
        print(f"{path.name:<26}{1 - err / max(1, chars):>9.2%}{f'{exact}/{len(gold)}':>17}{ms:>9.1f}", flush=True)
        for g, p, d in align(res[-1][0], gold) if errors else ():
            if d:
                print(f"    nhãn: {g or '(không có)'}\n    đọc:  {p or '(sót)'}")
        E, C, X, N = E + err, C + chars, X + exact, N + len(gold)
        all_ms.append(ms)
        rows.append({"image": path.name, "accuracy": round(1 - err / max(1, chars), 5), "exact": exact, "lines": len(gold), "ms": round(ms, 1),
                     "p95": round(float(np.percentile([r[1] for r in res], 95)), 1), "first": first and round(first, 1)})
    print(f"{'GỘP':<26}{1 - E / max(1, C):>9.2%}{f'{X}/{N} {X / max(1, N):.1%}':>17}{statistics.median(all_ms):>9.1f}")
    if warmup:
        print(f"Lần đọc đầu của mỗi ảnh: trung vị {statistics.median(r['first'] for r in rows):.1f} ms; p95 sau khởi động: {max(r['p95'] for r in rows):.1f} ms (ảnh chậm nhất)")
    return {"name": name, "accuracy": round(1 - E / max(1, C), 5), "exact": X, "lines": N, "ms": round(statistics.median(all_ms), 1), "images": rows}


def timed(fn):
    def read(path):
        t = time.perf_counter()
        texts = fn(str(path))
        return texts, (time.perf_counter() - t) * 1000
    return read


def easy_lines(items):
    """EasyOCR trả từng cụm từ: nối cụm sát nhau trên cùng hàng thành dòng như nhãn."""
    rows = []
    for box, text, _ in sorted(items, key=lambda r: min(p[0] for p in r[0])):
        b = np.array(box, float)
        x0, x1, h = b[:, 0].min(), b[:, 0].max(), np.linalg.norm(b[3] - b[0])
        yl, yr = b[[0, 3], 1].mean(), b[[1, 2], 1].mean()
        for r in rows:
            m = min(h, r["h"])
            if abs(r["y"] - yl) < 0.5 * m and -0.5 * m < x0 - r["x1"] < 0.8 * m:
                r.update(text=r["text"] + " " + text, x1=x1, y=yr)
                break
        else:
            rows.append({"text": text, "x1": x1, "y": yr, "h": h, "top": yl})
    return [r["text"] for r in sorted(rows, key=lambda r: r["top"])]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"])
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--easyocr", action="store_true", help="đo thêm EasyOCR (CPU, vi+en), 1 lượt mỗi ảnh")
    ap.add_argument("--errors", action="store_true", help="in từng dòng đọc sai")
    ap.add_argument("--json", metavar="TỆP", help="ghi số liệu của Mitus ra tệp này")
    ap.add_argument("--min-acc", type=float, default=0., metavar="0..1", help="thoát với mã 1 nếu độ đúng ký tự thấp hơn mức này")
    ap.add_argument("--samples", default=SAMPLES, help="thư mục ảnh của bạn, mỗi ảnh kèm tệp .txt cùng tên, mỗi dòng chữ một dòng")
    a = ap.parse_args(argv)
    if a.runs < 1:
        ap.error("--runs phải từ 1 trở lên")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data = load(a.samples)
    if not data:
        sys.exit(f"{a.samples} chưa có ảnh kèm nhãn .txt")
    failed = False
    try:
        from mitus.ocr import MitusOCR
        m = MitusOCR(device=a.device, det_size=960)
    except Exception as e:  # python toàn máy có EasyOCR nhưng có thể thiếu gói hoặc trọng số của Mitus
        if not a.easyocr:
            raise
        print(f"BỎ QUA Mitus, chỉ đo EasyOCR: {e}")
    else:
        stages = []

        def read(path):
            texts, ms = timed(lambda p: [r["text"] for r in m.read(p)])(path)
            stages.append((m.timing["det"], m.timing["rec"]))
            return texts, ms

        result = bench(f"Mitus AI ({m.device})", read, data, a.runs, errors=a.errors)
        if a.json:
            Path(a.json).write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
        failed = result["accuracy"] < a.min_acc
        det, rec = np.median(stages, axis=0)
        print(f"Trung vị từng khâu: dò {det:.1f} ms, đọc {rec:.1f} ms (cột ms ở bảng gồm cả mở ảnh)")
    if failed:
        sys.exit(f"Độ đúng {result['accuracy']:.2%} thấp hơn mức yêu cầu {a.min_acc:.2%}")
    if a.easyocr:
        import easyocr
        r = easyocr.Reader(["vi", "en"], gpu=False, verbose=False, download_enabled=False)
        r.readtext(str(data[0][0]))
        bench("EasyOCR (cpu)", timed(lambda p: easy_lines(r.readtext(p))), data, 1, warmup=0)


if __name__ == "__main__":
    main()
