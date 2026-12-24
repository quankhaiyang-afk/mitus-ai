"""Dòng lệnh: python -m mitus anh.png [thêm ảnh] [--json]. Xem --help."""
import argparse
import contextlib
import glob
import json
import os
import re
import sys
import time

from . import __version__


EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic", ".pdf")


def parser():
    ap = argparse.ArgumentParser(prog="mitus", description="Đọc chữ tiếng Việt và tiếng Anh trong ảnh.")
    ap.add_argument("--version", action="version", version=f"mitus {__version__}")
    ap.add_argument("images", nargs="*", help="ảnh hoặc thư mục cần đọc, dùng được *.png; - là đọc từ stdin")
    ap.add_argument("--clipboard", action="store_true", help="đọc ảnh đang có trong clipboard")
    ap.add_argument("-r", "--recursive", action="store_true", help="đọc cả thư mục con")
    ap.add_argument("-f", "--format", choices=["text", "json", "jsonl", "tsv", "hocr"], default="text",
                    help="text: chữ thuần; json: một đối tượng {tên ảnh: các dòng}; jsonl: mỗi ảnh một dòng JSON, ghi dần; tsv: bảng mở bằng Excel; hocr: chuẩn hOCR")
    ap.add_argument("--rows", action="store_const", dest="format", const="rows", help="chữ thuần, các ô cùng hàng nằm trên một dòng, cách nhau bằng tab")
    ap.add_argument("--json", action="store_const", dest="format", const="json", help="như --format json")
    ap.add_argument("-o", "--out", help="ghi kết quả ra tệp này (UTF-8) thay vì in ra màn hình")
    ap.add_argument("--out-dir", metavar="THƯ_MỤC", help="mỗi ảnh một tệp kết quả trong thư mục này")
    ap.add_argument("--skip-existing", action="store_true", help="với --out-dir: bỏ qua ảnh đã có kết quả")
    ap.add_argument("--draw", metavar="THƯ_MỤC", help="lưu thêm ảnh có khung quanh từng dòng vào thư mục này")
    ap.add_argument("--min-conf", type=float, default=0., metavar="0..1", help="bỏ dòng có độ tin thấp hơn mức này")
    ap.add_argument("--symbols", action="store_true", help="giữ cả dòng chỉ có ký hiệu")
    ap.add_argument("--rotate", action="store_true", help="tự dựng lại ảnh nằm ngang hoặc lộn ngược")
    ap.add_argument("--columns", action="store_true", help="đọc hết cột trái rồi mới sang cột phải")
    ap.add_argument("--words", action="store_true", help="kèm toạ độ từng từ (json, jsonl, hocr)")
    ap.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "RỘNG", "CAO"), help="chỉ đọc vùng này của ảnh")
    ap.add_argument("--device", choices=["auto", "cuda", "dml", "cpu"], help="mặc định: tự chọn CUDA > DirectML > CPU")
    ap.add_argument("--det-size", type=int, default=960, help="cỡ ô dò, giảm để nhanh hơn khi chữ to (mặc định 960)")
    ap.add_argument("--threads", type=int, default=0, help="số luồng CPU, 0 là tự chọn")
    ap.add_argument("--device-id", type=int, help="chọn GPU khi máy có nhiều card")
    ap.add_argument("--weights", help="thư mục trọng số khác")
    ap.add_argument("--time", action="store_true", help="in thời gian từng khâu ra stderr")
    ap.add_argument("--info", action="store_true", help="in thông tin máy và thiết bị đang dùng rồi thoát")
    return ap


def expand(items, deep=False):
    """Khai triển thư mục, và * ? (cmd, PowerShell không tự làm)."""
    out = []
    for p in items:
        if os.path.isdir(p):
            found = glob.glob(os.path.join(glob.escape(p), "**" if deep else "", "*"), recursive=deep)
            out += sorted(f for f in found if f.lower().endswith(EXTS) and os.path.isfile(f))
            continue
        out += [p] if os.path.exists(p) or not glob.has_magic(p) else sorted(glob.glob(p, recursive=True)) or [p]
    return out


def name_for(p, files):
    """Tên tệp kết quả của ảnh p. Giữ đuôi ảnh, và cả đường dẫn khi hai thư mục có ảnh trùng tên, để không đè nhau."""
    base = os.path.basename(p)
    same = sum(os.path.basename(f) == base for f in files) > 1
    return re.sub(r"[\\/:]+", "_", os.path.normpath(p)).strip("_.") if same else base


def clipboard():
    from PIL import ImageGrab
    im = ImageGrab.grabclipboard()
    if isinstance(im, list) and im:                          # chép tệp ảnh trong Explorer thì nhận được danh sách tên
        return im[0]
    if im is None or isinstance(im, list):
        raise ValueError("không có ảnh nào trong clipboard")
    return im


def info(ocr):
    """Mọi thứ cần gửi kèm khi báo lỗi."""
    import platform
    from importlib.metadata import distributions

    import cv2
    import numpy
    import onnxruntime
    packs = sorted({f"{d.metadata['Name']} {d.version}" for d in distributions() if (d.metadata["Name"] or "").lower().startswith("onnxruntime")})
    print(f"mitus {__version__}, Python {platform.python_version()}, {platform.platform()}")
    print(f"numpy {numpy.__version__}, OpenCV {cv2.__version__}, {', '.join(packs)}")
    print(f"onnxruntime hỗ trợ: {', '.join(onnxruntime.get_available_providers())}")
    print(f"đang dùng: {ocr.device}" + (" fp16" if ocr.half else " fp32"))
    for d, w in ocr.why.items():
        print(f"bỏ qua {d}: {w}")
    if len(packs) > 1:
        print("CẢNH BÁO: cài chồng nhiều gói onnxruntime thì chỉ một gói có tác dụng, GPU có thể biến mất. Gỡ hết rồi cài lại một gói.")


def main(argv=None):
    try:
        return run(argv)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:                                  # ví dụ: mitus ... | head
        sys.stdout = open(os.devnull, "w")                   # để Python khỏi báo lỗi lần nữa lúc đóng stdout
        return 0


def run(argv):
    for s in (sys.stdout, sys.stderr):                       # cmd cũ của Windows không in được tiếng Việt
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = parser()
    a = ap.parse_args(argv)
    if not a.images and not a.clipboard and not a.info:
        ap.error("cần ít nhất một ảnh, hoặc --clipboard")
    from .ocr import MitusOCR                                # sau parse_args để --help không phải chờ nạp onnxruntime
    ocr = MitusOCR(weights=a.weights, device=a.device, det_size=a.det_size, threads=a.threads, device_id=a.device_id)
    if a.info:
        info(ocr)
        return 0
    source = lambda p: clipboard() if a.clipboard and p == "clipboard" else sys.stdin.buffer.read() if p == "-" else p
    opts = dict(min_conf=a.min_conf, symbols=a.symbols, rotate=a.rotate, words=a.words, region=a.region, order="columns" if a.columns else "rows")
    files = expand(a.images, a.recursive) + ["clipboard"] * a.clipboard
    if not files:
        print("mitus: không có ảnh nào", file=sys.stderr)
        return 1
    if not a.out_dir:
        return batch(a, ocr, files, a.out, source, opts)
    os.makedirs(a.out_dir, exist_ok=True)
    bad, ext = 0, {"text": "txt", "rows": "txt"}.get(a.format, a.format)
    for p in files:
        dst = os.path.join(a.out_dir, name_for(p, files) + "." + ext)
        if a.skip_existing and os.path.exists(dst):
            continue
        if batch(a, ocr, [p], dst + ".tmp", source, opts):
            bad = 1
            os.remove(dst + ".tmp")
        else:
            os.replace(dst + ".tmp", dst)
    return bad


def batch(a, ocr, files, path, source, opts):
    """Đọc các ảnh rồi ghi vào một tệp (hoặc stdout). Trả về mã thoát."""
    import cv2

    from .image import pages
    from .output import STREAM, TSV_HEAD, draw, hocr
    res, bad = {}, 0
    with open(path, "w", encoding="utf-8-sig" if a.format == "tsv" else "utf-8", newline="\n") if path else contextlib.nullcontext(sys.stdout) as out:
        if a.format == "tsv":
            out.write(TSV_HEAD)
        for p in files:
            try:
                t = time.perf_counter()
                for n, g in enumerate(pages(source(p)), 1):
                    load = (time.perf_counter() - t) * 1e3   # ảnh được giải mã ở pages(), không phải trong read()
                    name = f"{p}#{n}" if n > 1 else p
                    r = ocr.read(g, **opts)
                    if a.time:
                        print(f"{name}: " + ", ".join(f"{k} {v:.0f} ms" for k, v in (ocr.timing | {"load": load, "total": ocr.timing["total"] + load}).items()), file=sys.stderr)
                    if a.draw:
                        os.makedirs(a.draw, exist_ok=True)
                        base = name_for(p, files) + (f"_{n}" if n > 1 else "")
                        cv2.imencode(".png", draw(g, r))[1].tofile(os.path.join(a.draw, base + ".png"))   # imwrite hỏng với tên có dấu
                    if a.format in STREAM:
                        out.write(STREAM[a.format](name, r, g.shape, len(files) > 1 or n > 1))
                        out.flush()
                    else:
                        res[name] = r, g.shape
                    t = time.perf_counter()
            except BrokenPipeError:
                raise
            except (OSError, ValueError) as e:
                bad += 1
                print(f"mitus: {p}: {e}", file=sys.stderr)
                if a.format == "jsonl":
                    print(json.dumps({"image": p, "error": str(e)}, ensure_ascii=False), file=out, flush=True)
        if a.format == "json":
            print(json.dumps({k: r for k, (r, _) in res.items()}, ensure_ascii=False), file=out)
        elif a.format == "hocr":
            out.write(hocr([(k, *v) for k, v in res.items()]))
    return 1 if bad else 0
