"""Chuyển kết quả của MitusOCR.read() sang các định dạng khác."""
import json
import math
from itertools import groupby
from xml.sax.saxutils import escape


def as_text(name, res, size, many):
    head = f"== {name}\n" if many else ""
    return head + "\n".join(r["text"] for r in res) + "\n"


def as_rows(name, res, size, many):
    head = f"== {name}\n" if many else ""
    return head + "\n".join("\t".join(r["text"] for r in row) for _, row in groupby(res, key=lambda r: r["row"])) + "\n"


def as_jsonl(name, res, size, many):
    return json.dumps({"image": name, "width": size[1], "height": size[0], "lines": res}, ensure_ascii=False) + "\n"


def rect(box):
    """Khung đứng (x, y, rộng, cao) bao quanh 4 góc."""
    xs, ys = zip(*box)
    x, y = math.floor(min(xs)), math.floor(min(ys))
    return x, y, math.ceil(max(xs)) - x, math.ceil(max(ys)) - y


TSV_HEAD = "image\trow\tconf\tx\ty\twidth\theight\ttext\n"


def as_tsv(name, res, size, many):
    return "".join("\t".join(map(str, (name, r["row"], r["conf"], *rect(r["box"]), r["text"]))) + "\n" for r in res)


STREAM = {"text": as_text, "rows": as_rows, "jsonl": as_jsonl, "tsv": as_tsv}                # ghi được ngay sau mỗi ảnh


def hocr(pages):
    """pages: [(tên, kết quả, (cao, rộng))] -> một tài liệu hOCR. Có "words" trong kết quả thì xuất tới từng từ."""
    bbox = lambda b: "bbox %d %d %d %d" % ((r := rect(b))[0], r[1], r[0] + r[2], r[1] + r[3])
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<html xmlns="http://www.w3.org/1999/xhtml" lang="vi"><head><title></title>',
           '<meta name="ocr-system" content="mitus"/><meta name="ocr-capabilities" content="ocr_page ocr_line ocrx_word"/></head><body>']
    for n, (name, res, size) in enumerate(pages, 1):
        out.append(f"<div class='ocr_page' id='page_{n}' title='image &quot;{escape(name, {chr(39): "&#39;", chr(34): "&#34;"})}&quot;; bbox 0 0 {size[1]} {size[0]}'>".replace("'image \"", "'image \""))
        for i, r in enumerate(res):
            words = r.get("words") or [r]
            out.append(f"<span class='ocr_line' id='line_{n}_{i}' title='{bbox(r['box'])}'>" + " ".join(
                f"<span class='ocrx_word' id='word_{n}_{i}_{k}' title='{bbox(w['box'])}; x_wconf {round(w['conf'] * 100)}'>{escape(w['text'])}</span>"
                for k, w in enumerate(words)) + "</span><br/>")
        out.append("</div>")
    return "\n".join(out) + "\n</body></html>\n"


def draw(g, res):
    """Ảnh màu BGR có khung quanh từng dòng: xanh khi độ tin từ 0,9, cam khi thấp hơn."""
    import cv2
    import numpy as np
    out, px = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), max(1, round(max(g.shape) / 700))
    for r in res:
        cv2.polylines(out, [np.int32(np.round(r["box"]))], True, (60, 160, 0) if r["conf"] >= .9 else (0, 110, 255), px, cv2.LINE_AA)
    return out
